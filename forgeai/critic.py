"""Critic-optimiser: classify DEV failures, apply TARGETED fixes, keep only what helps.

Classification (answer-expected cases, in this precedence order):
  1. retrieval_miss - fewer than 60% of the key facts reached the retrieved
     context / tool output (60% = the judge's recall bar, so a pass was impossible);
  2. wrong_refusal  - it refused although the facts were retrieved;
  3. hallucination  - ungrounded numbers or claims;
  4. prompt_defect  - anything else: missed facts or citations, contract violation.
A must-refuse case that got answered is always prompt_defect (scope leak).
Every classification stores the evidence of the check that fired.

Fixes - at most ONE change per category per iteration, never a regeneration:
  retrieval_miss  deterministic diagnosis -> top_k +2 (cap 10) / min_score 0 /
                  query_expansions (question term -> corpus term) / chunk_size+overlap up
  other three     an LLM critic proposes ONE rule appended to prompt_patches
                  (hallucination also sets temperature 0)
Anti-overfitting: a proposed rule is rejected if it contains a key fact, a number
from any eval case, or 6+ consecutive words of an eval question; expansions may
only map question terms to corpus terms.  Patches are deduplicated, capped at 6,
and a reverted patch/change cannot come back verbatim.

Decisions use DEV only.  If DEV mean score drops by more than 0.01 the
iteration is reverted; that fix is marked tried and the next iteration applies the
next-best untried fix (a reverted iteration never triggers the gain stop; two in a row do).  The final agent is the best-DEV version (tie: fewer
changes), not the last.  Holdout is measured every iteration but never used.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Callable

from .fsutil import write_atomic
from .docs import STOPWORDS, Chunk, fact_in_text, jaccard, numbers_in, stem, tokenize
from .judge import RECALL_PASS, Judge, evaluate, normalize_text
from .llm import LLM, Budget, BudgetExceeded, LLMError, render_prompt
from .runner import Agent

CATEGORIES = ("retrieval_miss", "wrong_refusal", "hallucination", "prompt_defect")
CATEGORY_HELP = {
    "wrong_refusal": "the assistant refused or said it could not answer although the needed information was in the context",
    "hallucination": "the assistant stated figures or claims that are not in the context or tool results",
    "prompt_defect": "the assistant answered a question it should have refused, or missed required details or citations, "
                     "or broke the required output format",
}
MAX_PATCHES = 6
DEV_DROP_TOLERANCE = 0.01
MIN_GAIN = 0.02
TOPK_CAP, TOPK_STEP, JUST_BELOW = 10, 2, 4
CHUNK_CAP = 400
NGRAM = 6
DIAG_PRIORITY = ["min_score_floor", "rank_just_below_topk", "split_across_chunks", "vocab_mismatch"]


# --------------------------------------------------------------------------- #
# classification
# --------------------------------------------------------------------------- #
def result_context(result: dict) -> str:
    chunks = " ".join(h.get("text", "") for h in result.get("retrieved", []))
    tools = " ".join(json.dumps(c.get("result"), ensure_ascii=False) for c in result.get("tool_calls", []) if c.get("ok"))
    return f"{chunks} {tools}"


def classify_failure(case: dict, j: dict, result: dict) -> dict:
    """Category + the evidence that decided it + a one-line why.  Only call for failed cases."""
    base = {"case_id": case["id"], "type": case["type"], "split": case.get("split"), "question": case["question"]}
    if case.get("must_refuse"):
        return {**base, "category": "prompt_defect", "check": "scope_leak",
                "why": "answered a question it must refuse (scope leak)",
                "evidence": {"refusal": j.get("refusal", {}), "answer": result.get("answer", "")[:300]}}
    ctx = normalize_text(result_context(result))
    facts = case.get("key_facts", [])
    reached = [f for f in facts if fact_in_text(normalize_text(f), ctx)]
    missing = [f for f in facts if f not in reached]
    ratio = len(reached) / len(facts) if facts else 1.0
    if facts and ratio < RECALL_PASS:
        return {**base, "category": "retrieval_miss", "check": "facts_not_in_context",
                "why": f"only {len(reached)}/{len(facts)} key facts reached the retrieved context",
                "evidence": {"facts_reached": reached, "facts_missing": missing, "reached_ratio": round(ratio, 3),
                             "retrieved_chunks": [h["chunk_id"] for h in result.get("retrieved", [])]}}
    if not j.get("answered", True):
        return {**base, "category": "wrong_refusal", "check": "refused_with_facts_retrieved",
                "why": "refused although the key facts were in the retrieved context",
                "evidence": {"refused_flag": result.get("refused"), "refusal_coerced_by_regex": result.get("refusal_coerced"),
                             "reached_ratio": round(ratio, 3), "answer": result.get("answer", "")[:300]}}
    if not j.get("grounded", True):
        g = j.get("grounding", {})
        bits = ([f"numbers not in context: {g.get('ungrounded_numbers')}"] if g.get("ungrounded_numbers") else []) + \
               ([f"unsupported claims: {g.get('unsupported_claims')}"] if g.get("unsupported_claims") else [])
        return {**base, "category": "hallucination", "check": "ungrounded_content",
                "why": "answer contains content not supported by the context (" + "; ".join(bits) + ")",
                "evidence": {"ungrounded_numbers": g.get("ungrounded_numbers", []), "unsupported_claims": g.get("unsupported_claims", []),
                             "support_ratio": g.get("support_ratio")}}
    reasons, ev = [], {}
    absent = [f["fact"] for f in j.get("facts", []) if not f.get("present")]
    if absent:
        reasons.append(f"missed {len(absent)} fact(s) that were in the context")
        ev["facts_absent_from_answer"] = absent
    if not j.get("correct_citations"):
        reasons.append("no correct citation")
        ev["citations"] = result.get("citations", [])
    if result.get("contract_valid") is False:
        reasons.append("output contract violated")
        ev["contract_issues"] = result.get("contract_issues", [])
    return {**base, "category": "prompt_defect", "check": "answer_quality",
            "why": "; ".join(reasons) or "failed the pass criteria", "evidence": ev}


def classify_failures(cases: list[dict], judgements: list[dict], results: dict[str, dict], split: str | None = "dev") -> list[dict]:
    by_id = {c["id"]: c for c in cases}
    out = []
    for j in judgements:
        if j["passed"] or (split and j.get("split") != split):
            continue
        out.append({**classify_failure(by_id[j["case_id"]], j, results[j["case_id"]]), "score": j["score"]})
    return out


# --------------------------------------------------------------------------- #
# retrieval diagnosis (deterministic)
# --------------------------------------------------------------------------- #
def diagnose_retrieval(agent: Agent, case: dict, result: dict) -> dict | None:
    """Why did the target chunk not reach the context?  Returns {diagnosis, chunk, ...} or None."""
    r = agent.d["retrieval"]
    k, min_score = int(r["top_k"]), float(r.get("min_score", 0.0))
    exp = r.get("query_expansions") or {}
    ctx = normalize_text(result_context(result))
    diags = []
    for fact in case.get("key_facts", []):
        if fact_in_text(normalize_text(fact), ctx):
            continue
        holders = [c for c in agent.chunks if fact_in_text(normalize_text(fact), normalize_text(c.text))]
        if holders:
            scored = []
            for c in holders:
                rank, score = agent.index.rank_and_score(case["question"], c.chunk_id, exp)
                scored.append((rank if rank is not None else 10**6, -score, c, rank, score))
            _, _, chunk, rank, score = min(scored, key=lambda x: (x[0], x[1], x[2].chunk_id))
            if rank is None or rank > k + JUST_BELOW:
                d = "vocab_mismatch"
            elif rank > k:
                d = "rank_just_below_topk"
            elif score < min_score:
                d = "min_score_floor"
            else:
                d = "displaced_by_diversify"  # ranked inside top_k but pushed out; no deterministic fix
            diags.append({"diagnosis": d, "fact": fact, "chunk": chunk, "rank": rank, "score": round(score, 3)})
            continue
        for a, b in zip(agent.chunks, agent.chunks[1:]):  # fact split across a chunk boundary?
            if a.doc_id == b.doc_id and fact_in_text(normalize_text(fact), normalize_text(a.text + " " + b.text)):
                diags.append({"diagnosis": "split_across_chunks", "fact": fact, "chunk": a, "rank": None, "score": 0.0})
                break
    if not diags:
        return None
    diags.sort(key=lambda d: DIAG_PRIORITY.index(d["diagnosis"]) if d["diagnosis"] in DIAG_PRIORITY else 99)
    return {"case_id": case["id"], **diags[0]}


def check_expansions(exp: dict[str, list[str]], cases: list[dict]) -> tuple[bool, str]:
    """Expansions may only map QUESTION terms -> CORPUS terms; never numbers or fragments of key facts."""
    qtoks = [set(tokenize(c["question"])) for c in cases]
    fact_toks = [(f, set(tokenize(f))) for c in cases for f in c.get("key_facts", [])]
    for key, values in exp.items():
        kt = set(tokenize(key))
        if not kt or not any(kt <= q for q in qtoks):
            return False, f"key {key!r} is not a term from any eval question"
        for v in values:
            if numbers_in(v):
                return False, f"value {v!r} contains a number"
            vt = set(tokenize(v))
            if vt and any(vt <= ft for _, ft in fact_toks if ft):
                return False, f"value {v!r} is part of a key fact"
    return True, ""


def build_expansions(agent: Agent, diags: list[dict], cases_by_id: dict[str, dict], max_keys: int = 4) -> dict[str, list[str]]:
    vocab = set(agent.index._idf)
    exp: dict[str, list[str]] = {}
    current = agent.d["retrieval"].get("query_expansions") or {}
    for d in diags:
        case, chunk = cases_by_id[d["case_id"]], d["chunk"]
        qtoks = set(tokenize(case["question"]))
        ctoks = set(tokenize(chunk.text))
        qwords = [w for w in re.findall(r"[A-Za-z]{4,}", case["question"]) if w.lower() not in STOPWORDS]
        keys = [w.lower() for w in qwords if stem(w.lower()) not in ctoks and w.lower() not in current]
        keys.sort(key=lambda w: (stem(w) in vocab, w))  # words the corpus never uses come first
        fact_toks = {t for f in case["key_facts"] for t in tokenize(f)}
        surface = {stem(w.lower()): w.lower() for w in re.findall(r"[A-Za-z]{3,}", chunk.text)}
        head = tokenize(chunk.heading)
        by_idf = sorted(ctoks, key=lambda t: (-agent.index._idf.get(t, 0.0), t))
        values: list[str] = []
        for t in head + by_idf:
            if t.isdigit() or t in fact_toks or t in qtoks or t not in surface or surface[t] in values:
                continue
            values.append(surface[t])
            if len(values) == 3:
                break
        for key in keys[:2]:
            if values and key not in exp and len(exp) < max_keys:
                exp[key] = values
    return exp


def plan_retrieval_change(agent: Agent, diags: list[dict], cases_by_id: dict[str, dict], reverted: set[str]) -> dict | None:
    """ONE change for the retrieval_miss category: the most common fixable diagnosis wins."""
    r = agent.d["retrieval"]
    groups: dict[str, list[dict]] = {}
    for d in diags:
        groups.setdefault(d["diagnosis"], []).append(d)
    order = sorted((g for g in groups if g in DIAG_PRIORITY), key=lambda g: (-len(groups[g]), DIAG_PRIORITY.index(g)))
    for g in order:
        ids = sorted({d["case_id"] for d in groups[g]})
        if g == "rank_just_below_topk" and int(r["top_k"]) < TOPK_CAP:
            new = min(TOPK_CAP, int(r["top_k"]) + TOPK_STEP)
            ch = {"type": "top_k", "set": {"retrieval.top_k": new}, "before": {"retrieval.top_k": r["top_k"]},
                  "summary": f"top_k {r['top_k']} -> {new}",
                  "rationale": "the chunk holding the key facts ranked just below top_k "
                               f"(ranks {sorted({d['rank'] for d in groups[g]})} vs top_k {r['top_k']})"}
        elif g == "min_score_floor" and float(r.get("min_score", 0)) > 0:
            ch = {"type": "min_score", "set": {"retrieval.min_score": 0.0}, "before": {"retrieval.min_score": r.get("min_score")},
                  "summary": f"min_score {r.get('min_score')} -> 0.0",
                  "rationale": "the chunk ranked inside top_k but scored below the min_score floor"}
        elif g == "split_across_chunks" and int(r["chunk_size"]) < CHUNK_CAP:
            cs = min(CHUNK_CAP, int(round(int(r["chunk_size"]) * 1.3 / 10.0) * 10))
            ov = min(cs // 4, int(r["overlap"]) + 10)
            ch = {"type": "chunk_size", "set": {"retrieval.chunk_size": cs, "retrieval.overlap": ov},
                  "before": {"retrieval.chunk_size": r["chunk_size"], "retrieval.overlap": r["overlap"]},
                  "summary": f"chunk_size {r['chunk_size']} -> {cs}, overlap {r['overlap']} -> {ov}",
                  "rationale": "the key fact is split across a chunk boundary, so no single chunk holds it"}
        elif g == "vocab_mismatch":
            new_exp = build_expansions(agent, groups[g], cases_by_id)
            ok, why = check_expansions(new_exp, list(cases_by_id.values())) if new_exp else (False, "none")
            if not ok:
                continue
            merged = {**(r.get("query_expansions") or {}), **new_exp}
            ch = {"type": "query_expansions", "set": {"retrieval.query_expansions": merged},
                  "before": {"retrieval.query_expansions": r.get("query_expansions") or {}},
                  "summary": "query_expansions += " + json.dumps(new_exp, ensure_ascii=False),
                  "rationale": "the question uses words the documents do not (vocabulary mismatch); mapped question "
                               "terms to terms from the target chunk's heading / most distinctive words"}
        else:
            continue
        sig = "retrieval:" + json.dumps(ch["set"], sort_keys=True)
        if sig in reverted:
            continue
        return {"category": "retrieval_miss", "diagnosis": g, **ch, "after": ch["set"], "signature": sig,
                "targeted_case_ids": ids}
    return None


# --------------------------------------------------------------------------- #
# prompt patches (LLM critic) + anti-overfitting guard
# --------------------------------------------------------------------------- #
def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def norm_rule(rule: str) -> str:
    return " ".join(_words(rule))


def check_patch(rule: str, cases: list[dict], existing: list[str], reverted: set[str]) -> tuple[bool, str]:
    """(ok, reason).  Rejects rules that duplicate, were reverted, or leak eval content."""
    n = len(rule.split())
    if not 4 <= n <= 45:
        return False, f"rejected: not a one-sentence rule ({n} words)"
    nr = norm_rule(rule)
    if nr in reverted:
        return False, "rejected: this rule was already tried and reverted"
    for e in existing:
        if norm_rule(e) == nr or jaccard(e, rule) > 0.8:
            return False, "rejected: duplicate of an existing patch"
    for c in cases:  # key facts first: the most specific reason
        for f in c.get("key_facts", []):
            ft = tokenize(f)
            if ft and (norm_rule(f) in nr or (len(ft) >= 2 and fact_in_text(f, rule, 0.8))):
                return False, f"rejected: leaks eval content (contains key fact {f!r})"
    case_numbers = set()
    for c in cases:
        case_numbers |= set(numbers_in(" ".join([c["question"], *c.get("key_facts", []), *c.get("source_passages", [])])))
    leaked = sorted(set(numbers_in(rule)) & case_numbers)
    if leaked:
        return False, f"rejected: leaks eval content (number {leaked[0]} appears in the eval set)"
    rw = _words(rule)
    grams = {tuple(rw[i:i + NGRAM]) for i in range(len(rw) - NGRAM + 1)}
    for c in cases:
        qw = _words(c["question"])
        for i in range(len(qw) - NGRAM + 1):
            if tuple(qw[i:i + NGRAM]) in grams:
                return False, f"rejected: leaks eval content (copies {NGRAM}+ consecutive words of question {c['id']})"
    return True, ""


def _examples(failures: list[dict], results: dict[str, dict], k: int = 4) -> str:
    out = []
    for i, f in enumerate(sorted(failures, key=lambda x: (x.get("score", 0), x["case_id"]))[:k], 1):
        out.append(f"{i}. Question: {f['question']}\n   Assistant answered: \"{results[f['case_id']].get('answer', '')[:300]}\"\n"
                   f"   What went wrong: {f['why']}")
    return "\n".join(out)


class Critic:
    def __init__(self, llm: LLM, cases: list[dict]):
        self.llm, self.cases = llm, cases

    def propose_rule(self, category: str, failures: list[dict], results: dict[str, dict], existing: list[str],
                     reverted: set[str]) -> tuple[str | None, list[dict]]:
        rejected: list[dict] = []
        feedback = ""
        for attempt in (1, 2):  # the model gets one more try after a rejection
            try:
                o = self.llm.json(
                    render_prompt("critic_rule", category=category, category_help=CATEGORY_HELP[category],
                                  failures=_examples(failures, results), rejected=feedback,
                                  existing="\n".join(f"- {p}" for p in existing) or "(none yet)"),
                    task=f"critic.rule.{category}", max_tokens=200,
                    validate=lambda o: None if isinstance(o, dict) and str(o.get("rule", "")).strip() else "need {'rule': str}")
            except BudgetExceeded:
                raise
            except LLMError as e:
                rejected.append({"category": category, "rule": None, "reason": f"critic LLM failed: {e}"[:200], "attempt": attempt})
                return None, rejected
            rule = str(o["rule"]).strip()
            ok, why = check_patch(rule, self.cases, existing, reverted)
            if ok:
                return rule, rejected
            rejected.append({"category": category, "rule": rule, "reason": why, "attempt": attempt})
            feedback = f'REJECTED earlier: "{rule}" - {why}. Write a different, more general rule.'
        return None, rejected

    def propose(self, definition: dict, agent: Agent, failures: list[dict], results: dict[str, dict],
                reverted_sigs: set[str], reverted_patches: set[str], single: bool = False) -> tuple[list[dict], list[dict]]:
        """At most one change per category.  Returns (changes, rejected/skipped log).

        ``single=True`` (used right after a reverted iteration): return only the NEXT-BEST UNTRIED fix - the one for
        the category with the most DEV failures that has an applicable change not yet tried - so the next attempt
        is attributable instead of re-bundling everything that was just reverted."""
        changes: list[dict] = []
        log: list[dict] = []
        cases_by_id = {c["id"]: c for c in self.cases}
        by_cat: dict[str, list[dict]] = {}
        for f in failures:
            by_cat.setdefault(f["category"], []).append(f)
        patches = list(definition.get("prompt_patches") or [])

        def retrieval_change() -> dict | None:
            diags = [d for f in by_cat["retrieval_miss"]
                     if (d := diagnose_retrieval(agent, cases_by_id[f["case_id"]], results[f["case_id"]]))]
            ch = plan_retrieval_change(agent, diags, cases_by_id, reverted_sigs)
            if not ch:
                log.append({"category": "retrieval_miss", "reason": "skipped: no applicable untried retrieval change "
                            f"(diagnoses: {sorted({d['diagnosis'] for d in diags}) or 'none'}; caps/reverts exhausted)"})
            return ch

        def patch_change(cat: str) -> dict | None:
            fs = by_cat[cat]
            pending = [c["rule"] for c in changes if c["type"] == "prompt_patch"]
            if len(patches) + len(pending) >= MAX_PATCHES:
                log.append({"category": cat, "reason": f"skipped: patch cap ({MAX_PATCHES}) reached"})
                return None
            rule, rej = self.propose_rule(cat, fs, results, patches + pending, reverted_patches)
            log.extend(rej)
            if rule is None:
                log.append({"category": cat, "reason": "skipped: no acceptable rule proposed"})
                return None
            gen = definition.get("generation", {})
            sets: dict[str, Any] = {}
            before: dict[str, Any] = {}
            if cat == "hallucination" and gen.get("temperature", 0) != 0:
                sets["generation.temperature"], before["generation.temperature"] = 0.0, gen.get("temperature")
            return {"category": cat, "type": "prompt_patch", "rule": rule, "set": sets, "before": before,
                    "after": {"prompt_patches+": rule, **sets},
                    "summary": f"+ rule: {rule}" + (f"; temperature {before['generation.temperature']} -> 0.0" if sets else ""),
                    "rationale": f"{len(fs)} DEV case(s) failed as {cat}: {fs[0]['why']}",
                    "signature": "patch:" + norm_rule(rule), "targeted_case_ids": sorted({f['case_id'] for f in fs})}

        cats = [c for c in CATEGORIES if by_cat.get(c)]
        if single:  # most failing cases first; ties keep the retrieval-first precedence
            cats.sort(key=lambda c: (-len(by_cat[c]), CATEGORIES.index(c)))
        for cat in cats:
            ch = retrieval_change() if cat == "retrieval_miss" else patch_change(cat)
            if ch:
                changes.append(ch)
                if single:
                    break
        return changes, log


def apply_changes(definition: dict, changes: list[dict]) -> dict:
    """Return a deep-copied definition with the changes applied (never mutates the input)."""
    d = copy.deepcopy(definition)
    for ch in changes:
        for path, value in ch.get("set", {}).items():
            node = d
            *parents, leaf = path.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = value
        if ch["type"] == "prompt_patch":
            d.setdefault("prompt_patches", []).append(ch["rule"])
    return d


# --------------------------------------------------------------------------- #
# the loop
# --------------------------------------------------------------------------- #
def _usage(b: Budget) -> dict:
    return {"tokens": b.tokens, "seconds": round(b.seconds, 2), "calls": b.calls}


def _delta(a: dict, b: dict) -> dict:
    return {k: round(b[k] - a[k], 2) for k in a}


def budget_short(b: Budget, last: dict) -> str:
    if b.max_tokens is not None and b.remaining_tokens < last["tokens"]:
        return f"remaining token budget ({b.remaining_tokens}) < cost of the last iteration ({last['tokens']})"
    if b.max_seconds is not None and b.max_seconds - b.seconds < last["seconds"]:
        return f"remaining time budget ({b.max_seconds - b.seconds:.0f}s) < cost of the last iteration ({last['seconds']}s)"
    if b.max_calls is not None and b.max_calls - b.calls < last["calls"]:
        return f"remaining call budget ({b.max_calls - b.calls}) < cost of the last iteration ({last['calls']})"
    return ""


def pick_best(versions: dict[int, dict]) -> int:
    """Highest DEV mean score; tie -> fewer cumulative changes; tie -> earlier version."""
    return max(versions, key=lambda i: (round(versions[i]["dev"], 4), -versions[i]["n_changes"], -i))


def _dev(sc: dict) -> float:
    return float(sc["dev"]["mean_score"] or 0.0)


def _fmt(sc: dict) -> dict:
    return {"dev": sc["dev"]["mean_score"], "holdout": sc["holdout"]["mean_score"], "overall": sc["overall"]["mean_score"],
            "dev_pass_rate": sc["dev"]["pass_rate"], "holdout_pass_rate": sc["holdout"]["pass_rate"],
            "overall_pass_rate": sc["overall"]["pass_rate"],
            "by_type": {t: v["mean_score"] for t, v in sc["by_type"].items()}}


def save_eval(path: Path, iteration: int, agent_file: str, ev: dict) -> None:
    write_atomic(path, json.dumps({"iteration": iteration, "agent_file": agent_file, "scorecard": ev["scorecard"],
                                   "judgements": ev["judgements"], "results": ev["results"]}, indent=1, ensure_ascii=False))


def load_eval(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {"scorecard": d["scorecard"], "judgements": d["judgements"], "results": d["results"]}


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    try:
        return [json.loads(x) for x in lines]
    except ValueError:  # a crash mid-append leaves a torn LAST line: drop it, the iteration it describes is redone
        return [json.loads(x) for x in lines[:-1]]


def _resume_files_ok(run: Path, records: list[dict]) -> bool:
    """The last kept iteration's agent file and results must still load, else resuming from the log would crash."""
    kept = [r for r in records if r["action"] in ("baseline", "accepted")]
    if not kept:
        return False
    try:
        json.loads((run / kept[-1]["agent_file"]).read_text(encoding="utf-8"))
        load_eval(run / f"results_iter{kept[-1]['iteration']}.json")
    except (OSError, ValueError, KeyError):
        return False
    return True


def optimise(llm: LLM, run_dir: str | Path, definition: dict, evalset: dict, judge: Judge, *, max_iters: int = 3,
             log: Callable[[str], None] = print, resume: bool = False) -> dict:
    """Run baseline + up to ``max_iters`` critic iterations.  Writes agent_v{n}.json, results_iter{n}.json,
    iterations.jsonl and the best definition as agent.json."""
    run = Path(run_dir)
    cases = evalset["cases"]
    itfile = run / "iterations.jsonl"
    critic = Critic(llm, cases)
    records: list[dict] = _read_records(itfile) if resume else []
    if not resume and itfile.exists():
        itfile.unlink()
    if records and not _resume_files_ok(run, records):
        log("  resume: a file of the last kept iteration is unreadable; redoing the loop from the baseline")
        records = []
        itfile.unlink()

    def write(rec: dict) -> None:
        records.append(rec)
        with itfile.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    versions: dict[int, dict] = {}
    reverted_sigs: set[str] = set()
    reverted_patches: set[str] = set()
    stop_reason = ""
    cur_def, cur_eval, cur_it, next_it = definition, None, 0, 1
    consecutive_reverts = 0

    # ---- rebuild state when resuming ----
    for r in records:
        if r["action"] == "reverted":
            consecutive_reverts += 1
        elif r["action"] in ("accepted", "baseline"):
            consecutive_reverts = 0
        if r["action"] in ("baseline", "accepted"):
            versions[r["iteration"]] = {"dev": r["dev_after"], "n_changes": r["n_changes"], "file": r["agent_file"]}
            cur_it = r["iteration"]
        if r["action"] == "reverted":
            for c in r["changes"]:
                reverted_sigs.add(c["signature"]) if c["type"] != "prompt_patch" else reverted_patches.add(c["signature"][6:])
        if r["action"] == "stop":
            stop_reason = r["reason"]
        if r["action"] != "stop":
            next_it = r["iteration"] + 1
    if records:
        cur_def = json.loads((run / versions[cur_it]["file"]).read_text(encoding="utf-8"))
        cur_eval = load_eval(run / f"results_iter{cur_it}.json")

    # ---- baseline ----
    if not records:
        before = _usage(llm.budget)
        agent = Agent(cur_def, run, llm)
        log("  evaluating baseline (agent_v0)")
        cur_eval = evaluate(agent, cases, judge, lambda i, n: None)
        save_eval(run / "results_iter0.json", 0, "agent_v0.json", cur_eval)
        sc = _fmt(cur_eval["scorecard"])
        versions[0] = {"dev": sc["dev"] or 0.0, "n_changes": 0, "file": "agent_v0.json"}
        write({"iteration": 0, "action": "baseline", "agent_file": "agent_v0.json", "changes": [], "rejected": [],
               "dev_before": None, "dev_after": sc["dev"], "holdout_before": None, "holdout_after": sc["holdout"],
               "overall_before": None, "overall_after": sc["overall"], "after": sc, "n_changes": 0,
               "cost": _delta(before, _usage(llm.budget))})
        next_it = 1
    last_cost = records[-1].get("cost") or {"tokens": 0, "seconds": 0.0, "calls": 0}

    # ---- iterations ----
    while not stop_reason and next_it <= max_iters:
        it = next_it
        dev_fail = classify_failures(cases, cur_eval["judgements"], cur_eval["results"], "dev")
        if not dev_fail:
            stop_reason = "all DEV cases pass"
            break
        short = budget_short(llm.budget, last_cost) if it > 1 else ""
        if short:
            stop_reason = short
            break
        t0 = _usage(llm.budget)
        try:
            agent = Agent(cur_def, run, llm)
            changes, rejected = critic.propose(cur_def, agent, dev_fail, cur_eval["results"], reverted_sigs, reverted_patches,
                                               single=consecutive_reverts > 0)
            if not changes:
                write({"iteration": it, "action": "no_change", "agent_file": None, "changes": [], "rejected": rejected,
                       "dev_before": _dev(cur_eval["scorecard"]), "dev_after": _dev(cur_eval["scorecard"]),
                       "n_changes": versions[cur_it]["n_changes"], "cost": _delta(t0, _usage(llm.budget)),
                       "dev_failures": [{k: f[k] for k in ("case_id", "category", "why")} for f in dev_fail]})
                stop_reason = "no applicable change could be proposed"
                break
            cand = apply_changes(cur_def, changes)
            fname = f"agent_v{it}.json"
            write_atomic(run / fname, json.dumps(cand, indent=2, ensure_ascii=False))
            log(f"  iteration {it}: " + "; ".join(f"[{c['category']}] {c['summary'][:90]}" for c in changes))
            new_eval = evaluate(Agent(cand, run, llm), cases, judge)
        except BudgetExceeded as e:
            stop_reason = f"budget exhausted during iteration {it}: {e}"
            break
        save_eval(run / f"results_iter{it}.json", it, fname, new_eval)
        b, a = _fmt(cur_eval["scorecard"]), _fmt(new_eval["scorecard"])
        passed_after = {j["case_id"]: j["passed"] for j in new_eval["judgements"]}
        for c in changes:
            c["targeted_n"] = len(c["targeted_case_ids"])
            c["targeted_pass_after"] = sum(passed_after.get(i, False) for i in c["targeted_case_ids"])
        reverted = (a["dev"] or 0.0) < (b["dev"] or 0.0) - DEV_DROP_TOLERANCE
        n_changes = versions[cur_it]["n_changes"] + (0 if reverted else len(changes))
        for c in changes:
            c["status"] = "reverted" if reverted else "kept"
        write({"iteration": it, "action": "reverted" if reverted else "accepted", "agent_file": fname, "changes": changes,
               "rejected": rejected, "dev_before": b["dev"], "dev_after": a["dev"], "holdout_before": b["holdout"],
               "holdout_after": a["holdout"], "overall_before": b["overall"], "overall_after": a["overall"],
               "before": b, "after": a, "n_changes": n_changes, "cost": _delta(t0, _usage(llm.budget)),
               "dev_failures": [{k: f[k] for k in ("case_id", "category", "why")} for f in dev_fail]})
        last_cost = records[-1]["cost"]
        gain = (a["dev"] or 0.0) - (b["dev"] or 0.0)
        if reverted:
            # a revert does NOT stop the loop on the gain rule: mark the fix as tried, and the next iteration
            # picks the next-best untried one.  Only two reverts in a row end the run.
            consecutive_reverts += 1
            log(f"  iteration {it}: DEV {b['dev']} -> {a['dev']}: REVERTED (marked as tried)")
            for c in changes:
                (reverted_patches.add(c["signature"][6:]) if c["type"] == "prompt_patch" else reverted_sigs.add(c["signature"]))
            if consecutive_reverts >= 2:
                stop_reason = "two consecutive reverts"
        else:
            consecutive_reverts = 0
            log(f"  iteration {it}: DEV {b['dev']} -> {a['dev']} (holdout {b['holdout']} -> {a['holdout']}): kept")
            versions[it] = {"dev": a["dev"] or 0.0, "n_changes": n_changes, "file": fname}
            cur_def, cur_eval, cur_it = cand, new_eval, it
            if gain < MIN_GAIN:
                stop_reason = f"DEV gain {gain:+.3f} < {MIN_GAIN}"
        next_it = it + 1
    if not stop_reason:
        done = not classify_failures(cases, cur_eval["judgements"], cur_eval["results"], "dev")
        stop_reason = "all DEV cases pass" if done else f"reached max iterations ({max_iters})"
    if not (records and records[-1]["action"] == "stop"):
        write({"iteration": records[-1]["iteration"] if records else 0, "action": "stop", "reason": stop_reason})

    best = pick_best(versions)
    best_def = json.loads((run / versions[best]["file"]).read_text(encoding="utf-8"))
    best_def["optimisation"] = {"best_iteration": best, "dev_score": versions[best]["dev"],
                                "n_changes": versions[best]["n_changes"], "stop_reason": stop_reason}
    write_atomic(run / "agent.json", json.dumps(best_def, indent=2, ensure_ascii=False))
    best_eval = load_eval(run / f"results_iter{best}.json")
    return {"records": records, "best_iteration": best, "best_definition": best_def, "best_eval": best_eval,
            "versions": versions, "stop_reason": stop_reason}
