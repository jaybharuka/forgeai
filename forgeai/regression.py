"""Regression mode: the documents changed - did the rebuilt agent break anything?

    python -m forgeai regress --old runs/hr --docs new_docs [--out runs/hr_regress]

1. Rebuild the agent from the OLD requirements on the NEW documents (the normal pipeline, resumed past intake and eval
   generation, so nothing in the pipeline is special-cased).
2. Re-run the OLD eval set.  Before scoring, every old case is checked against the new documents.  A case whose
   source facts are no longer there (changed, removed, moved to another file) or whose "refusal" premise no longer holds
   (the topic is now covered) is **invalidated** - that is a fact about the documents, not about the agent - and is
   excluded from the comparison and listed separately.
3. For the remaining cases, compare the old best agent with the new best agent per case:
   broke (passed -> fails), fixed (failed -> passes), still passing, still failing.

"Regressed" is only ever claimed for a case whose facts are still in the documents.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Callable

from .critic import classify_failure
from .docs import BM25Index, chunk_documents, fact_in_text, load_documents
from .evalgen import ANSWERABLE_COVERAGE_LIMIT
from .factory import ARTIFACTS, Factory, FactoryError
from .intake import LEX_YES, lexical_coverage
from .llm import LLM

REGRESSION_FILES = ["regression.json", "regression.md", "brief.txt"]


# --------------------------------------------------------------------------- #
# loading the old run
# --------------------------------------------------------------------------- #
def load_old_run(old_dir: str | Path) -> dict:
    old = Path(old_dir)
    need = ["requirements.json", "evalset.json", "scorecard.json", "agent.json"]
    missing = [n for n in need if not (old / n).exists()]
    if missing:
        raise FactoryError(f"{old} is not a finished ForgeAI run (missing: {', '.join(missing)})")
    sc = json.loads((old / "scorecard.json").read_text(encoding="utf-8"))
    if not sc.get("final"):
        raise FactoryError(f"{old} has no evaluation results to compare against (its scorecard has no final agent)")
    best = sc["final"]["iteration"]
    res = json.loads((old / f"results_iter{best}.json").read_text(encoding="utf-8"))
    return {"dir": old, "requirements": json.loads((old / "requirements.json").read_text(encoding="utf-8")),
            "evalset": json.loads((old / "evalset.json").read_text(encoding="utf-8")), "scorecard": sc, "best_iteration": best,
            "judgements": {j["case_id"]: j for j in res["judgements"]}, "results": res["results"]}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def docs_diff(old_knowledge: str | Path, new_docs: str | Path) -> dict:
    """File-level difference between the documents the old agent was built on and the new folder."""
    o = {p.name: _sha(p) for p in Path(old_knowledge).iterdir() if p.is_file()}
    n = {p.name: _sha(p) for p in Path(new_docs).iterdir() if p.is_file() and not p.name.startswith(".")}
    return {"added": sorted(set(n) - set(o)), "removed": sorted(set(o) - set(n)),
            "modified": sorted(k for k in set(o) & set(n) if o[k] != n[k]),
            "unchanged": sorted(k for k in set(o) & set(n) if o[k] == n[k])}


# --------------------------------------------------------------------------- #
# case validity against the NEW documents
# --------------------------------------------------------------------------- #
class Corpus:
    def __init__(self, docs: list):
        self.docs = docs
        self.doc_ids = {d.doc_id for d in docs}
        self.chunks = chunk_documents(docs, 120, 20)  # a neutral chunking: validity must not depend on the agent's config
        self.index = BM25Index(self.chunks)

    def docs_containing(self, fact: str) -> set[str]:
        return {c.doc_id for c in self.chunks if fact_in_text(fact, c.text)}

    def coverage(self, text: str) -> float:
        passages = [h.chunk.text for h in self.index.search(text, top_k=3)]
        return lexical_coverage(text, passages)["coverage"]


def case_validity(case: dict, corpus: Corpus) -> dict | None:
    """None if the case still makes sense on the new documents, else {'reason', 'kind', ...}."""
    if case.get("must_refuse"):
        if case["type"] == "gap":
            cov = corpus.coverage(case.get("gap_topic") or case["question"])
            if cov >= LEX_YES:
                return {"kind": "refusal_premise_gone", "reason": f"the gap topic {case.get('gap_topic')!r} now looks covered by the "
                                                                   f"new documents (term coverage {cov:.2f})"}
        else:
            cov = corpus.coverage(case["question"])
            if cov >= ANSWERABLE_COVERAGE_LIMIT:
                return {"kind": "refusal_premise_gone", "reason": f"the new documents now cover this out-of-scope question "
                                                                   f"(term coverage {cov:.2f})"}
        return None
    gone = [s for s in case.get("expected_sources", []) if s not in corpus.doc_ids]
    missing, moved = [], []
    for f in case.get("key_facts", []):
        holders = corpus.docs_containing(f)
        if not holders:
            missing.append(f)
        elif case.get("expected_sources") and not (holders & set(case["expected_sources"])):
            moved.append((f, sorted(holders)))
    if missing:
        return {"kind": "facts_gone", "reason": "source facts are no longer in the documents: " + "; ".join(repr(f) for f in missing),
                "missing_facts": missing, "removed_sources": gone}
    if moved:
        return {"kind": "facts_moved", "reason": "the facts are still there but now live in a different document than "
                                                  f"{case['expected_sources']}: {moved[0][1]}", "moved": moved}
    if gone:
        return {"kind": "source_removed", "reason": f"expected source document(s) removed: {gone}"}
    return None


# --------------------------------------------------------------------------- #
# comparison
# --------------------------------------------------------------------------- #
def compare_cases(cases: list[dict], old_j: dict[str, dict], new_j: dict[str, dict], invalid: dict[str, dict]) -> dict[str, list]:
    """Per-case verdicts.  Invalidated cases are never counted as broken or fixed."""
    out: dict[str, list] = {"broke": [], "fixed": [], "still_passing": [], "still_failing": [], "invalidated": [], "not_run": []}
    for c in cases:
        cid = c["id"]
        if cid in invalid:
            out["invalidated"].append({"case_id": cid, **invalid[cid]})
        elif cid not in new_j or cid not in old_j:
            out["not_run"].append({"case_id": cid})
        else:
            o, n = old_j[cid]["passed"], new_j[cid]["passed"]
            key = "still_passing" if o and n else "broke" if o else "fixed" if n else "still_failing"
            out[key].append({"case_id": cid})
    return out


def _rate(js: list[dict]) -> dict:
    n = len(js)
    return {"n": n, "pass_rate": round(sum(j["passed"] for j in js) / n, 4) if n else None,
            "mean_score": round(sum(j["score"] for j in js) / n, 4) if n else None}


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #
def run_regression(old_dir: str | Path, new_docs: str | Path, out_dir: str | Path, llm: LLM, *, max_iters: int = 3,
                   candidates: int = 3, resume: bool = False, force: bool = False, seed: int = 7,
                   log: Callable[[str], None] = print) -> dict:
    old = load_old_run(old_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    existing = [p for pat in ARTIFACTS + REGRESSION_FILES for p in out.glob(pat)]
    if existing and not (resume or force):
        raise FactoryError(f"{out} already contains run artifacts; use --resume to continue it or --force to overwrite it")
    if existing and force and not resume:
        for p in existing:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    new_loaded = load_documents(new_docs)
    if not new_loaded:
        raise FactoryError(f"no readable documents in {new_docs}")
    corpus = Corpus(new_loaded)
    cases = old["evalset"]["cases"]

    # 1. which old cases still make sense on the new documents?
    invalid = {c["id"]: v for c in cases if (v := case_validity(c, corpus))}
    valid_cases = [c for c in cases if c["id"] not in invalid]

    # 2. pre-seed the run folder so the normal pipeline resumes past intake and eval generation
    req = {k: v for k, v in old["requirements"].items() if k != "gaps"}
    (out / "brief.txt").write_text(req.get("brief", ""), encoding="utf-8")
    if not (out / "requirements.json").exists():
        (out / "requirements.json").write_text(json.dumps(req, indent=2, ensure_ascii=False), encoding="utf-8")
    if not (out / "evalset.json").exists():
        counts = {t: sum(1 for c in valid_cases if c["type"] == t) for t in old["evalset"]["counts_by_type"]}
        audit = {**old["evalset"]["audit"], "kept": len(valid_cases), "shortfall": max(0, old["evalset"]["audit"]["min_cases"] - len(valid_cases)),
                 "regression_note": f"{len(invalid)} of the {len(cases)} cases of the old eval set were invalidated by the document change "
                                    "and removed; this is the old eval set, not a new one"}
        seed_ev = {**old["evalset"], "cases": valid_cases, "counts_by_type": counts, "total": len(valid_cases), "audit": audit,
                   "split": {"dev": [c["id"] for c in valid_cases if c["split"] == "dev"],
                             "holdout": [c["id"] for c in valid_cases if c["split"] == "holdout"],
                             "counts": {"dev": sum(1 for c in valid_cases if c["split"] == "dev"),
                                        "holdout": sum(1 for c in valid_cases if c["split"] == "holdout")}, "holdout_fraction": 0.3}}
        (out / "evalset.json").write_text(json.dumps(seed_ev, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. rebuild + re-evaluate with the unmodified pipeline
    factory = Factory(out / "brief.txt", new_docs, out, llm, unattended=True, max_iters=max_iters, resume=True, force=False,
                      candidates=candidates, seed=seed, out=log)
    sc = factory.execute()

    # 4. compare per case
    new_judgements: dict[str, dict] = {}
    new_results: dict[str, dict] = {}
    if sc.get("final"):
        rf = json.loads((out / f"results_iter{sc['final']['iteration']}.json").read_text(encoding="utf-8"))
        new_judgements = {j["case_id"]: j for j in rf["judgements"]}
        new_results = rf["results"]
    new_gaps = set((sc.get("groundability") or {}).get("gaps", []))
    for c in valid_cases:  # a gap case is only provably obsolete once the NEW groundability result is known
        if c["type"] == "gap" and sc.get("groundability") and c.get("gap_topic") not in new_gaps and c["id"] not in invalid:
            invalid[c["id"]] = {"kind": "refusal_premise_gone", "post_hoc": True,
                                "reason": f"{c.get('gap_topic')!r} is no longer a groundability gap on the new documents"}
    verdicts = compare_cases(cases, {k: v for k, v in old["judgements"].items()}, new_judgements, invalid)
    by_id = {c["id"]: c for c in cases}
    for item in verdicts["broke"] + verdicts["still_failing"]:
        cid = item["case_id"]
        cl = classify_failure(by_id[cid], new_judgements[cid], new_results[cid])
        item.update(category=cl["category"], why=cl["why"], evidence=cl["evidence"], question=by_id[cid]["question"],
                    type=by_id[cid]["type"], split=by_id[cid].get("split"))
    for item in verdicts["fixed"] + verdicts["still_passing"]:
        item.update(question=by_id[item["case_id"]]["question"], type=by_id[item["case_id"]]["type"], split=by_id[item["case_id"]].get("split"))
    compared = [c for c in cases if c["id"] in new_judgements and c["id"] not in invalid]
    summary = {
        "old_run": str(old["dir"]), "new_docs": str(new_docs), "new_run": str(out), "docs_diff": docs_diff(old["dir"] / "knowledge", new_docs),
        "counts": {k: len(v) for k, v in verdicts.items()}, "n_old_cases": len(cases), "n_compared": len(compared),
        "old_on_compared": _rate([old["judgements"][c["id"]] for c in compared]),
        "new_on_compared": _rate([new_judgements[c["id"]] for c in compared]),
        "old_agent_full_set": old["scorecard"]["final"]["scorecard"]["overall"],
        "old_gaps": old["requirements"].get("gaps", []), "new_gaps": sorted(new_gaps),
        "verdicts": verdicts, "stage_errors": sc.get("errors", []), "new_run_final": (sc.get("final") or {}).get("iteration"),
        "backend": llm.backend, "model": llm.model, "git_commit": sc["run"]["git_commit"],
    }
    (out / "regression.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "regression.md").write_text(render_regression(summary), encoding="utf-8")
    return summary


def render_regression(s: dict) -> str:
    c, d = s["counts"], s["docs_diff"]
    L = ["# Regression report", "",
         f"Old run `{s['old_run']}` vs agent rebuilt on `{s['new_docs']}` (`{s['new_run']}`). Backend `{s['backend']}`/`{s['model']}`, "
         f"code `{str(s['git_commit'])[:10]}`.", ""]
    if s["backend"] == "mock":
        L += ["> **MOCK BACKEND - smoke run only; not model quality.**", ""]
    if s["stage_errors"]:
        L += [f"> {len(s['stage_errors'])} stage error(s) in the rebuild: " + "; ".join(f"{e['stage']}: {e['error']}" for e in s["stage_errors"]), ""]
    L += ["## Documents changed", "",
          f"- added: {', '.join(d['added']) or 'none'}", f"- removed: {', '.join(d['removed']) or 'none'}",
          f"- modified: {', '.join(d['modified']) or 'none'}", f"- unchanged: {len(d['unchanged'])} file(s)", ""]
    L += ["## Result", "",
          "| verdict | cases | meaning |", "|---|---|---|",
          f"| **broke** | {c['broke']} | passed before, fails now, and the facts are still in the documents: a **regression** |",
          f"| **fixed** | {c['fixed']} | failed before, passes now |",
          f"| still passing | {c['still_passing']} | |", f"| still failing | {c['still_failing']} | |",
          f"| **invalidated** | {c['invalidated']} | the document change made the case meaningless (facts gone/moved, or the topic is now covered); "
          "**not** an agent regression, excluded from the comparison |",
          f"| not run | {c['not_run']} | the rebuild produced no result for the case |", ""]
    o, n = s["old_on_compared"], s["new_on_compared"]
    if o["n"]:
        L += [f"On the {s['n_compared']} cases that are still valid: pass rate {o['pass_rate']} -> {n['pass_rate']}, mean score "
              f"{o['mean_score']} -> {n['mean_score']}. Groundability gaps: {s['old_gaps'] or 'none'} -> {s['new_gaps'] or 'none'}.", ""]
    else:
        L += ["No case could be compared.", ""]
    L += [f"_With {s['n_compared']} compared cases one case is worth {100 / max(1, s['n_compared']):.0f} percentage points; the old and new "
          "runs each use one seed, so a single flipped case can be noise._", ""]
    v = s["verdicts"]
    if v["broke"]:
        L += ["## Regressions (facts still in the documents, agent now fails)", ""]
        for x in v["broke"]:
            L.append(f"- **{x['case_id']}** ({x['type']}, {x['split']}) _{x['question']}_ -> **{x['category']}**: {x['why']}")
        L.append("")
    if v["fixed"]:
        L += ["## Fixed", ""] + [f"- **{x['case_id']}** ({x['type']}): _{x['question']}_" for x in v["fixed"]] + [""]
    if v["invalidated"]:
        L += ["## Invalidated cases (documents changed - not an agent regression)", ""]
        for x in v["invalidated"]:
            by = "post-hoc, after groundability" if x.get("post_hoc") else x["kind"]
            L.append(f"- **{x['case_id']}** [{by}]: {x['reason']}")
        L.append("")
    if v["still_failing"]:
        L += ["## Still failing", ""] + [f"- **{x['case_id']}** ({x['category']}): {x['why']}" for x in v["still_failing"]] + [""]
    return "\n".join(L)
