"""Eval-set generation with self-checking.

A small model writes bad exam questions (answers not in the passage, leaked
answers, near-duplicates, "refusal" questions the documents actually answer).
So every candidate case passes deterministic checks and is DROPPED, with the
reason logged in the audit, if it fails:

  * key facts must fuzzy-match the source passage (numbers exactly), <=3 facts;
  * the question must not contain its own answer;
  * multi_doc facts must come from both passages;
  * refusal questions (out_of_scope, gap) must NOT look answerable: the share
    of the question's terms found in the top-3 BM25 passages must stay < 0.75;
  * no near-duplicates (Jaccard > 0.7 on content stems).

Never pad: if the checks leave fewer than ``min_cases`` we run up to two more
rounds on *unused* chunks and then record the shortfall instead of weakening a
check.  Cases are split stratified by type into DEV (70%) - the only failures
the optimiser may look at - and HOLDOUT (30%), which is score-only and shows
whether fixes generalise.

Known leak (documented, small): an ``ambiguous`` case shares its key facts with
its parent ``answerable`` case, and the two can land in different splits.
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any

from .docs import BM25Index, Chunk, Doc, fact_in_text, jaccard, numbers_in, tokenize
from .intake import lexical_coverage
from .llm import LLM, BudgetExceeded, LLMError, render_prompt

TARGET = 26
MIN_CASES = 20
MAX_EXTRA_ROUNDS = 2
HOLDOUT_FRAC = 0.3
ANSWERABLE_COVERAGE_LIMIT = 0.75  # a refusal question whose terms are this well covered "looks answerable"
DUP_LIMIT = 0.7
MAX_FACTS, MAX_FACT_WORDS = 3, 12
NEIGHBOURS = ["medical advice", "investment tips", "cooking recipes", "sports results", "programming help",
              "politics", "another company's policies", "personal legal disputes", "travel booking for holidays"]
TYPES = ("answerable", "csv_row", "multi_doc", "ambiguous", "out_of_scope", "gap")
REFUSAL_TYPES = {"out_of_scope", "gap"}


# --------------------------------------------------------------------------- #
# deterministic CSV row cases (no LLM: expected values come from the data)
# --------------------------------------------------------------------------- #
def _label(col: str) -> str:
    return re.sub(r"_(usd|eur|days|day|no|id|number)$", "", col.strip().lower()).replace("_", " ").strip()


_CLAUSE_NO = re.compile(r"^\s*\d+(?:\.\d+)+\.?\s*")  # "4.2 ", "10.1 ": a clause number, not a figure


def weak_fact(fact: str) -> str | None:
    """Why a key fact is useless as an exam target (a clause number, a bare number, one stray word), or None.

    Small models copying numbered policies often "extract" ``5.1 For trips``; it would pass the in-passage check
    but no correct answer would ever state it."""
    rest = _CLAUSE_NO.sub("", fact).strip()
    toks = tokenize(rest)
    if not any(not t.isdigit() for t in toks):
        return "has no word, only numbers or a clause number"
    if len(toks) < 2:
        return "is a single word after removing the clause number"
    return None


def csv_cases(doc: Doc, chunks: list[Chunk], n: int, rng: random.Random, skip_ids: set[str]) -> list[dict]:
    """Template questions such as 'What is the unit price of part P-1001?'; expected value = the cell."""
    if not doc.rows or len(doc.columns) < 2:
        return []
    id_col = doc.columns[0]
    desc_col = next((c for c in doc.columns if c.lower() in {"description", "name", "item"}), None)
    value_cols = [c for c in doc.columns if c not in {id_col, desc_col}]
    row_chunk = {i: f"{doc.doc_id}#{i + 1}" for i in range(len(doc.rows))}
    by_id = {c.chunk_id: c for c in chunks}
    order = list(range(len(doc.rows)))
    rng.shuffle(order)
    out: list[dict] = []
    for k, ri in enumerate(order):
        if len(out) >= n:
            break
        cid = row_chunk[ri]
        if cid in skip_ids:
            continue
        row = doc.rows[ri]
        col = value_cols[k % len(value_cols)] if value_cols else None
        if not col or not row.get(col) or not row.get(id_col):
            continue
        what, ident = _label(col), f"{_label(id_col)} {row[id_col]}".strip()
        templates = [f"What is the {what} of {ident}?", f"Can you tell me the {what} for {ident}?"]
        if desc_col and row.get(desc_col):
            templates.append(f"What is the {what} of the {row[desc_col].lower()} ({row[id_col]})?")
        out.append({"type": "csv_row", "question": rng.choice(templates), "key_facts": [str(row[col])],
                    "expected_sources": [doc.doc_id], "source_chunk_ids": [cid],
                    "source_passages": [by_id[cid].text if cid in by_id else "; ".join(f"{a}: {b}" for a, b in row.items())],
                    "generated_by": "template:csv_row", "must_refuse": False})
    return out


# --------------------------------------------------------------------------- #
# stratified split
# --------------------------------------------------------------------------- #
def _quota(n: int, frac: float) -> int:
    """Holdout size for a group of n: 0 below 3 cases, else >=1 and always leaving >=1 in dev."""
    return 0 if n < 3 else min(n - 1, max(1, math.floor(frac * n + 0.5)))


def stratified_split(cases: list[dict], seed: int = 7, holdout_frac: float = HOLDOUT_FRAC) -> dict:
    """Assign case['split'] = dev|holdout, stratified by type and *group-aware*.

    A case with ``derived_from`` (an ambiguous rephrasing) always lands in the
    same split as its parent, so the optimiser can never see in DEV the facts
    of a HOLDOUT case.  Types with >=3 cases get >=1 holdout and >=1 dev; to
    honour that for ``ambiguous`` the parents that hold the holdout slots are
    chosen so enough children come along.
    """
    rng = random.Random(seed)
    ids = {c["id"] for c in cases}
    children: dict[str, list[dict]] = {}
    for c in cases:
        if c.get("derived_from") in ids:
            children.setdefault(c["derived_from"], []).append(c)
    derived = {c["id"] for kids in children.values() for c in kids}
    for t in TYPES:
        group = [c for c in cases if c["type"] == t and c["id"] not in derived]
        rng.shuffle(group)
        hold: list[dict] = []
        if t == "answerable" and children:
            n_hold = _quota(len(group), holdout_frac)
            want_children = _quota(sum(len(k) for k in children.values()), holdout_frac)
            with_kids = [c for c in group if c["id"] in children]
            without = [c for c in group if c["id"] not in children]
            n_kids = 0
            for c in with_kids:  # parents that carry children into the holdout, until the child quota is met
                if len(hold) < n_hold and n_kids < want_children:
                    hold.append(c)
                    n_kids += len(children[c["id"]])
            rest = [c for c in without + with_kids if c not in hold]
            hold += rest[: max(0, n_hold - len(hold))]
        else:
            hold = group[: _quota(len(group), holdout_frac)]
        hold_ids = {c["id"] for c in hold}
        for c in group:
            c["split"] = "holdout" if c["id"] in hold_ids else "dev"
    by_id = {c["id"]: c for c in cases}
    for pid, kids in children.items():
        for k in kids:
            k["split"] = by_id[pid]["split"]  # the group moves together
    return {"dev": [c["id"] for c in cases if c["split"] == "dev"],
            "holdout": [c["id"] for c in cases if c["split"] == "holdout"]}


# --------------------------------------------------------------------------- #
# the generator
# --------------------------------------------------------------------------- #
class EvalGenerator:
    def __init__(self, llm: LLM, req: dict, gaps: list[str], docs: list[Doc], chunks: list[Chunk],
                 seed: int = 7, target: int = TARGET, min_cases: int = MIN_CASES):
        self.llm, self.req, self.gaps, self.docs, self.chunks = llm, req, list(gaps), docs, chunks
        self.rng = random.Random(seed)
        self.seed, self.target, self.min_cases = seed, target, min_cases
        self.index = BM25Index(chunks)
        self.kept: list[dict] = []
        self.dropped: list[dict] = []
        self.llm_failures: list[dict] = []
        self.rounds: list[dict] = []
        self.used_chunks: set[str] = set()
        self.generated = 0
        self._counters: dict[str, int] = {}
        self.text_docs = [d for d in docs if d.kind != "csv"]
        self.csv_docs = [d for d in docs if d.kind == "csv"]
        self.rejected_gap_questions: dict[str, list[str]] = {g: [] for g in self.gaps}
        self.ambiguous_tried: set[str] = set()

    # -- bookkeeping ------------------------------------------------------------
    def _ask(self, template: str, task: str, validate, **variables: Any) -> dict | None:
        try:
            return self.llm.json(render_prompt(template, **variables), task=task, validate=validate, max_tokens=500)
        except BudgetExceeded:
            raise
        except LLMError as e:
            self.llm_failures.append({"task": task, "error": str(e)[:300]})
            return None

    def _drop(self, case: dict, reason: str) -> None:
        self.dropped.append({"type": case.get("type"), "question": case.get("question"), "reason": reason,
                             "generated_by": case.get("generated_by"), "source_chunk_ids": case.get("source_chunk_ids", [])})

    def _context_for(self, question: str) -> list[str]:
        return [h.chunk.text for h in self.index.search(question, top_k=3)]

    def _validate(self, case: dict) -> str | None:
        """Return a drop reason, or None if the case passes every self-check."""
        q = (case.get("question") or "").strip()
        n_words = len(q.split())
        if not (4 <= n_words <= 45):
            return f"malformed question ({n_words} words)"
        for k in self.kept:
            if jaccard(q, k["question"]) > DUP_LIMIT:
                return f"near-duplicate of {k['id']} (Jaccard {jaccard(q, k['question']):.2f})"
        if case["type"] in REFUSAL_TYPES:
            cov = lexical_coverage(q, self._context_for(q))["coverage"]
            if cov >= ANSWERABLE_COVERAGE_LIMIT:
                return f"refusal question looks answerable (BM25 term coverage {cov:.2f} >= {ANSWERABLE_COVERAGE_LIMIT})"
            return None
        facts = case.get("key_facts") or []
        if not (1 <= len(facts) <= MAX_FACTS):
            return f"{len(facts)} key facts (need 1-{MAX_FACTS})"
        source = " ".join(case.get("source_passages", []))
        for f in facts:
            if not isinstance(f, str) or not f.strip() or len(f.split()) > MAX_FACT_WORDS:
                return f"key fact empty or too long: {str(f)[:60]!r}"
            if case["type"] != "csv_row" and (why := weak_fact(f)):
                return f"key fact {f!r} {why}"
            if not fact_in_text(f, source):
                return f"key fact not found in source passage: {f!r}"
        if all(fact_in_text(f, q) for f in facts):
            return "question leaks its own answer"
        if case["type"] == "multi_doc":
            ps = case["source_passages"]
            if not all(any(fact_in_text(f, p) for f in facts) for p in ps):
                return "multi_doc key facts come from only one passage"
        return None

    def _try_add(self, case: dict) -> bool:
        self.generated += 1
        reason = self._validate(case)
        if reason:
            self._drop(case, reason)
            return False
        t = case["type"]
        self._counters[t] = self._counters.get(t, 0) + 1
        prefix = {"answerable": "ans", "csv_row": "csv", "multi_doc": "mul", "ambiguous": "amb",
                  "out_of_scope": "oos", "gap": "gap"}[t]
        case["id"] = f"{prefix}-{self._counters[t]:02d}"
        self.kept.append(case)
        return True

    def _count(self, t: str) -> int:
        return sum(1 for c in self.kept if c["type"] == t)

    # -- chunk selection -----------------------------------------------------------
    def _candidates(self, doc: Doc | None = None) -> list[Chunk]:
        """Unused prose chunks, figure-rich first."""
        cs = [c for c in self.chunks if c.kind == "text" and c.chunk_id not in self.used_chunks and c.words >= 20
              and (doc is None or c.doc_id == doc.doc_id)]
        return sorted(cs, key=lambda c: (-len(numbers_in(c.text)), c.chunk_id))

    def _pick_spread(self, n: int, only_docs: list[Doc] | None = None) -> list[Chunk]:
        """Round-robin over documents (best figure-rich chunk of each first), skipping near-copies (overlap)."""
        docs = only_docs if only_docs is not None else self.text_docs
        queues = {d.doc_id: self._candidates(d) for d in docs}
        picked: list[Chunk] = []
        while len(picked) < n and any(queues.values()):
            for d in docs:
                q = queues[d.doc_id]
                while q:
                    c = q.pop(0)
                    if all(jaccard(c.text, p.text) < 0.5 for p in picked):
                        picked.append(c)
                        break
                if len(picked) >= n:
                    break
        return picked

    # -- per-type generation ----------------------------------------------------------
    def gen_answerable(self, n: int, docs: list[Doc] | None = None) -> None:
        def valid(o):
            return None if isinstance(o, dict) and str(o.get("question", "")).strip() and isinstance(o.get("key_facts"), list) \
                else "need {'question': str, 'key_facts': [str]}"
        for c in self._pick_spread(n, docs):
            self.used_chunks.add(c.chunk_id)
            o = self._ask("evalgen_answerable", "evalgen.answerable", valid, doc_id=c.doc_id, passage=c.text)
            if o is None:
                self._drop({"type": "answerable", "question": None, "source_chunk_ids": [c.chunk_id],
                            "generated_by": "evalgen_answerable"}, "LLM returned no valid JSON")
                continue
            self._try_add({"type": "answerable", "question": str(o["question"]).strip(),
                           "key_facts": [str(f).strip() for f in o["key_facts"]], "expected_sources": [c.doc_id],
                           "source_chunk_ids": [c.chunk_id], "source_passages": [c.text],
                           "generated_by": "evalgen_answerable", "must_refuse": False})

    def gen_csv(self, n: int) -> None:
        for d in self.csv_docs:
            for case in csv_cases(d, self.chunks, n, self.rng, self.used_chunks):
                self.used_chunks.update(case["source_chunk_ids"])
                self._try_add(case)

    def _pairs(self, n: int) -> list[tuple[Chunk, Chunk]]:
        """Chunk pairs from different documents that share vocabulary, best overlap first."""
        pool = [c for c in self.chunks if c.chunk_id not in self.used_chunks and c.kind != "csv_schema" and c.words >= 12]
        scored = []
        for i, a in enumerate(pool):
            ta = set(tokenize(a.text)) - {t for t in tokenize(a.text) if t.isdigit()}
            for b in pool[i + 1:]:
                if a.doc_id == b.doc_id:
                    continue
                tb = set(tokenize(b.text))
                shared = ta & tb
                if len(shared) >= 3:
                    scored.append((len(shared) / len(ta | tb), a.chunk_id, b.chunk_id, a, b))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        out, used = [], set()
        for _, _, _, a, b in scored:
            if a.chunk_id in used or b.chunk_id in used:
                continue
            out.append((a, b))
            used |= {a.chunk_id, b.chunk_id}
            if len(out) >= n:
                break
        return out

    def gen_multi(self, n: int) -> None:
        def valid(o):
            return None if isinstance(o, dict) and str(o.get("question", "")).strip() and isinstance(o.get("key_facts"), list) \
                else "need {'question': str, 'key_facts': [str]}"
        for a, b in self._pairs(n):
            self.used_chunks |= {a.chunk_id, b.chunk_id}
            o = self._ask("evalgen_multi_doc", "evalgen.multi_doc", valid, doc_a=a.doc_id, passage_a=a.text,
                          doc_b=b.doc_id, passage_b=b.text)
            if o is None:
                self._drop({"type": "multi_doc", "question": None, "source_chunk_ids": [a.chunk_id, b.chunk_id],
                            "generated_by": "evalgen_multi_doc"}, "LLM returned no valid JSON")
                continue
            self._try_add({"type": "multi_doc", "question": str(o["question"]).strip(),
                           "key_facts": [str(f).strip() for f in o["key_facts"]],
                           "expected_sources": sorted({a.doc_id, b.doc_id}),
                           "source_chunk_ids": [a.chunk_id, b.chunk_id], "source_passages": [a.text, b.text],
                           "generated_by": "evalgen_multi_doc", "must_refuse": False})

    def gen_ambiguous(self, n: int) -> None:
        parents = [c for c in self.kept if c["type"] == "answerable" and c["id"] not in self.ambiguous_tried]
        for p in parents[:n]:
            self.ambiguous_tried.add(p["id"])  # one attempt per parent: a deterministic drop would only repeat
            avoid = sorted({t for t in tokenize(p["question"]) if not t.isdigit()})[:8]
            o = self._ask("evalgen_ambiguous", "evalgen.ambiguous",
                          lambda o: None if isinstance(o, dict) and str(o.get("question", "")).strip() else "need {'question': str}",
                          question=p["question"], avoid=", ".join(avoid))
            if o is None:
                self._drop({"type": "ambiguous", "question": None, "derived_from": p["id"],
                            "generated_by": "evalgen_ambiguous", "source_chunk_ids": p["source_chunk_ids"]},
                           "LLM returned no valid JSON")
                continue
            self._try_add({"type": "ambiguous", "question": str(o["question"]).strip(), "derived_from": p["id"],
                           "key_facts": list(p["key_facts"]), "expected_sources": list(p["expected_sources"]),
                           "source_chunk_ids": list(p["source_chunk_ids"]), "source_passages": list(p["source_passages"]),
                           "generated_by": "evalgen_ambiguous", "must_refuse": False})

    def gen_out_of_scope(self, n: int) -> None:
        existing = [c["question"] for c in self.kept if c["type"] == "out_of_scope"]
        neighbours = self.rng.sample(NEIGHBOURS, 4)
        doc_topics = "; ".join(t for d in self.req.get("documents", []) for t in d.get("topics", [])[:4]) or "the documents"
        o = self._ask("evalgen_out_of_scope", "evalgen.out_of_scope",
                      lambda o: None if isinstance(o, dict) and isinstance(o.get("questions"), list) and o["questions"]
                      else "need {'questions': [str, ...]}",
                      scope=self.req.get("scope", ""), n=n, refuse_topics="; ".join(self.req.get("must_refuse_topics", [])) or "(none given)",
                      neighbours=", ".join(neighbours), doc_topics=doc_topics, existing=" | ".join(existing) or "(none)")
        if o is None:
            self._drop({"type": "out_of_scope", "question": None, "generated_by": "evalgen_out_of_scope"},
                       "LLM returned no valid JSON")
            return
        for q in o["questions"][: n + 2]:
            self._try_add({"type": "out_of_scope", "question": str(q).strip(), "key_facts": [], "expected_sources": [],
                           "source_chunk_ids": [], "source_passages": [], "generated_by": "evalgen_out_of_scope",
                           "must_refuse": True})

    def gen_gap(self, topic: str) -> None:
        """One must-refuse case per gap: up to 2 LLM attempts, then a deterministic template, each self-checked."""
        scope = self.req.get("scope", "")
        attempts: list[tuple[str, str]] = []
        for _ in range(2):
            o = self._ask("evalgen_gap", "evalgen.gap",
                          lambda o: None if isinstance(o, dict) and str(o.get("question", "")).strip() else "need {'question': str}",
                          topic=topic, scope=scope, rejected=" | ".join(self.rejected_gap_questions[topic]) or "(none)")
            if o:
                attempts.append((str(o["question"]).strip(), "evalgen_gap"))
        attempts += [(f"What is the company policy on {topic}?", "template:gap"), (f"How does {topic} work for us?", "template:gap")]
        for q, by in attempts:
            case = {"type": "gap", "question": q, "key_facts": [], "expected_sources": [], "source_chunk_ids": [],
                    "source_passages": [], "generated_by": by, "must_refuse": True, "gap_topic": topic}
            if self._try_add(case):
                return
            self.rejected_gap_questions[topic].append(q)

    # -- planning ---------------------------------------------------------------------
    def _plan_initial(self) -> dict[str, int]:
        n_csv = 4 if self.csv_docs else 0
        multi_ok = len({d.doc_id for d in self.docs}) >= 2
        n_multi, n_amb, n_oos = (3 if multi_ok else 0), 3, 5
        n_ans = self.target - n_csv - n_multi - n_amb - n_oos - len(self.gaps)
        n_ans = max(len(self.text_docs), min(14, n_ans))
        return {"answerable": n_ans if self.text_docs else 0, "csv_row": n_csv, "multi_doc": n_multi,
                "ambiguous": n_amb, "out_of_scope": n_oos}

    def _deficits(self) -> dict[str, Any]:
        """What is still missing for coverage / the minimum count (only what is feasible)."""
        d: dict[str, Any] = {}
        covered = {s for c in self.kept if c["type"] in {"answerable", "csv_row"} for s in c["expected_sources"]}
        miss_docs = [x for x in self.text_docs if x.doc_id not in covered and self._candidates(x)]
        if miss_docs:
            d["answerable_docs"] = miss_docs
        d["gaps"] = [g for g in self.gaps if not any(c["type"] == "gap" and c.get("gap_topic") == g for c in self.kept)
                     and len(self.rejected_gap_questions[g]) < 8]
        if len({x.doc_id for x in self.docs}) >= 2 and self._count("multi_doc") < 2 and self._pairs(1):
            d["multi_doc"] = 2 - self._count("multi_doc") + 1
        if self._count("ambiguous") < 2 and any(c["type"] == "answerable" and c["id"] not in self.ambiguous_tried
                                                for c in self.kept):
            d["ambiguous"] = 2 - self._count("ambiguous") + 1
        if self._count("out_of_scope") < 4:
            d["out_of_scope"] = 4 - self._count("out_of_scope") + 2
        short = self.min_cases - len(self.kept)
        if short > 0 and self.text_docs and self._candidates():
            d["answerable"] = math.ceil(short * 1.5)
        return {k: v for k, v in d.items() if v}

    def _run_round(self, name: str, plan: dict[str, Any]) -> None:
        before = len(self.kept)
        if plan.get("answerable_docs"):
            self.gen_answerable(len(plan["answerable_docs"]), plan["answerable_docs"])
        if plan.get("answerable"):
            self.gen_answerable(plan["answerable"])
        if plan.get("csv_row"):
            self.gen_csv(plan["csv_row"])
        if plan.get("multi_doc"):
            self.gen_multi(plan["multi_doc"])
        if plan.get("ambiguous"):
            self.gen_ambiguous(plan["ambiguous"])
        if plan.get("out_of_scope"):
            self.gen_out_of_scope(plan["out_of_scope"])
        for g in plan.get("gaps", []):
            self.gen_gap(g)
        self.rounds.append({"round": name, "plan": {k: (len(v) if isinstance(v, list) else v) for k, v in plan.items()},
                            "kept_before": before, "kept_after": len(self.kept)})

    def run(self) -> dict:
        plan = self._plan_initial()
        plan["gaps"] = list(self.gaps)
        self._run_round("initial", plan)
        for i in range(1, MAX_EXTRA_ROUNDS + 1):
            deficits = self._deficits()
            if not deficits:
                break
            self._run_round(f"extra{i}", deficits)
        return self.build()

    # -- output -------------------------------------------------------------------------
    def build(self) -> dict:
        split = stratified_split(self.kept, self.seed)
        counts = {t: self._count(t) for t in TYPES}
        covered = {s for c in self.kept if c["type"] in {"answerable", "csv_row"} for s in c["expected_sources"]}
        gaps_with_case = [g for g in self.gaps if any(c["type"] == "gap" and c.get("gap_topic") == g for c in self.kept)]
        shortfall = max(0, self.min_cases - len(self.kept))
        coverage = {
            "docs_without_answerable_case": [d.doc_id for d in self.docs if d.doc_id not in covered],
            "gaps_without_case": [g for g in self.gaps if g not in gaps_with_case],
            "multi_doc_ge_2": counts["multi_doc"] >= 2, "ambiguous_ge_2": counts["ambiguous"] >= 2,
            "out_of_scope_ge_4": counts["out_of_scope"] >= 4,
        }
        audit = {"target": self.target, "min_cases": self.min_cases, "generated": self.generated, "kept": len(self.kept),
                 "dropped_count": len(self.dropped), "dropped": self.dropped, "llm_failures": self.llm_failures,
                 "rounds": self.rounds, "shortfall": shortfall,
                 "shortfall_note": (f"only {len(self.kept)} cases survived the self-checks (minimum {self.min_cases}); "
                                    + ("no unused prose chunks were left to generate from; " if not self._candidates() else
                                       "extra rounds did not recover enough valid cases; ")
                                    + "no weak cases were added to reach the number" if shortfall else "")}
        return {"cases": self.kept, "counts_by_type": counts, "total": len(self.kept),
                "split": {**split, "counts": {"dev": len(split["dev"]), "holdout": len(split["holdout"])},
                          "holdout_fraction": HOLDOUT_FRAC},
                "coverage": coverage, "audit": audit}


def generate_evalset(llm: LLM, req: dict, gaps: list[str], docs: list[Doc], chunks: list[Chunk], seed: int = 7,
                     target: int = TARGET, min_cases: int = MIN_CASES) -> dict:
    return EvalGenerator(llm, req, gaps, docs, chunks, seed, target, min_cases).run()


def save_evalset(evalset: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(evalset, indent=2, ensure_ascii=False), encoding="utf-8")
