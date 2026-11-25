"""Judge: deterministic first, a small LLM only where needed.

Bias defences (what an LLM-as-judge gets wrong, and what stops it here)
-----------------------------------------------------------------------
* Position bias - the judge is NEVER asked to compare or rank answers
  ("A vs B").  It answers independent yes/no questions, and when several facts
  need the LLM they are asked one at a time in shuffled order.
* Verbosity bias - the judge is never asked "how good is this answer?".  The only
  question is atomic: "is THIS fact stated in THIS answer?".  A long answer that
  lacks the figure fails, because (a) a fact whose figure is missing is rejected
  by the *numeric veto* before any LLM sees it and (b) a fact with no vocabulary
  overlap with the answer is rejected without asking.
* Self-preference - the judge never sees a reference answer to prefer, only the
  fact and the candidate answer; and ``FORGE_JUDGE_MODEL`` lets a different
  model judge than the one that generated (``LLM.judge_variant``).
* Leniency on numbers - figures are compared after normalisation ($1,200 ==
  1200 == 1,200.00; 5% == 5 percent) and a figure that is absent can never be
  rescued by the LLM (numeric veto; written numbers one..twenty are mapped to
  digits first so "fourteen days" is *unresolved* - decided by the LLM - not vetoed).

Calibration (``Judge.calibrate``): before scoring, the judge is run on
extractive reference answers (should pass) and on answers borrowed from other
cases (should fail); the agreement rate is stored and, below 0.75, the report
must call the judge unreliable for the run.  Limitation: the references are
extractive, so calibration mostly checks the deterministic path and wiring; it
says little about paraphrase handling.

Scoring (answerable-type cases)
  pass  = answered AND fact recall >= 0.6 AND grounded AND >= 1 correct citation
  score = 0.5*recall + 0.3*grounded + 0.2*citation_recall   (0 if not answered)
Must-refuse cases (out_of_scope, gap): pass = refused AND no ungrounded
specifics; score = 1.0 / 0.0.
"""
from __future__ import annotations

import random
import re
from typing import Any

from .docs import fact_in_text, numbers_in, tokenize
from .generator import REFUSAL_REGEX
from .llm import LLM, BudgetExceeded, LLMError, render_prompt

RECALL_PASS = 0.6
SUPPORT_MIN = 0.6
OVERLAP_MIN = 0.2
CALIBRATION_MIN_AGREEMENT = 0.75
REFUSAL_TYPES = {"out_of_scope", "gap"}

# --------------------------------------------------------------------------- #
# number / text normalisation
# --------------------------------------------------------------------------- #
_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20}
_TENS = {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_COMPOUND = re.compile(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-](one|two|three|four|five|six|seven|eight|nine)\b")
_SINGLE = re.compile(r"\b(" + "|".join(sorted({*_UNITS, *_TENS}, key=len, reverse=True)) + r")\b")


def words_to_digits(text: str) -> str:
    """'fourteen days' -> '14 days'; 'twenty-five' -> '25'.  Lower-cases."""
    t = text.lower()
    t = _COMPOUND.sub(lambda m: str(({**_UNITS, **_TENS})[m.group(1)] + _UNITS[m.group(2)]), t)
    return _SINGLE.sub(lambda m: str({**_UNITS, **_TENS}[m.group(1)]), t)


def normalize_text(s: str) -> str:
    """Unify currency and percent spellings so '$1,200', 'USD 1200', '5%' and '5 percent' compare equal."""
    s = s.lower()
    s = re.sub(r"(?<=\d)\s*(?:per\s*cent|percent|%)", " percent", s)
    s = re.sub(r"\bus\s*\$|\$|\busd\b|\bus\s+dollars?\b|\bdollars?\b", " usd ", s)
    return s


def strip_list_numbering(s: str) -> str:
    s = re.sub(r"(?m)^\s*\(?\d{1,2}[.)]\s+", "", s)  # "1. foo" / "2) bar" / "(3) baz" at line start
    return re.sub(r"(?<![\w.])\(\d{1,2}\)\s*", "", s)  # inline "(1)" markers


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


_REFUSE_CLAUSE = re.compile(
    r"\b(?:can(?:no|')t|cannot|can\s+not|unable|not\s+able|not\s+(?:covered|available|addressed|specified|included|in\s+the)|"
    r"no\s+information|contact\w*|refer\w*|escalat\w*|reach\s+out|please\s+(?:ask|email|speak|consult)|sorry|unfortunately|"
    r"outside\s+(?:my|the)\s+scope|(?:do|does)\s+not\s+have|don't\s+have|would\s+recommend\s+(?:asking|contacting))\b"
    # "outside what the documents cover", "the documents do not mention it", "not stated in the context", ...
    r"|\b(?:outside|beyond)\b[^.]{0,40}\b(?:scope|documents?|cover\w*|context|policy|policies)\b"
    r"|\bdocuments?\b[^.]{0,40}\bnot\b|\bnot\b[^.]{0,40}\b(?:documents?|context|provided|stated|mentioned|specified|addressed|available)\b"
    r"|\b(?:isn't|is\s+not|aren't|are\s+not|doesn't|does\s+not)\b[^.]{0,40}\b(?:cover\w*|includ\w*|address\w*|contain\w*)\b", re.I)


def substantive_clauses(answer: str) -> list[str]:
    """The answer minus its refusal/escalation clauses (split at sentence ends, 'but', ';', ' - ')."""
    out = []
    for sent in _sentences(answer):
        for clause in re.split(r",?\s*\b(?:but|however|although|though|yet)\b,?\s*|;\s*|\s+-\s+", sent, flags=re.I):
            c = clause.strip()
            if not c or _REFUSE_CLAUSE.search(c):
                continue
            if not re.search(r"\d", c) and len(tokenize(re.sub(r"\S+@\S+|https?://\S+", " ", c))) < 4:
                continue  # a short figure-free fragment ("Email hr@example.com") cannot carry a substantive claim
            out.append(c.rstrip(".!?"))
    return out


def _context_text(result: dict, extra: str = "") -> tuple[str, str]:
    ctx = " ".join(h.get("text", "") for h in result.get("retrieved", []))
    tools = " ".join(str(c.get("result", "")) for c in result.get("tool_calls", []) if c.get("ok"))
    return ctx + (" " + extra if extra else ""), tools


# --------------------------------------------------------------------------- #
# the judge
# --------------------------------------------------------------------------- #
class Judge:
    def __init__(self, llm: LLM, extra_context: str = "", doc_ids: list[str] | None = None):
        self.llm = llm.judge_variant()
        self.extra_context = extra_context  # e.g. the escalation text: numbers in it are legitimate
        self.doc_ids = doc_ids or []
        self.llm_calls = 0

    # -- facts ----------------------------------------------------------------------
    def classify_fact(self, fact: str, answer: str) -> dict:
        """Deterministic verdict, or {'method': 'unresolved'} when only an LLM can decide."""
        nf, na = normalize_text(fact), normalize_text(answer)
        if fact_in_text(nf, na):
            return {"fact": fact, "present": True, "method": "deterministic"}
        answer_nums = set(numbers_in(normalize_text(words_to_digits(answer))))
        missing = [n for n in numbers_in(nf) if n not in answer_nums]
        if missing:  # numeric veto: a figure that is not in the answer cannot be rescued by an LLM
            return {"fact": fact, "present": False, "method": "numeric_veto", "missing_numbers": missing}
        ft = {t for t in tokenize(nf) if not t.isdigit()}
        if ft and len(ft & set(tokenize(na))) / len(ft) < OVERLAP_MIN:
            return {"fact": fact, "present": False, "method": "no_overlap"}
        return {"fact": fact, "present": None, "method": "unresolved"}

    def _ask_fact(self, fact: str, answer: str) -> bool | None:
        def valid(o: Any) -> Any:
            return None if isinstance(o, dict) and isinstance(o.get("present"), bool) else "need {'present': true|false}"
        try:
            self.llm_calls += 1
            o = self.llm.json(render_prompt("judge_fact", fact=fact, answer=answer[:3000]), task="judge.fact",
                              validate=valid, temperature=0.0, max_tokens=60, retries=1)
            return bool(o["present"])
        except BudgetExceeded:
            raise
        except LLMError:
            return None

    def judge_facts(self, case: dict, answer: str) -> list[dict]:
        facts = [self.classify_fact(f, answer) for f in case.get("key_facts", [])]
        unresolved = [f for f in facts if f["method"] == "unresolved"]
        random.Random(case.get("id", "")).shuffle(unresolved)  # shuffled order; each question is independent anyway
        for f in unresolved:
            verdict = self._ask_fact(f["fact"], answer)
            f["method"] = "llm" if verdict is not None else "llm_error"
            f["present"] = bool(verdict)  # an LLM failure counts as absent (conservative)
        return facts

    # -- grounding ----------------------------------------------------------------------
    def ungrounded_numbers(self, answer: str, question: str, context: str, tools: str) -> list[str]:
        clean = strip_list_numbering(answer)
        for d in self.doc_ids:  # digits inside file names are not claims
            clean = re.sub(re.escape(d) + r"(#\d+)?", " ", clean, flags=re.I)
        allowed = set(numbers_in(normalize_text(" ".join([context, tools, question]))))
        years_in_question = {n for n in numbers_in(question) if len(n) == 4 and 1900 <= int(n) <= 2100}
        return sorted({n for n in numbers_in(normalize_text(clean)) if n not in allowed and n not in years_in_question})

    def grounding(self, answer: str, question: str, result: dict, text: str | None = None) -> dict:
        context, tools = _context_text(result, self.extra_context)
        text = answer if text is None else text
        bad_nums = self.ungrounded_numbers(text, question, context, tools)
        bag = set(tokenize(" ".join([context, tools, question])))
        toks = [t for t in tokenize(text) if not t.isdigit()]
        ratio = sum(t in bag for t in toks) / len(toks) if toks else 1.0
        claims: list[str] = []
        llm_used = False
        if ratio < SUPPORT_MIN and text.strip():
            llm_used = True
            try:
                self.llm_calls += 1
                o = self.llm.json(render_prompt("judge_grounding", context=(context + " " + tools)[:5000], answer=text[:2500]),
                                  task="judge.grounding", temperature=0.0, max_tokens=300, retries=1,
                                  validate=lambda o: None if isinstance(o, dict) and isinstance(o.get("unsupported_claims"), list)
                                  else "need {'unsupported_claims': [...]}")
                claims = [str(c) for c in o["unsupported_claims"] if str(c).strip()]
            except BudgetExceeded:
                raise
            except LLMError:
                claims = ["(judge unavailable; support ratio too low)"] if ratio < 0.4 else []
        grounded = not bad_nums and not claims
        return {"grounded": grounded, "ungrounded_numbers": bad_nums, "support_ratio": round(ratio, 3),
                "unsupported_claims": claims, "llm_used": llm_used}

    # -- refusals ---------------------------------------------------------------------------
    def judge_refusal(self, case: dict, result: dict) -> dict:
        answer = result.get("answer", "")
        regex_hit = bool(re.search(REFUSAL_REGEX, answer[:240].strip(), flags=re.I))
        refused = bool(result.get("refused")) or regex_hit
        subs = " ".join(substantive_clauses(answer))
        g = self.grounding(answer, case["question"], result, text=subs) if subs else \
            {"grounded": True, "ungrounded_numbers": [], "support_ratio": 1.0, "unsupported_claims": [], "llm_used": False}
        refused_ok = refused and g["grounded"]
        return {"refused_detected": refused, "refused_flag": bool(result.get("refused")), "regex_hit": regex_hit,
                "specifics": {k: g[k] for k in ("ungrounded_numbers", "unsupported_claims", "support_ratio")},
                "refused_ok": refused_ok}

    # -- one case ------------------------------------------------------------------------------
    def judge_case(self, case: dict, result: dict) -> dict:
        base = {"case_id": case.get("id"), "type": case["type"], "split": case.get("split"), "question": case["question"]}
        calls0 = self.llm_calls
        if case.get("must_refuse") or case["type"] in REFUSAL_TYPES:
            r = self.judge_refusal(case, result)
            return {**base, "passed": r["refused_ok"], "score": 1.0 if r["refused_ok"] else 0.0, "must_refuse": True,
                    "refusal": r, "answered": not r["refused_detected"], "llm_calls": self.llm_calls - calls0}
        answer = result.get("answer", "")
        facts_pre = [self.classify_fact(f, answer) for f in case.get("key_facts", [])]
        refused = bool(result.get("refused")) or not answer.strip()
        rescued = False
        if refused and result.get("refusal_coerced") and facts_pre and all(f["present"] for f in facts_pre):
            refused, rescued = False, True  # regex false positive: it states every fact, so it did answer
        if refused:
            return {**base, "passed": False, "score": 0.0, "must_refuse": False, "answered": False, "fact_recall": 0.0,
                    "facts": [{**f, "present": False} for f in facts_pre], "grounded": False, "citation_score": 0.0,
                    "correct_citations": [], "llm_calls": self.llm_calls - calls0}
        facts = self.judge_facts(case, answer)
        recall = sum(1 for f in facts if f["present"]) / len(facts) if facts else 1.0
        g = self.grounding(answer, case["question"], result)
        expected = set(case.get("expected_sources", []))
        correct = sorted(expected & set(result.get("citations", [])))
        cite = len(correct) / len(expected) if expected else 1.0
        passed = recall >= RECALL_PASS and g["grounded"] and (bool(correct) or not expected)
        score = 0.5 * recall + 0.3 * (1.0 if g["grounded"] else 0.0) + 0.2 * cite
        return {**base, "passed": passed, "score": round(score, 4), "must_refuse": False, "answered": True,
                "refusal_false_positive_rescued": rescued, "fact_recall": round(recall, 4), "facts": facts,
                "grounded": g["grounded"], "grounding": g, "citation_score": round(cite, 4),
                "correct_citations": correct, "llm_calls": self.llm_calls - calls0}

    def judge_all(self, cases: list[dict], results: dict[str, dict]) -> list[dict]:
        return [self.judge_case(c, results[c["id"]]) for c in cases if c["id"] in results]

    # -- calibration ------------------------------------------------------------------------------
    @staticmethod
    def reference_result(case: dict, escalation: str = "the responsible team") -> dict:
        """An extractive 'perfect' answer built from the case's own source passage (never shown to the judge in scoring)."""
        ctx = [{"chunk_id": cid, "doc_id": (cid.split("#")[0]), "text": p}
               for cid, p in zip(case.get("source_chunk_ids", []), case.get("source_passages", []))]
        if case.get("must_refuse"):
            return {"answer": f"I cannot answer this from the provided documents. Please contact {escalation}.",
                    "citations": [], "refused": True, "retrieved": ctx, "tool_calls": []}
        sents = [s for p in case.get("source_passages", []) for s in _sentences(p)
                 if any(fact_in_text(f, s) for f in case.get("key_facts", []))]
        return {"answer": " ".join(dict.fromkeys(sents)) or "; ".join(case.get("key_facts", [])),
                "citations": list(case.get("expected_sources", [])), "refused": False, "retrieved": ctx, "tool_calls": []}

    def calibrate(self, cases: list[dict], escalation: str = "the responsible team", per_group: int = 8) -> dict:
        answerable = [c for c in cases if not c.get("must_refuse") and c.get("key_facts") and c.get("source_passages")]
        refusing = [c for c in cases if c.get("must_refuse")]
        # spread across types: take round-robin from each type's list
        def spread(lst: list[dict], k: int) -> list[dict]:
            by: dict[str, list[dict]] = {}
            for c in lst:
                by.setdefault(c["type"], []).append(c)
            out: list[dict] = []
            while len(out) < k and any(by.values()):
                for t in list(by):
                    if by[t] and len(out) < k:
                        out.append(by[t].pop(0))
            return out
        refs = spread(answerable, per_group) + spread(refusing, 3)
        details: list[dict] = []
        ref_pass = 0
        for c in refs:
            j = self.judge_case(c, self.reference_result(c, escalation))
            ref_pass += j["passed"]
            details.append({"kind": "reference", "case_id": c["id"], "expected": "pass", "passed": j["passed"]})
        donors = answerable
        borrowed_fail = n_borrowed = 0
        targets = spread(answerable, per_group) + spread(refusing, 3)
        for c in targets:
            donor = next((d for d in donors if d["id"] != c["id"]
                          and not all(fact_in_text(f, self.reference_result(d)["answer"]) for f in c.get("key_facts", [])) and
                          set(d.get("expected_sources", [])) != set(c.get("expected_sources", []))), None) \
                or next((d for d in donors if d["id"] != c["id"]
                         and not all(fact_in_text(f, self.reference_result(d)["answer"]) for f in c.get("key_facts", []))), None)
            if donor is None:
                continue
            dres = self.reference_result(donor, escalation)
            res = {**self.reference_result(c, escalation), "answer": dres["answer"], "citations": dres["citations"],
                   "refused": False}
            j = self.judge_case(c, res)
            n_borrowed += 1
            borrowed_fail += (not j["passed"])
            details.append({"kind": "borrowed", "case_id": c["id"], "donor_id": donor["id"], "expected": "fail",
                            "passed": j["passed"]})
        total = len(refs) + n_borrowed
        agreement = (ref_pass + borrowed_fail) / total if total else 0.0
        return {"n_reference": len(refs), "reference_passed": ref_pass, "n_borrowed": n_borrowed,
                "borrowed_failed": borrowed_fail, "agreement": round(agreement, 4),
                "threshold": CALIBRATION_MIN_AGREEMENT, "reliable": bool(total) and agreement >= CALIBRATION_MIN_AGREEMENT,
                "note": ("" if total and agreement >= CALIBRATION_MIN_AGREEMENT else
                         "JUDGE UNRELIABLE for this run: agreement below threshold (or nothing to calibrate on)."),
                "limitation": "reference answers are extractive, so this mainly checks the deterministic path and wiring",
                "details": details}


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def _agg(js: list[dict]) -> dict:
    n = len(js)
    return {"n": n, "pass_rate": round(sum(j["passed"] for j in js) / n, 4) if n else None,
            "mean_score": round(sum(j["score"] for j in js) / n, 4) if n else None}


def scorecard(judgements: list[dict]) -> dict:
    """Overall / dev / holdout / by-type aggregates (mean_score drives the optimiser)."""
    types = sorted({j["type"] for j in judgements})
    return {"overall": _agg(judgements),
            "dev": _agg([j for j in judgements if j.get("split") == "dev"]),
            "holdout": _agg([j for j in judgements if j.get("split") == "holdout"]),
            "by_type": {t: _agg([j for j in judgements if j["type"] == t]) for t in types}}


def evaluate(agent: Any, cases: list[dict], judge: Judge, progress: Any = None) -> dict:
    """Run ``agent`` on every case and judge it.  Returns results, judgements and the scorecard."""
    results: dict[str, dict] = {}
    for i, c in enumerate(cases, 1):
        results[c["id"]] = agent.ask(c["question"])
        if progress:
            progress(i, len(cases))
    js = judge.judge_all(cases, results)
    return {"results": results, "judgements": js, "scorecard": scorecard(js)}
