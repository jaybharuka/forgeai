"""Stage 1: intake interview + requirements + groundability guard.

Flow: profile each document (LLM) -> propose <=5 clarifying questions, each with
a default assumption (LLM) -> collect answers (CLI / answers.json / defaults) and
record the *source* of every answer -> draft requirements (LLM) -> check that
each must-answer topic is actually supported by the documents (guard).

Defences against a small model (each is code, not prompt):
  * the 5-question cap is enforced twice: ``select_questions`` truncates the
    model's list and ``Interviewer.ask`` raises on a 6th question;
  * every LLM reply is validated and has a deterministic fallback, so a bad
    reply degrades a field instead of crashing the run (errors are recorded);
  * requester answers override the model's draft; assumed defaults never do;
  * groundability: the final verdict is the *minimum* of a deterministic
    lexical signal and a strict LLM verdict - the lexical signal can veto an
    optimistic model, but a pessimistic model is never overruled by lexical
    coverage.
"""
from __future__ import annotations

import builtins
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

from .docs import BM25Index, Doc, fact_in_text, tokenize
from .llm import LLM, BudgetExceeded, LLMError, render_prompt

MAX_QUESTIONS = 5
FIELDS = ("scope", "audience", "tone", "must_answer_topics", "must_refuse_topics", "capabilities",
          "escalation", "constraints")
LIST_FIELDS = {"must_answer_topics", "must_refuse_topics", "capabilities", "constraints"}
MAX_TOPICS = 10

DEFAULTS = {
    "scope": "Answer questions using only the provided documents.",
    "audience": "General users of the organisation.",
    "tone": "Professional, clear and concise.",
    "escalation": "If the answer is not in the documents, say so and refer the user to the responsible team.",
}


class QuestionCapExceeded(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _record(errors: list[dict], stage: str, e: Exception | str) -> None:
    errors.append({"stage": stage, "error": f"{e.__class__.__name__}: {e}" if isinstance(e, Exception) else e})


def _str_list(v: Any, limit: int = MAX_TOPICS, max_words: int = 12) -> list[str]:
    if isinstance(v, str):
        v = re.split(r"[;\n]|,(?![^()]*\))", v)
    out: list[str] = []
    for x in v if isinstance(v, list) else []:
        s = str(x).strip(" -*\t.")
        if s and len(s.split()) <= max_words and s.lower() not in {o.lower() for o in out}:
            out.append(s)
    return out[:limit]


def _excerpt(doc: Doc, max_words: int = 900) -> str:
    if doc.kind == "csv":
        sample = "\n".join("; ".join(f"{k}: {v}" for k, v in r.items()) for r in doc.rows[:6])
        return f"CSV table with {len(doc.rows)} rows. Columns: {', '.join(doc.columns)}.\nFirst rows:\n{sample}"
    words = doc.text.split()
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def _fallback_profile(doc: Doc) -> dict:
    if doc.kind == "csv":
        return {"summary": f"Table with {len(doc.rows)} rows and columns {', '.join(doc.columns)}.",
                "topics": doc.columns[:6]}
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"^#+\s*", "", doc.text.strip(), flags=re.M))
    freq: dict[str, int] = {}
    for t in tokenize(doc.text):
        if not t.isdigit() and len(t) > 3:
            freq[t] = freq.get(t, 0) + 1
    return {"summary": " ".join(sentences[:2])[:400], "topics": [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:5]]}


# --------------------------------------------------------------------------- #
# 1. profiling
# --------------------------------------------------------------------------- #
def profile_documents(llm: LLM, docs: list[Doc], errors: list[dict]) -> list[dict]:
    profiles = []
    for d in docs:
        def valid(o: Any) -> Any:
            if not isinstance(o, dict) or not str(o.get("summary", "")).strip():
                return "need a non-empty string 'summary'"
            if not _str_list(o.get("topics")):
                return "need a non-empty list 'topics' of short phrases"
            return None

        try:
            o = llm.json(render_prompt("intake_profile", doc_id=d.doc_id, excerpt=_excerpt(d)),
                         task="intake.profile", validate=valid)
            prof = {"summary": str(o["summary"]).strip(), "topics": _str_list(o["topics"], 8), "source": "llm"}
        except BudgetExceeded:
            raise
        except (LLMError, KeyError) as e:
            _record(errors, f"intake.profile[{d.doc_id}]", e)
            prof = {**_fallback_profile(d), "source": "fallback"}
        profiles.append({"doc_id": d.doc_id, "kind": d.kind, "words": d.words, **prof})
    return profiles


def _profiles_text(profiles: list[dict]) -> str:
    return "\n".join(f"- {p['doc_id']}: {p['summary']} Topics: {', '.join(p['topics'])}" for p in profiles)


# --------------------------------------------------------------------------- #
# 2. interview (cap enforced in code)
# --------------------------------------------------------------------------- #
def select_questions(raw: Any, max_q: int = MAX_QUESTIONS) -> list[dict]:
    """Validate and truncate the model's questions: known field, one per field,
    non-empty question and default, never more than ``max_q``."""
    out: list[dict] = []
    seen: set[str] = set()
    for q in raw if isinstance(raw, list) else []:
        if not isinstance(q, dict):
            continue
        field = str(q.get("field", "")).strip().lower()
        text, default = str(q.get("question", "")).strip(), str(q.get("default", "")).strip()
        if field not in FIELDS or field in seen or not text:
            continue
        if not default:
            default = DEFAULTS.get(field, "No specific preference.")
        seen.add(field)
        out.append({"id": f"q{len(out) + 1}", "field": field, "question": text, "default": default})
        if len(out) == max_q:
            break
    return out


def propose_questions(llm: LLM, brief: str, profiles: list[dict], errors: list[dict]) -> list[dict]:
    try:
        o = llm.json(render_prompt("intake_questions", brief=brief, profiles=_profiles_text(profiles),
                                   max_questions=MAX_QUESTIONS),
                     task="intake.questions",
                     validate=lambda o: None if isinstance(o, dict) and isinstance(o.get("questions"), list)
                     else "need {'questions': [...]}")
        return select_questions(o["questions"])
    except BudgetExceeded:
        raise
    except LLMError as e:
        _record(errors, "intake.questions", e)
        return []  # no questions is a valid (if less informed) interview


def _answers_from_file(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("answers"), dict):
        data = data["answers"]
    return {str(k).lower(): v for k, v in data.items()} if isinstance(data, dict) else {}


class Interviewer:
    """Collects answers and records where each came from.

    Answers come from ``answers.json`` (keyed by field name or question id) or,
    when interactive, the terminal; anything unanswered takes the question's
    default.  ``unattended`` only forbids prompting: answers given in a file
    are still used.  An answer is ``source = "requester"`` only if a person or
    file really supplied it.
    """

    def __init__(self, answers: dict[str, Any] | None = None, unattended: bool = False,
                 input_fn: Callable[[str], str] | None = None, output_fn: Callable[..., None] = print,
                 max_questions: int = MAX_QUESTIONS, interactive: bool | None = None):
        self.answers = answers or {}
        self.unattended = unattended
        # resolved at call time (not bound to the builtin at import) so tests can prove --unattended never reads stdin
        self.input_fn = input_fn or (lambda prompt="": builtins.input(prompt))
        self.output_fn = output_fn
        self.max_questions = max_questions
        self.interactive = (sys.stdin.isatty() if interactive is None else interactive)
        self.asked = 0

    def ask(self, q: dict) -> dict:
        if self.asked >= self.max_questions:
            raise QuestionCapExceeded(f"refusing question #{self.asked + 1}: cap is {self.max_questions}")
        self.asked += 1
        rec = {"id": q["id"], "field": q["field"], "question": q["question"], "default": q["default"]}
        given = self.answers.get(q["field"], self.answers.get(q["id"]))
        if given is None and not self.unattended and not self.answers and self.interactive:
            self.output_fn(f"\n[{q['id']}] {q['question']}\n     (press Enter to assume: {q['default']})")
            try:
                typed = self.input_fn("  > ").strip()
            except EOFError:
                typed = ""
            given = typed or None
        if given in (None, "", [], {}):  # unattended never prompts, but still honours an answers file
            return {**rec, "answer": q["default"], "source": "assumed"}
        if isinstance(given, list):
            given = "; ".join(str(g) for g in given)
        return {**rec, "answer": str(given).strip(), "source": "requester"}

    def run(self, questions: list[dict]) -> list[dict]:
        return [self.ask(q) for q in questions[: self.max_questions]]


def _interview_text(records: list[dict]) -> str:
    if not records:
        return "(no questions were asked)"
    return "\n".join(f"- [{r['field']}] Q: {r['question']} | A: {r['answer']} ({'REQUESTER' if r['source'] == 'requester' else 'ASSUMED'})"
                     for r in records)


# --------------------------------------------------------------------------- #
# 3. requirements
# --------------------------------------------------------------------------- #
def draft_requirements(llm: LLM, brief: str, profiles: list[dict], interview: list[dict], errors: list[dict]) -> dict:
    """LLM draft -> deterministic merge (requester answers win) -> provenance per field."""
    draft: dict[str, Any] = {}
    try:
        def valid(o: Any) -> Any:
            if not isinstance(o, dict):
                return "need a JSON object"
            if not _str_list(o.get("must_answer_topics")):
                return "must_answer_topics must be a non-empty list of short topic phrases"
            return None

        draft = llm.json(render_prompt("intake_requirements", brief=brief, profiles=_profiles_text(profiles),
                                       interview=_interview_text(interview)),
                         task="intake.requirements", validate=valid, max_tokens=1100)
    except BudgetExceeded:
        raise
    except LLMError as e:
        _record(errors, "intake.requirements", e)

    by_field = {r["field"]: r for r in interview}
    req: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for f in FIELDS:
        rec = by_field.get(f)
        llm_val = draft.get(f) if isinstance(draft, dict) else None
        value: Any = _str_list(llm_val) if f in LIST_FIELDS else (str(llm_val).strip() if llm_val else "")
        src = "inferred_from_brief" if value else ""
        if rec and rec["source"] == "requester":
            ans = _str_list(rec["answer"]) if f in LIST_FIELDS else rec["answer"]
            value = (list(dict.fromkeys(ans + [v for v in value if v.lower() not in {a.lower() for a in ans}]))[:MAX_TOPICS]
                     if f in LIST_FIELDS else ans)
            src = "requester_answer"
        elif rec and not value:
            value = _str_list(rec["default"]) if f in LIST_FIELDS else rec["default"]
            src = "assumed_default"
        elif rec and value:
            src = "assumed_default"  # model-drafted, but from our assumed default: not the requester's words
        if not value:
            value = [] if f in LIST_FIELDS else DEFAULTS.get(f, "")
            src = "fallback_default"
        req[f], sources[f] = value, src

    if not req["must_answer_topics"]:  # last resort so downstream stages have something to work with
        req["must_answer_topics"] = [t for p in profiles for t in p["topics"]][:6]
        sources["must_answer_topics"] = "fallback_from_document_topics"
    ctext = " ".join(req["constraints"]).lower()  # non-negotiable rules are guaranteed in code
    if "only" not in ctext or "document" not in ctext:
        req["constraints"].append("Answer only from the provided documents.")
    if "cit" not in ctext:
        req["constraints"].append("Cite the source document for every answer.")
    return {"brief": brief, **req, "field_sources": sources, "interview": interview, "documents": profiles}


def run_intake(llm: LLM, brief: str, docs: list[Doc], *, answers_path: str | Path | None = None,
               unattended: bool = False, input_fn: Callable[[str], str] | None = None,
               output_fn: Callable[..., None] = print, interactive: bool | None = None) -> dict:
    errors: list[dict] = []
    profiles = profile_documents(llm, docs, errors)
    questions = propose_questions(llm, brief, profiles, errors)
    try:
        answers = _answers_from_file(answers_path)
    except (OSError, ValueError) as e:
        _record(errors, "intake.answers_file", e)
        answers = {}
    interviewer = Interviewer(answers, unattended, input_fn, output_fn, interactive=interactive)
    interview = interviewer.run(questions)
    req = draft_requirements(llm, brief, profiles, interview, errors)
    req["questions_asked"] = len(interview)
    req["max_questions"] = MAX_QUESTIONS
    req["errors"] = errors
    return req


# --------------------------------------------------------------------------- #
# 4. groundability guard
# --------------------------------------------------------------------------- #
ORDER = {"no": 0, "partial": 1, "yes": 2}
LEX_YES, LEX_PARTIAL = 0.7, 0.4  # coverage thresholds for the deterministic signal


def lexical_coverage(topic: str, passages: list[str]) -> dict:
    """Fraction of the topic's content stems found in the top-3 passages (deterministic)."""
    terms = list(dict.fromkeys(tokenize(topic)))
    bag = {t for p in passages[:3] for t in tokenize(p)}
    present = [t for t in terms if t in bag]
    cov = len(present) / len(terms) if terms else 0.0
    verdict = "yes" if cov >= LEX_YES else "partial" if cov >= LEX_PARTIAL else "no"
    return {"coverage": round(cov, 3), "verdict": verdict, "terms": terms,
            "missing_terms": [t for t in terms if t not in bag]}


def _llm_verdict(llm: LLM, topic: str, passages: list[str], chunk_ids: list[str] | None = None) -> dict:
    ids = chunk_ids or [f"passage{i + 1}" for i in range(len(passages))]
    text = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages[:3])) or "(no passages were retrieved)"

    def valid(o: Any) -> Any:
        if not isinstance(o, dict) or str(o.get("verdict", "")).strip().lower() not in ORDER:
            return "verdict must be one of: yes, partial, no"
        return None

    o = llm.json(render_prompt("groundability_verdict", topic=topic, passages=text),
                 task="groundability.verdict", validate=valid, temperature=0.0, max_tokens=300)
    verdict = str(o["verdict"]).strip().lower()
    evidence = str(o.get("evidence", "") or "").strip()
    verified = bool(evidence) and fact_in_text(evidence, " ".join(passages[:3]), threshold=0.8)
    # which single passage (of the top 3) contains the quote?  A rescue needs it in the top 2.
    matched = next((cid for cid, p in zip(ids[:3], passages[:3]) if evidence and fact_in_text(evidence, p, 0.8)), None)
    extra = {"evidence_matched_chunk": matched, "evidence_in_top2": matched in ids[:2] if matched else False}
    if verdict == "yes" and not verified:
        # a "yes" with no quotable evidence in the passages is optimism, not support
        return {"verdict": "partial", "raw_verdict": "yes", "evidence": evidence, "evidence_verified": False,
                "note": "downgraded: evidence not found in the passages", **extra}
    return {"verdict": verdict, "raw_verdict": verdict, "evidence": evidence, "evidence_verified": verified, **extra}


def profile_terms_for(topic: str, profiles: list[dict] | None, limit: int = 3) -> list[str]:
    """Document-profile topic phrases that share at least one content stem with ``topic``.

    These carry the *documents'* vocabulary ("annual leave entitlement") so a
    requester's wording ("holiday entitlement") can still retrieve the right passages.
    """
    tset = set(tokenize(topic))
    scored = []
    for p in profiles or []:
        for phrase in p.get("topics", []):
            overlap = len(tset & set(tokenize(phrase)))
            if overlap and phrase.strip().lower() != topic.strip().lower():
                scored.append((-overlap, phrase))
    seen, out = set(), []
    for _, phrase in sorted(scored):
        if phrase.lower() not in seen:
            seen.add(phrase.lower())
            out.append(phrase)
    return out[:limit]


RESCUE_NOTE = "vocab mismatch, rescued by verified quote"


def check_groundability(llm: LLM, topics: list[str], index: BM25Index, *, top_k: int = 5,
                        expansions: dict | None = None, errors: list[dict] | None = None,
                        profiles: list[dict] | None = None) -> dict:
    """Per topic: retrieve, compute both signals, combine them.

    ``final``: supported | partial | gap.  Rule: ``min(lexical, llm)`` - a topic
    is a gap if either signal says "no" - with ONE exception: lexical "no" +
    LLM "yes" whose evidence quote is verified (``fact_in_text``) against one of
    the TOP 2 passages of the expanded query is a *vocabulary mismatch* and
    becomes "partial" (the matched chunk is logged), not a
    gap (a false gap would make the agent refuse a supported topic).  An
    unverified "yes" is downgraded by ``_llm_verdict`` and stays a gap.
    ``signals_disagree`` flags every topic where the two signals differ.
    Retrieval uses the topic plus overlapping document-profile phrases.
    """
    errors = errors if errors is not None else []
    results = []
    for topic in topics:
        added = profile_terms_for(topic, profiles)
        query = " ".join([topic] + added)
        hits = index.search(query, top_k=top_k, expansions=expansions)
        passages = [h.chunk.text for h in hits]
        lex = lexical_coverage(topic, passages)
        llm_res: dict[str, Any]
        try:
            llm_res = _llm_verdict(llm, topic, passages, [h.chunk.chunk_id for h in hits]) if passages else {
                "verdict": "no", "raw_verdict": "no", "evidence": "", "evidence_verified": False,
                "note": "no passages retrieved; model not consulted"}
        except BudgetExceeded:
            raise
        except LLMError as e:
            _record(errors, f"groundability[{topic}]", e)
            # without the model we cannot be confident: cap the deterministic signal at "partial"
            llm_res = {"verdict": "partial" if lex["verdict"] != "no" else "no", "raw_verdict": None,
                       "evidence": "", "evidence_verified": False, "error": str(e)}
        combined = min(lex["verdict"], llm_res["verdict"], key=ORDER.__getitem__)
        final = {"yes": "supported", "partial": "partial", "no": "gap"}[combined]
        reason = ""
        if lex["verdict"] == "no" and llm_res["verdict"] == "yes" and llm_res.get("evidence_verified"):
            if llm_res.get("evidence_in_top2"):
                final, reason = "partial", RESCUE_NOTE
            else:  # a real sentence, but from a low-ranked passage: could be unrelated to the topic
                reason = "rescue refused: quote verified only outside the top-2 passages"
        results.append({
            "topic": topic, "final": final, "reason": reason, "lexical": lex, "llm": llm_res,
            "signals_disagree": lex["verdict"] != llm_res["verdict"],
            "query_used": query, "profile_terms_added": added,
            "passages": [{"chunk_id": h.chunk.chunk_id, "score": round(h.score, 3), "text": h.chunk.text[:400]} for h in hits[:3]],
        })
    return {"topics": results, "gaps": [r["topic"] for r in results if r["final"] == "gap"],
            "partial": [r["topic"] for r in results if r["final"] == "partial"],
            "disagreements": [r["topic"] for r in results if r["signals_disagree"]],
            "thresholds": {"lexical_yes": LEX_YES, "lexical_partial": LEX_PARTIAL, "top_passages_for_lexical": 3,
                           "rule": "final = min(lexical, llm); gap if either signal says no; exception: lexical no + "
                                   "LLM yes with a verified evidence quote -> partial (vocab mismatch)"}}


# --------------------------------------------------------------------------- #
# 5. artifacts
# --------------------------------------------------------------------------- #
_SRC_LABEL = {"requester_answer": "requester", "assumed_default": "ASSUMED", "inferred_from_brief": "inferred from brief",
              "fallback_default": "fallback default", "fallback_from_document_topics": "fallback (doc topics)"}


def render_requirements_md(req: dict, ground: dict | None = None) -> str:
    L: list[str] = ["# Requirements", "", f"> Brief: {req['brief'].strip()}", ""]
    gaps = (ground or {}).get("gaps", [])
    if gaps:
        L += ["## GAPS - NOT IN DOCUMENTS", ""]
        for g in gaps:
            L += [f"### GAP - NOT IN DOCUMENTS: {g}", "",
                  "The brief asks for this, but the documents do not support it. The agent will **refuse and "
                  f"escalate** instead of answering. Escalation used: _{req.get('escalation', '')}_", ""]
    src = req.get("field_sources", {})
    tag = lambda f: f" _({_SRC_LABEL.get(src.get(f, ''), src.get(f, ''))})_"  # noqa: E731
    for f in ("scope", "audience", "tone", "escalation"):
        L += [f"## {f.replace('_', ' ').title()}{tag(f)}", "", str(req[f]), ""]
    for f in ("must_answer_topics", "must_refuse_topics", "capabilities", "constraints"):
        L += [f"## {f.replace('_', ' ').title()}{tag(f)}", ""]
        status = {t["topic"]: t for t in (ground or {}).get("topics", [])}
        for item in req[f] or ["_(none)_"]:
            mark = ""
            if f == "must_answer_topics" and item in status:
                s = status[item]
                mark = {"supported": " - supported", "partial": " - partially supported",
                        "gap": " - **GAP - NOT IN DOCUMENTS**"}[s["final"]]
                if s.get("reason"):
                    mark += f" ({s['reason']})"
                if s["signals_disagree"]:
                    mark += " (signals disagree: lexical=%s, llm=%s)" % (s["lexical"]["verdict"], s["llm"]["verdict"])
            L.append(f"- {item}{mark}")
        L.append("")
    L += ["## Interview", "", f"{req.get('questions_asked', 0)} of max {req.get('max_questions', MAX_QUESTIONS)} questions asked.", ""]
    for r in req.get("interview", []):
        L.append(f"- **{r['field']}** - {r['question']} -> {r['answer']} "
                 f"_({'from requester' if r['source'] == 'requester' else 'ASSUMED default'})_")
    L += ["", "## Documents", ""]
    for p in req.get("documents", []):
        L.append(f"- **{p['doc_id']}** ({p['words']} words): {p['summary']} _Topics: {', '.join(p['topics'])}_")
    if req.get("errors"):
        L += ["", "## Stage errors (recovered)", ""] + [f"- {e['stage']}: {e['error']}" for e in req["errors"]]
    return "\n".join(L) + "\n"


def write_intake_artifacts(run_dir: str | Path, req: dict, ground: dict | None) -> None:
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    req = {**req, "gaps": (ground or {}).get("gaps", [])}
    (run / "requirements.json").write_text(json.dumps(req, indent=2, ensure_ascii=False), encoding="utf-8")
    (run / "requirements.md").write_text(render_requirements_md(req, ground), encoding="utf-8")
    if ground is not None:
        (run / "groundability.json").write_text(json.dumps(ground, indent=2, ensure_ascii=False), encoding="utf-8")
