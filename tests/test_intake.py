import json

import pytest

from forgeai.docs import BM25Index, Doc, chunk_documents
from forgeai.intake import (MAX_QUESTIONS, Interviewer, QuestionCapExceeded, check_groundability,
                            lexical_coverage, render_requirements_md, run_intake, select_questions,
                            write_intake_artifacts)
from forgeai.llm import LLM

LEAVE = """# Leave Policy

## Annual Leave

All shore staff are entitled to 25 working days of paid annual leave per calendar year. Leave must be requested at
least 14 days in advance. Up to 5 unused days may be carried over into the next year.

## Sick Leave

A medical certificate is required after 3 consecutive days of sickness absence. Sick pay is 100% for the first 10 days.
"""
TRAVEL = """# Travel and Expenses

## Hotel limits

Hotel stays are reimbursed up to USD 180 per night in Europe. Receipts are mandatory for every expense claim.

## Claims

Expense claims must be submitted within 30 days of the trip.
"""
BRIEF = ("Build an HR policy assistant for shore staff of a shipping company. It answers questions on annual leave, "
         "sick leave and travel expense claims. It must also answer payroll tax questions.")


def docs():
    return [Doc("leave.md", "leave.md", "md", LEAVE), Doc("travel.md", "travel.md", "md", TRAVEL)]


def index():
    return BM25Index(chunk_documents(docs(), chunk_size=60, overlap=5))


# ---- the 5-question cap -------------------------------------------------------
def test_select_questions_truncates_dedupes_and_validates():
    raw = [{"field": f, "question": f"Q about {f}?", "default": "d"}
           for f in ("audience", "tone", "scope", "escalation", "constraints", "capabilities", "must_refuse_topics")]
    raw += [{"field": "audience", "question": "dup field", "default": "d"}, "junk", {"field": "bogus", "question": "x"}]
    out = select_questions(raw)
    assert len(out) == MAX_QUESTIONS == 5
    assert [q["id"] for q in out] == ["q1", "q2", "q3", "q4", "q5"]
    assert select_questions([{"field": "tone", "question": "Tone?"}])[0]["default"]  # default filled in code
    assert select_questions([{"field": "tone", "question": ""}, {"field": "x"}]) == []
    assert select_questions("not a list") == []


def test_interviewer_refuses_sixth_question_even_if_called_directly():
    iv = Interviewer(unattended=True)
    qs = [{"id": f"q{i}", "field": "tone", "question": "?", "default": "d"} for i in range(6)]
    for q in qs[:5]:
        iv.ask(q)
    with pytest.raises(QuestionCapExceeded):
        iv.ask(qs[5])
    assert len(Interviewer(unattended=True).run(qs)) == 5  # run() truncates instead of raising


def test_cap_holds_when_model_returns_twenty_questions():
    many = {"questions": [{"field": f, "question": "q?", "default": "d"} for f in
                          ["scope", "audience", "tone", "must_answer_topics", "must_refuse_topics",
                           "capabilities", "escalation", "constraints"] * 3]}
    llm = LLM("mock", transport=lambda m, j, t, n: (json.dumps(many), 1, 1))
    from forgeai.intake import propose_questions
    assert len(propose_questions(llm, "brief", [], [])) == 5


# ---- answer provenance --------------------------------------------------------
Q = [{"id": "q1", "field": "audience", "question": "Who asks?", "default": "Everyone"},
     {"id": "q2", "field": "tone", "question": "Tone?", "default": "Neutral"}]


def test_sources_unattended_file_and_cli():
    recs = Interviewer(unattended=True).run(Q)
    assert [r["source"] for r in recs] == ["assumed", "assumed"] and recs[0]["answer"] == "Everyone"
    recs = Interviewer({"audience": "Shore staff"}).run(Q)  # answers.json: one field answered, one not
    assert (recs[0]["source"], recs[0]["answer"]) == ("requester", "Shore staff")
    assert (recs[1]["source"], recs[1]["answer"]) == ("assumed", "Neutral")
    typed = iter(["Crew managers", ""])
    recs = Interviewer(input_fn=lambda p: next(typed), output_fn=lambda *a: None, interactive=True).run(Q)
    assert [r["source"] for r in recs] == ["requester", "assumed"]


def test_noninteractive_without_answers_assumes_defaults():
    recs = Interviewer(interactive=False).run(Q)
    assert all(r["source"] == "assumed" for r in recs)


# ---- groundability ------------------------------------------------------------
def scripted(verdict, evidence=""):
    return LLM("mock", transport=lambda m, j, t, n: (json.dumps({"verdict": verdict, "evidence": evidence}), 1, 1))


def test_lexical_coverage():
    c = lexical_coverage("payroll tax", ["Annual leave is 25 days."])
    assert c["coverage"] == 0 and c["verdict"] == "no" and c["missing_terms"] == ["payroll", "tax"]
    assert lexical_coverage("annual leave", ["Annual leave is 25 days."])["verdict"] == "yes"


def test_deterministic_signal_vetoes_optimistic_model():
    # "expense" matches, "tax" and "reimbursement" do not: passages are retrieved but only weakly related
    topic = "expense tax reimbursement"
    g = check_groundability(scripted("yes", "tax is deducted from every hotel reimbursement"), [topic], index())
    t = g["topics"][0]
    assert t["passages"] and t["lexical"]["verdict"] == "no"
    assert t["llm"]["raw_verdict"] == "yes" and t["llm"]["verdict"] == "partial"  # unverifiable quote -> downgraded
    assert t["final"] == "gap" and t["signals_disagree"] is True
    assert g["gaps"] == [topic] and g["disagreements"] == [topic]


PROFILES = [{"doc_id": "leave.md", "topics": ["annual leave entitlement", "sick leave"]},
            {"doc_id": "travel.md", "topics": ["hotel limits", "expense claims"]}]


def test_vocab_mismatch_is_rescued_by_a_verified_quote():
    """'holiday entitlement' vs docs saying 'annual leave': lexical=no, model=yes with a REAL quote -> partial."""
    topic = "holiday entitlement"
    # without profile terms nothing is even retrieved (no shared stems) ...
    assert index().search(topic, top_k=5) == []
    # ... with them, the document vocabulary gets a chance
    g = check_groundability(scripted("yes", "entitled to 25 working days of paid annual leave"), [topic], index(),
                            profiles=PROFILES)
    t = g["topics"][0]
    assert t["profile_terms_added"] == ["annual leave entitlement"] and "annual leave entitlement" in t["query_used"]
    assert t["lexical"]["verdict"] == "no" and t["llm"]["verdict"] == "yes" and t["llm"]["evidence_verified"]
    assert t["final"] == "partial" and t["reason"] == "vocab mismatch, rescued by verified quote"
    assert t["llm"]["evidence_matched_chunk"] in [p["chunk_id"] for p in t["passages"][:2]]
    assert t["llm"]["evidence_in_top2"] is True
    assert t["signals_disagree"] is True and g["gaps"] == [] and g["partial"] == [topic]


def test_unverified_yes_is_still_a_gap_on_vocab_mismatch():
    topic = "holiday entitlement"
    g = check_groundability(scripted("yes", "staff receive 400 days of holiday and a company pony"), [topic], index(),
                            profiles=PROFILES)
    t = g["topics"][0]
    assert t["lexical"]["verdict"] == "no" and not t["llm"]["evidence_verified"]
    assert t["final"] == "gap" and t["reason"] == "" and t["signals_disagree"] is True
    assert g["gaps"] == [topic]


def test_profile_terms_only_overlapping_phrases():
    from forgeai.intake import profile_terms_for
    assert profile_terms_for("holiday entitlement", PROFILES) == ["annual leave entitlement"]
    assert profile_terms_for("payroll tax", PROFILES) == []
    # the identical phrase is never added; a different phrase sharing a stem ("leave") is
    assert profile_terms_for("annual leave entitlement", PROFILES) == ["sick leave"]


def test_no_retrieved_passages_is_a_gap_without_asking_the_model():
    calls = []
    llm = LLM("mock", transport=lambda m, j, t, n: calls.append(1) or ('{"verdict": "yes"}', 1, 1))
    g = check_groundability(llm, ["payroll tax"], index())
    assert g["gaps"] == ["payroll tax"] and not calls and not g["topics"][0]["signals_disagree"]


def test_pessimistic_model_is_never_overruled_by_lexical():
    # words all appear in the docs (lexical yes) but the model says no -> still a gap
    g = check_groundability(scripted("no"), ["annual leave"], index())
    t = g["topics"][0]
    assert t["lexical"]["verdict"] == "yes" and t["final"] == "gap" and t["signals_disagree"]


def test_supported_topic_and_both_signals_stored():
    g = check_groundability(scripted("yes", "25 working days of paid annual leave"), ["annual leave"], index())
    t = g["topics"][0]
    assert t["final"] == "supported" and not t["signals_disagree"]
    assert {"coverage", "verdict", "missing_terms"} <= set(t["lexical"]) and {"verdict", "evidence"} <= set(t["llm"])
    assert t["passages"] and g["gaps"] == []


def test_yes_without_verifiable_evidence_is_downgraded():
    g = check_groundability(scripted("yes", "staff get 400 days of leave and a pony"), ["annual leave"], index())
    t = g["topics"][0]
    assert t["llm"]["verdict"] == "partial" and t["llm"]["raw_verdict"] == "yes" and t["final"] == "partial"


def test_llm_failure_is_recorded_and_capped_at_partial():
    llm = LLM("mock", transport=lambda m, j, t, n: ("garbage", 1, 1))
    errs = []
    g = check_groundability(llm, ["annual leave", "payroll tax"], index(), errors=errs)
    by = {t["topic"]: t["final"] for t in g["topics"]}
    assert by == {"annual leave": "partial", "payroll tax": "gap"} and len(errs) == 1  # payroll tax: no passages, model not consulted


# ---- end to end (mock backend) ----------------------------------------------
def test_mock_intake_to_artifacts(tmp_path):
    llm = LLM("mock", log_path=tmp_path / "llm_calls.jsonl")
    ans = tmp_path / "answers.json"
    ans.write_text(json.dumps({"audience": "Shore-based staff", "escalation": "Email hr@example.com"}))
    req = run_intake(llm, BRIEF, docs(), answers_path=ans, interactive=False)
    assert req["questions_asked"] <= 5
    src = {r["field"]: r["source"] for r in req["interview"]}
    assert src["audience"] == "requester" and src["tone"] == "assumed"
    assert req["field_sources"]["tone"] == "assumed_default" and req["field_sources"]["must_answer_topics"] == "inferred_from_brief"
    assert req["audience"] == "Shore-based staff" and req["field_sources"]["audience"] == "requester_answer"
    assert req["escalation"] == "Email hr@example.com"
    assert any("payroll tax" in t for t in req["must_answer_topics"])
    assert set(req) >= {"scope", "audience", "tone", "must_answer_topics", "must_refuse_topics",
                        "capabilities", "escalation", "constraints"}
    ground = check_groundability(llm, req["must_answer_topics"], index())
    assert "payroll tax" in ground["gaps"] and "annual leave" not in ground["gaps"]
    write_intake_artifacts(tmp_path, req, ground)
    md = (tmp_path / "requirements.md").read_text()
    assert "GAP - NOT IN DOCUMENTS: payroll tax" in md and "Email hr@example.com" in md
    saved = json.loads((tmp_path / "requirements.json").read_text())
    assert "payroll tax" in saved["gaps"]
    assert json.loads((tmp_path / "groundability.json").read_text())["topics"]
    assert (tmp_path / "llm_calls.jsonl").exists()


def test_unattended_marks_everything_assumed():
    req = run_intake(LLM("mock"), BRIEF, docs(), unattended=True)
    assert req["interview"] and all(r["source"] == "assumed" for r in req["interview"])
    assert "requester_answer" not in req["field_sources"].values()


def test_bad_llm_never_crashes_intake():
    llm = LLM("mock", transport=lambda m, j, t, n: ("total nonsense", 1, 1))
    req = run_intake(llm, BRIEF, docs(), unattended=True)
    assert req["must_answer_topics"] and req["errors"]  # fell back, recorded the failures
    assert any("only" in c.lower() for c in req["constraints"])  # non-negotiable rules still present
    assert req["documents"][0]["source"] == "fallback"
    assert "Stage errors" in render_requirements_md(req)


def test_missing_answers_file_is_recorded_not_fatal(tmp_path):
    req = run_intake(LLM("mock"), BRIEF, docs(), answers_path=tmp_path / "nope.json", interactive=False)
    assert any(e["stage"] == "intake.answers_file" for e in req["errors"])


def test_real_but_unrelated_quote_from_a_low_ranked_passage_does_not_rescue():
    """A verbatim sentence from the 3rd-ranked passage proves nothing about the topic: stays a gap."""
    docs_ = [Doc("a.md", "a.md", "md", "# A\n\nAnnual leave entitlement: staff receive 25 working days of annual leave."),
             Doc("b.md", "b.md", "md", "# B\n\nLeave entitlement exceptions: annual leave entitlement is reduced for contractors."),
             Doc("c.md", "c.md", "md", "# C\n\nLeave of absence entitlement for jury duty is paid. The canteen opens at seven in the morning.")]
    idx = BM25Index(chunk_documents(docs_, chunk_size=60, overlap=0))
    profiles = [{"doc_id": "a.md", "topics": ["annual leave entitlement"]}]
    topic = "holiday allowance entitlement"      # only 1 of 3 terms occurs in the passages -> lexical "no"
    query = topic + " annual leave entitlement"
    hits = idx.search(query, top_k=5)
    assert len(hits) >= 3
    third = hits[2].chunk
    quote = "The canteen opens at seven in the morning."
    assert quote in third.text and all(quote not in h.chunk.text for h in hits[:2])
    g = check_groundability(scripted("yes", quote), [topic], idx, profiles=profiles)
    t = g["topics"][0]
    assert t["llm"]["evidence_verified"] is True and t["llm"]["evidence_matched_chunk"] == third.chunk_id
    assert t["llm"]["evidence_in_top2"] is False
    assert t["final"] == "gap" and "rescue refused" in t["reason"] and g["gaps"] == [topic]


def test_generation_seed_in_definition_reaches_the_backend(kb_dir, tmp_path):
    import json as _json
    from forgeai.generator import generate_agent, save_agent
    from forgeai.docs import load_documents
    from forgeai.runner import Agent
    from conftest import REQ, GROUND

    agent = generate_agent(LLM("mock"), REQ, GROUND, load_documents(kb_dir), tmp_path / "run")
    agent["generation"]["seed"] = 99
    save_agent(agent, tmp_path / "run" / "agent.json")
    seen = {}

    class S:
        def post(self, url, json=None, **kw):
            seen.update(json["options"])

            class R:
                status_code = 200
                headers = {}

                def json(self_):
                    return {"message": {"content": _json.dumps({"answer": "x", "citations": ["leave.md"], "refused": False,
                                                                "refusal_reason": None, "assumptions": []})}}
            return R()
    Agent.load(tmp_path / "run" / "agent.json", LLM("ollama", "m", session=S(), seed=7)).ask("annual leave?")
    assert seen["seed"] == 99


def test_unattended_with_an_answers_file_uses_the_file_and_never_prompts(tmp_path, monkeypatch):
    import builtins

    def boom(*a, **k):
        raise AssertionError("input() called")
    monkeypatch.setattr(builtins, "input", boom)
    ans = tmp_path / "answers.json"
    ans.write_text(json.dumps({"audience": "Shore staff", "tone": "Short and precise"}))
    req = run_intake(LLM("mock"), BRIEF, docs(), answers_path=ans, unattended=True, interactive=True)
    src = {r["field"]: (r["source"], r["answer"]) for r in req["interview"]}
    assert src["audience"] == ("requester", "Shore staff") and src["tone"] == ("requester", "Short and precise")
    assert src["escalation"][0] == "assumed"                                    # not in the file -> default, no prompt
    assert req["field_sources"]["audience"] == "requester_answer"
