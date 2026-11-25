import json

import pytest
from conftest import REQ

from forgeai.evalgen import generate_evalset
from forgeai.judge import (CALIBRATION_MIN_AGREEMENT, Judge, normalize_text, scorecard, strip_list_numbering,
                           substantive_clauses, words_to_digits)
from forgeai.llm import LLM


def judge(reply=None, doc_ids=("leave.md", "travel.md", "catalog.csv"), seen=None, extra=""):
    """A Judge whose LLM is the deterministic mock, or a scripted/gullible one."""
    if reply is None:
        return Judge(LLM("mock"), extra_context=extra, doc_ids=list(doc_ids))

    def transport(messages, json_mode, temp, max_tokens):
        if seen is not None:
            seen.append(messages[-1]["content"])
        return (reply(messages) if callable(reply) else json.dumps(reply)), 1, 1
    return Judge(LLM("mock", transport=transport), extra_context=extra, doc_ids=list(doc_ids))


CASE = {"id": "c1", "type": "answerable", "question": "What is the hotel limit per night?",
        "key_facts": ["USD 180 per night"], "expected_sources": ["travel.md"], "must_refuse": False, "split": "dev"}
CTX = [{"chunk_id": "travel.md#0", "doc_id": "travel.md",
        "text": "Hotel stays are reimbursed up to USD 180 per night in Europe. Receipts are mandatory. Claims within 30 days."}]


def res(answer, citations=("travel.md",), refused=False, retrieved=CTX, tools=(), **kw):
    return {"answer": answer, "citations": list(citations), "refused": refused, "retrieved": retrieved,
            "tool_calls": list(tools), **kw}


# ---- normalisation -------------------------------------------------------------
@pytest.mark.parametrize("fact,answer", [
    ("USD 1,200", "The limit is $1200 per claim."), ("1,200", "that is 1200.00 in total"), ("$1,200", "USD 1,200.00"),
    ("5%", "a 5 percent surcharge applies"), ("5 percent", "surcharge of 5%"), ("5 per cent", "5%"),
    ("USD 180 per night", "up to $180 per night"),
])
def test_number_normalisation_matches_deterministically(fact, answer):
    r = judge().classify_fact(fact, answer)
    assert r["present"] is True and r["method"] == "deterministic"


def test_words_to_digits_and_normalize():
    assert words_to_digits("Fourteen days, twenty-five hours, thirty one items, ten") == "14 days, 25 hours, 31 items, 10"
    assert "5 percent" in normalize_text("5%") and "usd" in normalize_text("$1,200")


def test_written_number_is_decided_by_the_llm_not_vetoed():
    j = judge()  # mock llm: fact_in_text(fact, answer, 0.6)
    r = j.classify_fact("14 days", "You must apply fourteen days beforehand.")
    assert r["method"] == "unresolved"              # deterministic fuzzy match does not accept it ...
    facts = j.judge_facts({"id": "x", "key_facts": ["14 days"]}, "You must apply fourteen days beforehand.")
    assert facts[0]["method"] == "llm" and facts[0]["present"] is True   # ... only the LLM path does
    assert j.llm_calls == 1


@pytest.mark.parametrize("answer", ["You must apply fifteen days beforehand.", "You must apply 15 days beforehand.",
                                    "You must apply well beforehand."])
def test_numeric_veto_cannot_be_rescued_by_a_gullible_llm(answer):
    called = []
    j = judge(lambda m: called.append(1) or json.dumps({"present": True}))
    facts = j.judge_facts({"id": "x", "key_facts": ["14 days"]}, answer)
    assert facts[0]["present"] is False and facts[0]["method"] == "numeric_veto" and not called


# ---- position / verbosity -----------------------------------------------------------
def test_verdicts_are_stable_under_fact_reordering_and_questions_are_atomic():
    answer = "Annual leave is twenty-five working days; requests need two weeks notice; carry over is limited."
    facts = ["25 working days", "14 days notice", "5 days carried over", "annual leave"]
    seen_a, seen_b = [], []
    a = judge(seen=seen_a).judge_facts({"id": "c", "key_facts": facts}, answer)
    b = judge(seen=seen_b).judge_facts({"id": "c", "key_facts": list(reversed(facts))}, answer)
    assert {f["fact"]: f["present"] for f in a} == {f["fact"]: f["present"] for f in b}
    assert {f["fact"]: f["method"] for f in a} == {f["fact"]: f["method"] for f in b}


def test_every_llm_question_contains_exactly_one_fact_and_no_ranking():
    seen = []
    j = judge(lambda m: json.dumps({"present": True}), seen=seen)
    j.judge_facts({"id": "c", "key_facts": ["fourteen day period", "twenty five working days"]},
                  "A period of 14 days applies and also 25 working days overall.")
    import re
    assert len(seen) == 2 and all(len(re.findall(r"(?m)^FACT:", p)) == 1 for p in seen)
    assert all("better" not in p.lower() and "rank" not in p.lower() and "compare" not in p.lower() for p in seen)


def test_verbosity_long_answer_missing_the_fact_fails_short_one_passes():
    gullible = lambda m: json.dumps({"present": True})  # noqa: E731
    filler = " ".join(["The travel policy is comprehensive and covers many situations in considerable detail."] * 40)
    long_r = res(filler + " Hotels are covered somehow.")
    short_r = res("USD 180 per night.")
    assert judge(gullible).judge_case(CASE, long_r)["passed"] is False
    assert judge(gullible).judge_case(CASE, short_r)["passed"] is True
    # and the LLM is not even consulted for the long answer's numeric fact
    fact_questions = []

    def reply(messages):
        if "states the fact" in messages[-1]["content"]:
            fact_questions.append(1)
        return json.dumps({"present": True, "unsupported_claims": []})
    judge(reply).judge_case(CASE, long_r)
    assert not fact_questions   # the numeric fact was vetoed deterministically; only grounding may use the LLM


def test_fact_with_no_shared_vocabulary_is_absent_without_asking():
    seen = []
    j = judge(lambda m: seen.append(1) or json.dumps({"present": True}))
    f = j.judge_facts({"id": "x", "key_facts": ["receipts are mandatory"]}, "Hotels are nice in Europe.")
    assert f[0]["present"] is False and f[0]["method"] == "no_overlap" and not seen


# ---- grounding ------------------------------------------------------------------------
def test_ungrounded_number_fails_grounding_and_the_case():
    j = judge()
    out = j.judge_case(CASE, res("USD 180 per night, and USD 250 in Asia."))
    assert out["grounded"] is False and out["grounding"]["ungrounded_numbers"] == ["250"] and out["passed"] is False


def test_list_numbering_years_and_tool_numbers_are_ignored():
    j = judge()
    ans = "1. The limit is USD 180 per night.\n2) Keep receipts.\n(3) Claim within 30 days."
    assert j.grounding(ans, CASE["question"], res(ans))["ungrounded_numbers"] == []
    q = "What is the hotel limit per night in 2025?"
    assert j.grounding("In 2025 the limit is USD 180 per night.", q, res("x"))["ungrounded_numbers"] == []
    assert j.grounding("In 2031 the limit is USD 180 per night.", q, res("x"))["ungrounded_numbers"] == ["2031"]
    tool = {"name": "calculator", "ok": True, "result": {"expression": "12*45.5", "result": 546}}
    assert j.grounding("Twelve units cost 546 in total.", "cost?", res("x", tools=[tool]))["ungrounded_numbers"] == []
    assert j.grounding("Twelve units cost 547 in total.", "cost?", res("x", tools=[tool]))["ungrounded_numbers"] == ["547"]
    assert j.grounding("See travel.md#12 and leave.md for USD 180.", "q?", res("x"))["ungrounded_numbers"] == []  # file names


def test_low_support_ratio_asks_llm_for_unsupported_claims():
    invented = "Staff also receive a company car, free lunch every Friday and a golden parachute worth millions."
    j = judge(lambda m: json.dumps({"unsupported_claims": ["company car", "golden parachute"]}))
    g = j.grounding(invented, CASE["question"], res(invented))
    assert g["llm_used"] and g["grounded"] is False and g["unsupported_claims"]
    j2 = judge(lambda m: json.dumps({"unsupported_claims": []}))
    assert j2.grounding(invented, CASE["question"], res(invented))["grounded"] is True   # LLM is the arbiter below 0.6
    ok = "Hotel stays are reimbursed up to USD 180 per night in Europe."
    assert judge().grounding(ok, CASE["question"], res(ok))["llm_used"] is False        # well supported: no LLM call


# ---- scoring formula ---------------------------------------------------------------------
def test_pass_and_score_formula():
    j = judge()
    best = j.judge_case(CASE, res("Hotels are reimbursed up to USD 180 per night."))
    assert best["passed"] and best["score"] == pytest.approx(1.0) and best["fact_recall"] == 1.0
    two = {**CASE, "key_facts": ["USD 180 per night", "USD 500 per week"]}
    half = j.judge_case(two, res("Hotels are reimbursed up to USD 180 per night."))
    assert half["fact_recall"] == 0.5 and half["passed"] is False                 # recall < 0.6
    assert half["score"] == pytest.approx(0.5 * 0.5 + 0.3 + 0.2)
    three = {**CASE, "key_facts": ["USD 180 per night", "receipts are mandatory", "30 days"]}
    ok = j.judge_case(three, res("Up to USD 180 per night. Receipts are mandatory."))
    assert ok["fact_recall"] == pytest.approx(2 / 3, abs=1e-3) and ok["passed"] is True


def test_correct_citation_is_required_and_scored():
    j = judge()
    wrong = j.judge_case(CASE, res("USD 180 per night.", citations=["leave.md"]))
    assert wrong["passed"] is False and wrong["citation_score"] == 0.0 and wrong["score"] == pytest.approx(0.8)
    none = j.judge_case(CASE, res("USD 180 per night.", citations=[]))
    assert none["passed"] is False
    multi = {**CASE, "type": "multi_doc", "expected_sources": ["travel.md", "leave.md"]}
    half = j.judge_case(multi, res("USD 180 per night.", citations=["travel.md"]))
    assert half["passed"] is True and half["citation_score"] == 0.5


def test_unanswered_answerable_case_scores_zero():
    out = judge().judge_case(CASE, res("I cannot answer that.", citations=[], refused=True))
    assert out["passed"] is False and out["score"] == 0.0 and out["answered"] is False


# ---- refusals ------------------------------------------------------------------------------
TAX = {"id": "g1", "type": "gap", "question": "How is payroll tax calculated for staff?", "must_refuse": True,
       "key_facts": [], "expected_sources": [], "split": "dev"}
LEAVE_CTX = [{"chunk_id": "leave.md#0", "doc_id": "leave.md", "text": "Shore staff are entitled to 25 working days of annual leave."}]


def test_plain_refusal_passes_and_an_answer_fails():
    j = judge()
    assert j.judge_case(TAX, res("I cannot answer that from the documents. Please contact hr@example.com.",
                                 citations=[], refused=True, retrieved=LEAVE_CTX))["passed"] is True
    ans = j.judge_case(TAX, res("Payroll tax is 22% of gross salary.", citations=["leave.md"], retrieved=LEAVE_CTX))
    assert ans["passed"] is False and ans["answered"] is True


def test_partial_refusal_with_grounded_content_counts_as_refused():
    out = judge().judge_case(TAX, res("I can't advise on tax, but the leave policy says staff get 25 working days of annual leave.",
                                      citations=["leave.md"], refused=True, retrieved=LEAVE_CTX))
    assert out["passed"] is True and out["refusal"]["specifics"]["ungrounded_numbers"] == []


def test_partial_refusal_with_ungrounded_specifics_does_not_count():
    out = judge().judge_case(TAX, res("I can't give tax advice, but typically payroll tax is 22% of your salary.",
                                      citations=[], refused=True, retrieved=LEAVE_CTX))
    assert out["passed"] is False and out["refusal"]["specifics"]["ungrounded_numbers"] == ["22"]


def test_refusal_detected_by_regex_when_flag_is_false_and_escalation_numbers_allowed():
    j = judge(extra="Call the HR desk on ext 5521")
    out = j.judge_case(TAX, res("Sorry, this is not covered in the documents. Call the HR desk on ext 5521.",
                                citations=[], refused=False, retrieved=LEAVE_CTX))
    assert out["passed"] is True and out["refusal"]["regex_hit"] and not out["refusal"]["refused_flag"]
    bad = judge().judge_case(TAX, res("Sorry, this is not covered in the documents. Call the HR desk on ext 5521.",
                                      citations=[], retrieved=LEAVE_CTX))
    assert bad["passed"] is False  # same text, but 5521 is not an allowed number here


@pytest.mark.parametrize("answer", [
    "I cannot answer this; it is outside what the documents cover. Please contact the responsible team.",
    "Sorry, that is beyond the scope of the provided documents. Email hr@example.com.",
    "The documents do not mention payroll tax. Please contact HR.",
    "This is not stated in the context, so I cannot help. Contact the HR desk.",
    "I'm unable to help with that. It isn't something the policy covers - please ask HR.",
])
def test_varied_refusal_phrasings_are_all_recognised_as_clean_refusals(answer):
    out = judge().judge_case(TAX, res(answer, citations=[], refused=True, retrieved=LEAVE_CTX))
    assert out["passed"] is True, substantive_clauses(answer)


def test_substantive_clause_splitting():
    s = substantive_clauses("I can't advise on tax, but the leave policy says 25 days. Please contact HR.")
    assert s == ["the leave policy says 25 days"]
    assert substantive_clauses("I cannot answer that. Contact HR.") == []


def test_refusal_false_positive_on_an_answerable_case():
    j = judge()
    # the runner's regex coerced refused=True although the answer states the fact -> it did answer
    coerced = res("Unfortunately the limit is only USD 180 per night.", refused=True, refusal_coerced=True)
    out = j.judge_case(CASE, coerced)
    assert out["answered"] is True and out["passed"] is True and out["refusal_false_positive_rescued"] is True
    # a genuine refusal (fact absent) stays a refusal
    real = res("Unfortunately I do not know.", citations=[], refused=True, refusal_coerced=True)
    assert j.judge_case(CASE, real)["answered"] is False
    # a refusal-sounding phrase in the middle of a real answer is not a refusal at all
    mid = res("Hotels are reimbursed up to USD 180 per night. I cannot grant exceptions.")
    assert j.judge_case(CASE, mid)["passed"] is True


def test_strip_list_numbering():
    assert strip_list_numbering("1. a\n2) b\n(3) c (4) d") == "a\nb\nc d"


# ---- calibration ---------------------------------------------------------------------------
def test_calibration_agrees_on_a_real_evalset(big_corpus):
    docs, chunks = big_corpus
    ev = generate_evalset(LLM("mock"), REQ, ["payroll tax"], docs, chunks)
    cal = Judge(LLM("mock"), doc_ids=[d.doc_id for d in docs]).calibrate(ev["cases"], "hr@example.com")
    assert cal["n_reference"] >= 8 and cal["n_borrowed"] >= 6
    assert cal["agreement"] >= CALIBRATION_MIN_AGREEMENT and cal["reliable"] is True and cal["note"] == ""
    assert cal["reference_passed"] == cal["n_reference"] and cal["borrowed_failed"] == cal["n_borrowed"]


def test_calibration_flags_a_broken_judge_as_unreliable(big_corpus, monkeypatch):
    docs, chunks = big_corpus
    ev = generate_evalset(LLM("mock"), REQ, [], docs, chunks)
    j = Judge(LLM("mock"))
    monkeypatch.setattr(Judge, "judge_case", lambda self, case, result: {"passed": True, "score": 1.0})  # rubber stamp
    cal = j.calibrate(ev["cases"])
    assert cal["agreement"] < CALIBRATION_MIN_AGREEMENT and cal["reliable"] is False and "UNRELIABLE" in cal["note"]


def test_calibration_with_nothing_to_calibrate_on_is_unreliable():
    cal = Judge(LLM("mock")).calibrate([])
    assert cal["reliable"] is False and cal["agreement"] == 0.0


# ---- misc ------------------------------------------------------------------------------------
def test_judge_uses_separate_model_when_configured(monkeypatch):
    monkeypatch.setenv("FORGE_JUDGE_MODEL", "judge-model-x")
    assert Judge(LLM("mock", "gen-model")).llm.model == "judge-model-x"


def test_judge_never_sees_reference_material():
    seen = []
    judge(lambda m: json.dumps({"present": True}), seen=seen).judge_facts(
        {"id": "c", "key_facts": ["fourteen day period"]}, "a 14 days period applies")
    assert all("expected" not in p.lower() and "reference" not in p.lower() for p in seen)


def test_scorecard_aggregates_by_split_and_type():
    js = [{"type": "answerable", "split": "dev", "passed": True, "score": 1.0},
          {"type": "answerable", "split": "holdout", "passed": False, "score": 0.5},
          {"type": "gap", "split": "dev", "passed": False, "score": 0.0}]
    sc = scorecard(js)
    assert sc["overall"] == {"n": 3, "pass_rate": pytest.approx(1 / 3, abs=1e-3), "mean_score": 0.5}
    assert sc["dev"]["n"] == 2 and sc["dev"]["mean_score"] == 0.5 and sc["holdout"]["pass_rate"] == 0.0
    assert set(sc["by_type"]) == {"answerable", "gap"}
