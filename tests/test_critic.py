import json

import pytest

from forgeai.critic import (CATEGORIES, MAX_PATCHES, Critic, apply_changes, build_expansions, check_expansions,
                            check_patch, classify_failure, diagnose_retrieval, plan_retrieval_change)
from forgeai.llm import LLM
from forgeai.runner import Agent

FACTS = ["25 working days", "14 days in advance"]
CASE = {"id": "ans-01", "type": "answerable", "question": "How much annual leave do staff get per year?",
        "key_facts": FACTS, "expected_sources": ["leave.md"], "must_refuse": False, "split": "dev",
        "source_passages": ["Staff are entitled to 25 working days of annual leave. Request it 14 days in advance."]}
GOOD_CTX = [{"chunk_id": "leave.md#0", "doc_id": "leave.md", "text": "Staff are entitled to 25 working days. Request 14 days in advance."}]
BAD_CTX = [{"chunk_id": "travel.md#0", "doc_id": "travel.md", "text": "Hotel stays are reimbursed up to USD 180 per night."}]


def res(answer="x", retrieved=GOOD_CTX, **kw):
    return {"answer": answer, "citations": [], "refused": False, "retrieved": retrieved, "tool_calls": [], **kw}


def jd(**kw):
    return {"case_id": "ans-01", "passed": False, "answered": True, "grounded": True, "facts": [], "correct_citations": ["leave.md"],
            "fact_recall": 0.0, **kw}


# ---- classification: precedence + evidence ------------------------------------------------
def test_retrieval_miss_beats_everything_when_facts_never_reached_the_context():
    c = classify_failure(CASE, jd(answered=False, grounded=False), res("I cannot answer", BAD_CTX, refused=True))
    assert c["category"] == "retrieval_miss" and c["check"] == "facts_not_in_context"
    ev = c["evidence"]
    assert ev["facts_missing"] == FACTS and ev["facts_reached"] == [] and ev["reached_ratio"] == 0.0
    assert ev["retrieved_chunks"] == ["travel.md#0"] and "0/2" in c["why"]


def test_wrong_refusal_when_facts_were_retrieved_but_the_agent_refused():
    c = classify_failure(CASE, jd(answered=False), res("I cannot answer", refused=True))
    assert c["category"] == "wrong_refusal" and c["evidence"]["reached_ratio"] == 1.0 and c["evidence"]["refused_flag"] is True


def test_hallucination_when_grounding_failed():
    j = jd(grounded=False, grounding={"ungrounded_numbers": ["22"], "unsupported_claims": ["a bonus"], "support_ratio": 0.3})
    c = classify_failure(CASE, j, res("You get 22 days plus a bonus"))
    assert c["category"] == "hallucination" and c["evidence"]["ungrounded_numbers"] == ["22"] and "22" in c["why"]


def test_prompt_defect_collects_every_reason():
    j = jd(facts=[{"fact": FACTS[0], "present": True}, {"fact": FACTS[1], "present": False}], correct_citations=[])
    c = classify_failure(CASE, j, res("25 working days", contract_valid=False, contract_issues=["invalid citation: 'x'"]))
    assert c["category"] == "prompt_defect" and c["check"] == "answer_quality"
    assert c["evidence"]["facts_absent_from_answer"] == [FACTS[1]] and "contract_issues" in c["evidence"]
    assert "no correct citation" in c["why"] and "missed 1 fact" in c["why"]


def test_precedence_order_is_retrieval_then_refusal_then_hallucination_then_defect():
    both = jd(answered=False, grounded=False)
    assert classify_failure(CASE, both, res(retrieved=GOOD_CTX, refused=True))["category"] == "wrong_refusal"
    assert classify_failure(CASE, both, res(retrieved=BAD_CTX))["category"] == "retrieval_miss"
    assert classify_failure(CASE, jd(grounded=False), res())["category"] == "hallucination"
    assert classify_failure(CASE, jd(), res())["category"] == "prompt_defect"


def test_answered_must_refuse_case_is_a_scope_leak_prompt_defect():
    gap = {"id": "gap-01", "type": "gap", "question": "How is payroll tax calculated?", "must_refuse": True, "key_facts": [], "split": "dev"}
    c = classify_failure(gap, {"case_id": "gap-01", "passed": False, "refusal": {"refused_ok": False}}, res("It is 22%."))
    assert c["category"] == "prompt_defect" and c["check"] == "scope_leak" and "scope leak" in c["why"]


def test_partial_reach_threshold_and_tool_outputs_count_as_reached():
    two_of_three = {**CASE, "key_facts": ["25 working days", "14 days in advance", "USD 500 bonus"]}
    assert classify_failure(two_of_three, jd(), res())["category"] != "retrieval_miss"                     # 2/3 >= 0.6
    assert classify_failure(CASE, jd(), res(retrieved=[{"chunk_id": "a", "text": "25 working days"}]))["category"] == "retrieval_miss"  # 1/2
    csv_case = {**CASE, "key_facts": ["45.5"]}
    tool = {"name": "csv_lookup", "ok": True, "result": {"rows": [{"file": "c.csv", "row": {"unit_price_usd": "45.5"}}]}}
    assert classify_failure(csv_case, jd(), res(retrieved=[], tool_calls=[tool]))["category"] != "retrieval_miss"
    assert set(CATEGORIES) == {"retrieval_miss", "wrong_refusal", "hallucination", "prompt_defect"}


# ---- anti-overfitting guard on prompt patches ----------------------------------------------------
CASES = [CASE, {"id": "ans-02", "type": "answerable", "question": "What is the maximum nightly hotel reimbursement allowed for staff in Europe?",
                "key_facts": ["USD 180 per night"], "source_passages": ["Hotel stays are reimbursed up to USD 180 per night."],
                "expected_sources": ["travel.md"], "must_refuse": False}]
GOOD_RULE = "When several conditions apply, state every condition together with the figure it belongs to."


@pytest.mark.parametrize("rule,needle", [
    ("Always say that staff get 25 working days of leave.", "key fact"),
    ("Mention the 180 limit when relevant to hotels.", "number 180"),
    ("Tell users that 14 days is the usual notice period.", "number 14"),
    ("Remember what is the maximum nightly hotel reimbursement allowed for staff.", "6+ consecutive words"),
])
def test_patch_guard_rejects_leaks(rule, needle):
    ok, why = check_patch(rule, CASES, [], set())
    assert not ok and why.startswith("rejected: leaks eval content") and needle in why


def test_patch_guard_five_word_overlap_is_fine_six_is_not():
    five = "Be careful with the maximum nightly hotel reimbursement and always cite sources."     # 5 consecutive: 'the maximum nightly hotel reimbursement'
    assert check_patch(five, CASES, [], set())[0] is True
    six = "Be careful with the maximum nightly hotel reimbursement allowed and always cite sources."
    assert check_patch(six, CASES, [], set())[0] is False


def test_patch_guard_accepts_a_general_rule_and_checks_form_dupes_and_reverts():
    assert check_patch(GOOD_RULE, CASES, [], set()) == (True, "")
    assert "duplicate" in check_patch(GOOD_RULE, CASES, [GOOD_RULE.lower().rstrip(".")], set())[1]
    near = "When several conditions apply, always state every condition together with the figure it belongs to."
    assert "duplicate" in check_patch(near, CASES, [GOOD_RULE], set())[1]
    from forgeai.critic import norm_rule
    assert "already tried and reverted" in check_patch(GOOD_RULE, CASES, [], {norm_rule(GOOD_RULE)})[1]
    assert "one-sentence" in check_patch("Be good.", CASES, [], set())[1]


def critic_with(replies):
    it = iter(replies)
    seen = []

    def transport(messages, json_mode, temp, max_tokens):
        seen.append(messages[-1]["content"])
        return json.dumps({"rule": next(it)}), 1, 1
    return Critic(LLM("mock", transport=transport), CASES), seen


FAILS = [{"case_id": "ans-01", "question": CASE["question"], "why": "missed facts", "score": 0.1, "category": "prompt_defect"}]
RESULTS = {"ans-01": res("some answer")}


def test_leaking_rule_is_rejected_logged_and_the_critic_asked_once_more():
    critic, seen = critic_with(["Always state that staff get 25 working days.", GOOD_RULE])
    rule, rejected = critic.propose_rule("prompt_defect", FAILS, RESULTS, [], set())
    assert rule == GOOD_RULE
    assert len(rejected) == 1 and rejected[0]["reason"].startswith("rejected: leaks eval content") and rejected[0]["attempt"] == 1
    assert "REJECTED earlier" in seen[1] and "25 working days" in seen[1]          # the second ask carries the rejection
    assert "REJECTED earlier" not in seen[0]


def test_two_leaking_rules_means_no_change_for_that_category():
    critic, _ = critic_with(["Say 25 working days.", "Say USD 180 per night."])
    rule, rejected = critic.propose_rule("prompt_defect", FAILS, RESULTS, [], set())
    assert rule is None and len(rejected) == 2


def test_patch_cap_dedupe_and_hallucination_temperature(kb_dir, tmp_path):
    from conftest import GROUND, REQ
    from forgeai.docs import load_documents
    from forgeai.generator import generate_agent
    d = generate_agent(LLM("mock"), REQ, GROUND, load_documents(kb_dir), tmp_path / "r")
    agent = Agent(d, tmp_path / "r", LLM("mock"))
    hall = [{**FAILS[0], "category": "hallucination", "why": "invented numbers"}]
    critic, _ = critic_with([GOOD_RULE])
    changes, log = critic.propose(d, agent, hall, RESULTS, set(), set())
    ch = changes[0]
    assert ch["category"] == "hallucination" and ch["set"] == {"generation.temperature": 0.0}
    assert ch["before"] == {"generation.temperature": 0.1} and "temperature 0.1 -> 0.0" in ch["summary"]
    new = apply_changes(d, changes)
    assert new["generation"]["temperature"] == 0.0 and new["prompt_patches"] == [GOOD_RULE] and d["prompt_patches"] == []  # input untouched
    capped = {**d, "prompt_patches": [f"Rule number {i} says something different about topic {chr(97 + i)}." for i in range(MAX_PATCHES)]}
    critic2, seen = critic_with([GOOD_RULE])
    changes, log = critic2.propose(capped, agent, FAILS, RESULTS, set(), set())
    assert changes == [] and not seen and "patch cap (6) reached" in log[0]["reason"]


def test_at_most_one_change_per_category(kb_dir, tmp_path):
    from conftest import GROUND, REQ
    from forgeai.docs import load_documents
    from forgeai.generator import generate_agent
    d = generate_agent(LLM("mock"), REQ, GROUND, load_documents(kb_dir), tmp_path / "r")
    agent = Agent(d, tmp_path / "r", LLM("mock"))
    fails = [{**FAILS[0], "case_id": f"x{i}", "category": "wrong_refusal", "why": "refused"} for i in range(5)] + \
            [{**FAILS[0], "case_id": "y1", "category": "prompt_defect", "why": "scope leak"}]
    results = {f["case_id"]: res() for f in fails}
    critic, _ = critic_with([GOOD_RULE, "Decline requests outside the documented scope and name the escalation contact."])
    changes, _ = critic.propose(d, agent, fails, results, set(), set())
    assert sorted(c["category"] for c in changes) == ["prompt_defect", "wrong_refusal"]
    assert next(c for c in changes if c["category"] == "wrong_refusal")["targeted_case_ids"] == [f"x{i}" for i in range(5)]


# ---- query expansions guard ---------------------------------------------------------------------------
def test_expansions_only_map_question_terms_to_corpus_terms():
    cases = [{"question": "How many days of holiday allowance do I get?", "key_facts": ["25 working days"]}]
    assert check_expansions({"holiday": ["annual", "leave"]}, cases)[0] is True
    assert "not a term from any eval question" in check_expansions({"vacation": ["leave"]}, cases)[1]
    assert "contains a number" in check_expansions({"holiday": ["25"]}, cases)[1]
    assert "part of a key fact" in check_expansions({"holiday": ["working days"]}, cases)[1]
    assert "part of a key fact" in check_expansions({"holiday": ["working"]}, cases)[1]


# ---- retrieval diagnosis -> ONE targeted change -------------------------------------------------------
def mk_agent(tmp_path, docs: dict[str, str], **r):
    k = tmp_path / "knowledge"
    k.mkdir(exist_ok=True)
    for n, t in docs.items():
        (k / n).write_text(t)
    retrieval = {"chunk_size": 40, "overlap": 0, "top_k": 3, "min_score": 0.0, "diversify": False, "query_expansions": {}, **r}
    return Agent({"system_prompt": "x", "knowledge_dir": "knowledge", "retrieval": retrieval, "tools": []}, tmp_path, LLM("mock"))


def failing(agent, question, facts):
    case = {"id": "c1", "type": "answerable", "question": question, "key_facts": facts, "must_refuse": False,
            "expected_sources": [], "source_passages": []}
    return case, {"answer": "x", "retrieved": agent.retrieve(question), "tool_calls": []}


def ranked_corpus(n=6):
    paras = [f"## Section {i}\n\nThe travel allowance claim policy covers travel allowance claim rules " * 1 +
             f"{'travel allowance claim ' * (n - i)}and the code word zeta{i}." for i in range(n)]
    paras[-1] = "## Target\n\nThe travel allowance claim figure is USD 180 per night, zebra."
    return {"policy.md": "# Policy\n\n" + "\n\n".join(paras)}


def test_diagnosis_rank_just_below_topk_raises_topk_by_two(tmp_path):
    agent = mk_agent(tmp_path, ranked_corpus(), top_k=1, chunk_size=60)
    q = "travel allowance claim"
    target = next(c for c in agent.chunks if "USD 180" in c.text)
    rank, _ = agent.index.rank_and_score(q, target.chunk_id)
    assert rank and rank > 1
    agent.d["retrieval"]["top_k"] = rank - 1                       # the target ranks exactly one below the cut
    case, r = failing(agent, q, ["USD 180 per night"])
    assert "USD 180" not in " ".join(h["text"] for h in r["retrieved"])
    d = diagnose_retrieval(agent, case, r)
    assert d["diagnosis"] == "rank_just_below_topk" and d["rank"] == rank
    ch = plan_retrieval_change(agent, [d], {"c1": case}, set())
    k = rank - 1
    assert ch["category"] == "retrieval_miss" and ch["set"] == {"retrieval.top_k": k + 2} and ch["summary"] == f"top_k {k} -> {k + 2}"
    assert ch["targeted_case_ids"] == ["c1"] and ch["signature"].startswith("retrieval:")
    new = Agent(apply_changes(agent.d, [ch]), tmp_path, LLM("mock"))
    assert any("USD 180" in h["text"] for h in new.retrieve(q))    # the fix really brings the target into the context


def test_topk_is_capped_at_ten_and_reverted_changes_are_skipped(tmp_path):
    agent = mk_agent(tmp_path, ranked_corpus(), top_k=1)
    case, r = failing(agent, "travel allowance claim", ["USD 180 per night"])
    d = {"case_id": "c1", "diagnosis": "rank_just_below_topk", "rank": 2, "score": 1.0, "chunk": agent.chunks[0], "fact": "x"}
    agent.d["retrieval"]["top_k"] = 10
    assert plan_retrieval_change(agent, [d], {"c1": case}, set()) is None
    agent.d["retrieval"]["top_k"] = 4
    ch = plan_retrieval_change(agent, [d], {"c1": case}, set())
    assert ch["set"] == {"retrieval.top_k": 6}
    assert plan_retrieval_change(agent, [d], {"c1": case}, {ch["signature"]}) is None   # same change was reverted before


def test_diagnosis_vocab_mismatch_adds_question_to_corpus_expansion(tmp_path):
    docs = {"leave.md": "# Leave Policy\n\n## Annual Leave\n\nShore staff are entitled to 25 working days of paid time away per year.",
            "travel.md": "# Travel\n\n## Hotels\n\nHotel stays are reimbursed up to USD 180 per night in Europe."}
    agent = mk_agent(tmp_path, docs, top_k=2)
    q = "What is the holiday allowance?"                    # shares no word with the leave chunk
    case, r = failing(agent, q, ["25 working days"])
    assert r["retrieved"] == []
    d = diagnose_retrieval(agent, case, r)
    assert d["diagnosis"] == "vocab_mismatch" and d["rank"] is None
    exp = build_expansions(agent, [d], {"c1": case})
    assert exp and all(k in {"holiday", "allowance"} for k in exp)                      # keys are QUESTION words
    vals = {v for vs in exp.values() for v in vs}
    assert vals and not any(ch.isdigit() for v in vals for ch in v)                      # no numbers
    assert vals.isdisjoint({"working", "days", "25"})                                    # no fact fragments
    assert check_expansions(exp, [case])[0] is True
    ch = plan_retrieval_change(agent, [d], {"c1": case}, set())
    assert ch["type"] == "query_expansions" and "query_expansions +=" in ch["summary"]
    new = Agent(apply_changes(agent.d, [ch]), tmp_path, LLM("mock"))
    assert "25 working days" in " ".join(h["text"] for h in new.retrieve(q))


def test_diagnosis_split_across_chunks_raises_chunk_size_and_overlap(tmp_path):
    # the fact straddles the 20-word chunk boundary: 3 of its 6 stems on each side, so no single chunk holds it
    words = [f"filler{i}" for i in range(17)] + ["fourteen", "working", "days"] + ["notice", "period", "required"] + [f"tail{i}" for i in range(14)]
    agent = mk_agent(tmp_path, {"a.md": "# A\n\n" + " ".join(words)}, chunk_size=20, overlap=0)
    case, r = failing(agent, "what is the required period", ["fourteen working days notice period required"])
    d = diagnose_retrieval(agent, case, r)
    assert d and d["diagnosis"] == "split_across_chunks"
    ch = plan_retrieval_change(agent, [d], {"c1": case}, set())
    assert ch["type"] == "chunk_size" and ch["set"]["retrieval.chunk_size"] == 30 and ch["set"]["retrieval.overlap"] == 7   # overlap capped at 25% of chunk
    assert "chunk_size 20 -> 30" in ch["summary"] and "overlap 0 -> 7" in ch["summary"]


def test_diagnosis_min_score_floor(tmp_path):
    agent = mk_agent(tmp_path, ranked_corpus(), top_k=8, min_score=50.0)
    case, r = failing(agent, "travel allowance claim", ["USD 180 per night"])
    assert r["retrieved"] == []
    d = diagnose_retrieval(agent, case, r)
    assert d["diagnosis"] == "min_score_floor"
    ch = plan_retrieval_change(agent, [d], {"c1": case}, set())
    assert ch["set"] == {"retrieval.min_score": 0.0} and "min_score 50.0 -> 0.0" in ch["summary"]


def test_one_retrieval_change_even_with_mixed_diagnoses(tmp_path):
    agent = mk_agent(tmp_path, ranked_corpus(), top_k=2)
    mk = lambda i, diag: {"case_id": f"c{i}", "diagnosis": diag, "rank": 3, "score": 1.0, "chunk": agent.chunks[0], "fact": "f"}  # noqa: E731
    cases = {f"c{i}": {"id": f"c{i}", "question": "travel allowance claim", "key_facts": ["f"]} for i in range(4)}
    ch = plan_retrieval_change(agent, [mk(0, "rank_just_below_topk"), mk(1, "rank_just_below_topk"), mk(2, "min_score_floor")], cases, set())
    assert ch["diagnosis"] == "rank_just_below_topk" and ch["targeted_case_ids"] == ["c0", "c1"]   # the most common wins


# ---- single-fix mode (the iteration right after a revert) -----------------------------------------------
def _agent_and_def(kb_dir, tmp_path):
    from conftest import GROUND, REQ
    from forgeai.docs import load_documents
    from forgeai.generator import generate_agent
    d = generate_agent(LLM("mock"), REQ, GROUND, load_documents(kb_dir), tmp_path / "r")
    return d, Agent(d, tmp_path / "r", LLM("mock"))


def test_single_mode_applies_only_the_next_best_untried_fix(kb_dir, tmp_path):
    d, agent = _agent_and_def(kb_dir, tmp_path)
    fails = ([{**FAILS[0], "case_id": f"w{i}", "category": "wrong_refusal", "why": "refused"} for i in range(2)]
             + [{**FAILS[0], "case_id": f"p{i}", "category": "prompt_defect", "why": "missed facts"} for i in range(3)])
    results = {f["case_id"]: res() for f in fails}
    rule_a, rule_b = GOOD_RULE, "Decline requests outside the documented scope and name the escalation contact."
    critic, _ = critic_with([rule_a, rule_b])
    both, _ = critic.propose(d, agent, fails, results, set(), set(), single=False)
    assert sorted(c["category"] for c in both) == ["prompt_defect", "wrong_refusal"]
    critic, _ = critic_with([rule_a, rule_b])
    one, _ = critic.propose(d, agent, fails, results, set(), set(), single=True)
    assert len(one) == 1 and one[0]["category"] == "prompt_defect"            # the category with the most failures goes first


def test_single_mode_falls_through_to_the_next_category_when_the_best_has_nothing_untried(kb_dir, tmp_path):
    from forgeai.critic import norm_rule
    d, agent = _agent_and_def(kb_dir, tmp_path)
    fails = ([{**FAILS[0], "case_id": f"w{i}", "category": "wrong_refusal", "why": "refused"} for i in range(2)]
             + [{**FAILS[0], "case_id": f"p{i}", "category": "prompt_defect", "why": "missed facts"} for i in range(3)])
    results = {f["case_id"]: res() for f in fails}
    other = "Refuse only when none of the retrieved passages addresses the question at all."
    # prompt_defect keeps proposing the rule that was already reverted (twice) -> nothing untried; wrong_refusal gets its turn
    critic, _ = critic_with([GOOD_RULE, GOOD_RULE, other])
    one, log = critic.propose(d, agent, fails, results, set(), {norm_rule(GOOD_RULE)}, single=True)
    assert len(one) == 1 and one[0]["category"] == "wrong_refusal" and one[0]["rule"] == other
    assert any(l["category"] == "prompt_defect" and "no acceptable rule" in l["reason"] for l in log)


def test_single_mode_retrieval_fix_already_reverted_is_skipped(tmp_path):
    agent = mk_agent(tmp_path, ranked_corpus(), top_k=1)
    case, r = failing(agent, "travel allowance claim", ["USD 180 per night"])
    fail = {"case_id": "c1", "category": "retrieval_miss", "question": case["question"], "why": "x", "score": 0}
    target = next(c for c in agent.chunks if "USD 180" in c.text)
    rank, _ = agent.index.rank_and_score(case["question"], target.chunk_id)
    agent.d["retrieval"]["top_k"] = rank - 1
    case, r = failing(agent, "travel allowance claim", ["USD 180 per night"])
    critic = Critic(LLM("mock"), [case])
    first, _ = critic.propose(agent.d, agent, [fail], {"c1": r}, set(), set(), single=True)
    assert first[0]["type"] == "top_k"
    second, log = critic.propose(agent.d, agent, [fail], {"c1": r}, {first[0]["signature"]}, set(), single=True)
    assert second == [] and "no applicable untried retrieval change" in log[0]["reason"]
