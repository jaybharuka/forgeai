"""Critic loop mechanics, with a scripted world: dev/holdout scores are a function of the agent definition,
and the proposer returns scripted changes.  (Real classification/diagnosis is tested in test_critic.py;
a real mock-backend loop is in test_factory.py.)"""
import json

import pytest

from forgeai import critic
from forgeai.critic import Critic, optimise, pick_best
from forgeai.judge import Judge, scorecard
from forgeai.llm import LLM, Budget

CASES = ([{"id": f"d{i}", "type": "answerable", "question": f"dev question number {i} here", "key_facts": ["f"], "split": "dev",
           "must_refuse": False, "expected_sources": ["a.md"], "source_passages": ["p"]} for i in range(5)]
         + [{"id": f"h{i}", "type": "answerable", "question": f"holdout question number {i} here", "key_facts": ["f"],
             "split": "holdout", "must_refuse": False, "expected_sources": ["a.md"], "source_passages": ["p"]} for i in range(2)])
EVALSET = {"cases": CASES}


class StubAgent:
    def __init__(self, definition, base, llm):
        self.d = definition


def world(dev_by_topk, holdout_by_topk=None, cost=0):
    """top_k -> DEV score; the same for holdout unless given.  Every eval 'costs' ``cost`` tokens."""
    holdout_by_topk = holdout_by_topk or dev_by_topk

    def fake_evaluate(agent, cases, judge, progress=None):
        budget = judge.llm.budget
        if cost:
            budget.check("eval")          # like a real LLM call: refuse to start when the budget is already spent
            budget.charge("eval", cost, 0.0)
        k = agent.d["retrieval"]["top_k"]
        js, results = [], {}
        for c in cases:
            s = (dev_by_topk if c["split"] == "dev" else holdout_by_topk)[k]
            js.append({"case_id": c["id"], "type": c["type"], "split": c["split"], "question": c["question"],
                       "passed": s >= 0.9, "score": s, "answered": True, "grounded": True, "facts": [], "fact_recall": 1.0,
                       "correct_citations": ["a.md"], "must_refuse": False})
            results[c["id"]] = {"answer": "x", "citations": [], "retrieved": [], "tool_calls": [], "refused": False}
        return {"results": results, "judgements": js, "scorecard": scorecard(js)}
    return fake_evaluate


def set_topk(k, targeted=("d0", "d1"), cat="retrieval_miss", sig=None):
    return {"category": cat, "type": "top_k", "set": {"retrieval.top_k": k}, "before": {}, "after": {"retrieval.top_k": k},
            "summary": f"top_k -> {k}", "rationale": "scripted", "signature": sig or f"retrieval:top_k={k}",
            "targeted_case_ids": list(targeted)}


def setup(tmp_path, monkeypatch, scores, script, holdout=None, cost=0, **llm_kw):
    """script: list of change-lists returned by successive propose() calls."""
    d0 = {"system_prompt": "x", "knowledge_dir": "knowledge", "retrieval": {"top_k": 1}, "prompt_patches": []}
    (tmp_path / "agent_v0.json").write_text(json.dumps(d0))
    calls = {"propose": 0, "evaluate": 0, "reverted_seen": [], "single": []}
    monkeypatch.setattr(critic, "Agent", StubAgent)
    ev = world(scores, holdout, cost)

    def counting_eval(*a, **k):
        calls["evaluate"] += 1
        return ev(*a, **k)
    monkeypatch.setattr(critic, "evaluate", counting_eval)
    it = iter(script)

    def propose(self, definition, agent, failures, results, reverted_sigs, reverted_patches, single=False):
        calls["propose"] += 1
        calls["single"].append(single)
        calls["reverted_seen"].append(set(reverted_sigs))
        return next(it, []), []
    monkeypatch.setattr(Critic, "propose", propose)
    llm = LLM("mock", **llm_kw)
    return d0, llm, calls


def go(tmp_path, d0, llm, **kw):
    return optimise(llm, tmp_path, d0, EVALSET, Judge(llm), log=lambda m: None, **kw)


def lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "iterations.jsonl").read_text().splitlines()]


def test_improvement_is_kept_and_the_final_agent_is_the_best(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.7, 5: 0.95}, [[set_topk(3)], [set_topk(5)]])
    out = go(tmp_path, d0, llm, max_iters=3)
    assert out["best_iteration"] == 2 and out["stop_reason"] == "all DEV cases pass"
    assert json.loads((tmp_path / "agent.json").read_text())["retrieval"]["top_k"] == 5
    recs = lines(tmp_path)
    assert [r["action"] for r in recs] == ["baseline", "accepted", "accepted", "stop"]
    r1 = recs[1]
    assert (r1["dev_before"], r1["dev_after"]) == (0.4, 0.7) and r1["holdout_before"] == 0.4 and r1["overall_after"] == 0.7
    ch = r1["changes"][0]
    assert ch["status"] == "kept" and ch["targeted_n"] == 2 and ch["targeted_pass_after"] == 0 and ch["rationale"]
    assert recs[2]["changes"][0]["targeted_pass_after"] == 2     # scores 0.95 >= 0.9 -> both targeted cases pass now
    assert (tmp_path / "agent_v1.json").exists() and (tmp_path / "agent_v2.json").exists() and (tmp_path / "results_iter2.json").exists()


def test_a_dev_drop_over_tolerance_is_reverted_and_best_is_not_the_last(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.7, 5: 0.5}, [[set_topk(3)], [set_topk(5)]])
    out = go(tmp_path, d0, llm, max_iters=3)
    recs = lines(tmp_path)
    assert [r["action"] for r in recs][:3] == ["baseline", "accepted", "reverted"]
    assert recs[2]["changes"][0]["status"] == "reverted" and recs[2]["dev_after"] == 0.5 and recs[2]["dev_before"] == 0.7
    assert out["best_iteration"] == 1 and json.loads((tmp_path / "agent.json").read_text())["retrieval"]["top_k"] == 3  # not the last
    assert "DEV gain" not in out["stop_reason"]              # a revert never triggers the gain stop
    assert (tmp_path / "agent_v2.json").exists()             # the rejected candidate stays on disk for inspection


def test_a_revert_does_not_stop_the_loop_the_next_iteration_tries_the_next_untried_fix(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.7, 5: 0.5, 7: 0.95},
                           [[set_topk(3)], [set_topk(5)], [set_topk(7)]])
    out = go(tmp_path, d0, llm, max_iters=3)
    recs = lines(tmp_path)
    assert [r["action"] for r in recs] == ["baseline", "accepted", "reverted", "accepted", "stop"]
    assert calls["single"] == [False, False, True]           # right after a revert only ONE (the next-best) fix is applied
    assert "retrieval:top_k=5" in calls["reverted_seen"][2] and "retrieval:top_k=5" not in calls["reverted_seen"][1]
    assert out["best_iteration"] == 3 and out["stop_reason"] == "all DEV cases pass"
    assert recs[2]["changes"][0]["status"] == "reverted" and recs[3]["changes"][0]["status"] == "kept"
    assert json.loads((tmp_path / "agent.json").read_text())["retrieval"]["top_k"] == 7


def test_two_consecutive_reverts_stop_the_run(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.7, 3: 0.4, 5: 0.3, 7: 0.99}, [[set_topk(3)], [set_topk(5)], [set_topk(7)]])
    out = go(tmp_path, d0, llm, max_iters=3)
    assert [r["action"] for r in lines(tmp_path)] == ["baseline", "reverted", "reverted", "stop"]
    assert out["stop_reason"] == "two consecutive reverts" and calls["propose"] == 2 and out["best_iteration"] == 0


def test_reverts_must_be_consecutive_an_accepted_iteration_resets_the_count(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.5, 3: 0.3, 5: 0.6, 7: 0.2, 9: 0.9},
                           [[set_topk(3)], [set_topk(5)], [set_topk(7)]])
    out = go(tmp_path, d0, llm, max_iters=3)
    assert [r["action"] for r in lines(tmp_path)][:4] == ["baseline", "reverted", "accepted", "reverted"]
    assert "two consecutive" not in out["stop_reason"] and out["stop_reason"] == "reached max iterations (3)" and out["best_iteration"] == 2


def test_low_gain_stop_applies_after_a_kept_iteration_that_followed_a_revert(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.5, 3: 0.2, 5: 0.51, 7: 0.9}, [[set_topk(3)], [set_topk(5)], [set_topk(7)]])
    out = go(tmp_path, d0, llm, max_iters=3)
    assert [r["action"] for r in lines(tmp_path)] == ["baseline", "reverted", "accepted", "stop"]
    assert "DEV gain +0.010 < 0.02" in out["stop_reason"] and calls["propose"] == 2


def test_after_a_revert_with_nothing_left_to_try_the_loop_stops_cleanly(tmp_path, monkeypatch):
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.7, 3: 0.4}, [[set_topk(3)], []])
    out = go(tmp_path, d0, llm)
    assert [r["action"] for r in lines(tmp_path)] == ["baseline", "reverted", "no_change", "stop"]
    assert "no applicable change" in out["stop_reason"]


def test_drop_within_tolerance_is_kept_but_best_stays_the_higher_dev_version(tmp_path, monkeypatch):
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.50, 3: 0.495}, [[set_topk(3)]])
    out = go(tmp_path, d0, llm)
    assert lines(tmp_path)[1]["action"] == "accepted"          # -0.005 is inside the 0.01 tolerance
    assert out["best_iteration"] == 0                          # ... but v0 has the higher DEV score


def test_tie_prefers_fewer_changes():
    assert pick_best({0: {"dev": 0.5, "n_changes": 0}, 1: {"dev": 0.5, "n_changes": 2}, 2: {"dev": 0.5, "n_changes": 1}}) == 0
    assert pick_best({0: {"dev": 0.5, "n_changes": 0}, 1: {"dev": 0.6, "n_changes": 3}}) == 1
    assert pick_best({1: {"dev": 0.6, "n_changes": 2}, 2: {"dev": 0.6, "n_changes": 2}}) == 1


def test_zero_gain_iteration_is_kept_during_the_run_but_not_in_the_final_agent(tmp_path, monkeypatch):
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.5, 3: 0.5}, [[set_topk(3)]])
    out = go(tmp_path, d0, llm)
    assert out["best_iteration"] == 0
    assert json.loads((tmp_path / "agent.json").read_text())["retrieval"]["top_k"] == 1
    assert "DEV gain +0.000 < 0.02" in out["stop_reason"]


def test_early_stop_when_all_dev_pass_at_baseline(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 1.0}, [[set_topk(3)]])
    out = go(tmp_path, d0, llm)
    assert out["stop_reason"] == "all DEV cases pass" and calls["propose"] == 0 and [r["action"] for r in lines(tmp_path)] == ["baseline", "stop"]


def test_early_stop_when_gain_is_below_two_points(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.50, 3: 0.51, 5: 0.9}, [[set_topk(3)], [set_topk(5)]])
    out = go(tmp_path, d0, llm)
    assert calls["propose"] == 1 and "DEV gain +0.010 < 0.02" in out["stop_reason"] and out["best_iteration"] == 1


def test_max_iterations_is_respected(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.1, 3: 0.2, 5: 0.3, 7: 0.4, 9: 0.5},
                           [[set_topk(3)], [set_topk(5)], [set_topk(7)], [set_topk(9)]])
    out = go(tmp_path, d0, llm, max_iters=2)
    assert calls["propose"] == 2 and out["stop_reason"] == "reached max iterations (2)" and out["best_iteration"] == 2


def test_early_stop_when_remaining_budget_is_below_the_last_iterations_cost(tmp_path, monkeypatch):
    # each evaluation costs 100 tokens; baseline 100 + iteration 1 (100) = 200 used, limit 250 -> 50 left < 100
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.1, 3: 0.3, 5: 0.5}, [[set_topk(3)], [set_topk(5)]], cost=100,
                           budget=Budget(max_tokens=250))
    out = go(tmp_path, d0, llm, max_iters=3)
    assert calls["propose"] == 1 and "remaining token budget (50) < cost of the last iteration (100)" in out["stop_reason"]
    assert out["best_iteration"] == 1


def test_budget_exhausted_mid_iteration_keeps_the_best_so_far(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.1, 3: 0.3}, [[set_topk(3)]], cost=100, budget=Budget(max_tokens=100))
    out = go(tmp_path, d0, llm)
    assert "budget exhausted during iteration 1" in out["stop_reason"] and out["best_iteration"] == 0
    assert (tmp_path / "agent.json").exists()


def test_no_applicable_change_is_logged_and_stops(tmp_path, monkeypatch):
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.4}, [[]])
    out = go(tmp_path, d0, llm)
    recs = lines(tmp_path)
    assert recs[1]["action"] == "no_change" and "no applicable change" in out["stop_reason"]
    assert {f["category"] for f in recs[1]["dev_failures"]} == {"retrieval_miss"}      # real classification ran on the stub results


def test_decisions_use_dev_only_never_holdout(tmp_path, monkeypatch):
    # DEV improves while holdout collapses -> still kept (holdout is reported, not decided on)
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.7}, [[set_topk(3)]], holdout={1: 0.8, 3: 0.0})
    out = go(tmp_path, d0, llm)
    r = lines(tmp_path)[1]
    assert r["action"] == "accepted" and r["holdout_before"] == 0.8 and r["holdout_after"] == 0.0 and out["best_iteration"] == 1
    # DEV drops while holdout soars -> reverted
    (tmp_path / "b").mkdir()
    d0, llm, _ = setup(tmp_path / "b", monkeypatch, {1: 0.7, 3: 0.4}, [[set_topk(3)]], holdout={1: 0.0, 3: 1.0})
    out = go(tmp_path / "b", d0, llm)
    assert lines(tmp_path / "b")[1]["action"] == "reverted" and out["best_iteration"] == 0


def test_resume_after_a_crash_continues_and_remembers_what_was_reverted(tmp_path, monkeypatch):
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.7, 5: 0.5, 7: 0.9}, [[set_topk(3)], [set_topk(5)]])
    go(tmp_path, d0, llm, max_iters=2)                       # baseline, accepted, reverted -> stops at max iterations
    recs = lines(tmp_path)
    assert [r["action"] for r in recs][-2:] == ["reverted", "stop"]
    # simulate a crash right after the reverted iteration: drop the stop record, then resume with more room
    (tmp_path / "iterations.jsonl").write_text("\n".join(json.dumps(r) for r in recs[:-1]) + "\n")
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.7, 5: 0.5, 7: 0.9}, [[set_topk(7)]])
    out = go(tmp_path, d0, llm, max_iters=5, resume=True)
    assert calls["propose"] == 1 and "retrieval:top_k=5" in calls["reverted_seen"][0]     # revert memory survived the crash
    assert calls["single"] == [True]                                                         # ... and so did "one fix at a time"
    assert calls["evaluate"] == 1                                                            # baseline/earlier evals were not repeated
    assert [r["action"] for r in lines(tmp_path)][:3] == ["baseline", "accepted", "reverted"] and out["best_iteration"] == 3


def test_resume_of_a_finished_loop_does_no_work(tmp_path, monkeypatch):
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.95}, [[set_topk(3)]])
    first = go(tmp_path, d0, llm)
    d0, llm, calls = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.95}, [[set_topk(9)]])
    again = go(tmp_path, d0, llm, resume=True)
    assert (calls["propose"], calls["evaluate"]) == (0, 0)
    assert again["best_iteration"] == first["best_iteration"] and again["stop_reason"] == first["stop_reason"]
    assert len(lines(tmp_path)) == 3          # baseline, iteration 1, stop: nothing was appended


def test_a_non_resumed_run_starts_the_log_fresh(tmp_path, monkeypatch):
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.95}, [[set_topk(3)]])
    go(tmp_path, d0, llm)
    n = len(lines(tmp_path))
    d0, llm, _ = setup(tmp_path, monkeypatch, {1: 0.4, 3: 0.95}, [[set_topk(3)]])
    go(tmp_path, d0, llm)
    assert len(lines(tmp_path)) == n
