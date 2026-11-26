import builtins
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from forgeai import factory as factory_mod
from forgeai.cli import main
from forgeai.factory import Factory, FactoryError
from forgeai.llm import LLM, Budget
from forgeai.report import render_report
from forgeai.runner import Agent

FIX = Path(__file__).parent / "fixtures" / "mini"
ARTIFACTS = ["provenance.json", "tournament.json", "requirements.json", "requirements.md", "groundability.json", "agent_v0.json", "agent.json", "evalset.json",
             "calibration.json", "results_iter0.json", "iterations.jsonl", "scorecard.json", "report.md", "llm_calls.jsonl", "run.log"]


def make(tmp_path, llm=None, name="run", **kw):
    run = tmp_path / name
    run.mkdir(exist_ok=True)
    llm = llm or LLM("mock", log_path=run / "llm_calls.jsonl")
    kw.setdefault("answers_path", FIX / "answers.json")
    logs: list[str] = []
    f = Factory(FIX / "brief.txt", FIX / "docs", run, llm, out=logs.append, **kw)
    f.logs = logs
    return f


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    f = make(tmp)
    sc = f.execute()
    return tmp / "run", sc, f


def test_end_to_end_mock_run_produces_every_artifact(e2e):
    run, sc, f = e2e
    for a in ARTIFACTS:
        assert (run / a).exists(), a
    assert (run / "knowledge" / "leave.md").exists() and (run / "knowledge" / "catalog.csv").exists()
    assert sc["errors"] == [] and sc["final"] and sc["stop_reason"]
    assert sc["run"]["backend"] == "mock" and sc["tournament"]["ran"] is True and sc["tournament"]["winner"] == "strict"
    assert set(sc["stages"]) == {"load_documents", "intake", "groundability", "generate", "evalgen", "calibrate_judge",
                                 "prompt_tournament", "baseline_and_optimise"}
    assert all(v["status"] == "ok" for v in sc["stages"].values())
    assert sc["evalset"]["total"] >= 20 and sc["calibration"]["reliable"] is True
    assert json.loads((run / "scorecard.json").read_text())["final"]["iteration"] == sc["final"]["iteration"]


def test_requirements_and_gap_flow_through_the_pipeline(e2e):
    run, sc, _ = e2e
    req = json.loads((run / "requirements.json").read_text())
    src = {r["field"]: r["source"] for r in req["interview"]}
    assert src["audience"] == "requester" and src["tone"] == "requester" and src["escalation"] == "requester"
    assert "payroll tax" in req["gaps"] and "payroll tax" in (run / "requirements.md").read_text().split("## Scope")[0]
    agent = json.loads((run / "agent.json").read_text())
    assert "payroll tax" in agent["system_prompt"].lower() and "hr@example.com" in agent["system_prompt"]
    ev = json.loads((run / "evalset.json").read_text())
    assert any(c["type"] == "gap" and c["gap_topic"] == "payroll tax" and c["must_refuse"] for c in ev["cases"])
    assert agent["tools"] == []                                      # HR brief: no weather, no csv_lookup, nothing
    assert all(not d["attached"] for d in agent["tool_decisions"])


def test_final_agent_is_the_best_dev_version_and_runs_standalone(e2e, tmp_path, monkeypatch):
    run, sc, _ = e2e
    recs = [json.loads(x) for x in (run / "iterations.jsonl").read_text().splitlines()]
    kept = {r["iteration"]: r["dev_after"] for r in recs if r["action"] in ("baseline", "accepted")}
    assert sc["final"]["scorecard"]["dev"]["mean_score"] == max(kept.values())
    dest = tmp_path / "elsewhere"
    dest.mkdir()
    shutil.copy(run / "agent.json", dest / "agent.json")
    shutil.copytree(run / "knowledge", dest / "knowledge")
    monkeypatch.chdir(tmp_path)
    res = Agent.load(dest / "agent.json", LLM("mock")).ask("What is the hotel allowance?")
    assert res["retrieved"] and "answer" in res


def test_report_has_every_required_section_and_mirrors_the_scorecard(e2e):
    run, sc, _ = e2e
    md = (run / "report.md").read_text()
    for h in ["## 1. Headline numbers", "## 2. Per-iteration scorecard", "## 3. Change log", "## 4. What still fails",
              "## 5. Groundability gaps", "## 6. Tool decisions", "## 7. Judge calibration", "## 8. Eval set",
              "## 9. Budget used", "## 10. Caveats"]:
        assert h in md, h
    fs = sc["final"]["scorecard"]
    for k in ("dev", "holdout", "overall"):
        assert f"{fs[k]['mean_score']:.3f}" in md
    assert "MOCK BACKEND" in md and "GAP - NOT IN DOCUMENTS" in md and "payroll tax" in md
    for f in sc["remaining_failures"]:
        assert f["case_id"] in md and f["category"] in md
    for stage in sc["stages"]:
        assert stage in md


def test_run_log_has_stage_timings_and_one_line_summary(e2e):
    run, sc, f = e2e
    log = (run / "run.log").read_text()
    assert "stage intake: ok in" in log and "stage baseline_and_optimise" in log
    done = [l for l in log.splitlines() if "DONE" in l]
    assert len(done) == 1 and "dev" in done[0] and "holdout" in done[0] and "iterations" in done[0] and "report.md" in done[0]
    assert any("DONE" in l for l in f.logs)                         # also printed to stdout


# ---- unattended / interactive / checkpoint ------------------------------------------------------------
def test_unattended_never_calls_input_even_on_a_tty_with_checkpoint(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("input() was called in --unattended mode")
    monkeypatch.setattr(builtins, "input", boom)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)           # a terminal is attached: it must STILL not ask
    f = make(tmp_path, unattended=True, checkpoint=True, answers_path=None)
    sc = f.execute()
    req = json.loads((tmp_path / "run" / "requirements.json").read_text())
    assert req["interview"] and all(r["source"] == "assumed" for r in req["interview"])
    assert sc["final"] and any("checkpoint ignored" in l for l in f.logs)


def test_interactive_asks_the_questions_and_the_checkpoint_edit_is_honoured(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    asked = []

    def fake_input(prompt=""):
        asked.append(prompt)
        if "CHECKPOINT" in prompt:  # the requester edits requirements.json while paused
            p = tmp_path / "run" / "requirements.json"
            d = json.loads(p.read_text())
            d["must_answer_topics"].append("overtime pay")
            p.write_text(json.dumps(d))
            return ""
        return "Crew managers" if len(asked) == 1 else ""
    f = make(tmp_path, answers_path=None, input_fn=fake_input, checkpoint=True)
    sc = f.execute()
    req = json.loads((tmp_path / "run" / "requirements.json").read_text())
    srcs = [r["source"] for r in req["interview"]]
    assert srcs[0] == "requester" and "assumed" in srcs and 1 <= len(req["interview"]) <= 5
    assert any("CHECKPOINT" in a for a in asked)
    assert "overtime pay" in req["must_answer_topics"]
    assert "overtime pay" in [t["topic"] for t in sc["groundability"]["topics"]]   # the edit reached the next stage


# ---- resume + failure handling ---------------------------------------------------------------------------
def test_resume_skips_finished_stages_and_makes_no_llm_calls(tmp_path):
    first = make(tmp_path).execute()
    llm2 = LLM("mock", log_path=tmp_path / "run" / "llm_calls.jsonl")
    f2 = make(tmp_path, llm=llm2, resume=True)
    second = f2.execute()
    assert llm2.budget.calls == 0
    assert {s: v["status"] for s, v in second["stages"].items() if s not in ("load_documents", "baseline_and_optimise")} == \
           {"intake": "resumed", "groundability": "resumed", "generate": "resumed", "evalgen": "resumed", "calibrate_judge": "resumed",
            "prompt_tournament": "resumed"}
    assert second["final"]["scorecard"] == first["final"]["scorecard"] and second["stop_reason"] == first["stop_reason"]


def test_a_failed_stage_is_recorded_and_the_run_continues_then_resume_finishes_it(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model fell over")
    with monkeypatch.context() as m:
        m.setattr(factory_mod, "generate_evalset", boom)
        sc = make(tmp_path).execute()
    assert [e["stage"] for e in sc["errors"]] == ["evalgen"] and "model fell over" in sc["errors"][0]["error"]
    assert sc["stages"]["evalgen"]["status"] == "failed" and sc["stages"]["calibrate_judge"]["status"].startswith("skipped")
    assert "final" not in sc and (tmp_path / "run" / "agent.json").exists()            # a runnable agent still exists
    md = (tmp_path / "run" / "report.md").read_text()
    assert "## Errors" in md and "model fell over" in md and "No evaluation results" in md
    again = make(tmp_path, resume=True).execute()                                       # resume with the fault fixed
    assert again["errors"] == [] and again["final"] and again["stages"]["intake"]["status"] == "resumed"


def test_garbage_llm_replies_never_crash_the_factory(tmp_path):
    llm = LLM("mock", transport=lambda m, j, t, n: ("complete garbage", 1, 1))
    sc = make(tmp_path, llm=llm).execute()
    assert (tmp_path / "run" / "report.md").exists() and (tmp_path / "run" / "agent.json").exists()
    assert sc["warnings"]                                                               # recovered problems are listed, not hidden


def test_budget_exhaustion_is_recorded_and_still_reports(tmp_path):
    llm = LLM("mock", budget=Budget(max_calls=12))
    sc = make(tmp_path, llm=llm).execute()
    assert any("budget exceeded" in e["error"] for e in sc["errors"])
    assert (tmp_path / "run" / "report.md").exists() and "Errors" in (tmp_path / "run" / "report.md").read_text()


def test_no_documents_is_a_clean_error_not_a_crash(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    run = tmp_path / "run"
    f = Factory(FIX / "brief.txt", empty, run, LLM("mock"), out=lambda m: None)
    sc = f.execute()
    assert "no readable documents" in sc["errors"][0]["error"] and "final" not in sc and (run / "report.md").exists()


def test_existing_run_requires_resume_or_force(tmp_path):
    make(tmp_path).execute()
    with pytest.raises(FactoryError, match="--resume"):
        make(tmp_path).execute()
    marker = tmp_path / "run" / "evalset.json"
    marker.write_text("{}")
    sc = make(tmp_path, force=True).execute()
    assert sc["final"] and json.loads(marker.read_text())["cases"]                       # force regenerated it


# ---- CLI -------------------------------------------------------------------------------------------------------
def test_cli_build_and_eval(tmp_path, capsys):
    out = tmp_path / "cli_run"
    code = main(["build", "--brief", str(FIX / "brief.txt"), "--docs", str(FIX / "docs"), "--out", str(out),
                 "--backend", "mock", "--unattended", "--max-iters", "1"])
    assert code == 0
    assert "DONE" in capsys.readouterr().out and (out / "report.md").exists() and (out / "llm_calls.jsonl").stat().st_size > 0
    assert main(["eval", str(out / "agent.json"), "--backend", "mock", "--split", "dev"]) == 0
    assert "dev" in capsys.readouterr().out
    assert main(["build", "--brief", str(FIX / "brief.txt"), "--docs", str(FIX / "docs"), "--out", str(out),
                 "--backend", "mock", "--unattended"]) == 1                              # refuses to clobber without --resume/--force
    assert "--resume" in capsys.readouterr().err
    from forgeai.cli import build_parser
    a = build_parser().parse_args(["build", "--brief", "b", "--docs", "d", "--out", "o", "--answers", "a.json", "--unattended"])
    assert a.answers == "a.json" and a.unattended is True                                  # the two flags combine


# ---- report honesty -----------------------------------------------------------------------------------------------
def test_report_flags_unreliable_judge_and_suspicious_perfect_score(e2e):
    _, sc, _ = e2e
    s = copy.deepcopy(sc)
    s["calibration"].update(reliable=False, agreement=0.6)
    md = render_report(s)
    assert "JUDGE UNRELIABLE FOR THIS RUN" in md and "**UNRELIABLE**" in md
    s["final"]["scorecard"]["overall"].update(pass_rate=1.0)
    assert "100% pass rate is suspicious" in render_report(s)
    s["calibration"] = None
    assert "Judge calibration was not run" in render_report(s)


def test_report_marks_reverted_rejected_and_not_in_final_changes(e2e):
    _, sc, _ = e2e
    s = copy.deepcopy(sc)
    base = s["iterations"][0]
    s["final"]["iteration"] = 0
    s["iterations"] = [base, {"iteration": 1, "action": "reverted", "after": base["after"], "dev_after": 0.1, "holdout_after": 0.2,
                              "overall_after": 0.3, "rejected": [{"category": "hallucination", "rule": "Say 25 days.",
                                                                  "reason": "rejected: leaks eval content (number 25 appears in the eval set)"}],
                              "changes": [{"category": "retrieval_miss", "summary": "top_k 4 -> 6", "rationale": "ranked just below",
                                           "status": "reverted", "targeted_n": 3, "targeted_case_ids": ["a", "b", "c"], "targeted_pass_after": 1}]},
                      {"iteration": 2, "action": "accepted", "after": base["after"], "dev_after": 0.5, "holdout_after": 0.5, "overall_after": 0.5,
                       "rejected": [], "changes": [{"category": "prompt_defect", "summary": "+ rule: x", "rationale": "r", "status": "kept",
                                                    "targeted_n": 1, "targeted_case_ids": ["a"], "targeted_pass_after": 0}]}]
    md = render_report(s)
    assert "REVERTED" in md and "top_k 4 -> 6" in md and "1 of them pass after the change" in md
    assert 'REJECTED**: rule "Say 25 days."' in md and "leaks eval content" in md
    assert "NOT IN THE FINAL AGENT" in md and "**(final agent)**" in md


def test_report_generalisation_sentence_does_not_overclaim(e2e):
    _, sc, _ = e2e
    s = copy.deepcopy(sc)
    s["iterations"][0]["after"].update(dev=0.4, holdout=0.6)
    s["final"]["iteration"] = 1
    s["final"]["scorecard"]["dev"]["mean_score"] = 0.7
    s["final"]["scorecard"]["holdout"]["mean_score"] = 0.5
    md = render_report(s)
    assert "did **not** carry over" in md and "may be overfitting" in md
    s["final"]["scorecard"]["holdout"]["mean_score"] = 0.8
    assert "consistent with the fixes generalising" in render_report(s) and "noise" in render_report(s)


def test_factory_loop_diagnoses_and_fixes_a_weak_retrieval_baseline(tmp_path, monkeypatch):
    """Real components end to end (mock LLM): start from top_k=1, the critic must find and fix the retrieval problem."""
    from forgeai import generator
    real = generator.derive_retrieval

    def weak(docs):
        r = real(docs)
        r.update(top_k=1, min_score=0.0, diversify=False)
        return r
    monkeypatch.setattr(generator, "derive_retrieval", weak)
    sc = make(tmp_path).execute()
    recs = [json.loads(x) for x in (tmp_path / "run" / "iterations.jsonl").read_text().splitlines()]
    assert recs[0]["action"] == "baseline" and recs[1]["action"] == "accepted"
    ch = recs[1]["changes"][0]
    assert ch["category"] == "retrieval_miss" and ch["summary"] == "top_k 1 -> 3" and ch["status"] == "kept"
    assert ch["targeted_n"] >= 1 and ch["targeted_pass_after"] == ch["targeted_n"]          # every targeted case now passes
    assert recs[1]["dev_after"] > recs[1]["dev_before"] and recs[1]["holdout_after"] >= recs[1]["holdout_before"]
    agent = json.loads((tmp_path / "run" / "agent.json").read_text())
    assert agent["retrieval"]["top_k"] == 3 and agent["optimisation"]["best_iteration"] == 1
    md = (tmp_path / "run" / "report.md").read_text()
    assert "top_k 1 -> 3" in md and "retrieval_miss" in md and "(final agent)" in md
    assert sc["final"]["iteration"] == 1


# ---- prompt tournament -------------------------------------------------------------------------------------------------
def fake_scores(monkeypatch, by_variant, seen=None):
    """Replace the tournament's evaluator: score depends on which prompt variant the agent runs."""
    import forgeai.tournament as tm

    def fake(agent, cases, judge, progress=None):
        if seen is not None:
            seen.append([c["split"] for c in cases])
        s = by_variant[agent.d["prompt_variant"]]
        js = [{"case_id": c["id"], "type": c["type"], "split": c["split"], "passed": s >= 0.9, "score": s} for c in cases]
        from forgeai.judge import scorecard
        return {"results": {}, "judgements": js, "scorecard": scorecard(js)}
    monkeypatch.setattr(tm, "evaluate", fake)


def tcases():
    return [{"id": f"d{i}", "type": "answerable", "split": "dev"} for i in range(5)] + \
           [{"id": f"h{i}", "type": "answerable", "split": "holdout"} for i in range(2)]


def tdef(tmp_path):
    from conftest import GROUND, REQ
    from forgeai.generator import generate_agent
    from forgeai.docs import load_documents
    return generate_agent(LLM("mock"), REQ, GROUND, load_documents(FIX / "docs"), tmp_path)


def test_tournament_picks_the_highest_dev_score_scores_dev_only_and_breaks_ties_to_strict(tmp_path, monkeypatch):
    from forgeai.judge import Judge
    from forgeai.tournament import run_tournament
    d = tdef(tmp_path)
    seen: list = []
    fake_scores(monkeypatch, {"strict": 0.5, "helpful": 0.8, "concise": 0.6}, seen)
    res, win = run_tournament(LLM("mock"), tmp_path, d, tcases(), Judge(LLM("mock")), 3, log=lambda m: None)
    assert res["winner"] == "helpful" and not res["tie"] and win["prompt_variant"] == "helpful"
    assert win["system_prompt"] == d["prompt_candidates"]["helpful"]["system_prompt"] and d["prompt_variant"] == "strict"  # input untouched
    assert seen == [["dev"] * 5] * 3                                    # every variant scored on the DEV cases only, never holdout
    assert [r["variant"] for r in res["table"]] == ["strict", "helpful", "concise"] and res["scored_on"] == "DEV only"
    assert (tmp_path / "tournament.json").exists()
    fake_scores(monkeypatch, {"strict": 0.7, "helpful": 0.7, "concise": 0.7})
    assert run_tournament(LLM("mock"), tmp_path, d, tcases(), Judge(LLM("mock")), 3, log=lambda m: None)[0]["winner"] == "strict"
    fake_scores(monkeypatch, {"strict": 0.4, "helpful": 0.7, "concise": 0.7})                       # tie between the other two
    res, _ = run_tournament(LLM("mock"), tmp_path, d, tcases(), Judge(LLM("mock")), 3, log=lambda m: None)
    assert res["winner"] == "helpful" and res["tie"] and res["tied_variants"] == ["helpful", "concise"]
    fake_scores(monkeypatch, {"strict": 0.4, "helpful": 0.7, "concise": 0.9})                       # --candidates 2 never looks at concise
    assert run_tournament(LLM("mock"), tmp_path, d, tcases(), Judge(LLM("mock")), 2, log=lambda m: None)[0]["winner"] == "helpful"


def test_the_tournament_winner_becomes_the_baseline_and_is_reported(tmp_path, monkeypatch):
    fake_scores(monkeypatch, {"strict": 0.2, "helpful": 0.9, "concise": 0.3})
    sc = make(tmp_path).execute()
    run = tmp_path / "run"
    v0 = json.loads((run / "agent_v0.json").read_text())
    assert v0["prompt_variant"] == "helpful" and v0["system_prompt"] == v0["prompt_candidates"]["helpful"]["system_prompt"]
    assert json.loads((run / "agent.json").read_text())["prompt_variant"] in {"helpful"}
    tn = sc["tournament"]
    assert tn["ran"] and tn["winner"] == "helpful" and [r["variant"] for r in tn["table"]] == ["strict", "helpful", "concise"]
    md = (run / "report.md").read_text()
    assert "### Prompt tournament" in md and "| helpful |" in md and "**yes**" in md and "holdout untouched" in md
    assert sc["stages"]["prompt_tournament"]["status"] == "ok" and sc["final"]


def test_candidates_1_skips_the_tournament(tmp_path):
    sc = make(tmp_path, candidates=1).execute()
    assert sc["stages"]["prompt_tournament"]["status"].startswith("skipped") and sc["tournament"]["ran"] is False
    assert not (tmp_path / "run" / "tournament.json").exists() and sc["final"]
    assert json.loads((tmp_path / "run" / "agent_v0.json").read_text())["prompt_variant"] == "strict"


def test_a_failing_tournament_keeps_the_default_prompt_and_the_run_continues(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("tournament exploded")
    monkeypatch.setattr(factory_mod, "run_tournament", boom)
    sc = make(tmp_path).execute()
    assert [e["stage"] for e in sc["errors"]] == ["prompt_tournament"] and sc["final"]
    assert json.loads((tmp_path / "run" / "agent_v0.json").read_text())["prompt_variant"] == "strict"
    assert "Prompt tournament: not run" in (tmp_path / "run" / "report.md").read_text()


# ---- provenance ----------------------------------------------------------------------------------------------------------
def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def tmp_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_provenance_reports_commit_and_ignores_the_runs_folder(tmp_repo):
    from forgeai.factory import provenance
    p = provenance(tmp_repo)
    assert p["git_commit"] == _git(tmp_repo, "rev-parse", "HEAD") and len(p["git_commit"]) == 40 and p["git_dirty"] is False
    assert p["timestamp"].count("-") >= 2 and p["forgeai_version"]
    (tmp_repo / "runs" / "hr").mkdir(parents=True)
    (tmp_repo / "runs" / "hr" / "report.md").write_text("a run's own artifacts")
    assert provenance(tmp_repo)["git_dirty"] is False                     # a run's artifacts must not make the tree "dirty"
    (tmp_repo / "a.py").write_text("x = 2\n")
    assert provenance(tmp_repo)["git_dirty"] is True                      # changed code does
    _git(tmp_repo, "checkout", "--", "a.py")
    (tmp_repo / "new_module.py").write_text("y = 1\n")
    assert provenance(tmp_repo)["git_dirty"] is True                      # so does an untracked source file


def test_provenance_outside_git_is_unknown(tmp_path):
    from forgeai.factory import provenance
    p = provenance(tmp_path)
    assert p["git_commit"] == "unknown" and p["git_dirty"] is None


def test_scorecard_report_log_and_file_carry_the_commit_and_model(e2e):
    from forgeai.factory import provenance
    run, sc, f = e2e
    head = provenance()["git_commit"]
    assert sc["run"]["git_commit"] == head and sc["run"]["backend"] == "mock" and sc["run"]["created"][:4].isdigit()
    md = (run / "report.md").read_text()
    assert f"git `{head[:10]}`" in md and "Backend `mock`" in md
    assert (run / "run.log").read_text().splitlines()[0].find(head[:10]) != -1
    hist = json.loads((run / "provenance.json").read_text())
    assert len(hist) == 1 and hist[0]["git_commit"] == head and hist[0]["resumed"] is False


def test_report_flags_dirty_unknown_and_mixed_code_versions(e2e):
    _, sc, _ = e2e
    s = copy.deepcopy(sc)
    s["run"].update(git_dirty=True)
    assert "produced from uncommitted code" in render_report(s) and "with uncommitted changes" in render_report(s)
    s["run"].update(git_dirty=False, git_commit="unknown")
    assert "code version is **unknown**" in render_report(s)
    s["run"].update(git_commit="a" * 40, code_commits_seen=["a" * 40, "b" * 40])
    assert "resumed across different code versions" in render_report(s)


def test_resuming_on_different_code_is_recorded(tmp_path, monkeypatch):
    base = factory_mod.provenance()
    monkeypatch.setattr(factory_mod, "provenance", lambda *a, **k: {**base, "git_commit": "1" * 40})
    make(tmp_path).execute()
    monkeypatch.setattr(factory_mod, "provenance", lambda *a, **k: {**base, "git_commit": "2" * 40})
    sc = make(tmp_path, resume=True).execute()
    assert sc["run"]["code_commits_seen"] == ["1" * 40, "2" * 40] and sc["run"]["git_commit"] == "2" * 40
    assert "resumed across different code versions" in (tmp_path / "run" / "report.md").read_text()
    assert [h["resumed"] for h in json.loads((tmp_path / "run" / "provenance.json").read_text())] == [False, True]
