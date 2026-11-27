"""Robustness: unseen inputs, crash-safe artifact writes, --resume after corrupted artifacts, calculator fuzzing."""
import json
import os
import random
import shutil
import time
from pathlib import Path

import pytest

from forgeai import fsutil
from forgeai.factory import Factory
from forgeai.llm import LLM
from forgeai.tools import CalcError, safe_calculate

FIX = Path(__file__).parent / "fixtures" / "mini"
BRIEF = "Build an HR policy assistant for shore staff that answers questions about annual leave and expenses."


# ---- atomic writes -------------------------------------------------------------------------------------------------------------
def test_write_atomic_replaces_whole_file_and_leaves_no_temp(tmp_path):
    p = tmp_path / "a.json"
    fsutil.write_atomic(p, "old")
    fsutil.write_atomic(p, "new")
    assert p.read_text() == "new" and [x.name for x in tmp_path.iterdir()] == ["a.json"]


def test_a_crash_during_the_swap_leaves_the_old_file_intact_and_no_temp(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    p.write_text("old")

    def boom(src, dst):
        raise OSError("disk pulled")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        fsutil.write_atomic(p, "new and much longer")
    assert p.read_text() == "old" and [x.name for x in tmp_path.iterdir()] == ["a.json"]


# ---- unseen inputs: 11 corpora / briefs the pipeline was never tuned on ------------------------------------------------------------
def _md(n_paras, words=40):
    return "# Policy\n\n" + "\n\n".join(f"## Rule {i}\n\n" + " ".join(f"term{i} word{j} value{i * j}" for j in range(words // 3))
                                       for i in range(n_paras))


CASES = {
    "one_tiny_doc": (BRIEF, {"a.md": "# A\n\nStaff get 25 days of leave."}),
    "csv_only": (BRIEF, {"c.csv": "part,price\nP-1,10\nP-2,20\n"}),
    "huge_doc": (BRIEF, {"big.md": _md(150)}),
    "latin1_text": (BRIEF, {"l.txt": "Caf\xe9 allowance is 12 euros per day.\n\nR\xe9sum\xe9 due in 5 days.".encode("latin-1")}),
    "empty_plus_valid": (BRIEF, {"empty.md": "", "ok.md": "# OK\n\nExpense claims are due within 30 days."}),
    "corrupt_pdf_plus_valid": (BRIEF, {"bad.pdf": b"%PDF-1.4 garbage \x00\x01", "ok.md": "# OK\n\nHotel limit is USD 180 per night."}),
    "unicode_long_brief": ("Construire un assistant RH \U0001F600 " * 200, {"a.md": "# A\n\nStaff get 25 days of leave."}),
    "duplicate_content": (BRIEF, {"a.md": "# A\n\nHotel limit is USD 180.", "b.md": "# A\n\nHotel limit is USD 180."}),
    "one_giant_paragraph": (BRIEF, {"p.txt": " ".join(f"sentence{i} says value {i}." for i in range(600))}),
    "unsupported_extension_only": (BRIEF, {"sheet.xlsx": b"PK\x03\x04 not really"}),
    "empty_brief": ("   ", {"a.md": "# A\n\nStaff get 25 days of leave."}),
}


@pytest.mark.parametrize("name", list(CASES))
def test_unseen_input_never_crashes_and_always_reports(tmp_path, name):
    brief, files = CASES[name]
    docs = tmp_path / "docs"
    docs.mkdir()
    for fn, data in files.items():
        (docs / fn).write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    (tmp_path / "brief.txt").write_text(brief, encoding="utf-8")
    run = tmp_path / "run"
    sc = Factory(tmp_path / "brief.txt", docs, run, LLM("mock", log_path=run / "llm_calls.jsonl"), unattended=True,
                 out=lambda m: None).execute()
    assert (run / "report.md").exists() and (run / "scorecard.json").exists()
    assert "final" in sc or sc["errors"], "a run must either produce a result or say why not"
    for e in sc["errors"]:                                                          # failures are explained, not opaque
        assert e["error"].strip()


# ---- --resume after a crash corrupted one artifact -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("resume_src")
    run = tmp / "run"
    Factory(FIX / "brief.txt", FIX / "docs", run, LLM("mock", log_path=run / "llm_calls.jsonl"), answers_path=FIX / "answers.json",
            out=lambda m: None).execute()
    return run


TRUNCATABLE = ["requirements.json", "groundability.json", "evalset.json", "calibration.json", "tournament.json",
               "results_iter0.json", "agent_v0.json", "agent.json", "provenance.json", "iterations.jsonl", "scorecard.json"]


@pytest.mark.parametrize("artifact", TRUNCATABLE)
def test_resume_survives_a_truncated_artifact(tmp_path, finished_run, artifact):
    run = tmp_path / "run"
    shutil.copytree(finished_run, run)
    p = run / artifact
    data = p.read_bytes()
    p.write_bytes(data[: max(1, len(data) // 2)])                                   # what a crash mid-write used to leave behind
    sc = Factory(FIX / "brief.txt", FIX / "docs", run, LLM("mock", log_path=run / "llm_calls.jsonl"), answers_path=FIX / "answers.json",
                 resume=True, out=lambda m: None).execute()
    assert (run / "report.md").exists() and (run / "agent.json").exists()
    assert sc["final"] and sc["errors"] == [], sc["errors"]
    json.loads((run / "agent.json").read_text(encoding="utf-8"))


def test_resume_after_a_torn_last_line_in_the_change_log(tmp_path, finished_run):
    run = tmp_path / "run"
    shutil.copytree(finished_run, run)
    log = run / "iterations.jsonl"
    log.write_text(log.read_text(encoding="utf-8") + '{"iteration": 9, "action": "acc', encoding="utf-8")
    sc = Factory(FIX / "brief.txt", FIX / "docs", run, LLM("mock"), answers_path=FIX / "answers.json", resume=True, out=lambda m: None).execute()
    assert sc["final"] and sc["errors"] == []


# ---- calculator fuzzing ---------------------------------------------------------------------------------------------------------------
ALPHABET = list("0123456789 .,+-*/%^()$x") + ["**", "//", "e", "sqrt(", "abs(", "round(", "pi", "__import__", "'", "\x00", "\n", "lambda",
                                              "1e308", "9**9", "[", "]", "{", "}", "==", ":", "if", "for"]


def _random_expr(rng: random.Random) -> str:
    return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 60)))


def test_calculator_fuzz_only_returns_a_number_or_raises_calcerror():
    rng = random.Random(1234)
    for _ in range(4000):
        expr = _random_expr(rng)
        t0 = time.time()
        try:
            r = safe_calculate(expr)
        except CalcError:
            pass
        else:
            assert isinstance(r, (int, float)) and abs(r) <= 1e15, (expr, r)
        assert time.time() - t0 < 0.5, f"slow expression {expr!r}"


@pytest.mark.parametrize("expr", ["9**9**9", "10**400", "(" * 150 + "1" + ")" * 150, "-" * 190 + "1", "1" + "+1" * 99, "2**100", "\x001",
                                  "1/0", "0**-1", "(-8)**(1/3)", "1e308*10", "__import__('os').system('x')", "().__class__", "a", ""])
def test_calculator_hostile_inputs_are_calcerrors_not_crashes_or_hangs(expr):
    t0 = time.time()
    try:
        safe_calculate(expr)
    except CalcError:
        pass
    assert time.time() - t0 < 0.5


# ---- human-baseline scaffold ---------------------------------------------------------------------------------------------------------------
def test_human_baseline_refuses_the_todo_prompt_then_scores_a_real_one(tmp_path, finished_run, capsys):
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import human_baseline as hb
    run = tmp_path / "run"
    shutil.copytree(finished_run, run)
    prompt = tmp_path / "p.md"
    prompt.write_text("TODO(human): write it", encoding="utf-8")
    assert hb.main(["--run", str(run), "--prompt", str(prompt), "--backend", "mock"]) == 2
    prompt.write_text("Answer only from the documents, cite the file, refuse otherwise.", encoding="utf-8")
    assert hb.main(["--run", str(run), "--prompt", str(prompt), "--backend", "mock"]) == 0
    d = json.loads((run / "baseline" / "agent.json").read_text(encoding="utf-8"))
    base = json.loads((run / "agent.json").read_text(encoding="utf-8"))
    assert d["system_prompt"].startswith("Answer only") and d["prompt_patches"] == [] and d["retrieval"] == base["retrieval"]
    assert "| dev |" in (run / "baseline" / "comparison.md").read_text(encoding="utf-8")
