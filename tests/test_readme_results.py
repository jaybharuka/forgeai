import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fill_readme_results as fr  # noqa: E402


def write_run(runs: Path, name: str, backend="ollama", dirty=False, final=True):
    d = runs / name
    d.mkdir(parents=True)
    ag = lambda dev, hold, n=10: {"n": n, "pass_rate": 0.6, "mean_score": dev}  # noqa: E731
    sc = {"run": {"backend": backend, "model": "qwen2.5:3b", "git_commit": "ab" * 20, "git_dirty": dirty},
          "final": {"iteration": 2, "scorecard": {"dev": ag(0.81, 0, 14), "holdout": ag(0.7, 0, 6), "overall": ag(0.77, 0, 20)}} if final else None,
          "iterations": [{"action": "baseline", "after": {"dev": 0.62, "holdout": 0.66}}, {"action": "accepted"}, {"action": "reverted"}],
          "evalset": {"total": 20, "dev": 14, "holdout": 6, "shortfall": 0}, "calibration": {"reliable": True, "agreement": 0.95},
          "tool_decisions": [{"tool": "csv_lookup", "override": True}], "tools": ["csv_lookup"], "groundability": {"gaps": ["payroll tax"]},
          "stop_reason": "all DEV cases pass", "remaining_failures": [{}, {}], "errors": []}
    (d / "scorecard.json").write_text(json.dumps(sc))


def readme(tmp_path, body="OLD"):
    p = tmp_path / "README.md"
    p.write_text(f"intro\n{fr.START}\n{body}\n{fr.END}\noutro\n")
    return p


def test_only_real_runs_count_and_every_number_comes_from_the_scorecard(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "hr")
    write_run(runs, "procurement", dirty=True)
    write_run(runs, "mocked", backend="mock")                      # a mock run outside _smoke_mock must never reach the README
    write_run(runs, "_smoke_mock", backend="mock")
    write_run(runs, "broken", final=False)                           # no result -> nothing to report
    text = fr.render(fr.load_runs(runs))
    assert "[hr](runs/hr/report.md)" in text and "[procurement]" in text and "mocked" not in text and "broken" not in text and "smoke" not in text
    assert "0.62 -> 0.81" in text and "0.66 -> 0.70" in text and "12/20" in text                  # baseline -> final, from the scorecard
    assert "`abababab`*" in text and "`abababab` |" in text                                          # dirty tree is starred, clean is not
    assert "gate overrides: csv_lookup" in text and "payroll tax" in text and "(1 reverted)" in text and "reliable (0.95)" in text


def test_fill_is_idempotent_replaces_only_the_block_and_check_mode_works(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    write_run(runs, "hr")
    p = readme(tmp_path)
    old, new = fr.fill(p, runs)
    p.write_text(new)
    assert new.startswith("intro\n") and new.endswith("outro\n") and "OLD" not in new and "hr" in new
    old2, new2 = fr.fill(p, runs)
    assert old2 == new2                                               # idempotent
    monkeypatch.setattr(fr, "ROOT", tmp_path)
    assert fr.main(["--check"]) == 0
    write_run(runs, "procurement")
    assert fr.main(["--check"]) == 1                                  # a new run makes the README stale
    assert fr.main([]) == 0 and fr.main(["--check"]) == 0


def test_no_real_runs_leaves_an_honest_placeholder(tmp_path):
    (tmp_path / "runs").mkdir()
    write_run(tmp_path / "runs", "_smoke_mock", backend="mock")
    assert fr.render(fr.load_runs(tmp_path / "runs")) == fr.EMPTY and "no number in this README comes from the mock backend" in fr.EMPTY


def test_the_committed_readme_results_block_is_in_sync_with_the_committed_runs():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fill_readme_results.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, "README Results are out of date: run `python scripts/fill_readme_results.py`"


def test_readme_documents_every_requirement_and_points_at_files_that_exist():
    md = (ROOT / "README.md").read_text()
    for n in range(1, 10):
        assert f"| {n} |" in md
    import re
    for path in set(re.findall(r"`((?:forgeai|scripts|demos|docs)/[A-Za-z0-9_./*-]+\.(?:py|md|sh))`", md)):
        if "*" in path or path.startswith("forgeai/prompts/"):
            continue
        assert (ROOT / path).exists(), f"README mentions {path} which does not exist"
    assert "mermaid" in md and "RESULTS:START" in md and "Known limitations" in md and "Demo video" in md
