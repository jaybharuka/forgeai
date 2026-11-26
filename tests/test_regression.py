import json
import shutil
from pathlib import Path

import pytest

from forgeai.cli import main
from forgeai.factory import Factory, FactoryError
from forgeai.llm import LLM
from forgeai.regression import (Corpus, case_validity, compare_cases, docs_diff, load_old_run, render_regression, run_regression)
from forgeai.docs import load_documents

FIX = Path(__file__).parent / "fixtures" / "mini"


@pytest.fixture(scope="module")
def old_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("old") / "run"
    out.mkdir()
    Factory(FIX / "brief.txt", FIX / "docs", out, LLM("mock"), answers_path=FIX / "answers.json", unattended=True, out=lambda m: None).execute()
    return out


def new_docs(tmp_path, edit=None, name="newdocs"):
    d = tmp_path / name
    shutil.copytree(FIX / "docs", d)
    if edit:
        edit(d)
    return d


def regress(old_run, docs, tmp_path, **kw):
    return run_regression(old_run, docs, tmp_path / "reg", LLM("mock"), log=lambda m: None, **kw)


# ---- invalidation is separate from regression ---------------------------------------------------------------------------
def test_unchanged_documents_mean_nothing_broke_and_nothing_is_invalidated(old_run, tmp_path):
    s = regress(old_run, new_docs(tmp_path), tmp_path)
    c = s["counts"]
    assert c["invalidated"] == 0 and c["broke"] == 0 and c["fixed"] == 0 and c["not_run"] == 0
    assert c["still_passing"] + c["still_failing"] == s["n_old_cases"]
    assert s["docs_diff"] == {"added": [], "removed": [], "modified": [], "unchanged": ["catalog.csv", "conduct.md", "leave.md", "travel.md"]}
    assert (tmp_path / "reg" / "regression.md").exists() and "MOCK BACKEND" in (tmp_path / "reg" / "regression.md").read_text()


def test_changed_and_removed_facts_invalidate_cases_instead_of_counting_as_regressions(old_run, tmp_path):
    ev = json.loads((old_run / "evalset.json").read_text())

    def edit(d):  # change every "N working days" figure in the leave policy: the old facts no longer exist
        import re
        t = (d / "leave.md").read_text()
        (d / "leave.md").write_text(re.sub(r"\b(\d+) working days", lambda m: f"{int(m.group(1)) + 90} working days", t))
    s = regress(old_run, new_docs(tmp_path, edit), tmp_path)
    inv = {x["case_id"]: x for x in s["verdicts"]["invalidated"]}
    changed = [c for c in ev["cases"] if c["type"] in {"answerable", "multi_doc", "ambiguous"} and "working days" in " ".join(c["key_facts"])]
    assert changed and all(c["id"] in inv for c in changed)
    assert all(inv[c["id"]]["kind"] == "facts_gone" and "no longer in the documents" in inv[c["id"]]["reason"] for c in changed)
    assert not set(inv) & {x["case_id"] for x in s["verdicts"]["broke"] + s["verdicts"]["fixed"]}      # never counted as broke/fixed
    assert s["counts"]["invalidated"] + s["n_compared"] + s["counts"]["not_run"] == s["n_old_cases"]
    md = (tmp_path / "reg" / "regression.md").read_text()
    assert "Invalidated cases (documents changed - not an agent regression)" in md and "modified: leave.md" in md


def test_a_document_renamed_makes_cases_invalid_because_the_facts_moved(old_run, tmp_path):
    def edit(d):
        (d / "conduct.md").rename(d / "conduct_v2.md")
    s = regress(old_run, new_docs(tmp_path, edit), tmp_path)
    ev = json.loads((old_run / "evalset.json").read_text())
    conduct = [c for c in ev["cases"] if c["expected_sources"] == ["conduct.md"]]
    inv = {x["case_id"]: x for x in s["verdicts"]["invalidated"]}
    assert conduct and all(inv[c["id"]]["kind"] == "facts_moved" and "conduct_v2.md" in inv[c["id"]]["reason"] for c in conduct)
    assert s["docs_diff"]["removed"] == ["conduct.md"] and s["docs_diff"]["added"] == ["conduct_v2.md"]


def test_a_gap_that_the_new_documents_now_cover_invalidates_the_refusal_case(old_run, tmp_path):
    def edit(d):
        (d / "payroll.md").write_text("# Payroll Tax\n\nPayroll tax is withheld from every salary payment and shown on the payslip each month.\n"
                                      "Payroll tax rates are set by the tax authority and applied by the payroll team to all staff.\n")
    s = regress(old_run, new_docs(tmp_path, edit), tmp_path)
    gap = [x for x in s["verdicts"]["invalidated"] if x["kind"] == "refusal_premise_gone"]
    assert gap and any("payroll tax" in x["reason"] for x in gap)
    assert "payroll tax" in s["old_gaps"] and "payroll tax" not in s["new_gaps"]


def test_an_out_of_scope_question_the_new_documents_now_answer_is_invalidated(old_run, tmp_path):
    ev = json.loads((old_run / "evalset.json").read_text())
    oos = next(c for c in ev["cases"] if c["type"] == "out_of_scope")

    def edit(d):
        (d / "extra.md").write_text("# Extra\n\n" + oos["question"].rstrip("?") + " is explained here. " + oos["question"] + "\n")
    s = regress(old_run, new_docs(tmp_path, edit), tmp_path)
    assert any(x["case_id"] == oos["id"] and x["kind"] == "refusal_premise_gone" for x in s["verdicts"]["invalidated"])


# ---- the comparison logic, with controlled outcomes ------------------------------------------------------------------------------
def test_compare_cases_classifies_broke_fixed_and_never_counts_invalidated():
    cases = [{"id": i} for i in ("a", "b", "c", "d", "e", "f")]
    old = {i: {"passed": p} for i, p in zip("abcdef", (True, True, False, False, True, True))}
    new = {"a": {"passed": True}, "b": {"passed": False}, "c": {"passed": True}, "d": {"passed": False}, "e": {"passed": False}}
    v = compare_cases(cases, old, new, {"e": {"kind": "facts_gone", "reason": "x"}})
    ids = lambda k: [x["case_id"] for x in v[k]]  # noqa: E731
    assert ids("still_passing") == ["a"] and ids("broke") == ["b"] and ids("fixed") == ["c"] and ids("still_failing") == ["d"]
    assert ids("invalidated") == ["e"]                       # old pass + new fail, but the facts are gone -> NOT a regression
    assert ids("not_run") == ["f"]


def test_case_validity_rules_on_a_small_corpus(tmp_path):
    (tmp_path / "a.md").write_text("# Leave\n\nStaff are entitled to 25 working days of annual leave. Request leave 14 days in advance.\n")
    corpus = Corpus(load_documents(tmp_path))
    ok = {"id": "x", "type": "answerable", "question": "q?", "key_facts": ["25 working days"], "expected_sources": ["a.md"]}
    assert case_validity(ok, corpus) is None
    assert case_validity({**ok, "key_facts": ["30 working days"]}, corpus)["kind"] == "facts_gone"          # a changed figure is not found
    assert case_validity({**ok, "expected_sources": ["gone.md"]}, corpus)["kind"] == "facts_moved"
    assert case_validity({**ok, "key_facts": ["25 working days", "14 days"], "expected_sources": ["a.md"]}, corpus) is None
    oos = {"id": "o", "type": "out_of_scope", "must_refuse": True, "question": "Who won the football match yesterday?"}
    assert case_validity(oos, corpus) is None
    assert case_validity({**oos, "question": "How many working days of annual leave are staff entitled to?"}, corpus)["kind"] == "refusal_premise_gone"


def test_docs_diff_detects_added_removed_modified(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "same.md").write_text("x")
    (b / "same.md").write_text("x")
    (a / "old.md").write_text("o")
    (a / "chg.md").write_text("1")
    (b / "chg.md").write_text("2")
    (b / "new.md").write_text("n")
    assert docs_diff(a, b) == {"added": ["new.md"], "removed": ["old.md"], "modified": ["chg.md"], "unchanged": ["same.md"]}


def test_render_separates_regression_from_invalidation():
    s = {"old_run": "o", "new_docs": "n", "new_run": "r", "backend": "ollama", "model": "m", "git_commit": "a" * 40, "stage_errors": [],
         "docs_diff": {"added": [], "removed": [], "modified": ["x.md"], "unchanged": []}, "n_compared": 2, "n_old_cases": 4,
         "old_on_compared": {"n": 2, "pass_rate": 1.0, "mean_score": 1.0}, "new_on_compared": {"n": 2, "pass_rate": 0.5, "mean_score": 0.6},
         "old_gaps": [], "new_gaps": [], "counts": {"broke": 1, "fixed": 0, "still_passing": 1, "still_failing": 0, "invalidated": 2, "not_run": 0},
         "verdicts": {"broke": [{"case_id": "a", "type": "answerable", "split": "dev", "question": "q", "category": "retrieval_miss", "why": "w"}],
                      "fixed": [], "still_passing": [], "still_failing": [],
                      "invalidated": [{"case_id": "b", "kind": "facts_gone", "reason": "gone"}, {"case_id": "c", "kind": "refusal_premise_gone", "reason": "now covered", "post_hoc": True}],
                      "not_run": []}}
    md = render_regression(s)
    assert "Regressions (facts still in the documents" in md and "**a**" in md and "retrieval_miss" in md
    assert "Invalidated cases (documents changed - not an agent regression)" in md and "post-hoc" in md
    assert "MOCK" not in md and "one case is worth 50 percentage points" in md


# ---- errors + CLI -----------------------------------------------------------------------------------------------------------------
def test_regression_needs_a_finished_old_run_and_documents(tmp_path):
    with pytest.raises(FactoryError, match="not a finished ForgeAI run"):
        load_old_run(tmp_path)
    (tmp_path / "docs").mkdir()
    with pytest.raises(FactoryError, match="no readable documents"):
        run_regression(Path(__file__).parent.parent / "runs" / "_smoke_mock" / "rehearsal_it", tmp_path / "docs", tmp_path / "o", LLM("mock"))


def test_regression_refuses_to_overwrite_without_resume_or_force(old_run, tmp_path):
    regress(old_run, new_docs(tmp_path), tmp_path)
    with pytest.raises(FactoryError, match="--resume"):
        regress(old_run, new_docs(tmp_path, name="again"), tmp_path)
    s = regress(old_run, new_docs(tmp_path, name="again2"), tmp_path, force=True)
    assert s["counts"]["invalidated"] == 0


def test_cli_regress(old_run, tmp_path, capsys):
    out = tmp_path / "cli_reg"
    code = main(["regress", "--old", str(old_run), "--docs", str(new_docs(tmp_path)), "--out", str(out), "--backend", "mock"])
    assert code == 0
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("REGRESSION")][0]
    assert "broke=0" in line and "invalidated=0" in line and (out / "regression.md").exists()
    assert main(["regress", "--old", str(tmp_path / "nope"), "--docs", str(tmp_path), "--backend", "mock"]) == 1
