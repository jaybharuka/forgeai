"""The demo inputs are part of the product: these tests pin the traps they are meant to contain, the tool-gate outcome on the
real briefs, reproducibility of the PDFs, the run script, and that no mock output can pass as a real result."""
import csv
import json
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from pypdf import PdfReader

from forgeai.docs import load_documents
from forgeai.tools import build_requester_fields, corpus_info, gate_tools

BASH = shutil.which("bash") or "bash"  # PATH order: Git bash, not the WSL stub that CreateProcess finds first
ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "demos"
ALL_TOOLS = [{"name": n, "reason": "seems useful for the brief"} for n in ("csv_lookup", "calculator", "weather", "current_date")]


def pdf_text(p: Path) -> str:
    return "\n".join(pg.extract_text() or "" for pg in PdfReader(str(p)).pages)


def corpus_text(demo: str) -> str:
    return "\n".join(pdf_text(p) for p in sorted((DEMOS / demo / "docs").glob("*.pdf")))


def brief(demo: str) -> str:
    return (DEMOS / demo / "brief.txt").read_text()


# ---- layout ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("demo", ["hr", "procurement", "rehearsal_it"])
def test_every_demo_has_brief_docs_sources_and_synthesis(demo):
    d = DEMOS / demo
    assert (d / "brief.txt").read_text().strip() and (d / "SYNTHESIS.md").exists()
    assert list((d / "docs").glob("*.pdf")) and list((d / "source").glob("*.md"))
    s = (d / "SYNTHESIS.md").read_text()
    assert "Claude" in s and "synthetic" in s.lower()                     # says honestly who wrote it and that it is invented
    assert len(load_documents(d / "docs")) >= 2                           # the pipeline's own loader can read every file


def test_hr_and_procurement_have_answers_keyed_by_intake_field_and_rehearsal_has_none():
    fields = {"scope", "audience", "tone", "must_answer_topics", "must_refuse_topics", "capabilities", "escalation", "constraints"}
    for demo in ("hr", "procurement"):
        a = json.loads((DEMOS / demo / "answers.json").read_text())
        assert a and set(a) <= fields and all(isinstance(v, str) and v for v in a.values())
    assert not (DEMOS / "rehearsal_it" / "answers.json").exists()


# ---- HR traps ----------------------------------------------------------------------------------------------------
def test_hr_documents_size_structure_and_table():
    for name in ("leave_policy", "travel_expenses_policy", "code_of_conduct"):
        t = pdf_text(DEMOS / "hr" / "docs" / f"{name}.pdf")
        assert 800 <= len(t.split()) <= 1200, name
        assert re.search(r"(?m)^1\. Purpose", t) and re.search(r"(?m)^\d+\.\d+ ", t)        # numbered sections and clauses
        rows = [l for l in t.splitlines() if " | " in l and "Document HR-" not in l]
        assert len(rows) >= 4, name                                                          # one table, one text line per row


def test_hr_traps_are_present():
    leave, travel, conduct = (pdf_text(DEMOS / "hr" / "docs" / f"{n}.pdf") for n in ("leave_policy", "travel_expenses_policy", "code_of_conduct"))
    allt = leave + travel + conduct
    # synonyms: the documents say "annual leave"; "holidays"/"PTO" only exist as "public holidays"
    assert "annual leave" in leave.lower() and not re.search(r"\bPTO\b|vacation", allt, re.I)
    assert all(m.group(0).lower().startswith("public") for m in re.finditer(r"(?:\w+ )?holidays?", allt, re.I) if m.group(0).lower() != "holiday")
    # exception clause
    assert re.search(r"less than 1 year of service on 31 December may carry over a maximum of 2 days", leave.replace("\n", " "))
    assert re.search(r"Up to 5 unused days", leave.replace("\n", " "))
    # cross-references both ways
    flat_leave, flat_travel = leave.replace("\n", " "), travel.replace("\n", " ")
    assert "Section 7 of the Travel and Expenses Policy" in flat_leave and "Leave Policy (document HR-LV-01)" in flat_travel
    # similar figures that are easy to confuse
    assert "USD 55 for domestic travel and USD 75 for international" in travel.replace("\n", " ")
    assert all(f"{n}" in conduct for n in ("25", "75", "150", "100"))
    # decoys: 'weather' in the docs, 'payroll' in passing (leave 8.1, travel 6.4) - but nothing about payroll tax or salary slips
    assert "weather" in travel.lower() and len(re.findall(r"payroll", allt, re.I)) == 2
    assert not re.search(r"payroll tax|salary slip|payslip|income tax", allt, re.I)


def test_hr_brief_asks_for_the_uncovered_topic_and_mentions_travel_but_not_weather():
    b = brief("hr").lower()
    assert "payroll tax" in b and "salary slip" in b and "business travel" in b
    assert not re.search(r"weather|forecast|temperature|rain", b)


# ---- procurement traps -----------------------------------------------------------------------------------------------
def test_catalogue_shape_and_traps():
    rows = list(csv.DictReader((DEMOS / "procurement" / "docs" / "catalogue.csv").open()))
    assert list(rows[0]) == ["part_no", "description", "equipment", "maker", "unit_price_usd", "lead_time_days", "supplier",
                             "min_order_qty", "stock_status"]
    assert 38 <= len(rows) <= 42 and {r["supplier"] for r in rows} == {"Baltic Marine Supply", "Pacific Engine Parts"}
    parts = [r["part_no"] for r in rows]
    assert {"MP-4410", "MP-4410A", "ME-2210", "ME-2210A"} <= set(parts)                       # look-alike part numbers
    dup = [p for p in set(parts) if parts.count(p) == 2]
    assert dup and all(len({r["unit_price_usd"] for r in rows if r["part_no"] == p}) == 2 for p in dup)     # same part, 2 suppliers, 2 prices
    by_desc: dict[str, set[str]] = {}
    for r in rows:
        by_desc.setdefault(r["description"], set()).add(r["supplier"])
    assert sum(len(s) == 2 for s in by_desc.values()) >= 4                                    # same description from both suppliers
    assert all(float(r["unit_price_usd"]) > 0 and int(r["lead_time_days"]) > 0 and int(r["min_order_qty"]) > 0 for r in rows)
    assert {r["stock_status"] for r in rows} >= {"In stock", "Low stock", "Made to order", "Backorder"}


def test_supplier_terms_are_similar_in_structure_but_differ_in_every_figure():
    bms = pdf_text(DEMOS / "procurement" / "docs" / "terms_baltic_marine_supply.pdf").replace("\n", " ")
    pep = pdf_text(DEMOS / "procurement" / "docs" / "terms_pacific_engine_parts.pdf").replace("\n", " ")
    for t in (bms, pep):
        for needle in ("Volume discount", "Incoterms 2020", "surcharge", "Warranty", "Payment terms", "minimum order quantity"):
            assert needle.lower() in t.lower()
        assert len([l for l in t.split(" | ") if "%" in l]) >= 3                               # a tiered discount table
    assert "FCA Gdansk" in bms and "DAP Singapore" in pep
    assert "12 months" in bms and "18 months" in pep and "30 days net" in bms and "45 days net" in pep
    assert "15%" in bms and "20%" in pep


def test_procurement_brief_has_the_needs_and_the_unsupported_ask():
    b = brief("procurement").lower()
    assert "vessel" in b and "port" in b and "steel" in b and "exchange rate" in b
    assert not re.search(r"weather|forecast|temperature|rain", b)
    assert not re.search(r"steel market|exchange rate|usd/eur", corpus_text("procurement"), re.I)    # genuinely not covered


# ---- the tool gate on the REAL briefs -------------------------------------------------------------------------------------
def gate(demo, proposals):
    docs = load_documents(DEMOS / demo / "docs")
    return gate_tools(proposals, corpus_info(docs), build_requester_fields(brief(demo)))


def test_hr_gets_no_tools_even_if_the_model_proposes_everything():
    names, log = gate("hr", ALL_TOOLS)
    assert names == [] and not any(d["override"] for d in log)
    assert next(d for d in log if d["tool"] == "weather")["need_signals"] == []


@pytest.mark.parametrize("proposals", [[], ALL_TOOLS, [{"name": "weather", "reason": "ports"}]])
def test_procurement_gets_exactly_the_right_tools_whatever_the_model_says(proposals):
    names, log = gate("procurement", proposals)
    assert set(names) == {"csv_lookup", "calculator", "current_date"} and "weather" not in names
    if not proposals:                                                                          # the model missed all three -> overrides, logged
        assert {d["tool"] for d in log if d["override"]} == set(names)


def test_rehearsal_brief_attaches_no_tools():
    assert gate("rehearsal_it", ALL_TOOLS)[0] == []


# ---- reproducibility ---------------------------------------------------------------------------------------------------------
def test_committed_pdfs_match_their_markdown_sources():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_demo_docs.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("ok ") == 7 and "DIFFERS" not in r.stdout


# ---- run_demos.sh -------------------------------------------------------------------------------------------------------------
def run_script(env_extra: dict, timeout=180):
    import os
    env = {**os.environ, "PYTHON": sys.executable, **env_extra}
    return subprocess.run([BASH, (ROOT / "scripts" / "run_demos.sh").as_posix()], capture_output=True, text=True, env=env, cwd=ROOT, timeout=timeout)


class FakeOllama(BaseHTTPRequestHandler):
    models: list[str] = []

    def do_GET(self):
        body = json.dumps({"models": [{"name": m, "model": m} for m in self.models]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def fake_ollama(models):
    FakeOllama.models = models
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_script_says_how_to_start_ollama_or_pull_the_model():
    r = run_script({"OLLAMA_HOST": "http://127.0.0.1:9"})
    assert r.returncode == 2 and "ollama serve" in r.stdout
    srv, host = fake_ollama(["llama3:8b"])
    try:
        r = run_script({"OLLAMA_HOST": host})
        assert r.returncode == 2 and "ollama pull qwen2.5:3b" in r.stdout
        r = run_script({"OLLAMA_HOST": host, "MODEL": "phi3:mini"})
        assert "ollama pull phi3:mini" in r.stdout
    finally:
        srv.shutdown()
    srv, host = fake_ollama(["qwen2.5:3b"])
    try:
        r = run_script({"OLLAMA_HOST": host, "DEMOS": "no_such_demo"})              # preflight passes; nothing to run
        assert r.returncode == 0 and "ollama ok" in r.stdout
    finally:
        srv.shutdown()


def test_script_openai_needs_a_key_and_unknown_backend_is_rejected():
    r = run_script({"BACKEND": "openai", "OPENAI_API_KEY": "", "GROQ_API_KEY": ""})
    assert r.returncode == 2 and "OPENAI_API_KEY" in r.stderr
    assert run_script({"BACKEND": "nope"}).returncode == 2


def test_script_mock_run_is_labelled_unattended_resumable_and_timed(tmp_path):
    out = tmp_path / "smoke"
    env = {"BACKEND": "mock", "OUT_ROOT": str(out), "DEMOS": "rehearsal_it hr", "FORGE_ARGS": "--max-iters 1"}
    r = run_script(env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "MOCK BACKEND" in r.stdout and "wall time per demo" in r.stdout
    assert re.search(r"hr\s+\d+s\s+exit=0", r.stdout) and re.search(r"rehearsal_it\s+\d+s\s+exit=0", r.stdout)
    for d in ("hr", "rehearsal_it"):
        assert "MOCK BACKEND" in (out / d / "report.md").read_text()
    hr = json.loads((out / "hr" / "requirements.json").read_text())
    assert any(i["source"] == "requester" for i in hr["interview"])                          # hr used its answers.json
    it = json.loads((out / "rehearsal_it" / "requirements.json").read_text())
    assert all(i["source"] == "assumed" for i in it["interview"])                            # rehearsal: defaults only
    r2 = run_script(env)                                                                     # --resume: a second run redoes nothing
    assert r2.returncode == 0 and "resumed" in r2.stdout


def test_quick_runs_only_the_rehearsal_demo_with_explicit_three_iterations_and_three_prompts(tmp_path):
    import os
    out = tmp_path / "q"
    env = {**os.environ, "PYTHON": sys.executable, "BACKEND": "mock", "OUT_ROOT": str(out)}
    r = subprocess.run([BASH, (ROOT / "scripts" / "run_demos.sh").as_posix(), "quick"], capture_output=True, text=True, env=env, cwd=ROOT, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert [p.name for p in out.iterdir()] == ["rehearsal_it"] and "################ hr" not in r.stdout
    sc = json.loads((out / "rehearsal_it" / "scorecard.json").read_text())
    assert sc["run"]["max_iters"] == 3 and sc["tournament"]["ran"] and len(sc["tournament"]["table"]) == 3
    assert "--max-iters 3 --candidates 3" in (ROOT / "scripts" / "run_demos.sh").read_text()
    assert run_script({"BACKEND": "mock", "OUT_ROOT": str(tmp_path / "x")}.copy() | {"DEMOS": "none"}).returncode == 0
    bad = subprocess.run([BASH, (ROOT / "scripts" / "run_demos.sh").as_posix(), "bogus"], capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode == 2


# ---- committed runs: mock output can never pass as a result ---------------------------------------------------------------------
def test_committed_runs_are_labelled_and_real_runs_are_not_mock():
    runs = ROOT / "runs"
    for d in sorted(p for p in runs.iterdir() if p.is_dir()):
        sc = json.loads((d / "scorecard.json").read_text()) if (d / "scorecard.json").exists() else None
        if d.name == "_smoke_mock":
            for sub in sorted(p for p in d.iterdir() if p.is_dir()):
                assert "MOCK BACKEND" in (sub / "report.md").read_text(), sub
                assert json.loads((sub / "scorecard.json").read_text())["run"]["backend"] == "mock"
        elif sc:
            assert sc["run"]["backend"] != "mock", f"{d} was produced by the mock backend and must live under runs/_smoke_mock/"
            assert sc["run"]["git_commit"] != "unknown" and sc["run"]["git_dirty"] is False, \
                f"{d} must be tied to a commit and produced from a clean tree"
