from datetime import date

import pytest

from forgeai.tools import (CalcError, ToolContext, build_requester_fields, call_tool, corpus_info,
                           gate_overrides, gate_tools, safe_calculate)


# ---- calculator safety ------------------------------------------------------
@pytest.mark.parametrize("expr,val", [
    ("2 + 3 * 4", 14), ("(1+2)**3", 27), ("10 / 4", 2.5), ("15% * 200", 30.0), ("1,200 * 2", 2400),
    ("round(12.3456, 2)", 12.35), ("max(3, 9) - min(1, 2)", 8), ("17 % 5", 2), ("-3 + +5", 2), ("2^10", 1024),
])
def test_calculator_ok(expr, val):
    assert safe_calculate(expr) == pytest.approx(val)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "open('/etc/passwd')", "().__class__", "[1,2][0]", "lambda: 1",
    "'a' * 3", "x + 1", "2 ** 9999", "9e9 ** 9e9", "1/0", "abs.__call__(1)", "print(1)", "True + 1",
    "(lambda x: x)(1)", "[i for i in range(3)]", "1" * 300, "", "f'{1}'",
])
def test_calculator_rejects_unsafe(expr):
    with pytest.raises(CalcError):
        safe_calculate(expr)


def test_call_tool_never_raises():
    ctx = ToolContext()
    assert call_tool("calculator", {"expression": "__import__('os')"}, ctx)["ok"] is False
    assert call_tool("calculator", "not a dict", ctx)["ok"] is False
    assert call_tool("nope", {}, ctx)["ok"] is False
    assert call_tool("weather", {}, ctx, allowed=["calculator"])["ok"] is False


# ---- date / csv / weather ----------------------------------------------------
def test_current_date_offset():
    ctx = ToolContext(today=date(2026, 1, 30))
    r = call_tool("current_date", {"offset_days": 5}, ctx)["result"]
    assert r["date"] == "2026-02-04" and r["weekday"] == "Wednesday"
    assert call_tool("current_date", {"offset_days": "abc"}, ctx)["ok"] is False


def test_csv_lookup(tmp_path):
    (tmp_path / "cat.csv").write_text("part_no,description,unit_price_usd\nP-1,Fuel filter,45.5\nP-2,Oil seal,12\n")
    ctx = ToolContext(knowledge_dir=tmp_path)
    r = call_tool("csv_lookup", {"column": "Part No", "value": "p-2"}, ctx)["result"]
    assert r["rows"][0]["row"]["unit_price_usd"] == "12"
    r = call_tool("csv_lookup", {"query": "fuel filter price"}, ctx)["result"]
    assert r["rows"][0]["row"]["part_no"] == "P-1"
    assert call_tool("csv_lookup", {"column": "nope", "value": "x"}, ctx)["ok"] is False


def test_weather_uses_injected_http():
    def fake(url, params):
        if "geocoding" in url:
            return {"results": [{"name": "Oslo", "country": "Norway", "latitude": 59.9, "longitude": 10.7}]}
        return {"current_weather": {"temperature": 3.1, "windspeed": 12, "weathercode": 3}, "daily": {}}
    r = call_tool("weather", {"location": "Oslo"}, ToolContext(http_get=fake))["result"]
    assert r["temperature_c"] == 3.1 and r["conditions"] == "overcast"


# ---- the gate ----------------------------------------------------------------
HR_BRIEF = ("Build an HR policy assistant for shore staff of a shipping company. It answers questions on annual leave, "
            "travel and expense claims and the code of conduct, and must escalate payroll tax questions to HR.")
PROC_BRIEF = ("Build a ship-spares procurement assistant. It looks up part prices and lead times in the catalogue, "
              "computes order totals with supplier discounts and works out expected delivery dates.")
ALL_TOOLS = [{"name": n, "reason": "seems useful"} for n in ("csv_lookup", "calculator", "weather", "current_date")]


def attached(brief, docs_csv, proposals=ALL_TOOLS, **kw):
    corpus = {"csv_files": ["cat.csv"] if docs_csv else []}
    names, log = gate_tools(proposals, corpus, build_requester_fields(brief, **kw))
    return names, log


def test_hr_brief_gets_no_weather_and_no_csv():
    names, log = attached(HR_BRIEF, docs_csv=False)
    assert "weather" not in names and "csv_lookup" not in names
    assert {d["tool"] for d in log} >= {"csv_lookup", "calculator", "weather", "current_date"}  # all decisions logged


def test_procurement_brief_gets_the_right_tools():
    names, _ = attached(PROC_BRIEF, docs_csv=True)
    assert set(names) == {"csv_lookup", "calculator", "current_date"}


def test_precondition_blocks_csv_even_with_signal():
    names, log = attached(PROC_BRIEF, docs_csv=False)
    assert "csv_lookup" not in names
    d = next(x for x in log if x["tool"] == "csv_lookup")
    assert d["need_signals"] and not d["precondition_ok"]


def test_llm_justification_is_never_evidence():
    props = [{"name": "weather", "reason": "the agent should check the weather and forecast and temperature"}]
    names, log = attached(HR_BRIEF, docs_csv=False, proposals=props)
    assert names == []
    assert next(x for x in log if x["tool"] == "weather")["need_signals"] == []


def test_assumed_interview_answers_are_not_requester_words():
    answers = [{"question": "Weather?", "answer": "check the weather forecast", "source": "assumed"}]
    fields = build_requester_fields(HR_BRIEF, answers=answers)
    assert "weather" not in fields["interview_answers"]
    answers[0]["source"] = "requester"
    names, _ = gate_tools(ALL_TOOLS, {"csv_files": []}, build_requester_fields(HR_BRIEF, answers=answers))
    assert "weather" in names  # but if the requester really said it, it is a legitimate need


def test_override_attaches_tools_the_llm_missed():
    """(a) LLM proposes nothing for a procurement brief -> csv_lookup + calculator attached by override."""
    names, log = attached(PROC_BRIEF, docs_csv=True, proposals=[])
    assert {"csv_lookup", "calculator"} <= set(names)
    d = next(x for x in log if x["tool"] == "csv_lookup")
    assert d["decision"] == "attached: gate override (not proposed by LLM)" and d["override"] and not d["proposed_by_llm"]
    assert {x["tool"] for x in gate_overrides(log)} == set(names)
    assert "weather" not in names


def test_override_still_respects_precondition():
    names, log = attached(PROC_BRIEF, docs_csv=False, proposals=[])
    assert "csv_lookup" not in names and not next(x for x in log if x["tool"] == "csv_lookup")["override"]


def test_hr_brief_with_llm_proposed_weather_still_rejected():
    """(b) proposal without any requester signal is rejected, with or without override logic."""
    names, log = attached(HR_BRIEF, docs_csv=False, proposals=[{"name": "weather", "reason": "staff travel"}])
    assert "weather" not in names
    assert not next(x for x in log if x["tool"] == "weather")["override"]


def test_single_weak_signal_not_proposed_is_not_attached():
    """(c) one signal term (repeated or not) is not enough for an override."""
    brief = "HR assistant. Staff ask what the total leave entitlement is; the total depends on grade."
    names, log = attached(brief, docs_csv=False, proposals=[])
    assert "calculator" not in names
    d = next(x for x in log if x["tool"] == "calculator")
    assert len(d["need_signals"]) == 1 and not d["attached"] and "override needs" in d["decision"]
    # ... but the same single signal is enough when the LLM did propose the tool
    names, _ = attached(brief, docs_csv=False, proposals=[{"name": "calculator", "reason": "x"}])
    assert "calculator" in names


def test_distinct_signals_counted_across_fields():
    fields = build_requester_fields("Needs a quote.", capabilities=["compute totals"])
    names, _ = gate_tools([], {"csv_files": []}, fields)
    assert "calculator" in names  # 'quote'... + 'totals'/'compute' from a different field


def test_unknown_tool_rejected():
    _, log = attached(HR_BRIEF, False, proposals=[{"name": "send_email", "reason": "x"}])
    assert any(d["tool"] == "send_email" and not d["attached"] for d in log)


def test_corpus_info():
    class D:  # minimal stand-in
        def __init__(s, i, k): s.doc_id, s.kind = i, k
    assert corpus_info([D("a.pdf", "pdf"), D("b.csv", "csv")])["csv_files"] == ["b.csv"]
