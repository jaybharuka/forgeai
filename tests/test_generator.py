import json

from conftest import GROUND, REQ

from forgeai import mock_llm
from forgeai.docs import load_documents
from forgeai.generator import (DEFAULT_STYLE, STYLES, derive_retrieval, enforce_prompt, generate_agent,
                               save_agent)
from forgeai.llm import LLM


# ---- retrieval config derived from statistics ---------------------------------
def test_retrieval_config_is_derived_with_rationale(kb_dir):
    r = derive_retrieval(load_documents(kb_dir))
    assert 80 <= r["chunk_size"] <= 240 and r["overlap"] > 0 and 4 <= r["top_k"] <= 8
    assert r["diversify"] is True and r["query_expansions"] == {} and r["min_score"] >= 0
    st = r["stats"]
    assert st["n_docs"] == 2 and st["avg_paragraph_words"] > 0
    for needle in ("chunk_size", "top_k", "overlap", str(st["avg_paragraph_words"]), "min_score"):
        assert needle in r["rationale"]


def test_retrieval_config_scales_with_paragraph_length(tmp_path):
    short = tmp_path / "s"; short.mkdir()
    longd = tmp_path / "l"; longd.mkdir()
    (short / "a.md").write_text("\n\n".join(f"Short rule number {i} applies to all staff members here." for i in range(30)))
    (longd / "a.md").write_text("\n\n".join(" ".join(f"word{j}" for j in range(110)) + "." for i in range(6)))
    assert derive_retrieval(load_documents(longd))["chunk_size"] > derive_retrieval(load_documents(short))["chunk_size"]


def test_retrieval_config_csv_only_corpus(tmp_path):
    (tmp_path / "c.csv").write_text("part_no,description\n" + "\n".join(f"P-{i},thing {i}" for i in range(40)))
    r = derive_retrieval(load_documents(tmp_path))
    assert r["top_k"] >= 5 and r["diversify"] is False and "CSV" in r["rationale"]


# ---- deterministic enforcement -------------------------------------------------
def test_enforce_prompt_appends_everything_the_model_left_out():
    weak = "You are a friendly helper. Be nice."
    out, appended = enforce_prompt(weak, REQ, ["payroll tax"])
    low = out.lower()
    assert set(appended) == {"context_only", "cite_sources", "refuse_gaps", "must_refuse:legal advice",
                             "gap:payroll tax", "escalation"}
    assert "legal advice" in low and "payroll tax" in low and "email hr@example.com" in low
    assert "only from the provided context" in low and "cite the source" in low
    assert out.startswith(weak)  # the model's text is kept, additions come after it


def test_enforce_prompt_only_appends_what_is_missing():
    partial = ("You answer only from the provided context and always cite the source document. "
               "You decline legal advice questions.")
    out, appended = enforce_prompt(partial, REQ, ["payroll tax"])
    assert set(appended) == {"refuse_gaps", "gap:payroll tax", "escalation"} or "refuse_gaps" not in appended
    assert "gap:payroll tax" in appended and "escalation" in appended
    assert "must_refuse:legal advice" not in appended and "context_only" not in appended


def test_conditional_only_does_not_count_as_the_context_only_rule():
    """'answer only WHEN the context states it' is not 'answer only FROM the context'."""
    out, appended = enforce_prompt("Be strict. Answer only when the context clearly states the answer. Cite the source "
                                   "document. Refuse legal advice and payroll tax; Email hr@example.com", REQ, ["payroll tax"])
    assert appended == ["context_only"] and "ONLY from the provided context" in out


def test_enforce_prompt_is_idempotent_on_a_complete_prompt():
    full = ("You answer only from the provided context and always cite the source document. You refuse legal advice "
            "and payroll tax questions and tell the user: Email hr@example.com")
    out, appended = enforce_prompt(full, REQ, ["payroll tax"])
    assert appended == [] and out == full
    again, appended2 = enforce_prompt(enforce_prompt("Hi.", REQ, ["payroll tax"])[0], REQ, ["payroll tax"])
    assert appended2 == []


# ---- generate_agent ------------------------------------------------------------
def test_generate_agent_end_to_end(kb_dir_csv, tmp_path):
    run = tmp_path / "run"
    agent = generate_agent(LLM("mock"), REQ, GROUND, load_documents(kb_dir_csv), run)
    assert set(agent["prompt_candidates"]) == set(STYLES) == {"strict", "helpful", "concise"}
    assert agent["prompt_variant"] == DEFAULT_STYLE == "strict"
    assert agent["system_prompt"] == agent["prompt_candidates"]["strict"]["system_prompt"]
    for c in agent["prompt_candidates"].values():  # every candidate is enforced, not just the default
        assert "payroll tax" in c["system_prompt"].lower() and "email hr@example.com" in c["system_prompt"].lower()
        assert "gap:payroll tax" in c["appended_by_code"] and "must_refuse:legal advice" in c["appended_by_code"]
    assert {p.name for p in (run / "knowledge").iterdir()} == {"leave.md", "travel.md", "catalog.csv"}
    assert set(agent["output_contract"]["required"]) == {"answer", "citations", "refused", "refusal_reason", "assumptions"}
    assert agent["prompt_patches"] == [] and agent["max_tool_calls"] == 3
    assert agent["refusal"]["gap_topics"] == ["payroll tax"] and agent["refusal"]["regex"]
    assert agent["retrieval"]["rationale"] and agent["generation"]["temperature"] is not None
    assert isinstance(agent["tool_decisions"], list) and {d["tool"] for d in agent["tool_decisions"]} >= set(
        ["csv_lookup", "calculator", "weather", "current_date"])
    save_agent(agent, run / "agent_v0.json")
    assert json.loads((run / "agent_v0.json").read_text())["system_prompt"] == agent["system_prompt"]


def test_hr_agent_gets_no_weather_even_if_llm_proposes_it(kb_dir, tmp_path, monkeypatch):
    monkeypatch.setitem(mock_llm.HANDLERS, "generator.tools", lambda m: json.dumps(
        {"tools": [{"name": "weather", "reason": "staff travel a lot"}, {"name": "csv_lookup", "reason": "x"}]}))
    agent = generate_agent(LLM("mock"), REQ, GROUND, load_documents(kb_dir), tmp_path / "run")
    assert agent["tools"] == [] and agent["tool_config"] == {}
    d = {x["tool"]: x for x in agent["tool_decisions"]}
    assert d["weather"]["proposed_by_llm"] and not d["weather"]["attached"]
    assert not d["csv_lookup"]["precondition_ok"]  # no CSV in the docs


def test_procurement_style_agent_attaches_tools_and_records_override(kb_dir_csv, tmp_path, monkeypatch):
    monkeypatch.setitem(mock_llm.HANDLERS, "generator.tools", lambda m: json.dumps({"tools": []}))  # model misses all
    req = {**REQ, "brief": "Spares assistant. Looks up part prices and lead times in the catalogue, computes order "
                           "totals with discounts.", "capabilities": ["calculate totals"]}
    agent = generate_agent(LLM("mock"), req, {"gaps": []}, load_documents(kb_dir_csv), tmp_path / "run")
    assert {"csv_lookup", "calculator"} <= set(agent["tools"]) and "weather" not in agent["tools"]
    assert {"csv_lookup", "calculator"} <= set(agent["tool_overrides"])
    assert agent["tool_config"]["csv_lookup"]["files"] == ["catalog.csv"]


def test_garbage_llm_still_yields_complete_agent(kb_dir, tmp_path):
    llm = LLM("mock", transport=lambda m, j, t, n: ("total nonsense", 1, 1))
    agent = generate_agent(llm, REQ, GROUND, load_documents(kb_dir), tmp_path / "run")
    assert agent["generator_errors"] and all(c["source"] == "fallback" for c in agent["prompt_candidates"].values())
    low = agent["system_prompt"].lower()
    assert "payroll tax" in low and "only from the provided context" in low and "email hr@example.com" in low
