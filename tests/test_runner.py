import json
import shutil

import pytest
from conftest import GROUND, REQ

from forgeai.cli import format_result, main
from forgeai.docs import load_documents
from forgeai.generator import generate_agent, save_agent
from forgeai.llm import LLM
from forgeai.runner import Agent, enforce_contract, map_citations

IDS = ["leave.md", "travel.md", "catalog.csv"]


def build(kb, run, tools=None, req=REQ):
    agent = generate_agent(LLM("mock"), req, GROUND, load_documents(kb), run)
    if tools is not None:
        agent["tools"] = tools
    save_agent(agent, run / "agent.json")
    return run / "agent.json"


def scripted(replies, seen=None):
    it = iter(replies)

    def transport(messages, json_mode, temp, max_tokens):
        if seen is not None:
            seen.append(messages)
        r = next(it)
        return (r if isinstance(r, str) else json.dumps(r)), 5, 5
    return LLM("mock", transport=transport)


FINAL = {"answer": "25 days", "citations": ["leave.md"], "refused": False, "refusal_reason": None, "assumptions": []}


# ---- self-containment ---------------------------------------------------------
def test_agent_loads_from_a_different_directory_with_only_knowledge(kb_dir, tmp_path, monkeypatch):
    src = tmp_path / "factory_run"
    path = build(kb_dir, src)
    dest = tmp_path / "elsewhere" / "deployed"
    dest.mkdir(parents=True)
    shutil.copy(path, dest / "agent.json")
    shutil.copytree(src / "knowledge", dest / "knowledge")
    shutil.rmtree(src)       # the original run, the docs folder and requirements are all gone
    shutil.rmtree(kb_dir)
    monkeypatch.chdir(tmp_path / "elsewhere")
    agent = Agent.load(dest / "agent.json", LLM("mock"))
    res = agent.ask("How many days of annual leave do staff get?")
    assert res["refused"] is False and "25 working days" in res["answer"] and res["citations"] == ["leave.md"]
    assert res["retrieved"][0]["chunk_id"].startswith("leave.md#") and res["tool_calls"] == []
    assert res["contract_valid"] is True


def test_missing_knowledge_or_keys_fail_clearly(kb_dir, tmp_path):
    path = build(kb_dir, tmp_path / "r")
    shutil.rmtree(tmp_path / "r" / "knowledge")
    with pytest.raises(FileNotFoundError):
        Agent.load(path, LLM("mock"))
    with pytest.raises(ValueError, match="missing required keys"):
        Agent({"system_prompt": "x"}, tmp_path, LLM("mock"))


# ---- tools ---------------------------------------------------------------------
def test_agent_without_csv_lookup_cannot_call_it_even_if_asked(kb_dir_csv, tmp_path):
    path = build(kb_dir_csv, tmp_path / "r", tools=[])  # csv in knowledge/, but tool not attached
    seen = []
    llm = scripted([{"tool_call": {"name": "csv_lookup", "args": {"column": "part_no", "value": "P-1001"}}}, FINAL], seen)
    res = Agent.load(path, llm).ask("What does P-1001 cost?")
    assert res["tool_calls"][0]["ok"] is False and "not available" in res["tool_calls"][0]["error"]
    assert "45.5" not in json.dumps(res["tool_calls"])  # the CSV was never read
    assert "- csv_lookup:" not in seen[0][0]["content"] and "no tools" in seen[0][0]["content"]
    assert "not available" in seen[1][-1]["content"]


def test_tool_loop_runs_calculator_and_feeds_result_back(kb_dir, tmp_path):
    path = build(kb_dir, tmp_path / "r", tools=["calculator"])
    seen = []
    llm = scripted([{"tool_call": {"name": "calculator", "args": {"expression": "12 * 45.5"}}},
                    {**FINAL, "answer": "546"}], seen)
    res = Agent.load(path, llm).ask("What is 12 x 45.5?")
    assert res["tool_calls"][0]["ok"] and res["tool_calls"][0]["result"]["result"] == 546
    assert seen[1][-1]["content"].startswith("TOOL RESULT (calculator)") and "546" in seen[1][-1]["content"]
    assert "- calculator:" in seen[0][0]["content"] and res["answer"] == "546"


def test_tool_loop_is_capped_at_three_calls(kb_dir, tmp_path):
    path = build(kb_dir, tmp_path / "r", tools=["calculator"])
    n = []
    call = {"tool_call": {"name": "calculator", "args": {"expression": "1+1"}}}

    def transport(messages, json_mode, temp, max_tokens):
        n.append(messages)
        return json.dumps(call), 1, 1
    res = Agent.load(path, LLM("mock", transport=transport)).ask("loop forever?")
    assert len(res["tool_calls"]) == 3 and len(n) == 4          # 3 executed, then forced to answer
    assert "limit reached" in n[3][-1]["content"].lower()
    assert res["contract_valid"] is False and any("kept calling" in i for i in res["contract_issues"])
    assert res["retrieved"] is not None and "answer" in res


def test_model_answers_after_limit_notice(kb_dir, tmp_path):
    path = build(kb_dir, tmp_path / "r", tools=["calculator"])
    call = {"tool_call": {"name": "calculator", "args": {"expression": "2*2"}}}
    res = Agent.load(path, scripted([call, call, call, FINAL])).ask("q")
    assert len(res["tool_calls"]) == 3 and res["contract_valid"] and res["answer"] == "25 days"


def test_csv_lookup_through_the_loop_with_mock_model(kb_dir_csv, tmp_path):
    path = build(kb_dir_csv, tmp_path / "r", tools=["csv_lookup"])
    res = Agent.load(path, LLM("mock")).ask("What is the price of P-1001?")
    assert res["tool_calls"][0]["ok"] and res["tool_calls"][0]["result"]["rows"][0]["row"]["unit_price_usd"] == "45.5"
    assert res["citations"] == ["catalog.csv"] and res["citations_unretrieved"] == [] and res["contract_valid"]


# ---- contract enforcement ------------------------------------------------------
@pytest.mark.parametrize("raw,valid,invalid,chunks", [
    (["leave.md"], ["leave.md"], [], []),
    (["[leave.md#3]"], ["leave.md"], [], ["leave.md#3"]),
    (["leave"], ["leave.md"], [], []),                                   # file stem
    (["see LEAVE.MD, travel.md p.2"], ["leave.md", "travel.md"], [], []),
    (["travel.md, then leave.md"], ["travel.md", "leave.md"], [], []),   # reading order, not alphabetical
    ("leave.md", ["leave.md"], [], []),                                  # bare string instead of list
    (["leave.md", "made_up.pdf", "HR handbook"], ["leave.md"], ["made_up.pdf", "HR handbook"], []),
    ([], [], [], []),
    (None, [], [], []),
])
def test_map_citations(raw, valid, invalid, chunks):
    assert map_citations(raw, IDS) == (valid, invalid, chunks)


def test_longer_doc_id_is_not_double_mapped():
    ids = ["leave.md", "annual_leave.md"]
    assert map_citations(["annual_leave.md#2"], ids) == (["annual_leave.md"], [], ["annual_leave.md#2"])
    assert map_citations(["leave.md and annual_leave.md"], ids)[0] == ["leave.md", "annual_leave.md"]


def test_invalid_citation_is_flagged_and_contract_invalid():
    r = enforce_contract({**FINAL, "citations": ["leave.md", "ghost.pdf"]}, IDS)
    assert r["citations"] == ["leave.md"] and r["invalid_citations"] == ["ghost.pdf"] and r["contract_valid"] is False


def test_clean_reply_is_valid():
    r = enforce_contract(FINAL, IDS)
    assert r["contract_valid"] and r["contract_issues"] == [] and r["refused"] is False and r["refusal_reason"] is None


def test_refused_flag_is_coerced():
    r = enforce_contract({**FINAL, "refused": "true"}, IDS)
    assert r["refused"] is True and not r["contract_valid"] and r["refusal_reason"]    # reason defaulted
    assert enforce_contract({**FINAL, "refused": "banana"}, IDS)["refused"] is False


@pytest.mark.parametrize("answer", ["I cannot answer that from the documents.", "Sorry, this is not covered.",
                                    "The payroll tax rules are not covered in the provided documents."])
def test_refusal_regex_overrides_refused_false(answer):
    r = enforce_contract({**FINAL, "answer": answer, "citations": []}, IDS)
    assert r["refused"] is True and r["refusal_coerced"] is True and r["contract_valid"] is False


def test_regex_does_not_flag_normal_answers_mentioning_refusal_later():
    r = enforce_contract({**FINAL, "answer": "Staff get 25 days; I cannot grant exceptions here."}, IDS)
    assert r["refused"] is False and r["refusal_coerced"] is False


def test_missing_and_malformed_fields_are_defaulted_and_recorded():
    r = enforce_contract({"answer": "x"}, IDS)
    assert r["contract_valid"] is False and r["citations"] == [] and r["assumptions"] == []
    assert "missing key: citations" in r["contract_issues"] and "missing key: refused" in r["contract_issues"]
    r = enforce_contract(["not", "a", "dict"], IDS)
    assert r["contract_valid"] is False and r["answer"] == ""
    r = enforce_contract({**FINAL, "answer": {"k": 1}, "assumptions": "oops"}, IDS)
    assert r["answer"] == '{"k": 1}' and r["assumptions"] == [] and not r["contract_valid"]


def test_non_refusal_without_citation_violates_contract():
    r = enforce_contract({**FINAL, "citations": []}, IDS)
    assert r["contract_valid"] is False and "non-refusal answer without any citation" in r["contract_issues"]


def test_refusal_may_have_no_citation():
    r = enforce_contract({"answer": "Not available; contact HR.", "citations": [], "refused": True,
                          "refusal_reason": "gap", "assumptions": []}, IDS)
    assert r["contract_valid"] is True and r["refusal_reason"] == "gap"


# ---- robustness + patches + cli --------------------------------------------------
def test_total_llm_failure_still_returns_retrieval_and_tool_calls(kb_dir, tmp_path):
    path = build(kb_dir, tmp_path / "r")
    res = Agent.load(path, LLM("mock", transport=lambda m, j, t, n: ("garbage", 1, 1))).ask("annual leave days?")
    assert res["contract_valid"] is False and res["retrieved"] and res["tool_calls"] == []
    assert any("no usable reply" in i for i in res["contract_issues"])


def test_prompt_patches_reach_the_model(kb_dir, tmp_path):
    path = build(kb_dir, tmp_path / "r")
    d = json.loads(path.read_text())
    d["prompt_patches"] = ["Always state the notice period."]
    path.write_text(json.dumps(d))
    seen = []
    Agent.load(path, scripted([FINAL], seen)).ask("q")
    assert "ADDITIONAL RULES" in seen[0][0]["content"] and "Always state the notice period." in seen[0][0]["content"]


def test_retrieval_respects_agent_config_and_expansions(kb_dir, tmp_path):
    path = build(kb_dir, tmp_path / "r")
    d = json.loads(path.read_text())
    d["retrieval"]["top_k"] = 1
    d["retrieval"]["query_expansions"] = {"holiday": ["annual leave"]}
    path.write_text(json.dumps(d))
    agent = Agent.load(path, LLM("mock"))
    hits = agent.retrieve("holiday allowance?")
    assert len(hits) == 1 and hits[0]["doc_id"] == "leave.md"


def test_format_result_debug_shows_retrieval_and_tools(kb_dir_csv, tmp_path):
    path = build(kb_dir_csv, tmp_path / "r", tools=["csv_lookup"])
    res = Agent.load(path, LLM("mock")).ask("What is the price of P-1001?")
    plain, dbg = format_result(res, False), format_result(res, True)
    assert "-- debug --" not in plain and "-- debug --" in dbg
    assert "score=" in dbg and "tool call 1: csv_lookup" in dbg and "contract_valid=True" in dbg


def test_chat_cli_once_and_repl(kb_dir, tmp_path, capsys, monkeypatch):
    path = build(kb_dir, tmp_path / "r")
    assert main(["chat", str(path), "--backend", "mock", "--once", "How many days of annual leave?", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "[ANSWER]" in out and "retrieved:" in out and "leave.md#" in out
    lines = iter(["How many days of annual leave?", ":debug", "What is the hotel limit?", ":quit"])
    monkeypatch.setattr("builtins.input", lambda p="": next(lines))
    assert main(["chat", str(path), "--backend", "mock"]) == 0
    out = capsys.readouterr().out
    assert "debug on" in out and out.count("-- debug --") == 1
    assert main(["chat", str(tmp_path / "nope.json"), "--backend", "mock"]) == 1
