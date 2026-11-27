import pytest
import requests

from forgeai.llm import (LLM, Budget, BudgetExceeded, JSONError, LLMError, LLMJSONError, extract_json,
                         render_prompt, repair_json)


@pytest.mark.parametrize("raw,expected", [
    ('{"a": 1}', {"a": 1}),
    ('Sure! Here it is:\n```json\n{"a": [1, 2]}\n```\nHope that helps', {"a": [1, 2]}),
    ("{'a': 'it\\'s', 'b': True, 'c': None}", {"a": "it's", "b": True, "c": None}),
    ('{"a": 1, "b": [1, 2,],}', {"a": 1, "b": [1, 2]}),
    ('{"a": "line1\nline2"}', {"a": "line1\nline2"}),
    ('{answer: "yes", refused: false}', {"answer": "yes", "refused": False}),
    ('{"a": {"b": [1, 2', {"a": {"b": [1, 2]}}),                    # truncated
    ('{"a": "unterminated', {"a": "unterminated"}),
    ('noise {"x": 1} trailing words', {"x": 1}),
    ("[1, 2, 3]", [1, 2, 3]),
    ('{“a”: “b”}', {"a": "b"}),                    # smart quotes
])
def test_extract_json(raw, expected):
    assert extract_json(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "no json here at all"])
def test_extract_json_failures(raw):
    with pytest.raises(JSONError):
        extract_json(raw)


def test_repair_is_idempotent_on_valid_json():
    import json
    s = '{"a": [1, {"b": "x, y"}], "c": "}"}'
    assert json.loads(repair_json(s)) == json.loads(s)


def scripted(replies):
    """A transport returning scripted replies and recording the messages it saw."""
    seen = []
    it = iter(replies)

    def transport(messages, json_mode, temp, max_tokens):
        seen.append(messages)
        return next(it), 10, 5
    return transport, seen


def test_json_retry_feeds_error_back():
    t, seen = scripted(["not json at all", '{"ok": true}'])
    llm = LLM("mock", transport=t)
    assert llm.json("give json", task="t") == {"ok": True}
    assert len(seen) == 2
    assert "rejected" in seen[1][-1]["content"] and seen[1][-2]["role"] == "assistant"


def test_json_validate_callback_and_exhaustion():
    t, seen = scripted(['{"n": 1}', '{"n": 2}', '{"n": 3}'])
    llm = LLM("mock", transport=t)
    ok = llm.json("p", task="t", validate=lambda o: True if o["n"] == 2 else "n must be 2")
    assert ok == {"n": 2} and "n must be 2" in seen[1][-1]["content"]
    t2, _ = scripted(["x", "y", "z"])
    with pytest.raises(LLMJSONError):
        LLM("mock", transport=t2).json("p", task="t", retries=2)


def test_budget_enforced_and_tracked_per_task():
    t, _ = scripted(["a"] * 10)
    b = Budget(max_calls=2)
    llm = LLM("mock", transport=t, budget=b)
    llm.complete("x", task="stage1")
    llm.complete("x", task="stage2")
    with pytest.raises(BudgetExceeded):
        llm.complete("x", task="stage3")
    assert b.calls == 2 and set(b.by_task) == {"stage1", "stage2"} and b.tokens == 30
    with pytest.raises(BudgetExceeded):
        Budget(max_tokens=5, tokens=5).check("t")


def test_calls_are_logged(tmp_path):
    t, _ = scripted(['{"a":1}'])
    log = tmp_path / "llm_calls.jsonl"
    LLM("mock", transport=t, log_path=log).json("hello", task="intake.profile")
    import json
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["task"] == "intake.profile" and "hello" in rec["prompt"] and rec["completion_tokens"] == 5


def test_mock_backend_unknown_task_degrades_softly():
    assert LLM("mock").json("x", task="no.such.task") == {}


class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._b, self.headers, self.text = status, body or {}, headers or {}, "err"
    def json(self):
        return self._b


class FakeSession:
    def __init__(self, resps):
        self.resps, self.calls = list(resps), 0
    def post(self, url, **kw):
        self.calls += 1
        r = self.resps.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_openai_backoff_on_429_and_connection_errors():
    ok = FakeResp(200, {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
    s = FakeSession([FakeResp(429, headers={"Retry-After": "2"}), requests.ConnectionError("x"), ok])
    sleeps = []
    llm = LLM("openai", "m", base_url="http://x", session=s, sleep=sleeps.append)
    assert llm.complete("q") == "hi"
    assert s.calls == 3 and sleeps[0] == 2.0 and len(sleeps) == 2


def test_http_gives_up_and_surfaces_4xx():
    s = FakeSession([FakeResp(503)] * 3)
    with pytest.raises(LLMError):
        LLM("openai", "m", base_url="http://x", session=s, sleep=lambda x: None, max_http_retries=3).complete("q")
    with pytest.raises(LLMError, match="HTTP 401"):
        LLM("openai", "m", base_url="http://x", session=FakeSession([FakeResp(401)]), sleep=lambda x: None).complete("q")


def test_ollama_payload_has_format_json_and_seed():
    captured = {}
    class S:
        def post(self, url, json=None, **kw):
            captured.update(url=url, **json)
            return FakeResp(200, {"message": {"content": "{}"}, "prompt_eval_count": 4, "eval_count": 2})
    LLM("ollama", "qwen2.5:3b", session=S(), seed=42).json("p", task="t")
    assert captured["format"] == "json" and captured["options"]["seed"] == 42 and captured["url"].endswith("/api/chat")


def test_judge_variant_uses_env_model(monkeypatch):
    monkeypatch.setenv("FORGE_JUDGE_MODEL", "other-model")
    llm = LLM("mock", "main-model")
    j = llm.judge_variant()
    assert j.model == "other-model" and j.budget is llm.budget and j.role == "judge"


def test_render_prompt_template_and_json_braces(tmp_path):
    (tmp_path / "t.md").write_text('Return {"name": "$name", "n": $n}')
    assert render_prompt("t", prompt_dir=tmp_path, name="x", n=3) == 'Return {"name": "x", "n": 3}'
    with pytest.raises(KeyError):
        render_prompt("t", prompt_dir=tmp_path, name="x")


# ---- secrets never reach llm_calls.jsonl or error messages ----------------------------------------------------------------------
class _Resp:
    def __init__(self, status, text):
        self.status_code, self.text, self.headers = status, text, {}

    def json(self):
        raise ValueError("no json")


def test_api_key_echoed_by_the_provider_is_redacted_in_the_error_and_the_log(tmp_path):
    key = "gsk_SECRETSECRETSECRET123456"

    class Sess:
        def post(self, url, json=None, headers=None, timeout=None):
            return _Resp(401, f'{{"error":"Incorrect API key provided: {key}. Authorization: Bearer {key}"}}')

    log = tmp_path / "calls.jsonl"
    llm = LLM("openai", api_key=key, session=Sess(), log_path=log, sleep=lambda s: None)
    with pytest.raises(LLMError) as ei:
        llm.complete("hi", task="t")
    assert key not in str(ei.value)
    assert key not in log.read_text(encoding="utf-8")


def test_key_shaped_strings_in_prompts_and_replies_are_redacted_in_the_log(tmp_path):
    log = tmp_path / "calls.jsonl"
    leak = "sk-abcdefghijklmnopqrstuvwx and gsk_abcdefghijklmnopqrstuvwx and Bearer abc.def-123"
    t = lambda m, j, temp, mt: (f"you said {leak}", 1, 1)  # noqa: E731
    LLM("mock", transport=t, log_path=log).complete(f"my key is {leak}", task="t")
    text = log.read_text(encoding="utf-8")
    assert "abcdefghijklmnopqrstuvwx" not in text and "abc.def-123" not in text
