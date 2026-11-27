"""LLM access layer: backends, JSON extraction/repair, retries and budgets.

Design notes (defensible choices):

* Three backends behind one tiny interface, ``(messages, json_mode, ...) -> text``:
  ``ollama`` (default, local, ``format=json`` + fixed seed for reproducibility),
  ``openai`` (any OpenAI-compatible endpoint, e.g. Groq, with 429 backoff) and
  ``mock`` (deterministic heuristics in ``mock_llm.py``; tests / offline smoke
  runs ONLY, never used for committed results).
* Small models emit broken JSON all the time, so ``LLM.json`` never trusts a
  reply: it extracts the JSON span, repairs the common defects, runs an optional
  ``validate`` callback and, on failure, *feeds the error back* to the model
  and retries.  Only after the retries are used up does it raise
  ``LLMJSONError`` - which every pipeline stage catches, records and survives.
* A ``Budget`` tracks tokens / seconds / calls per task and raises
  ``BudgetExceeded`` *before* a call that would start over budget.
* Every call is appended to ``llm_calls.jsonl`` so a run is fully auditable.
* Prompts live in ``forgeai/prompts/*.md`` and use ``string.Template``
  (``$var``) so literal JSON braces in the prompt never need escaping.
"""
from __future__ import annotations

import json
import os
import re
import string
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

PROMPT_DIR = Path(__file__).parent / "prompts"


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #
def load_prompt(name: str, prompt_dir: Path | None = None) -> str:
    return ((prompt_dir or PROMPT_DIR) / f"{name}.md").read_text(encoding="utf-8")


def render_prompt(name: str, /, prompt_dir: Path | None = None, **variables: Any) -> str:
    """Render ``prompts/<name>.md``; ``$var`` placeholders, strict (missing var -> KeyError)."""
    tpl = string.Template(load_prompt(name, prompt_dir))
    return tpl.substitute({k: str(v) for k, v in variables.items()})


# --------------------------------------------------------------------------- #
# secrets
# --------------------------------------------------------------------------- #
_SECRET_SHAPES = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{6,}|\bgsk_[A-Za-z0-9]{10,}|\bsk-[A-Za-z0-9_-]{10,}")


def redact(text: str, *secrets: str) -> str:
    """Remove the configured key (if echoed) and anything shaped like an API key / bearer token."""
    for s in secrets:
        if s and len(s) >= 6:
            text = text.replace(s, "[REDACTED]")
    return _SECRET_SHAPES.sub("[REDACTED]", text)


# --------------------------------------------------------------------------- #
# errors + budget
# --------------------------------------------------------------------------- #
class LLMError(RuntimeError):
    """Transport-level failure (network, HTTP status, empty reply)."""


class LLMJSONError(LLMError):
    """The model never produced acceptable JSON within the retry allowance."""


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    """Tracks tokens, LLM seconds and calls, in total and per task."""

    max_tokens: int | None = None
    max_seconds: float | None = None
    max_calls: int | None = None
    tokens: int = 0
    seconds: float = 0.0
    calls: int = 0
    by_task: dict[str, dict[str, float]] = field(default_factory=dict)

    def charge(self, task: str, tokens: int, seconds: float) -> None:
        self.tokens += tokens
        self.seconds += seconds
        self.calls += 1
        t = self.by_task.setdefault(task, {"tokens": 0, "seconds": 0.0, "calls": 0})
        t["tokens"] += tokens
        t["seconds"] += seconds
        t["calls"] += 1

    def check(self, task: str = "") -> None:
        if self.max_tokens is not None and self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"token budget exhausted ({self.tokens}/{self.max_tokens}) before task '{task}'")
        if self.max_seconds is not None and self.seconds >= self.max_seconds:
            raise BudgetExceeded(f"time budget exhausted ({self.seconds:.0f}/{self.max_seconds:.0f}s) before task '{task}'")
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded(f"call budget exhausted ({self.calls}/{self.max_calls}) before task '{task}'")

    @property
    def remaining_tokens(self) -> float:
        return float("inf") if self.max_tokens is None else max(0, self.max_tokens - self.tokens)

    def snapshot(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens, "seconds": round(self.seconds, 2), "calls": self.calls,
            "max_tokens": self.max_tokens, "max_seconds": self.max_seconds, "max_calls": self.max_calls,
            "by_task": {k: {"tokens": v["tokens"], "seconds": round(v["seconds"], 2), "calls": v["calls"]}
                        for k, v in self.by_task.items()},
        }


# --------------------------------------------------------------------------- #
# JSON extraction + repair
# --------------------------------------------------------------------------- #
class JSONError(ValueError):
    pass


_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_SMART = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PYLIT = {"True": "true", "False": "false", "None": "null", "true": "true", "false": "false", "null": "null"}


def _json_span(text: str) -> str:
    """Substring from the first '{' / '[' to its matching close (or to the end if unbalanced)."""
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return text
    i = min(starts)
    depth, in_str, q, j = 0, False, "", i
    while j < len(text):
        c = text[j]
        if in_str:
            if c == "\\":
                j += 2
                continue
            if c == q:
                in_str = False
        elif c in "\"'":
            in_str, q = True, c
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return text[i : j + 1]
        j += 1
    return text[i:]


def repair_json(s: str) -> str:
    """Best-effort fix of typical small-model JSON defects.

    Handles: single quotes, smart quotes, raw newlines inside strings, trailing
    commas, Python literals (True/None), unquoted keys/barewords, and truncated
    output (closes open strings/brackets).  Pure function, one pass.
    """
    s = s.translate(_SMART)
    out: list[str] = []
    stack: list[str] = []
    i, n = 0, len(s)
    in_str, q = False, ""
    while i < n:
        c = s[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                nxt = s[i + 1]
                out.append(nxt if (q == "'" and nxt == "'") else c + nxt)
                i += 2
                continue
            if c == q:
                in_str = False
                out.append('"')
            elif c == "\n":
                out.append("\\n")
            elif c == "\t":
                out.append("\\t")
            elif c == "\r":
                pass
            elif c == '"':
                out.append('\\"')  # only reachable inside a single-quoted string
            else:
                out.append(c)
            i += 1
            continue
        if c in "\"'":
            in_str, q = True, c
            out.append('"')
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
            out.append(c)
        elif c in "}]":
            while out and (out[-1].isspace() or out[-1] == ","):
                out.pop()
            if stack:
                stack.pop()
            out.append(c)
        elif c.isalpha() or c == "_":
            m = _WORD.match(s, i)
            w = m.group(0)
            out.append(_PYLIT[w] if w in _PYLIT else '"%s"' % w)
            i = m.end()
            continue
        else:
            out.append(c)
        i += 1
    if in_str:
        out.append('"')
    while out and (out[-1].isspace() or out[-1] in ",:"):
        if out[-1] == ":":
            out.append(" null")
            break
        out.pop()
    out.extend(reversed(stack))
    return "".join(out)


def extract_json(text: str) -> Any:
    """Parse the first JSON value in ``text`` (fences/prose tolerated, repaired if needed)."""
    if text is None or not str(text).strip():
        raise JSONError("empty reply")
    t = str(text).strip()
    fenced = _FENCE.search(t)
    if fenced:
        t = fenced.group(1).strip()
    span = _json_span(t)
    last: Exception | None = None
    for cand in (t, span, None):
        try:
            obj = json.loads(repair_json(span) if cand is None else cand)
        except (json.JSONDecodeError, ValueError) as e:
            last = e
            continue
        if isinstance(obj, (dict, list)):  # a bare scalar ("x", 3) is never an acceptable reply
            return obj
        last = ValueError("expected a JSON object or array")
    raise JSONError(f"could not parse JSON ({last.__class__.__name__}: {last})") from last


# --------------------------------------------------------------------------- #
# the LLM client
# --------------------------------------------------------------------------- #
Transport = Callable[[list[dict], bool, float, int], tuple[str, int, int]]


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LLM:
    _current_task = ""

    def __init__(
        self,
        backend: str = "ollama",
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        seed: int = 7,
        temperature: float = 0.2,
        budget: Budget | None = None,
        log_path: str | Path | None = None,
        role: str = "main",
        num_ctx: int = 8192,
        timeout: float = 300.0,
        max_http_retries: int = 5,
        transport: Transport | None = None,
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.backend = backend
        self.model = model or self._default_model(backend)
        self.base_url = (base_url or self._default_url(backend)).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY") or ""
        self.seed = seed
        self.temperature = temperature
        self.budget = budget or Budget()
        self.log_path = Path(log_path) if log_path else None
        self.role = role
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.max_http_retries = max_http_retries
        self._transport = transport
        self._session = session or requests
        self._sleep = sleep

    # -- construction helpers ------------------------------------------------
    @staticmethod
    def _default_model(backend: str) -> str:
        env = os.environ.get("FORGE_MODEL")
        if env:
            return env
        return {"ollama": "qwen2.5:3b", "openai": "llama-3.1-8b-instant", "mock": "mock"}.get(backend, "mock")

    @staticmethod
    def _default_url(backend: str) -> str:
        if backend == "ollama":
            return os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if backend == "openai":
            return os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
        return ""

    def judge_variant(self) -> "LLM":
        """Same backend/budget/log, but model from FORGE_JUDGE_MODEL if set.

        Using a different model for judging than for generating reduces
        self-preference bias (a model favouring text written in its own style).
        """
        jm = os.environ.get("FORGE_JUDGE_MODEL")
        return self.with_model(jm or self.model, role="judge")

    def with_model(self, model: str, role: str | None = None) -> "LLM":
        return LLM(
            self.backend, model, base_url=self.base_url, api_key=self.api_key, seed=self.seed,
            temperature=self.temperature, budget=self.budget, log_path=self.log_path,
            role=role or self.role, num_ctx=self.num_ctx, timeout=self.timeout,
            max_http_retries=self.max_http_retries, transport=self._transport,
            session=self._session, sleep=self._sleep,
        )

    def with_seed(self, seed: int) -> "LLM":
        c = self.with_model(self.model)
        c.seed = seed
        return c

    # -- low level ------------------------------------------------------------
    def _post(self, url: str, payload: dict, headers: dict | None = None) -> dict:
        last = ""
        for attempt in range(self.max_http_retries):
            try:
                r = self._session.post(url, json=payload, headers=headers or {}, timeout=self.timeout)
            except requests.RequestException as e:  # connection errors, timeouts
                last = f"{e.__class__.__name__}: {e}"
                self._sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                try:
                    wait = float(r.headers.get("Retry-After", ""))
                except (TypeError, ValueError):
                    wait = min(2 ** (attempt + 1), 60)
                self._sleep(wait)
                continue
            if r.status_code >= 400:
                raise LLMError(redact(f"HTTP {r.status_code} from {url}: {r.text[:300]}", self.api_key))
            try:
                return r.json()
            except ValueError as e:
                raise LLMError(f"non-JSON HTTP body from {url}: {e}") from e
        raise LLMError(f"gave up after {self.max_http_retries} attempts ({last}) calling {url}")

    def _call(self, messages: list[dict], json_mode: bool, temperature: float, max_tokens: int) -> tuple[str, int, int]:
        if self._transport:
            return self._transport(messages, json_mode, temperature, max_tokens)
        if self.backend == "mock":
            from . import mock_llm

            text = mock_llm.respond(self._current_task, messages, json_mode)
            return text, _est_tokens(" ".join(m["content"] for m in messages)), _est_tokens(text)
        if self.backend == "ollama":
            payload = {
                "model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": temperature, "seed": self.seed,
                            "num_predict": max_tokens, "num_ctx": self.num_ctx},
            }
            if json_mode:
                payload["format"] = "json"
            data = self._post(f"{self.base_url}/api/chat", payload)
            text = (data.get("message") or {}).get("content", "")
            return text, int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)
        if self.backend == "openai":
            payload = {"model": self.model, "messages": messages, "temperature": temperature,
                       "max_tokens": max_tokens, "seed": self.seed}
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            data = self._post(f"{self.base_url}/chat/completions", payload, headers)
            try:
                text = data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError) as e:
                raise LLMError(f"unexpected response shape: {str(data)[:200]}") from e
            usage = data.get("usage") or {}
            return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        raise LLMError(f"unknown backend '{self.backend}'")

    def _log(self, rec: dict) -> None:
        if not self.log_path:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                clean = {k: redact(v, self.api_key) if isinstance(v, str) else v for k, v in rec.items()}
                f.write(json.dumps(clean, ensure_ascii=False) + "\n")
        except OSError:
            pass  # logging must never break a run

    # -- public API -------------------------------------------------------------
    def complete(
        self,
        prompt: str | None = None,
        system: str | None = None,
        *,
        messages: list[dict] | None = None,
        task: str = "llm",
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int = 800,
    ) -> str:
        if messages is None:
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt or ""}
            ]
        temp = self.temperature if temperature is None else temperature
        self.budget.check(task)
        self._current_task = task
        t0 = time.time()
        err = None
        text, pin, pout = "", 0, 0
        try:
            text, pin, pout = self._call(messages, json_mode, temp, max_tokens)
        except Exception as e:  # noqa: BLE001 - logged then re-raised
            err = f"{e.__class__.__name__}: {e}"
            raise
        finally:
            dt = time.time() - t0
            if err is None:
                self.budget.charge(task, pin + pout, dt)
            self._log({
                "ts": round(t0, 3), "role": self.role, "task": task, "backend": self.backend,
                "model": self.model, "prompt_tokens": pin, "completion_tokens": pout,
                "seconds": round(dt, 3), "error": err,
                "prompt": json.dumps(messages, ensure_ascii=False)[:6000], "response": text[:6000],
            })
        return text

    def json(
        self,
        prompt: str | None = None,
        system: str | None = None,
        *,
        messages: list[dict] | None = None,
        task: str = "llm.json",
        validate: Callable[[Any], Any] | None = None,
        retries: int = 2,
        temperature: float | None = None,
        max_tokens: int = 900,
    ) -> Any:
        """Ask for JSON; extract + repair; validate; on failure feed the error back and retry.

        ``validate(obj)`` returns None/True when fine, or a string (the error
        message to show the model) / False when not.
        """
        if messages is None:
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt or ""}]
        last_err = "no attempt made"
        for attempt in range(retries + 1):
            text = self.complete(messages=messages, task=task, json_mode=True,
                                 temperature=temperature, max_tokens=max_tokens)
            try:
                obj = extract_json(text)
                verdict = validate(obj) if validate else None
                if verdict is None or verdict is True:
                    return obj
                last_err = verdict if isinstance(verdict, str) else "output failed validation"
            except JSONError as e:
                last_err = str(e)
            messages = messages + [
                {"role": "assistant", "content": text[:2000]},
                {"role": "user", "content": f"Your previous reply was rejected: {last_err}. "
                                            "Reply again with ONLY one valid JSON object, no commentary."},
            ]
        raise LLMJSONError(f"task '{task}': no valid JSON after {retries + 1} attempts ({last_err})")
