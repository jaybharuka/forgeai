"""Deterministic stand-in for a real model.

FOR TESTS AND OFFLINE SMOKE RUNS ONLY.  Nothing committed as a "result" may come
from this backend; smoke runs are labelled ``runs/_smoke_mock/``.

Handlers are registered per task name (``@handler("intake.profile")``) and
receive the chat ``messages``; they return the raw reply string.  Later phases
register their handlers next to the code they imitate.  An unknown task gets an
empty JSON object (or "OK") so a stage fails *softly* - exercising the
factory's per-stage error handling.
"""
from __future__ import annotations

from typing import Callable

Handler = Callable[[list[dict]], str]
HANDLERS: dict[str, Handler] = {}


def handler(task: str) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        HANDLERS[task] = fn
        return fn

    return deco


def user_text(messages: list[dict]) -> str:
    """The latest user message (what the handler usually needs to read)."""
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"]
    return ""


def respond(task: str, messages: list[dict], json_mode: bool) -> str:
    fn = HANDLERS.get(task)
    if fn is None:
        return "{}" if json_mode else "OK"
    return fn(messages)
