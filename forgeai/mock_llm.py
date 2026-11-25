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


# --------------------------------------------------------------------------- #
# Phase 2 handlers: intake + groundability
# --------------------------------------------------------------------------- #
import json  # noqa: E402
import re  # noqa: E402


def section(text: str, label: str) -> str:
    """Body of a ``LABEL:\n<<<\n...\n>>>`` block or of a ``LABEL: value`` line in a prompt."""
    m = re.search(rf"{label}:\s*\n<<<\n(.*?)\n>>>", text, flags=re.S)
    if m:
        return m.group(1)
    m = re.search(rf"{label}:[ \t]*(.*)", text)
    return m.group(1).strip() if m else ""


def _words(s: str) -> list[str]:
    from .docs import tokenize

    return tokenize(s)


@handler("intake.profile")
def _m_profile(messages: list[dict]) -> str:
    text = section(user_text(messages), "DOCUMENT EXCERPT")
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"^#+\s*", "", text.strip(), flags=re.M))
    heads = [re.sub(r"^#+\s*|^\d+[.)]\s*", "", ln).strip() for ln in text.split("\n")
             if re.match(r"^(#+\s|\d+[.)]\s+[A-Z])", ln.strip())]
    freq: dict[str, int] = {}
    for w in _words(text):
        if not w.isdigit() and len(w) > 3:
            freq[w] = freq.get(w, 0) + 1
    topics = [h for h in heads if len(h.split()) <= 5][:6] or [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:5]]
    return json.dumps({"summary": " ".join(sentences[:2])[:300] or "Document.", "topics": topics or ["general"]})


@handler("intake.questions")
def _m_questions(messages: list[dict]) -> str:
    return json.dumps({"questions": [
        {"field": "audience", "question": "Who will be asking the agent questions?", "default": "Employees of the organisation"},
        {"field": "tone", "question": "What tone should the agent use?", "default": "Professional, clear and concise"},
        {"field": "escalation", "question": "Where should unanswerable questions be sent?",
         "default": "Refer the user to the responsible team"},
    ]})


def _topics_from_brief(brief: str) -> list[str]:
    found: list[str] = []
    for pat in (r"(?:questions? (?:on|about)|covering|regarding|answers? (?:questions )?(?:on|about))\s+([^.]+)",
                r"(?:also|additionally)\s+(?:answer|explain|cover|handle|tell)\s+(?:questions? (?:on|about)\s+)?([^.]+)",
                r"(?:look(?:s)? up|compute(?:s)?|works? out|calculate(?:s)?)\s+([^.]+)"):
        for m in re.finditer(pat, brief, flags=re.I):
            for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1)):
                part = re.sub(r"^(?:the|its|their|any|all)\s+", "", part.strip(" ,;"), flags=re.I)
                part = re.sub(r"\s+(?:questions?|queries)$", "", part, flags=re.I)
                if 1 <= len(part.split()) <= 6 and part.lower() not in {f.lower() for f in found}:
                    found.append(part)
    return found[:8]


@handler("intake.requirements")
def _m_requirements(messages: list[dict]) -> str:
    t = user_text(messages)
    brief = section(t, "BRIEF")
    interview = section(t, "INTERVIEW")

    def ans(field: str, default: str) -> str:
        m = re.search(rf"\[{field}\] Q: .*? \| A: (.*?) \((?:REQUESTER|ASSUMED)\)", interview)
        return m.group(1) if m else default

    topics = _topics_from_brief(brief) or ["general questions"]
    caps = [c for c, kw in (("look up catalogue prices and lead times", r"catalog|price"),
                            ("calculate totals", r"total|discount|calculat|comput"),
                            ("provide delivery dates", r"delivery date|dates?")) if re.search(kw, brief, re.I)]
    return json.dumps({
        "scope": brief.split(".")[0][:200], "audience": ans("audience", "Employees"), "tone": ans("tone", "Professional"),
        "must_answer_topics": topics, "must_refuse_topics": ["legal advice", "topics outside the documents"],
        "capabilities": caps, "escalation": ans("escalation", "Refer the user to the responsible team"),
        "constraints": ["Answer only from the provided documents.", "Cite the source document for every answer."]})


@handler("groundability.verdict")
def _m_verdict(messages: list[dict]) -> str:
    t = user_text(messages)
    topic = re.search(r"TOPIC:[ \t]*(.*)", t).group(1)
    passages = re.findall(r"^\[\d+\] (.*)$", t, flags=re.M)
    terms = list(dict.fromkeys(_words(topic)))
    bag = {w for p in passages for w in _words(p)}
    cov = sum(w in bag for w in terms) / len(terms) if terms else 0
    best = max(passages, key=lambda p: sum(w in set(_words(p)) for w in terms), default="")
    verdict = "yes" if cov >= 0.8 else "partial" if cov >= 0.5 else "no"
    return json.dumps({"verdict": verdict, "evidence": best[:200] if verdict != "no" else ""})
