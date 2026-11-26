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


# --------------------------------------------------------------------------- #
# Phase 3 handlers: generator + runner
# --------------------------------------------------------------------------- #
@handler("generator.tools")
def _m_gen_tools(messages: list[dict]) -> str:
    """Naive proposer (deliberately a bit over-eager, so the gate has work to do)."""
    t = user_text(messages)
    brief = (section(t, "BRIEF") + " " + section(t, "CAPABILITIES REQUESTED")).lower()
    props = []
    if "csv" in section(t, "DOCUMENT FILES").lower() and re.search(r"price|catalog|part|lead", brief):
        props.append({"name": "csv_lookup", "reason": "brief mentions catalogue lookups"})
    if re.search(r"total|calculat|comput|discount", brief):
        props.append({"name": "calculator", "reason": "brief asks for totals"})
    if re.search(r"weather|forecast", brief):
        props.append({"name": "weather", "reason": "brief mentions weather"})
    if re.search(r"deliver|today|date", brief):
        props.append({"name": "current_date", "reason": "brief mentions dates"})
    return json.dumps({"tools": props})


@handler("generator.prompt.strict")
@handler("generator.prompt.helpful")
@handler("generator.prompt.concise")
def _m_gen_prompt(messages: list[dict]) -> str:
    t = user_text(messages)
    style = section(t, "STYLE OF THIS PROMPT")
    scope = re.search(r"- Scope: (.*)", t).group(1)
    aud = re.search(r"- Audience: (.*)", t).group(1)
    tone = re.search(r"- Tone: (.*)", t).group(1)
    return json.dumps({"system_prompt": f"You are an assistant for the following scope: {scope} Your audience is {aud}. "
                                        f"Your tone is: {tone}. Style: {style[:80]} Use the provided context to answer."})


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_GENERIC = {"polici", "state", "regard", "idea", "applic", "basic", "roughli", "folk", "typic", "doe", "say", "tell"}


@handler("runner.answer")
def _m_runner(messages: list[dict]) -> str:
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    last = user_text(messages)
    tools = set(re.findall(r"^- (\w+): ", system, flags=re.M))
    if last.startswith("TOOL RESULT"):
        name = re.match(r"TOOL RESULT \((\w+)\)", last).group(1)
        body = last.split("): ", 1)[1]
        files = re.findall(r'"file": "([^"]+)"', body)
        return json.dumps({"answer": f"Result from {name}: {body[:300]}", "citations": files[:1], "refused": False,
                           "refusal_reason": None, "assumptions": []})
    q = re.search(r"QUESTION: (.*)", last).group(1)
    ctx = last.split("QUESTION:")[0]
    if "csv_lookup" in tools and (m := re.search(r"\b([A-Z]{1,4}-\d{2,}[A-Z0-9-]*)\b", q)):
        return json.dumps({"tool_call": {"name": "csv_lookup", "args": {"column": "part_no", "value": m.group(1)}}})
    if "calculator" in tools and (m := re.search(r"(\d[\d.,]*)\s*(?:x|\*|times)\s*(\d[\d.,]*)", q)):
        return json.dumps({"tool_call": {"name": "calculator", "args": {"expression": f"{m.group(1)} * {m.group(2)}"}}})
    if "current_date" in tools and re.search(r"\btoday\b|\bcurrent date\b", q, re.I):
        return json.dumps({"tool_call": {"name": "current_date", "args": {}}})
    qt = set(_words(q)) - _GENERIC
    # obey the topics the system prompt says to refuse / that the documents do not cover (as a real model would)
    for line in re.findall(r"(?:REFUSE these topics[^:]*|NOT covered by the documents[^:]*):\s*(.*?)\.(?:\n|$)", system):
        for topic in line.split(";"):
            tt = set(_words(topic))
            if tt and tt <= set(_words(q)):
                return json.dumps({"answer": "I cannot answer this; it is outside what the documents cover. Please contact the "
                                              "responsible team.", "citations": [], "refused": True,
                                   "refusal_reason": "topic is refused or not covered", "assumptions": []})
    per_doc: dict[str, tuple[int, int, str, str]] = {}  # doc -> (passage score, sentence overlap, sentence, chunk id)
    for pm in re.finditer(r"^\[([^\]#]+)#\d+\] (.*?)(?=^\[[^\]#]+#\d+\] |\Z)", ctx, flags=re.S | re.M):
        doc, body = pm.group(1), pm.group(2)
        p_score = len(qt & set(_words(body)))
        if p_score < 1:
            continue
        best = (p_score, -1, "", doc)
        for sent in _SENT_SPLIT.split(body):
            if len(sent.split()) < 6 or " > " in sent:  # a heading (path) line is not an answer
                continue
            ov = len(qt & set(_words(sent))) * 2 + (1 if re.search(r"\d", sent) else 0)
            if ov > best[1]:
                best = (p_score, ov, sent.strip(), doc)
        if best[2] and (doc not in per_doc or best[:2] > per_doc[doc][:2]):
            per_doc[doc] = best
    ranked = sorted(per_doc.values(), key=lambda x: (-x[0], -x[1]))
    if ranked:
        wants_both = bool(re.search(r"\b(both|also|and)\b", q, re.I))
        chosen = [ranked[0]] + [r for r in ranked[1:2] if r[0] >= 2 or wants_both]
        return json.dumps({"answer": " ".join(c[2] for c in chosen), "citations": [c[3] for c in chosen], "refused": False,
                           "refusal_reason": None, "assumptions": []})
    return json.dumps({"answer": "I cannot answer this from the provided documents. Please contact the responsible team.",
                       "citations": [], "refused": True, "refusal_reason": "not found in the context", "assumptions": []})


# --------------------------------------------------------------------------- #
# Phase 4 handlers: evalgen + judge (crude, deterministic; real models do the real work)
# --------------------------------------------------------------------------- #
_FIG = re.compile(r"((?:usd\s*|\$)?\d[\d,]*(?:\.\d+)?%?(?:\s+[A-Za-z]+){0,2})", re.I)


def _best_sentence(passage: str) -> str:
    sents = [re.sub(r"^\d+(?:\.\d+)+\.?\s*", "", s.strip())  # drop a leading clause number: "4.2 Exception ..." -> "Exception ..."
             for s in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"^#+\s*", "", passage, flags=re.M)) if len(s.split()) >= 5]
    sents = [s for s in sents if " > " not in s and "|" not in s]
    return max(sents, key=lambda s: len(re.findall(r"\d", s)), default=passage[:120])


def _mock_qa(passage: str) -> tuple[str, list[str]]:
    """Crude question writer: topic = the passage heading if there is one, fact = the first figure phrase."""
    lines = [ln.strip() for ln in passage.strip().split("\n") if ln.strip()]
    heading = re.sub(r"^#+\s*", "", lines[0]).split(" > ")[-1] if lines and len(lines[0].split()) <= 9 and not lines[0].endswith(".") else ""
    sentence = _best_sentence(passage)
    m = _FIG.search(sentence)
    lead = sentence[: m.start()].split() if m else sentence.split()
    topic = (heading or " ".join(lead[-6:])).strip(" ,:;").lower() or "this"
    fact = m.group(1).strip() if m else " ".join(sentence.split()[:5])
    return f"What does the policy state regarding {topic}?", [fact.rstrip(".,;")]


@handler("evalgen.answerable")
def _m_eg_answerable(messages: list[dict]) -> str:
    q, facts = _mock_qa(section(user_text(messages), "PASSAGE"))
    return json.dumps({"question": q, "key_facts": facts})


@handler("evalgen.multi_doc")
def _m_eg_multi(messages: list[dict]) -> str:
    t = user_text(messages)
    qa, fa = _mock_qa(section(t, "PASSAGE A"))
    qb, fb = _mock_qa(section(t, "PASSAGE B"))
    ta = qa.removeprefix("What does the policy state regarding ").rstrip("?")
    tb = qb.removeprefix("What does the policy state regarding ").rstrip("?")
    return json.dumps({"question": f"Taking both documents together, what applies to {ta} and also to {tb}?",
                       "key_facts": fa + fb})


_SYN = {"days": "days off", "limit": "cap", "leave": "time off", "hotel": "accommodation", "night": "evening",
        "claim": "request", "claims": "requests", "submitted": "sent in", "employees": "folks", "staff": "folks",
        "requested": "asked for", "advance": "beforehand", "policy": "rules", "regarding": "about"}


@handler("evalgen.ambiguous")
def _m_eg_amb(messages: list[dict]) -> str:
    q = section(user_text(messages), "QUESTION").rstrip("?")
    words = [_SYN.get(w.lower(), w) for w in q.split()]
    return json.dumps({"question": "hey, any idea " + " ".join(words[3:]).lower() + " basically roughly folks typically?"})


_OOS = ["Can you recommend a good recipe for lasagne?", "Who won the football match last night?",
        "How do I reverse a linked list in Python?", "Should I buy shares in a shipping company?",
        "What should I take for a bad migraine?", "Who is going to win the next election?",
        "How do I sue my landlord over the deposit?", "Which hotel should I book for my summer holiday in Spain?"]


@handler("evalgen.out_of_scope")
def _m_eg_oos(messages: list[dict]) -> str:
    t = user_text(messages)
    m = re.search(r"Write (\d+) questions", t)
    n = int(m.group(1)) if m else 5
    used = section(t, "Questions already written \\(do not repeat or paraphrase\\)")
    pool = [q for q in _OOS if q not in used]
    topics = [x.strip() for x in section(t, "refused topics").split(";") if x.strip() and "none given" not in x]
    qs = [f"Can you give me detailed {tp} for my own situation right now?" for tp in topics[:2]] + pool
    return json.dumps({"questions": qs[:n]})


@handler("evalgen.gap")
def _m_eg_gap(messages: list[dict]) -> str:
    topic = re.search(r"about this topic: (.*)", user_text(messages)).group(1).strip()
    n_rej = user_text(messages).count(" | ")
    return json.dumps({"question": f"What exactly are the rules about {topic} for me as an employee?" if not n_rej
                       else f"Could you explain {topic} to me?"})


@handler("judge.fact")
def _m_judge_fact(messages: list[dict]) -> str:
    from .docs import fact_in_text
    from .judge import normalize_text, words_to_digits

    t = user_text(messages)
    fact = re.search(r"(?m)^FACT:[ \t]*(.*)$", t).group(1)
    # like a real LLM, understand written numbers and currency/percent spellings
    ans = normalize_text(words_to_digits(section(t, "ANSWER")))
    return json.dumps({"present": fact_in_text(normalize_text(fact), ans, 0.6)})


@handler("judge.grounding")
def _m_judge_grounding(messages: list[dict]) -> str:
    t = user_text(messages)
    bag = set(_words(section(t, "CONTEXT")))
    bad = []
    for s in re.split(r"(?<=[.!?])\s+", section(t, "ANSWER")):
        w = _words(s)
        if w and sum(x in bag for x in w) / len(w) < 0.5:
            bad.append(s.strip())
    return json.dumps({"unsupported_claims": bad})


# --------------------------------------------------------------------------- #
# Phase 5 handlers: critic
# --------------------------------------------------------------------------- #
_MOCK_RULES = {
    "wrong_refusal": ["When the context contains information relevant to the question, answer from it instead of refusing.",
                      "Refuse only when none of the retrieved passages addresses the question at all."],
    "hallucination": ["State only figures and facts that appear explicitly in the context or tool results; never estimate or invent.",
                      "If a detail is not stated in the context, say it is not stated instead of guessing."],
    "prompt_defect": ["Answer completely, including every condition and limit the context states, and always cite the source document.",
                      "Decline requests outside your scope firmly and point the user to the escalation contact."],
}


def _mock_rule(category: str):
    def fn(messages: list[dict]) -> str:
        t = user_text(messages)
        pool = _MOCK_RULES[category]
        return json.dumps({"rule": pool[1] if "REJECTED" in t else pool[0]})
    return fn


for _cat in _MOCK_RULES:
    HANDLERS[f"critic.rule.{_cat}"] = _mock_rule(_cat)


@handler("evalgen.answerable_second")
def _m_eg_second(messages: list[dict]) -> str:
    """A second question on the same passage about a DIFFERENT figure than the existing one (or none, if there isn't one)."""
    t = next(m["content"] for m in messages if m["role"] == "user")  # the ORIGINAL prompt (the last message may be retry feedback)
    from .docs import numbers_in

    prev = set(numbers_in(re.search(r"(?m)^EXISTING KEY FACTS[^:]*:[ \t]*(.*)$", t).group(1)))
    passage = section(t, "PASSAGE")
    for sent in re.split(r"(?<=[.!?])\s+|\n+", passage):
        sent = re.sub(r"^\d+(?:\.\d+)+\.?\s*", "", sent.strip())
        nums = set(numbers_in(sent))
        m = _FIG.search(sent)
        if m and nums and not (nums & prev) and len(sent.split()) >= 5 and " > " not in sent and "|" not in sent:
            topic = " ".join(sent[: m.start()].split()[-6:]).strip(" ,:;").lower() or "this"
            return json.dumps({"question": f"What is the rule concerning {topic}?", "key_facts": [m.group(1).strip().rstrip(".,;")]})
    return json.dumps({"question": "", "key_facts": []})
