"""Stage 2: turn requirements + groundability into a declarative ``agent.json``.

Principle: the LLM writes prose (the persona/prompt); *code* guarantees
everything that must not depend on a small model's goodwill:

* retrieval parameters are derived from document statistics, with a rationale;
* tools pass the deterministic gate (tools.gate_tools);
* the non-negotiable rules, every must-refuse topic, every groundability gap
  and the escalation text are checked in the finished prompt and *appended* if
  the model left any out (``enforce_prompt``);
* all three prompt variants (strict / helpful / concise) are generated now;
  "strict" is the default, and the Phase-8 tournament merely scores them.

agent.json is self-contained: documents are copied to ``knowledge/`` next to it,
and the runner needs nothing else.
"""
from __future__ import annotations

import json
import re
import shutil
import statistics
from pathlib import Path
from typing import Any

from .fsutil import write_atomic
from .docs import BM25Index, Doc, chunk_documents, paragraph_word_counts, tokenize, numbers_in
from .intake import _record
from .llm import LLM, BudgetExceeded, LLMError, render_prompt
from .tools import TOOLS, build_requester_fields, corpus_info, gate_tools, gate_overrides, tool_catalog

STYLES = {
    "strict": "Strict and conservative. Answer only when the context clearly states the answer; otherwise refuse and "
              "escalate. Prefer refusing over guessing. Short, exact answers with figures and citations.",
    "helpful": "Helpful and complete. Answer fully using everything relevant in the context, explain conditions and "
               "exceptions, and suggest the related policy the user may need - but still never go beyond the context.",
    "concise": "Concise. Answer in one to three sentences with the key figure or rule and the citation. No preamble.",
}
DEFAULT_STYLE = "strict"

OUTPUT_CONTRACT = {
    "type": "object",
    "required": ["answer", "citations", "refused", "refusal_reason", "assumptions"],
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}, "description": "document ids (file names)"},
        "refused": {"type": "boolean"},
        "refusal_reason": {"type": ["string", "null"]},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "additionalProperties": False,
}

# Rules that must be in every prompt.  (id, detector, text appended if the detector fails)
RULES = [
    ("context_only", lambda t: bool(re.search(
        r"\b(?:only|solely|exclusively)\b(?!\s+(?:when|if|unless|once|after))[^.]{0,50}"
        r"\b(?:context|documents?|passages|provided|sources?)\b", t)),
     "Answer ONLY from the provided context (retrieved passages and tool results). Never use outside knowledge."),
    ("cite_sources", lambda t: "cit" in t and ("source" in t or "document" in t),
     "Cite the source document for every answer."),
    ("refuse_gaps", lambda t: bool(re.search(r"refus|decline|cannot answer|can't answer|not able to answer", t)),
     "If the context does not contain the answer, do not guess: refuse politely and escalate."),
]

REFUSAL_REGEX = (r"^\W*(?:i\s+(?:cannot|can't|can\s+not|am\s+unable|am\s+not\s+able|could\s+not|couldn't|do\s+not\s+have|don't\s+have)"
                 r"|sorry|unfortunately|i'm\s+unable|there\s+is\s+no\s+(?:information|mention)"
                 r"|(?:this|that|the)\b[^.]{0,80}\b(?:is|are)\s+not\s+(?:covered|available|addressed|specified|included)"
                 r"|not\s+(?:covered|found|available)\s+in)")


# --------------------------------------------------------------------------- #
# retrieval configuration derived from document statistics
# --------------------------------------------------------------------------- #
def corpus_stats(docs: list[Doc]) -> dict:
    text_docs = [d for d in docs if d.kind != "csv"]
    paras = [n for d in text_docs for n in paragraph_word_counts(d)]
    words = sum(d.words for d in text_docs)
    nums = sum(len(numbers_in(d.text)) for d in text_docs)
    return {
        "n_docs": len(docs), "n_text_docs": len(text_docs), "n_csv_docs": len(docs) - len(text_docs),
        "csv_rows": sum(len(d.rows) for d in docs if d.kind == "csv"),
        "text_words": words,
        "avg_paragraph_words": round(statistics.mean(paras), 1) if paras else 0.0,
        "median_paragraph_words": round(statistics.median(paras), 1) if paras else 0.0,
        "numbers_per_100_words": round(100 * nums / words, 1) if words else 0.0,
    }


def _round10(x: float) -> int:
    return int(round(x / 10.0) * 10)


def derive_retrieval(docs: list[Doc]) -> dict:
    """chunk_size / overlap / top_k / min_score / diversify from corpus statistics, plus a rationale."""
    st = corpus_stats(docs)
    why: list[str] = []
    if st["avg_paragraph_words"]:
        cs = max(80, min(240, _round10(2.5 * st["avg_paragraph_words"])))
        why.append(f"{st['n_text_docs']} text document(s), {st['text_words']} words, average paragraph "
                   f"{st['avg_paragraph_words']} words -> chunk_size {cs} (~2.5 paragraphs, so a rule and its figures "
                   "usually share a chunk)")
        if st["numbers_per_100_words"] > 5:
            cs = max(80, cs - 20)
            why.append(f"figure-dense text ({st['numbers_per_100_words']} numbers per 100 words) -> chunk_size reduced "
                       f"to {cs} for precision")
    else:
        cs = 150
        why.append("no prose documents; chunk_size left at the default 150 (CSV rows are one chunk each)")
    ov = max(10, _round10(0.15 * cs))
    why.append(f"overlap {ov} words (~15%) so a fact straddling a boundary is still retrievable whole")
    chunks = chunk_documents(docs, cs, ov)
    n = len(chunks)
    top_k = 4 if n < 60 else 5 if n < 200 else 6
    if st["csv_rows"]:
        top_k = max(top_k, 5)
    if st["n_docs"] >= 3:
        top_k += 1
    top_k = min(top_k, 8)
    why.append(f"{n} chunks in total -> top_k {top_k} (more chunks and more documents need a wider net; the critic "
               "may raise it to 10 if the evals show the target ranks just below the cut)")
    # min_score: a floor of 10% of the median best-score of self-queries, to drop pure noise matches only
    idx = BM25Index(chunks)
    sample = [c for c in chunks if c.kind != "csv_schema"][:: max(1, n // 30)][:30]
    best = [h[0].score for h in (idx.search(" ".join(c.text.split()[:12]), top_k=1) for c in sample) if h]
    min_score = round(0.1 * statistics.median(best), 2) if best else 0.0
    why.append(f"min_score {min_score} = 10% of the median top-1 BM25 score of sample queries: removes noise matches "
               "without hurting recall")
    div = st["n_docs"] > 1
    if div:
        why.append("diversify on: with several documents, the top-k should not all come from one file")
    return {"chunk_size": cs, "overlap": ov, "top_k": top_k, "min_score": min_score, "diversify": div,
            "query_expansions": {}, "stats": st, "rationale": "; ".join(why) + "."}


# --------------------------------------------------------------------------- #
# prompt generation + deterministic enforcement
# --------------------------------------------------------------------------- #
def _mentions(prompt_tokens: set[str], phrase: str) -> bool:
    toks = set(tokenize(phrase))
    return bool(toks) and toks <= prompt_tokens


def enforce_prompt(prompt: str, requirements: dict, gaps: list[str]) -> tuple[str, list[str]]:
    """Append anything non-negotiable the model left out.  Returns (prompt, list of what was appended)."""
    appended: list[str] = []
    lines: list[str] = []
    low = prompt.lower()
    for rid, detect, text in RULES:
        if not detect(low):
            lines.append(text)
            appended.append(rid)
    toks = set(tokenize(prompt))
    escalation = (requirements.get("escalation") or "").strip()
    for kind, topics in (("refuse", requirements.get("must_refuse_topics", [])), ("gap", gaps)):
        missing = [t for t in topics if not _mentions(toks, t)]
        if missing and kind == "refuse":
            lines.append("You must REFUSE these topics (decline politely, do not answer): " + "; ".join(missing) + ".")
            appended += [f"must_refuse:{t}" for t in missing]
        elif missing:
            lines.append("These topics are NOT covered by the documents; never answer them, refuse and escalate: "
                         + "; ".join(missing) + ".")
            appended += [f"gap:{t}" for t in missing]
    if escalation and escalation.lower() not in low:
        lines.append(f"Escalation: when you cannot answer or must refuse, tell the user: {escalation}")
        appended.append("escalation")
    if lines:
        prompt = prompt.rstrip() + "\n\nNON-NEGOTIABLE RULES (added automatically):\n" + "\n".join(f"- {l}" for l in lines)
    return prompt, appended


def fallback_prompt(style: str, req: dict, gaps: list[str]) -> str:
    """Used when the LLM fails to write a prompt: plain, deterministic, still complete."""
    return (f"You are an assistant for this scope: {req.get('scope', 'the provided documents')}. "
            f"Your audience: {req.get('audience', 'general users')}. Tone: {req.get('tone', 'professional')}. "
            f"{STYLES[style]}")


def _bullets(items: list[str]) -> str:
    return "; ".join(items) if items else "(none)"


def generate_prompt_candidates(llm: LLM, req: dict, gaps: list[str], tools: list[str], errors: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for style, guidance in STYLES.items():
        prompt, source = "", "llm"
        try:
            o = llm.json(render_prompt(
                "generator_system_prompt", style_guidance=guidance, scope=req.get("scope", ""),
                audience=req.get("audience", ""), tone=req.get("tone", ""),
                must_answer=_bullets(req.get("must_answer_topics", [])),
                must_refuse=_bullets(req.get("must_refuse_topics", [])), gaps=_bullets(gaps),
                escalation=req.get("escalation", ""), constraints=_bullets(req.get("constraints", [])),
                tools=_bullets(tools)),
                task=f"generator.prompt.{style}",
                validate=lambda o: None if isinstance(o, dict) and len(str(o.get("system_prompt", "")).split()) >= 15
                else "need {'system_prompt': '<at least a few sentences>'}", max_tokens=900)
            prompt = str(o["system_prompt"]).strip()
        except BudgetExceeded:
            raise
        except LLMError as e:
            _record(errors, f"generator.prompt.{style}", e)
            prompt, source = fallback_prompt(style, req, gaps), "fallback"
        final, appended = enforce_prompt(prompt, req, gaps)
        out[style] = {"system_prompt": final, "source": source, "appended_by_code": appended}
    return out


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
def select_tools(llm: LLM, req: dict, docs: list[Doc], errors: list[dict]) -> tuple[list[str], list[dict], dict]:
    corpus = corpus_info(docs)
    proposals: list = []
    try:
        o = llm.json(render_prompt("generator_tools", catalog=json.dumps(tool_catalog(list(TOOLS)), indent=1),
                                   brief=req.get("brief", ""), capabilities=_bullets(req.get("capabilities", [])),
                                   files=", ".join(corpus["doc_ids"])),
                     task="generator.tools",
                     validate=lambda o: None if isinstance(o, dict) and isinstance(o.get("tools"), list)
                     else "need {'tools': [...]}")
        proposals = o["tools"]
    except BudgetExceeded:
        raise
    except LLMError as e:
        _record(errors, "generator.tools", e)  # no proposals: the gate's override can still attach clear needs
    answers = req.get("interview", [])
    fields = build_requester_fields(req.get("brief", ""), req.get("must_answer_topics"), req.get("capabilities"), answers)
    attached, decisions = gate_tools(proposals, corpus, fields)
    config = {}
    for name in attached:
        config[name] = {"files": corpus["csv_files"]} if name == "csv_lookup" else {}
    return attached, decisions, config


# --------------------------------------------------------------------------- #
# assemble + persist
# --------------------------------------------------------------------------- #
def copy_knowledge(docs: list[Doc], run_dir: Path) -> None:
    kdir = run_dir / "knowledge"
    kdir.mkdir(parents=True, exist_ok=True)
    for d in docs:
        shutil.copy2(d.path, kdir / d.doc_id)


def generate_agent(llm: LLM, req: dict, ground: dict | None, docs: list[Doc], run_dir: str | Path,
                   errors: list[dict] | None = None) -> dict:
    """Build the full agent definition and copy ``knowledge/`` into the run folder."""
    run = Path(run_dir)
    errors = errors if errors is not None else []
    gaps = list((ground or {}).get("gaps", []))
    tools, decisions, tool_config = select_tools(llm, req, docs, errors)
    candidates = generate_prompt_candidates(llm, req, gaps, tools, errors)
    retrieval = derive_retrieval(docs)
    copy_knowledge(docs, run)
    agent = {
        "format_version": 1,
        "name": (req.get("scope") or "agent")[:80],
        "brief": req.get("brief", ""),
        "system_prompt": candidates[DEFAULT_STYLE]["system_prompt"],
        "prompt_variant": DEFAULT_STYLE,
        "prompt_candidates": candidates,
        "prompt_patches": [],
        "retrieval": retrieval,
        "tools": tools,
        "tool_config": tool_config,
        "tool_decisions": decisions,
        "tool_overrides": [d["tool"] for d in gate_overrides(decisions)],
        "max_tool_calls": 3,
        "output_contract": OUTPUT_CONTRACT,
        "generation": {"temperature": 0.1, "max_tokens": 600, "seed": llm.seed},
        "refusal": {"escalation": req.get("escalation", ""), "gap_topics": gaps,
                    "must_refuse_topics": req.get("must_refuse_topics", []), "regex": REFUSAL_REGEX},
        "knowledge_dir": "knowledge",
        "documents": [{"doc_id": d.doc_id, "kind": d.kind, "words": d.words} for d in docs],
        "requirements_digest": {k: req.get(k) for k in ("scope", "audience", "tone", "must_answer_topics",
                                                         "must_refuse_topics", "capabilities", "escalation")},
        "generator_errors": [e for e in errors if e["stage"].startswith("generator")],
    }
    return agent


def save_agent(agent: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(p, json.dumps(agent, indent=2, ensure_ascii=False))