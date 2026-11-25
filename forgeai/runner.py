"""Generic agent runtime: loads ANY ``agent.json`` and answers questions.

Per question:  BM25 retrieval  ->  JSON tool-call loop (at most N calls)  ->
answer in the output contract.  The runner never trusts the model's JSON: the
contract is *enforced deterministically* in ``enforce_contract`` (citations are
mapped to real document ids and unknown ones flagged, the ``refused`` flag is
coerced and cross-checked with a refusal regex, missing fields are defaulted
and recorded).  Every result carries the retrieved chunks and the tool calls,
because the judge and the critic need them to explain a failure.

The only things the runner reads are the definition and the ``knowledge/``
folder next to it - that is what "self-contained" means.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

from .docs import BM25Index, chunk_documents, load_documents
from .generator import REFUSAL_REGEX
from .llm import LLM, LLMError, LLMJSONError, render_prompt
from .tools import TOOLS, ToolContext, call_tool

REQUIRED_KEYS = ("system_prompt", "retrieval", "knowledge_dir")


# --------------------------------------------------------------------------- #
# deterministic contract enforcement
# --------------------------------------------------------------------------- #
def _truthy(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in {"true", "yes", "false", "no"}:
        return v.strip().lower() in {"true", "yes"}
    return None


def map_citations(raw: Any, doc_ids: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Map free-form citations to real doc ids.

    Accepts ``leave.pdf``, ``[leave.pdf#3]``, ``leave`` (file stem), ``see leave.pdf, p.2``.
    Returns (valid doc ids in order, invalid raw strings, cited chunk ids).
    """
    items = raw if isinstance(raw, list) else ([] if raw in (None, "") else [raw])
    by_len = sorted(doc_ids, key=len, reverse=True)
    valid: list[str] = []
    invalid: list[str] = []
    chunks: list[str] = []
    for it in items:
        s = str(it).strip()
        if not s:
            continue
        low = s.lower()
        spans: list[tuple[int, int]] = []  # longest ids claim their text first: "annual_leave.md" is not also "leave.md"
        hits: list[tuple[int, str]] = []
        for d in by_len:
            for m in re.finditer(re.escape(d.lower()), low):
                if not any(m.start() < e and st < m.end() for st, e in spans):
                    spans.append((m.start(), m.end()))
                    hits.append((m.start(), d))
        found = [d for _, d in sorted(hits)]
        if not found:  # fall back to the file stem as a whole word: "leave_policy" -> leave_policy.pdf
            found = [d for d in doc_ids if re.search(rf"(?<![\w.-]){re.escape(Path(d).stem.lower())}(?![\w-])", low)]
        if not found:
            invalid.append(s)
            continue
        for d in found:
            if d not in valid:
                valid.append(d)
            for m in re.finditer(rf"(?<![\w-]){re.escape(d.lower())}#(\d+)", low):
                cid = f"{d}#{m.group(1)}"
                if cid not in chunks:
                    chunks.append(cid)
    return valid, invalid, chunks


def enforce_contract(raw: Any, doc_ids: list[str], refusal_regex: str = REFUSAL_REGEX,
                     fallback_reason: str = "Not covered by the provided documents.") -> dict:
    """Coerce whatever the model produced into the output contract and say what had to be fixed."""
    issues: list[str] = []
    if not isinstance(raw, dict):
        return {"answer": "", "citations": [], "refused": False, "refusal_reason": None, "assumptions": [],
                "contract_valid": False, "contract_issues": ["reply was not a JSON object"],
                "invalid_citations": [], "cited_chunks": [], "refusal_coerced": False}
    for k in ("answer", "citations", "refused", "refusal_reason", "assumptions"):
        if k not in raw:
            issues.append(f"missing key: {k}")
    answer = raw.get("answer", "")
    if not isinstance(answer, str):
        issues.append("answer is not a string")
        answer = json.dumps(answer, ensure_ascii=False) if answer not in (None,) else ""
    answer = answer.strip()
    if not answer:
        issues.append("empty answer")
    if "citations" in raw and not isinstance(raw["citations"], list):
        issues.append("citations is not a list")
    citations, invalid, cited_chunks = map_citations(raw.get("citations"), doc_ids)
    issues += [f"invalid citation: {c!r}" for c in invalid]

    refused = _truthy(raw.get("refused"))
    if refused is None:
        if "refused" in raw:
            issues.append("refused is not a boolean")
        refused = False
    elif not isinstance(raw.get("refused"), bool):
        issues.append("refused is not a boolean")
    coerced = False
    if not refused and answer and re.search(refusal_regex, answer[:240].strip(), flags=re.I):
        refused, coerced = True, True
        issues.append("refused=false but the answer is a refusal (coerced to true by regex)")
    reason = raw.get("refusal_reason")
    reason = None if reason in (None, "") else str(reason).strip()
    if refused and not reason:
        reason = fallback_reason
    if not refused:
        reason = None
        if not citations and not invalid and answer:
            issues.append("non-refusal answer without any citation")
    assumptions = raw.get("assumptions")
    if not isinstance(assumptions, list):
        if "assumptions" in raw:
            issues.append("assumptions is not a list")
        assumptions = []
    assumptions = [str(a) for a in assumptions]
    return {"answer": answer, "citations": citations, "refused": refused, "refusal_reason": reason,
            "assumptions": assumptions, "contract_valid": not issues, "contract_issues": issues,
            "invalid_citations": invalid, "cited_chunks": cited_chunks, "refusal_coerced": coerced}


# --------------------------------------------------------------------------- #
# the agent
# --------------------------------------------------------------------------- #
class Agent:
    def __init__(self, definition: dict, base_dir: str | Path, llm: LLM, today: date | None = None):
        missing = [k for k in REQUIRED_KEYS if k not in definition]
        if missing:
            raise ValueError(f"agent definition is missing required keys: {missing}")
        self.d = definition
        self.base = Path(base_dir)
        seed = (definition.get("generation") or {}).get("seed")
        self.llm = llm.with_seed(seed) if isinstance(seed, int) and seed != llm.seed else llm  # definition's seed wins
        self.knowledge = self.base / definition["knowledge_dir"]
        if not self.knowledge.is_dir():
            raise FileNotFoundError(f"knowledge folder not found: {self.knowledge}")
        self.docs = load_documents(self.knowledge)
        if not self.docs:
            raise ValueError(f"no readable documents in {self.knowledge}")
        self.doc_ids = [d.doc_id for d in self.docs]
        r = definition["retrieval"]
        self.chunks = chunk_documents(self.docs, int(r.get("chunk_size", 180)), int(r.get("overlap", 30)))
        self.index = BM25Index(self.chunks)
        self.tools = [t for t in definition.get("tools", []) if t in TOOLS]
        self.max_calls = int(definition.get("max_tool_calls", 3))
        self.ctx = ToolContext(knowledge_dir=self.knowledge, today=today)

    @classmethod
    def load(cls, path: str | Path, llm: LLM, today: date | None = None) -> "Agent":
        p = Path(path)
        return cls(json.loads(p.read_text(encoding="utf-8")), p.parent, llm, today)

    # -- prompt -------------------------------------------------------------------
    def _tools_block(self) -> str:
        if not self.tools:
            return "TOOLS: you have no tools. Never output a tool_call.\n\n"
        lines = [f"TOOLS: you may call at most {self.max_calls} tools per question. To call one, reply with ONLY:",
                 '{"tool_call": {"name": "<tool name>", "args": {...}}}', "Available tools:"]
        for t in self.tools:
            spec = TOOLS[t].spec()
            lines.append(f"- {spec['name']}: {spec['description']} args: {json.dumps(spec['args'])}")
        lines.append("Use tool results exactly as returned (do not recompute by hand). After a tool result you may "
                     "call another tool or give the final answer.\n\n")
        return "\n".join(lines)

    def system_prompt(self) -> str:
        base = self.d["system_prompt"].rstrip()
        patches = self.d.get("prompt_patches") or []
        if patches:
            base += "\n\nADDITIONAL RULES (learned from evaluation failures):\n" + "\n".join(f"- {p}" for p in patches)
        return base + render_prompt("runner_protocol", tools_block=self._tools_block())

    # -- retrieval ----------------------------------------------------------------
    def retrieve(self, question: str) -> list[dict]:
        r = self.d["retrieval"]
        hits = self.index.search(question, top_k=int(r.get("top_k", 5)), min_score=float(r.get("min_score", 0.0)),
                                 expansions=r.get("query_expansions") or None, diversify=bool(r.get("diversify")))
        return [{"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id, "rank": h.rank, "score": round(h.score, 3),
                 "heading": h.chunk.heading, "text": h.chunk.text} for h in hits]

    # -- the question loop -----------------------------------------------------------
    @staticmethod
    def _as_tool_call(obj: Any) -> tuple[str, Any] | None:
        if not isinstance(obj, dict):
            return None
        tc = obj.get("tool_call")
        if isinstance(tc, dict) and tc.get("name"):
            return str(tc["name"]), tc.get("args", {})
        if "answer" not in obj and obj.get("tool") and isinstance(obj.get("args", {}), dict):
            return str(obj["tool"]), obj.get("args", {})
        return None

    def ask(self, question: str, task: str = "runner.answer") -> dict:
        t0 = time.time()
        retrieved = self.retrieve(question)
        context = "\n\n".join(f"[{h['chunk_id']}] {h['text']}" for h in retrieved) or "(no passages were retrieved)"
        messages = [{"role": "system", "content": self.system_prompt()},
                    {"role": "user", "content": render_prompt("runner_user", context=context, question=question)}]
        gen = self.d.get("generation", {})
        tool_calls: list[dict] = []
        raw: Any = None
        failure = ""
        limit_notice = False
        try:
            for _ in range(self.max_calls + 2):
                if len(tool_calls) >= self.max_calls and not limit_notice:
                    limit_notice = True
                    messages.append({"role": "user", "content": "Tool call limit reached. Give your FINAL ANSWER now "
                                                                "in the required JSON format."})
                obj = self.llm.json(messages=messages, task=task, retries=1, temperature=gen.get("temperature"),
                                    max_tokens=int(gen.get("max_tokens", 600)))
                call = self._as_tool_call(obj)
                if call and len(tool_calls) < self.max_calls:
                    name, args = call
                    res = call_tool(name, args, self.ctx, allowed=self.tools)
                    tool_calls.append({"name": name, "args": args, **res})
                    messages += [{"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
                                 {"role": "user", "content": f"TOOL RESULT ({name}): "
                                                             f"{json.dumps(res, ensure_ascii=False)[:2500]}"}]
                    continue
                if call:
                    failure = "model kept calling tools after the limit"
                else:
                    raw = obj
                break
        except LLMJSONError as e:
            failure = str(e)
        except LLMError as e:
            failure = f"{e.__class__.__name__}: {e}"
        refusal_re = (self.d.get("refusal") or {}).get("regex") or REFUSAL_REGEX
        res = enforce_contract(raw, self.doc_ids, refusal_re)
        if failure:
            res["contract_valid"] = False
            res["contract_issues"] = [f"no usable reply: {failure}"] + res["contract_issues"]
        tool_files: set[str] = set()  # documents legitimately consulted through a tool (csv rows)
        for c in tool_calls:
            if c.get("ok") and isinstance(c.get("result"), dict):
                tool_files |= {r["file"] for r in c["result"].get("rows", []) if isinstance(r, dict) and r.get("file")}
        res["citations_unretrieved"] = [c for c in res["citations"]
                                        if c not in {h["doc_id"] for h in retrieved} and c not in tool_files]
        return {"question": question, **res, "retrieved": retrieved, "tool_calls": tool_calls,
                "seconds": round(time.time() - t0, 2)}
