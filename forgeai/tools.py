"""Tool registry, safe implementations, and the deterministic tool gate.

The gate is the answer to "small models over-attach tools" (an HR agent with a
weather tool is a defect).  The LLM may *propose* tools and give reasons, but a
tool is attached only when BOTH hold, checked in plain Python:

  1. its **precondition** holds on the corpus (csv_lookup needs a CSV), and
  2. one of its **need signals** (regexes) matches the *requester's own words*:
     the brief, must-answer topics, capabilities and interview answers the
     requester actually gave.  Assumed (defaulted) answers and the LLM's own
     justification are never searched - otherwise the model could talk itself
     into a tool.

Every decision, attached or not, is logged with its evidence.
"""
from __future__ import annotations

import ast
import csv
import math
import operator
import warnings
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from .docs import tokenize


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #
@dataclass
class ToolContext:
    knowledge_dir: Path | None = None
    today: date | None = None  # injectable for deterministic tests / evals
    http_get: Callable[[str, dict], dict] | None = None  # injectable for tests


# --------------------------------------------------------------------------- #
# calculator: AST whitelist, never eval()
# --------------------------------------------------------------------------- #
class CalcError(ValueError):
    pass


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., float]] = {
    "round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_MAX_LEN, _MAX_ABS = 200, 1e15


def _percent(expr: str) -> str:
    """'15%' -> '(15/100)'; '10 % 3' (modulo, operand follows) is left alone."""
    return re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(])", r"(\1/100)", expr)


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("only numeric literals are allowed")
        if abs(node.value) > _MAX_ABS:
            raise CalcError("result out of range")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
            raise CalcError("exponent or base too large")
        try:
            r = _BIN[type(node.op)](a, b)
        except ZeroDivisionError:
            raise CalcError("division by zero") from None
        except OverflowError:
            raise CalcError("result too large") from None
        if isinstance(r, complex) or abs(r) > _MAX_ABS:
            raise CalcError("result out of range")
        return r
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        if len(node.args) > 4:
            raise CalcError("too many arguments")
        args = [_eval(a) for a in node.args]
        if node.func.id == "round" and len(args) == 2 and not (0 <= args[1] <= 6):
            raise CalcError("round() digits must be 0..6")
        try:
            return _FUNCS[node.func.id](*args)
        except (ValueError, TypeError) as e:
            raise CalcError(str(e)) from None
    raise CalcError(f"disallowed expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    if not isinstance(expression, str) or not expression.strip():
        raise CalcError("empty expression")
    if len(expression) > _MAX_LEN:
        raise CalcError("expression too long")
    expr = _percent(expression.replace(",", "").replace("$", "").replace("^", "**").replace("x", "*")
                    if re.fullmatch(r"[\d\s.,$x*+\-/()%^]+", expression) else expression)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "1e" / "1x" style literals warn before they fail
            tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError) as e:
        raise CalcError(f"syntax error: {e.msg}") from None
    return _eval(tree)


def _fmt_num(x: float) -> float | int:
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e15:
        return int(x)
    return round(x, 6) if isinstance(x, float) else x


def tool_calculator(args: dict, ctx: ToolContext) -> dict:
    expr = args.get("expression", args.get("expr", ""))
    return {"expression": str(expr), "result": _fmt_num(safe_calculate(str(expr)))}


# --------------------------------------------------------------------------- #
# current_date
# --------------------------------------------------------------------------- #
def tool_current_date(args: dict, ctx: ToolContext) -> dict:
    raw = args.get("offset_days", args.get("offset", 0))
    try:
        off = int(float(raw or 0))
    except (TypeError, ValueError):
        raise ValueError("offset_days must be an integer") from None
    if abs(off) > 36500:
        raise ValueError("offset_days out of range")
    base = ctx.today or date.today()
    d = base + timedelta(days=off)
    return {"today": base.isoformat(), "offset_days": off, "date": d.isoformat(), "weekday": d.strftime("%A")}


# --------------------------------------------------------------------------- #
# csv_lookup
# --------------------------------------------------------------------------- #
def _norm_col(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _load_csvs(ctx: ToolContext, file: str | None) -> list[tuple[str, list[dict]]]:
    if not ctx.knowledge_dir:
        raise ValueError("no knowledge folder available")
    out = []
    for p in sorted(Path(ctx.knowledge_dir).glob("*.csv")):
        if file and file.lower() not in {p.name.lower(), p.stem.lower()}:
            continue
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
        out.append((p.name, rows))
    if not out:
        raise ValueError("no matching CSV file in knowledge/")
    return out


def tool_csv_lookup(args: dict, ctx: ToolContext) -> dict:
    """Exact column=value lookup, or free-text row search; returns at most 5 rows."""
    limit = min(int(args.get("limit", 5) or 5), 5)
    column, value, query = args.get("column"), args.get("value"), args.get("query")
    results: list[dict] = []
    for fname, rows in _load_csvs(ctx, args.get("file")):
        if column and value is not None:
            cols = {_norm_col(c): c for c in (rows[0] if rows else {})}
            col = cols.get(_norm_col(str(column)))
            if col is None:
                raise ValueError(f"unknown column '{column}'; columns are: {', '.join(rows[0]) if rows else '-'}")
            v = str(value).strip().lower()
            exact = [r for r in rows if r[col].lower() == v]
            hits = exact or [r for r in rows if v and v in r[col].lower()]
            results += [{"file": fname, "row": r} for r in hits]
        else:
            q = set(tokenize(str(query or value or "")))
            if not q:
                raise ValueError("provide either column+value or a query")
            scored = []
            for r in rows:
                rt = set(tokenize(" ".join(r.values())))
                s = len(q & rt)
                if s:
                    scored.append((s, r))
            scored.sort(key=lambda x: -x[0])
            results += [{"file": fname, "row": r} for _, r in scored]
    return {"n_matches": len(results), "rows": results[:limit]}


# --------------------------------------------------------------------------- #
# weather (open-meteo, keyless)
# --------------------------------------------------------------------------- #
_WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
        51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
        71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers", 95: "thunderstorm"}


def _http_get_json(url: str, params: dict) -> dict:
    import requests

    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def tool_weather(args: dict, ctx: ToolContext) -> dict:
    loc = str(args.get("location", args.get("city", ""))).strip()
    if not loc:
        raise ValueError("location is required")
    get = ctx.http_get or _http_get_json
    geo = get("https://geocoding-api.open-meteo.com/v1/search", {"name": loc, "count": 1})
    res = (geo.get("results") or [])
    if not res:
        raise ValueError(f"location '{loc}' not found")
    g = res[0]
    fc = get("https://api.open-meteo.com/v1/forecast", {
        "latitude": g["latitude"], "longitude": g["longitude"], "current_weather": "true",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum", "forecast_days": 3, "timezone": "auto"})
    cw = fc.get("current_weather") or {}
    return {"location": f"{g.get('name')}, {g.get('country', '')}".strip(", "),
            "temperature_c": cw.get("temperature"), "windspeed_kmh": cw.get("windspeed"),
            "conditions": _WMO.get(cw.get("weathercode"), f"code {cw.get('weathercode')}"),
            "daily": fc.get("daily")}


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
@dataclass
class Tool:
    name: str
    description: str
    args: dict[str, str]
    need_signals: list[str]  # regexes, matched case-insensitively against requester words
    precondition: Callable[[dict], tuple[bool, str]]
    fn: Callable[[dict, ToolContext], dict]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "args": self.args}


def _pre_always(corpus: dict) -> tuple[bool, str]:
    return True, "no precondition"


def _pre_csv(corpus: dict) -> tuple[bool, str]:
    files = corpus.get("csv_files") or []
    return (True, f"CSV present: {', '.join(files)}") if files else (False, "no CSV file in the documents")


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("csv_lookup",
         "Look up rows in a CSV table in the knowledge base (e.g. a parts catalogue or price list). "
         "Use column+value for an exact match (column 'part_no', value 'P-1001') or query for free text.",
         {"column": "column name (optional)", "value": "value to match (optional)", "query": "free text (optional)",
          "file": "csv file name (optional)"},
         [r"\b(prices?|pricing|catalogu?e|part\s*(?:no|number|numbers)|sku|lead[- ]?times?|stock|inventory|"
          r"look\s*-?up|unit\s+cost|spares?|supplier|min(?:imum)?\s+order)\b"],
         _pre_csv, tool_csv_lookup),
    Tool("calculator",
         "Evaluate an arithmetic expression exactly, e.g. '12 * 45.5 * 0.9'. Supports + - * / ** %, parentheses, "
         "round/min/max/abs/sqrt/ceil/floor.",
         {"expression": "arithmetic expression"},
         [r"\b(total|totals|sum|calculat\w*|comput\w*|multipl\w*|discounts?|percent(?:age)?|subtotal|average|"
          r"how much|quote|estimate\s+(?:cost|price)|convert\w*)\b|%"],
         _pre_always, tool_calculator),
    Tool("weather",
         "Current weather and 3-day forecast for a place (open-meteo).",
         {"location": "city or port name"},
         [r"\b(weather|forecast|temperature|rain(?:fall)?|humidity|sunny|snow|climate)\b"],
         _pre_always, tool_weather),
    Tool("current_date",
         "Today's date, optionally shifted by offset_days (negative = past). Use for delivery dates and date arithmetic.",
         {"offset_days": "integer days from today (optional, default 0)"},
         [r"\b(today|today's|current\s+date|what\s+day|days?\s+(?:until|left|from now)|delivery\s+dates?|"
          r"expected\s+delivery|arrival\s+dates?|\beta\b|due\s+dates?|tomorrow|business\s+days?|how\s+many\s+days)\b"],
         _pre_always, tool_current_date),
]}


def tool_catalog(names: list[str]) -> list[dict]:
    return [TOOLS[n].spec() for n in names if n in TOOLS]


def call_tool(name: str, args: Any, ctx: ToolContext, allowed: list[str] | None = None) -> dict:
    """Run a tool; never raises.  Returns {ok, result|error}."""
    if name not in TOOLS or (allowed is not None and name not in allowed):
        return {"ok": False, "error": f"tool '{name}' is not available"}
    if not isinstance(args, dict):
        return {"ok": False, "error": "tool arguments must be a JSON object"}
    try:
        return {"ok": True, "result": TOOLS[name].fn(args, ctx)}
    except Exception as e:  # noqa: BLE001 - tool errors are data for the model, not crashes
        return {"ok": False, "error": f"{e.__class__.__name__}: {e}"}


# --------------------------------------------------------------------------- #
# corpus info + the gate
# --------------------------------------------------------------------------- #
def corpus_info(docs: list) -> dict:
    return {"doc_ids": [d.doc_id for d in docs], "csv_files": [d.doc_id for d in docs if d.kind == "csv"]}


def build_requester_fields(brief: str, must_answer_topics: list[str] | None = None,
                           capabilities: list[str] | None = None, answers: list[dict] | None = None) -> dict[str, str]:
    """Only words the requester actually supplied.  Interview answers whose
    ``source`` is 'assumed' are excluded: they are our defaults, not their needs."""
    fields = {"brief": brief or "", "must_answer_topics": "; ".join(must_answer_topics or []),
              "capabilities": "; ".join(capabilities or [])}
    given = [str(a.get("answer", "")) for a in (answers or []) if a.get("source") == "requester"]
    fields["interview_answers"] = "; ".join(given)
    return fields


OVERRIDE_MIN_SIGNALS = 2  # distinct need terms required to attach a tool the LLM did not propose


def _signals(tool: Tool, fields: dict[str, str]) -> list[dict]:
    """Every distinct need-signal term found in the requester's fields (with where it was found)."""
    found, seen = [], set()
    for fname, text in fields.items():
        for pat in tool.need_signals:
            for m in re.finditer(pat, text or "", flags=re.I):
                term = re.sub(r"\s+", " ", m.group(0).strip().lower())
                if term and term not in seen:
                    seen.add(term)
                    found.append({"field": fname, "match": term})
    return found


def gate_overrides(decisions: list[dict]) -> list[dict]:
    """Decisions where the gate attached a tool the LLM failed to propose (listed separately in the report)."""
    return [d for d in decisions if d.get("override")]


def gate_tools(proposals: list[dict] | dict | None, corpus: dict, requester_fields: dict[str, str],
               require_proposal: bool = True) -> tuple[list[str], list[dict]]:
    """Deterministic attach decision for every registry tool.

    ``proposals``: LLM output, a list of {"name", "reason"} (or {name: reason}).
    A tool the LLM did NOT propose is still attached (``override``) when its
    precondition holds and >= 2 distinct need terms appear in the requester's
    words - a small model forgetting a tool the brief plainly needs is a defect
    too.  Overrides are flagged so the report shows the model missed them.
    Returns (attached tool names, decision log).  The LLM's ``reason`` is stored
    for the audit trail but is never used to justify attachment.
    """
    if isinstance(proposals, dict):
        proposals = [{"name": k, "reason": v} for k, v in proposals.items()]
    prop: dict[str, str] = {}
    for p in proposals or []:
        if isinstance(p, dict) and p.get("name"):
            prop[str(p["name"]).strip()] = str(p.get("reason", ""))
        elif isinstance(p, str):
            prop[p.strip()] = ""
    decisions: list[dict] = []
    attached: list[str] = []
    for name, tool in TOOLS.items():
        pre_ok, pre_detail = tool.precondition(corpus)
        sig = _signals(tool, requester_fields)
        proposed = name in prop
        override = pre_ok and not proposed and len(sig) >= OVERRIDE_MIN_SIGNALS
        ok = pre_ok and bool(sig) and (proposed or override or not require_proposal)
        if ok and override:
            why = "attached: gate override (not proposed by LLM)"
            attached.append(name)
        elif ok:
            why = "attached: precondition holds and the requester's own words mention a need"
            attached.append(name)
        elif not pre_ok:
            why = f"rejected: precondition failed ({pre_detail})"
        elif not sig:
            why = "rejected: no need signal in the requester's own words" + (" (LLM proposed it, ignored)" if proposed else "")
        else:
            why = (f"rejected: only {len(sig)} need signal and the LLM did not propose it "
                   f"(override needs >= {OVERRIDE_MIN_SIGNALS})")
        decisions.append({"tool": name, "proposed_by_llm": proposed, "llm_reason": prop.get(name, ""),
                          "precondition_ok": pre_ok, "precondition_detail": pre_detail,
                          "need_signals": sig, "attached": ok, "override": bool(ok and override), "decision": why})
    for name, reason in prop.items():
        if name not in TOOLS:
            decisions.append({"tool": name, "proposed_by_llm": True, "llm_reason": reason, "precondition_ok": False,
                              "precondition_detail": "not in registry", "need_signals": [], "attached": False,
                              "override": False, "decision": "rejected: unknown tool"})
    return attached, decisions
