"""Prompt tournament: pick the best of the generated prompt variants before the critic loop starts.

The generator already wrote all variants (strict / helpful / concise).  Here each is scored on the DEV split
ONLY (cheap mode: no holdout calls, and the holdout is never used for a decision).  Winner = highest DEV mean score;
a tie goes to the earlier variant in the order strict > helpful > concise (so "strict" wins ties).  The winning prompt
becomes the baseline (agent_v0) the loop improves.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Callable

from .fsutil import write_atomic
from .judge import Judge, evaluate
from .llm import LLM
from .runner import Agent

STYLE_ORDER = ["strict", "helpful", "concise"]


def with_prompt(definition: dict, style: str) -> dict:
    d = copy.deepcopy(definition)
    d["system_prompt"] = definition["prompt_candidates"][style]["system_prompt"]
    d["prompt_variant"] = style
    return d


def run_tournament(llm: LLM, run_dir: str | Path, definition: dict, cases: list[dict], judge: Judge, n_candidates: int = 3,
                   log: Callable[[str], None] = print) -> tuple[dict, dict]:
    """Returns (result, definition-with-the-winning-prompt).  ``n_candidates`` takes the first N styles."""
    styles = [s for s in STYLE_ORDER if s in (definition.get("prompt_candidates") or {})][: max(1, n_candidates)]
    dev = [c for c in cases if c.get("split") == "dev"]
    if len(styles) < 2 or not dev:
        raise ValueError(f"nothing to compare ({len(styles)} candidate(s), {len(dev)} DEV case(s))")
    rows = []
    for style in styles:
        log(f"  tournament: scoring '{style}' on {len(dev)} DEV cases")
        ev = evaluate(Agent(with_prompt(definition, style), run_dir, llm), dev, judge)
        sc = ev["scorecard"]["overall"]  # every case here is a DEV case
        cand = definition["prompt_candidates"][style]
        rows.append({"variant": style, "dev_mean_score": sc["mean_score"], "dev_pass_rate": sc["pass_rate"], "n_dev": sc["n"],
                     "prompt_words": len(cand["system_prompt"].split()), "appended_by_code": len(cand.get("appended_by_code", []))})
    best = max(round(r["dev_mean_score"] or 0.0, 4) for r in rows)
    tied = [r["variant"] for r in rows if round(r["dev_mean_score"] or 0.0, 4) == best]
    winner = min(tied, key=STYLE_ORDER.index)  # tie -> strict (then helpful, concise)
    for r in rows:
        r["winner"] = r["variant"] == winner
    result = {"scored_on": "DEV only", "n_dev": len(dev), "candidates": styles, "table": rows, "winner": winner,
              "tie": len(tied) > 1, "tied_variants": tied, "default": "strict",
              "rule": "highest DEV mean score; ties go to strict, then helpful, then concise"}
    write_atomic(Path(run_dir) / "tournament.json", json.dumps(result, indent=2))
    return result, with_prompt(definition, winner)
