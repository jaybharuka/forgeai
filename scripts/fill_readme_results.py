#!/usr/bin/env python3
"""Fill the RESULTS block of README.md from the real runs' scorecard.json files.

    python scripts/fill_readme_results.py            # rewrites the block between <!-- RESULTS:START --> and <!-- RESULTS:END -->
    python scripts/fill_readme_results.py --check    # exit 1 if the README block is out of date

Only runs made with a real backend count (``runs/_smoke_mock`` and any run whose backend is "mock" are ignored), and every
row carries the model, the commit and whether the tree was clean, so each number in the README is traceable to a run.
No number is ever typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
ORDER = ["hr", "procurement", "rehearsal_it"]
EMPTY = ("_No real-model runs are committed yet, so there are no results to show. This section is filled from "
         "`runs/*/scorecard.json` by `python scripts/fill_readme_results.py`; no number in this README comes from the mock backend._")


def f(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def rate(a):
    return "n/a" if not a or not a.get("n") else f"{round((a['pass_rate'] or 0) * a['n'])}/{a['n']}"


def load_runs(runs: Path) -> list[tuple[str, dict]]:
    out = []
    for d in sorted((p for p in runs.iterdir() if p.is_dir() and not p.name.startswith("_")), key=lambda p: (ORDER.index(p.name) if p.name in ORDER else 99, p.name)):
        sc = d / "scorecard.json"
        if not sc.exists():
            continue
        data = json.loads(sc.read_text(encoding="utf-8"))
        if data.get("run", {}).get("backend") == "mock" or not data.get("final"):
            continue
        out.append((d.name, data))
    return out


def render(runs: list[tuple[str, dict]]) -> str:
    if not runs:
        return EMPTY
    L = ["| demo | model | commit | cases (dev/holdout) | DEV score (baseline -> final) | holdout score | overall pass | iterations | judge |",
         "|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for name, s in runs:
        r, fin, its, ev, cal = s["run"], s["final"]["scorecard"], s.get("iterations") or [], s["evalset"], s.get("calibration") or {}
        base = (its[0].get("after") or {}) if its else {}
        done = [i for i in its if i["action"] in ("accepted", "reverted")]
        commit = f"`{str(r.get('git_commit', 'unknown'))[:8]}`" + ("*" if r.get("git_dirty") else "")
        L.append(f"| [{name}](runs/{name}/report.md) | `{r['model']}` | {commit} | {ev['total']} ({ev['dev']}/{ev['holdout']}) | "
                 f"{f(base.get('dev'))} -> {f(fin['dev']['mean_score'])} | {f(base.get('holdout'))} -> {f(fin['holdout']['mean_score'])} | "
                 f"{rate(fin['overall'])} | {len(done)} ({sum(1 for i in done if i['action'] == 'reverted')} reverted) | "
                 f"{'reliable' if cal.get('reliable') else 'UNRELIABLE'} ({f(cal.get('agreement'))}) |")
        ov = [d["tool"] for d in (s.get("tool_decisions") or []) if d.get("override")]
        detail.append(f"- **{name}**: tools attached: {', '.join(s.get('tools') or []) or 'none'}"
                      + (f" (gate overrides: {', '.join(ov)})" if ov else "")
                      + f"; groundability gaps: {', '.join((s.get('groundability') or {}).get('gaps') or []) or 'none'}"
                      + f"; stop reason: {s.get('stop_reason')}; remaining failures: {len(s.get('remaining_failures') or [])}"
                      + (f"; eval-set shortfall: {ev['shortfall']}" if ev.get("shortfall") else "")
                      + (f"; {len(s['errors'])} stage error(s)" if s.get("errors") else ""))
    L += ["", *detail, "", "Scores are mean per-case scores in [0, 1] on the auto-generated eval set (see the caveats in each report). "
          "`*` after a commit means the run came from a tree with uncommitted changes."]
    return "\n".join(L)


def fill(readme: Path, runs_dir: Path) -> tuple[str, str]:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"{readme}: RESULTS markers not found")
    a, rest = text.split(START, 1)
    _, b = rest.split(END, 1)
    new = f"{a}{START}\n{render(load_runs(runs_dir))}\n{END}{b}"
    return text, new


def main(argv: list[str]) -> int:
    readme, runs = ROOT / "README.md", ROOT / "runs"
    old, new = fill(readme, runs)
    if "--check" in argv:
        print("README results are up to date" if old == new else "README results are OUT OF DATE")
        return 0 if old == new else 1
    readme.write_text(new, encoding="utf-8")
    print("README RESULTS block updated" if old != new else "README RESULTS block already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
