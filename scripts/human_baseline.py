"""Factory vs hand-written baseline (stretch goal).

Takes a finished run, swaps ONLY the system prompt for one you wrote by hand (retrieval, tools, output contract and
generation settings stay identical, so any difference is the prompt), scores it on the run's own eval set with the same
judge, and writes ``<run>/baseline/baseline_scorecard.json`` plus a side-by-side table.

    python scripts/human_baseline.py --run runs/hr --prompt demos/hr/baseline_prompt.md --backend ollama

The prompt file must be written by a human WITHOUT looking at the eval set (that is the point of the comparison).
It refuses to run while the file still contains the TODO marker.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeai.cli import add_llm_args, llm_from_args  # noqa: E402
from forgeai.fsutil import write_atomic  # noqa: E402
from forgeai.judge import Judge, evaluate  # noqa: E402
from forgeai.runner import Agent  # noqa: E402

TODO_MARKER = "TODO(human)"
SPLITS = ("dev", "holdout", "overall")


def baseline_definition(definition: dict, prompt: str) -> dict:
    """Same agent, hand-written prompt: prompt_patches and the tournament candidates are dropped, everything else kept."""
    d = {k: v for k, v in definition.items() if k not in ("prompt_patches", "prompt_candidates", "optimisation")}
    return {**d, "system_prompt": prompt.strip(), "prompt_patches": [], "prompt_variant": "human_baseline"}


def comparison_table(factory: dict, human: dict) -> str:
    rows = ["| split | n | factory mean | human mean | factory pass | human pass |", "|---|---|---|---|---|---|"]
    for s in SPLITS:
        f, h = factory[s], human[s]
        rows.append(f"| {s} | {f['n']} | {f['mean_score']:.2f} | {h['mean_score']:.2f} | {f['pass_rate']} | {h['pass_rate']} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="finished run folder, e.g. runs/hr")
    p.add_argument("--prompt", required=True, help="your hand-written system prompt (markdown/text)")
    add_llm_args(p)
    args = p.parse_args(argv)
    run, text = Path(args.run), Path(args.prompt).read_text(encoding="utf-8")
    if TODO_MARKER in text or not text.strip():
        print(f"{args.prompt} still contains {TODO_MARKER} (or is empty): write your own system prompt first.", file=sys.stderr)
        return 2
    try:
        definition = json.loads((run / "agent.json").read_text(encoding="utf-8"))
        evalset = json.loads((run / "evalset.json").read_text(encoding="utf-8"))
        factory = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))["final"]["scorecard"]
    except (OSError, ValueError, KeyError) as e:
        print(f"{run} is not a finished run ({e.__class__.__name__}: {e})", file=sys.stderr)
        return 1
    out = run / "baseline"
    if (out / "knowledge").exists():
        shutil.rmtree(out / "knowledge")
    shutil.copytree(run / definition.get("knowledge_dir", "knowledge"), out / "knowledge", dirs_exist_ok=True)
    write_atomic(out / "agent.json", json.dumps(baseline_definition(definition, text), indent=2, ensure_ascii=False))
    llm = llm_from_args(args, log_path=out / "llm_calls.jsonl")
    agent = Agent.load(out / "agent.json", llm)
    ev = evaluate(agent, evalset["cases"], Judge(llm, doc_ids=agent.doc_ids), lambda i, n: print(f"\r{i}/{n}", end="", file=sys.stderr))
    human = ev["scorecard"]
    table = comparison_table(factory, human)
    write_atomic(out / "baseline_scorecard.json", json.dumps({"factory": factory, "human_baseline": human, "backend": args.backend,
                                                              "model": llm.model, "prompt_file": str(args.prompt)}, indent=2))
    write_atomic(out / "comparison.md", table + "\n\nSame retrieval, tools, contract and eval set; only the system prompt differs. "
                 "Small eval set: differences under about 0.1 are noise (see the README's limitations).\n")
    print("\n" + table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
