"""Command line entry point: ``python -m forgeai <build|chat|eval|regress>``.

``chat`` works now; the other sub-commands are wired up phase by phase and say
so clearly until then.
"""
from __future__ import annotations

import argparse
import sys

from . import __version__

_PENDING: dict[str, str] = {}  # sub-commands not implemented yet (none)


def add_llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="ollama", choices=["ollama", "openai", "mock"],
                   help="LLM backend (mock = tests/offline smoke only)")
    p.add_argument("--model", default=None, help="model name (default: FORGE_MODEL or qwen2.5:3b)")
    p.add_argument("--seed", type=int, default=7)


def llm_from_args(args: argparse.Namespace, **kw):
    from .llm import LLM

    return LLM(args.backend, args.model, seed=args.seed, **kw)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forgeai", description="ForgeAI: the agent that builds agents")
    p.add_argument("--version", action="version", version=f"forgeai {__version__}")
    sub = p.add_subparsers(dest="command")
    for name, phase in _PENDING.items():
        sub.add_parser(name, help=f"(arrives in {phase})")
    b = sub.add_parser("build", help="build, test and improve an agent from a brief and a folder of documents")
    b.add_argument("--brief", required=True, help="text file with the one-paragraph brief")
    b.add_argument("--docs", required=True, help="folder of documents (pdf, md, txt, csv, docx)")
    b.add_argument("--out", required=True, help="run folder, e.g. runs/hr")
    b.add_argument("--answers", help="answers.json for the intake questions (keys = field names)")
    b.add_argument("--unattended", action="store_true",
                   help="never read stdin: unanswered questions take their default (answers from --answers are still used)")
    b.add_argument("--checkpoint", action="store_true", help="pause so you can edit requirements.json (ignored if --unattended)")
    b.add_argument("--candidates", type=int, default=3,
                   help="prompt variants scored on DEV before the loop (strict/helpful/concise, first N); 1 = no tournament")
    b.add_argument("--max-iters", type=int, default=3)
    b.add_argument("--budget-tokens", type=int, default=None, help="stop optimising when tokens run out")
    b.add_argument("--budget-seconds", type=float, default=None)
    b.add_argument("--resume", action="store_true", help="continue an interrupted run, skipping finished stages")
    b.add_argument("--force", action="store_true", help="overwrite an existing run folder's artifacts")
    add_llm_args(b)
    e = sub.add_parser("eval", help="evaluate an agent.json on the evalset.json in its folder")
    e.add_argument("agent")
    e.add_argument("--split", choices=["dev", "holdout", "all"], default="all")
    add_llm_args(e)
    r = sub.add_parser("regress", help="rebuild from an old run's requirements on changed documents and report broke/fixed per case")
    r.add_argument("--old", required=True, help="a finished run folder, e.g. runs/hr")
    r.add_argument("--docs", required=True, help="the NEW document folder")
    r.add_argument("--out", help="folder for the rebuilt run + regression report (default: <old>_regress)")
    r.add_argument("--max-iters", type=int, default=3)
    r.add_argument("--candidates", type=int, default=3)
    r.add_argument("--budget-tokens", type=int, default=None)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--force", action="store_true")
    add_llm_args(r)
    c = sub.add_parser("chat", help="chat with any agent.json")
    c.add_argument("agent", help="path to agent.json (its knowledge/ folder must sit next to it)")
    c.add_argument("--debug", action="store_true", help="start with :debug on")
    c.add_argument("--once", metavar="QUESTION", help="ask one question, print the result and exit")
    add_llm_args(c)
    return p


def format_result(res: dict, debug: bool) -> str:
    out = []
    tag = "REFUSED" if res["refused"] else "ANSWER"
    out.append(f"[{tag}] {res['answer'] or '(empty)'}")
    if res["refused"] and res.get("refusal_reason"):
        out.append(f"  reason: {res['refusal_reason']}")
    if res["citations"]:
        out.append("  sources: " + ", ".join(res["citations"]))
    if res.get("assumptions"):
        out.append("  assumptions: " + "; ".join(res["assumptions"]))
    if debug:
        out.append("  -- debug --")
        out.append(f"  contract_valid={res['contract_valid']} issues={res['contract_issues']} "
                   f"refusal_coerced={res['refusal_coerced']} ({res['seconds']}s)")
        out.append("  retrieved:" if res["retrieved"] else "  retrieved: (nothing above min_score)")
        for h in res["retrieved"]:
            snippet = " ".join(h["text"].split())[:110]
            out.append(f"    #{h['rank']} {h['chunk_id']:<28} score={h['score']:<7} {snippet}")
        for i, c in enumerate(res["tool_calls"], 1):
            body = c.get("result") if c["ok"] else c.get("error")
            out.append(f"  tool call {i}: {c['name']}({c['args']}) ok={c['ok']} -> {str(body)[:200]}")
    return "\n".join(out)


def cmd_chat(args: argparse.Namespace) -> int:
    from .runner import Agent

    try:
        agent = Agent.load(args.agent, llm_from_args(args))
    except (OSError, ValueError) as e:
        print(f"cannot load agent: {e}", file=sys.stderr)
        return 1
    debug = args.debug
    if args.once:
        print(format_result(agent.ask(args.once), debug))
        return 0
    print(f"{agent.d.get('name', 'agent')}  |  tools: {', '.join(agent.tools) or 'none'}  |  "
          f"{len(agent.docs)} docs, {len(agent.chunks)} chunks")
    print("Type a question. Commands: :debug (toggle retrieval/tool view), :quit")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in {":q", ":quit", ":exit"}:
            return 0
        if q == ":debug":
            debug = not debug
            print(f"debug {'on' if debug else 'off'}")
            continue
        print(format_result(agent.ask(q), debug))


def cmd_build(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .factory import FactoryError, run_factory
    from .llm import Budget

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = llm_from_args(args, budget=Budget(max_tokens=args.budget_tokens, max_seconds=args.budget_seconds),
                        log_path=out / "llm_calls.jsonl")
    try:
        sc = run_factory(args.brief, args.docs, out, llm, answers_path=args.answers, unattended=args.unattended,
                         checkpoint=args.checkpoint, max_iters=args.max_iters, resume=args.resume, force=args.force,
                         candidates=args.candidates, seed=args.seed)
    except FactoryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0 if sc.get("final") else 3


def cmd_regress(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .factory import FactoryError
    from .llm import Budget
    from .regression import run_regression

    out = Path(args.out) if args.out else Path(str(args.old).rstrip("/\\") + "_regress")
    out.mkdir(parents=True, exist_ok=True)
    llm = llm_from_args(args, budget=Budget(max_tokens=args.budget_tokens), log_path=out / "llm_calls.jsonl")
    try:
        s = run_regression(args.old, args.docs, out, llm, max_iters=args.max_iters, candidates=args.candidates,
                           resume=args.resume, force=args.force, seed=args.seed)
    except FactoryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    c = s["counts"]
    print(f"REGRESSION broke={c['broke']} fixed={c['fixed']} invalidated={c['invalidated']} still_passing={c['still_passing']} "
          f"still_failing={c['still_failing']} | report: {out / 'regression.md'}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from .judge import Judge, evaluate
    from .runner import Agent

    path = Path(args.agent)
    try:
        llm = llm_from_args(args)
        agent = Agent.load(path, llm)
        evalset = json.loads((path.parent / "evalset.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"cannot evaluate: {e}", file=sys.stderr)
        return 1
    cases = [c for c in evalset["cases"] if args.split == "all" or c["split"] == args.split]
    ev = evaluate(agent, cases, Judge(llm, doc_ids=agent.doc_ids), lambda i, n: print(f"\r{i}/{n}", end="", file=sys.stderr))
    print()
    sc = ev["scorecard"]
    for k in ("overall", "dev", "holdout"):
        print(f"{k:8} n={sc[k]['n']:<3} pass_rate={sc[k]['pass_rate']} mean_score={sc[k]['mean_score']}")
    for t, v in sc["by_type"].items():
        print(f"  {t:13} n={v['n']:<3} pass_rate={v['pass_rate']} mean_score={v['mean_score']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "chat":
        return cmd_chat(args)
    if args.command == "build":
        return cmd_build(args)
    if args.command == "eval":
        return cmd_eval(args)
    if args.command == "regress":
        return cmd_regress(args)
    print(f"`{args.command}` is not implemented yet (arrives in {_PENDING[args.command]}).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
