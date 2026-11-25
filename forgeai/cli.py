"""Command line entry point: ``python -m forgeai <build|chat|eval|regress>``.

``chat`` works now; the other sub-commands are wired up phase by phase and say
so clearly until then.
"""
from __future__ import annotations

import argparse
import sys

from . import __version__

_PENDING = {"build": "Phase 5", "eval": "Phase 4", "regress": "Phase 8"}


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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "chat":
        return cmd_chat(args)
    print(f"`{args.command}` is not implemented yet (arrives in {_PENDING[args.command]}).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
