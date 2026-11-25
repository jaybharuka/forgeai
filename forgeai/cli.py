"""Command line entry point: ``python -m forgeai <build|chat|eval|regress>``.

Sub-commands are wired up phase by phase; unimplemented ones say so clearly
rather than failing obscurely.
"""
from __future__ import annotations

import argparse
import sys

from . import __version__

_PENDING = {
    "build": "Phase 3-5",
    "chat": "Phase 3",
    "eval": "Phase 4",
    "regress": "Phase 8",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forgeai", description="ForgeAI: the agent that builds agents")
    p.add_argument("--version", action="version", version=f"forgeai {__version__}")
    sub = p.add_subparsers(dest="command")
    for name, phase in _PENDING.items():
        sub.add_parser(name, help=f"(arrives in {phase})")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    print(f"`{args.command}` is not implemented yet (arrives in {_PENDING[args.command]}).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
