"""Command-line entry point.

Examples:
  python main.py --topic "quadratic equations" --level IGCSE --count 6
  python main.py --request "8 IB Maths AA SL questions on differentiation, mixed difficulty"
  python main.py --topic "fractions" --level GCSE --auto-approve
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from mathset.pipeline import run_pipeline
from mathset.tools.export_tools import verified_questions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SymTutor: multi-agent maths practice-set generator (Google ADK + SymPy)")
    p.add_argument("--request", help="Free-text request. Overrides --topic/--level/--count.")
    p.add_argument("--topic", default="quadratic equations")
    p.add_argument("--level", default="IGCSE")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--auto-approve", action="store_true", help="Skip the human approval prompt (for evaluation).")
    p.add_argument("--quiet", action="store_true", help="Only print the summary.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    request = args.request or (
        f"Make {args.count} {args.level} practice questions on {args.topic}, "
        f"with mixed difficulty and worked solutions."
    )
    print(f"Request: {request}\n")
    result = asyncio.run(run_pipeline(request, auto_approve=args.auto_approve, verbose=not args.quiet))

    state = result.state
    verification = state.get("verification") or {}
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    guard = state.get("guard") or {}
    print(f"Guardrail: {'allowed' if guard.get('allowed') else 'BLOCKED'} ({guard.get('reason', '')})")
    if guard.get("allowed"):
        planned = len((state.get("plan") or {}).get("items", []))
        print(f"Planned: {planned} | written: {len(state.get('questions') or [])} | "
              f"verified: {len(verified_questions(state))} | "
              f"failed: {sum(1 for r in verification.values() if not r.get('passed'))}")
        print(f"Fix rounds: {state.get('fix_rounds', 0)} | tool calls: {len(result.tool_calls)} | "
              f"tool errors: {len(result.tool_errors)} | time: {result.seconds:.1f}s")
        export = state.get("export")
        print(f"Exported: {export['worksheet'] if export else 'no'}")
    return 0 if guard.get("allowed") is not None else 1


if __name__ == "__main__":
    sys.exit(main())
