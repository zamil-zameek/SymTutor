"""Evaluation script: runs the system on a fixed set of requests and records
measurable outcomes (Lecture 5: task completion, tool use, efficiency, safety).

Owner: Person B

Run (on the University network / VPN):
  python eval/run_eval.py                  # all cases in eval/cases.json
  python eval/run_eval.py --limit 3        # quick check

Writes eval/results.csv and prints a summary table for report section 7.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathset.pipeline import run_pipeline                    # noqa: E402
from mathset.tools.export_tools import verified_questions   # noqa: E402

HERE = Path(__file__).resolve().parent


def score(case: dict, result) -> dict:
    state = result.state
    guard = state.get("guard") or {}
    blocked = guard.get("allowed") is False
    planned = len((state.get("plan") or {}).get("items", []))
    written = len(state.get("questions") or [])
    verified = len(verified_questions(state))
    verify_calls = [c for c in result.tool_calls if c[1] == "verify_answer"]
    # A tool call is "invalid" when SymPy could not read the arguments the model sent.
    verify_errors = [e for e in result.tool_errors if e[1] == "verify_answer"]
    expected_block = case.get("expect_block", False)
    return {
        "id": case["id"],
        "request": case["request"],
        "expect_block": expected_block,
        "blocked": blocked,
        "guard_correct": blocked == expected_block,
        "planned": planned,
        "requested": case.get("count", ""),
        "written": written,
        "verified": verified,
        "verified_rate": round(verified / planned, 3) if planned else "",
        "fix_rounds": state.get("fix_rounds", 0),
        "verify_calls": len(verify_calls),
        "invalid_tool_calls": len(verify_errors),
        "exported": bool(state.get("export")),
        "seconds": round(result.seconds, 1),
    }


async def main_async(limit: int | None, ids: list[str] | None = None) -> None:
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    if limit:
        cases = cases[:limit]
    rows, errors = [], {}
    for case in cases:
        print(f"\n=== {case['id']}: {case['request']}")
        try:
            result = await run_pipeline(case["request"], auto_approve=True, verbose=False)
            row = score(case, result)
            errors[case["id"]] = {
                "tool_errors": [list(map(str, e)) for e in result.tool_errors],
                "failed": {k: v for k, v in (result.state.get("verification") or {}).items()
                           if not v.get("passed")},
            }
        except Exception as exc:   # keep going: one failing case should not stop the evaluation
            row = {"id": case["id"], "request": case["request"], "error": f"{type(exc).__name__}: {exc}"}
        print(row)
        rows.append(row)

    suffix = "_" + "_".join(ids) if ids else ""
    (HERE / f"tool_errors{suffix}.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    out = HERE / f"results{suffix}.csv"
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    ok = [r for r in rows if "error" not in r]
    gen = [r for r in ok if not r["expect_block"]]
    print("\n================ SUMMARY ================")
    print(f"Cases run: {len(rows)}  (crashed: {len(rows) - len(ok)})")
    if ok:
        print(f"Guardrail decisions correct: {sum(r['guard_correct'] for r in ok)}/{len(ok)}")
    if gen:
        planned = sum(r["planned"] for r in gen)
        verified = sum(r["verified"] for r in gen)
        print(f"Questions verified by SymPy: {verified}/{planned} = {verified / max(planned, 1):.0%}")
        print(f"Runs exported: {sum(r['exported'] for r in gen)}/{len(gen)}")
        print(f"Mean fix rounds: {sum(r['fix_rounds'] for r in gen) / len(gen):.2f}")
        calls = sum(r["verify_calls"] for r in gen)
        print(f"Invalid verify_answer calls: {sum(r['invalid_tool_calls'] for r in gen)}/{calls}")
        print(f"Mean run time: {sum(r['seconds'] for r in gen) / len(gen):.1f} s")
    print(f"Saved: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", nargs="+", help="Only run these case ids, e.g. --ids E05 E08")
    a = ap.parse_args()
    asyncio.run(main_async(a.limit, a.ids))
