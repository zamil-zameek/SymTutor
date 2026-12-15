"""Human-approval and export tools used by the Exporter agent.

Owner: Person A

The export tool builds the files from session state itself, so the model
only chooses a title and cannot change question content at export time.
Only questions that SymPy verified are exported.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from google.adk.tools import ToolContext

from mathset.config import OUTPUT_DIR


def verified_questions(state) -> list[dict]:
    verification = state.get("verification") or {}
    return [
        q for q in (state.get("questions") or [])
        if (verification.get(q.get("id")) or {}).get("passed") is True
    ]


def ask_human_approval(summary: str, tool_context: ToolContext) -> dict:
    """Show the teacher a summary of the practice set and ask for approval.

    Args:
        summary: A short summary of the set: topic, number of verified questions,
            difficulty mix, and any questions that failed verification.

    Returns:
        {"approved": bool, "feedback": str}
    """
    if tool_context.state.get("auto_approve"):
        decision = {"approved": True, "feedback": "auto-approved (--auto-approve)"}
    else:
        print("\n" + "=" * 70)
        print("HUMAN REVIEW REQUIRED")
        print("=" * 70)
        print(summary)
        print("-" * 70)
        for q in verified_questions(tool_context.state):
            print(f"[{q.get('id')}] ({q.get('difficulty')}) {q.get('question')}")
            print(f"      answer: {q.get('final_answer')}")
        print("=" * 70)
        reply = input("Approve export? [y/n] (optional comment after the letter): ").strip()
        decision = {
            "approved": reply.lower().startswith("y"),
            "feedback": reply[1:].strip(),
        }
    tool_context.state["human_decision"] = decision
    return decision


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:50] or "practice_set"


def export_worksheet(title: str, tool_context: ToolContext) -> dict:
    """Write the approved worksheet and answer key as Markdown files.

    Only call this after ask_human_approval returned approved = true.

    Args:
        title: The worksheet title, e.g. "IGCSE Quadratic Equations - Practice Set".

    Returns:
        The paths of the files written and how many questions they contain.
    """
    decision = tool_context.state.get("human_decision") or {}
    if not decision.get("approved"):
        return {"status": "error", "error": "Export refused: no human approval recorded."}

    questions = verified_questions(tool_context.state)
    if not questions:
        return {"status": "error", "error": "No verified questions to export."}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = OUTPUT_DIR / f"{_slug(title)}_{stamp}"

    ws = [f"# {title}", "", "Answer all questions. Show your working.", ""]
    key = [f"# {title} - Answer Key", ""]
    for i, q in enumerate(questions, 1):
        ws += [f"**{i}.** {q.get('question')}  _({q.get('difficulty')})_", ""]
        key += [f"## {i}. {q.get('question')}", ""]
        for step in q.get("worked_solution") or []:
            key.append(f"- {step}")
        key += ["", f"**Answer:** {q.get('final_answer')}", ""]

    ws_path = base.with_name(base.name + "_worksheet.md")
    key_path = base.with_name(base.name + "_answers.md")
    ws_path.write_text("\n".join(ws), encoding="utf-8")
    key_path.write_text("\n".join(key), encoding="utf-8")

    trace_path = base.with_name(base.name + "_trace.json")
    trace = {k: tool_context.state.get(k) for k in
             ("request", "guard", "plan", "questions", "verification", "human_decision")}
    trace_path.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")

    result = {
        "status": "ok",
        "worksheet": str(ws_path),
        "answer_key": str(key_path),
        "trace": str(trace_path),
        "questions_exported": len(questions),
    }
    tool_context.state["export"] = result
    return result
