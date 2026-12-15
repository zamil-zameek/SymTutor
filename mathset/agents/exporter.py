"""Exporter agent: asks the human for approval, then exports the set.

Owner: Person A
"""
from __future__ import annotations

import json
from typing import Optional

from google.adk.agents import LlmAgent
from google.genai import types

from mathset.config import MAIN_MODEL_ID, make_model
from mathset.tools.export_tools import ask_human_approval, export_worksheet, verified_questions
from mathset.utils import is_blocked


def _instruction(ctx) -> str:
    state = ctx.state
    plan = state.get("plan") or {}
    verification = state.get("verification") or {}
    verified = verified_questions(state)
    failed = [qid for qid, r in verification.items() if not r.get("passed")]
    overview = [{"id": q["id"], "difficulty": q.get("difficulty"), "skill": q.get("skill")}
                for q in verified]
    return f"""You are the Exporter. You hand the finished practice set to a human tutor.

Plan title: {plan.get('title', '')} | level: {plan.get('level', '')} | topic: {plan.get('topic', '')}
Verified questions ({len(verified)}): {json.dumps(overview)}
Questions that failed verification and will be left out: {failed or 'none'}
Questions the writers did not produce: {state.get('missing_questions') or 'none'}

Steps:
1. Call ask_human_approval with a 2-4 sentence summary: title, number of verified
   questions, difficulty mix, and which questions were left out and why.
2. If approved is true, call export_worksheet with a clear title
   (level + topic + "Practice Set").
3. If approved is false, do not export.
Finally reply with a short report of what happened, including the file paths."""


def _skip(callback_context) -> Optional[types.Content]:
    state = callback_context.state
    if is_blocked(state):
        reason = (state.get("guard") or {}).get("reason", "")
        return types.Content(role="model", parts=[types.Part(text=f"Request blocked: {reason}")])
    if not verified_questions(state):
        return types.Content(role="model", parts=[types.Part(
            text="No question passed verification, so nothing was exported.")])
    return None


def build_exporter_agent() -> LlmAgent:
    return LlmAgent(
        name="exporter",
        model=make_model(MAIN_MODEL_ID, temperature=0.0),
        description="Gets human approval and writes the worksheet and answer key.",
        instruction=_instruction,
        include_contents="none",
        tools=[ask_human_approval, export_worksheet],
        before_agent_callback=_skip,
    )
