"""Planner agent: turns the teacher's request into a structured question plan.

Owner: Person A
"""
from __future__ import annotations

from typing import Optional

from google.adk.agents import LlmAgent
from google.genai import types

from mathset.config import MAIN_MODEL_ID, MAX_QUESTIONS, MIN_QUESTIONS, make_model
from mathset.tools.sympy_check import CHECK_TYPES
from mathset.utils import extract_json, skip_if_blocked

INSTRUCTION = f"""You are the Planner of a maths practice-set generator for tutors.

Read the teacher's request and design a practice set. Decide:
- the curriculum level (e.g. IGCSE, IB Maths AA SL, A-Level, SAT) and the topic;
- between {MIN_QUESTIONS} and {MAX_QUESTIONS} questions (use the number requested if given,
  otherwise 6);
- for each question: the specific skill it practises, a difficulty
  (easy, medium or hard) and the check_type that best fits how its final answer
  can be verified by a computer algebra system:
  {", ".join(CHECK_TYPES)}.
  ("solve" = find the value(s) of a variable; "evaluate" = a numeric result;
  "equivalent" = simplify/expand/factorise; "differentiate"; "integrate").
Mix difficulties from easy to hard and avoid repeating the same skill twice in a row.
Only plan questions whose final answer is a single mathematical expression or a set
of values (no proofs, no graphs, no word-only answers).

Reply with ONLY JSON in exactly this shape:
{{"title": "...", "level": "...", "topic": "...",
  "items": [{{"id": "Q1", "skill": "...", "difficulty": "easy", "check_type": "solve"}}]}}"""


def _parse_plan(callback_context) -> Optional[types.Content]:
    plan = extract_json(callback_context.state.get("plan_raw"))
    items = plan.get("items") if isinstance(plan, dict) else None
    if not isinstance(items, list) or not items:
        callback_context.state["plan"] = {"error": "planner output could not be parsed", "items": []}
        return None
    clean = []
    for i, item in enumerate(items[:MAX_QUESTIONS], 1):
        if not isinstance(item, dict):
            continue
        check_type = str(item.get("check_type", "solve")).lower()
        clean.append({
            "id": f"Q{i}",   # re-number so ids are unique and predictable
            "skill": str(item.get("skill", "")),
            "difficulty": str(item.get("difficulty", "medium")).lower(),
            "check_type": check_type if check_type in CHECK_TYPES else "solve",
        })
    plan["items"] = clean
    callback_context.state["plan"] = plan
    return None


def build_planner_agent() -> LlmAgent:
    return LlmAgent(
        name="planner",
        model=make_model(MAIN_MODEL_ID, temperature=0.3),
        description="Breaks the request into a list of skills, difficulties and check types.",
        instruction=lambda ctx: INSTRUCTION,
        output_key="plan_raw",
        before_agent_callback=skip_if_blocked,
        after_agent_callback=_parse_plan,
    )
