"""Writer agents: three writers run concurrently (ParallelAgent), each writing
the questions assigned to it by the plan (items are dealt round-robin).

Owner: Person B
"""
from __future__ import annotations

import json
from typing import Optional

from google.adk.agents import LlmAgent, ParallelAgent
from google.genai import types

from mathset.config import WRITER_MODEL_ID, make_model
from mathset.utils import is_blocked

NUM_WRITERS = 3

# Each writer gets a different style so the set does not feel repetitive.
STYLES = [
    "Write direct, exam-style questions in the wording used by Cambridge/Edexcel papers.",
    "Write short real-world context questions (money, travel, geometry, science) "
    "that still need the same algebra/calculus skill.",
    "Write multi-step questions where the student must combine two ideas, but keep "
    "a single final answer.",
]


def items_for_writer(plan: dict, index: int) -> list[dict]:
    return [it for i, it in enumerate(plan.get("items") or []) if i % NUM_WRITERS == index]


def _make_instruction(index: int):
    def instruction(ctx) -> str:
        plan = ctx.state.get("plan") or {}
        items = items_for_writer(plan, index)
        return f"""You are Writer {index + 1} in a team that writes maths practice questions.
Level: {plan.get('level', '')}. Topic: {plan.get('topic', '')}.
Style: {STYLES[index]}

Write exactly one question for each plan item below and keep its id:
{json.dumps(items, indent=2)}

Rules:
- The question must be solvable at the stated level and difficulty.
- Give a worked solution as a list of short steps, then the final answer.
- Write the question text the way it would appear on a student worksheet:
  3x^2 + 8x - 2 (no * signs), sqrt(22) for roots. Use only single-letter variables.
- Write the final_answer so a computer algebra system can read it:
  ^ for powers, * between factors (e.g. "(-4 + sqrt(22))/3"), sqrt(), pi.
- For "solve" questions give ALL real solutions, e.g. "x = 2, x = -3",
  or "no real solutions".
- Double-check your arithmetic; every answer will be verified by SymPy.

Reply with ONLY a JSON list:
[{{"id": "Q1", "skill": "...", "difficulty": "easy", "check_type": "solve",
   "question": "...", "worked_solution": ["step 1", "step 2"], "final_answer": "..."}}]
If you have no items, reply with []."""
    return instruction


def _skip_if_nothing_to_write(index: int):
    def callback(callback_context) -> Optional[types.Content]:
        state = callback_context.state
        if is_blocked(state) or not items_for_writer(state.get("plan") or {}, index):
            state[f"writer_{index + 1}_raw"] = "[]"
            return types.Content(role="model", parts=[types.Part(text="[]")])
        return None
    return callback


def build_writer_team() -> ParallelAgent:
    writers = [
        LlmAgent(
            name=f"writer_{i + 1}",
            model=make_model(WRITER_MODEL_ID, temperature=0.7),
            description=f"Writes questions and worked solutions for plan items {i + 1}, {i + 1 + NUM_WRITERS}, ...",
            instruction=_make_instruction(i),
            include_contents="none",       # works only from the plan in state
            output_key=f"writer_{i + 1}_raw",
            before_agent_callback=_skip_if_nothing_to_write(i),
        )
        for i in range(NUM_WRITERS)
    ]
    return ParallelAgent(
        name="writer_team",
        description="Runs the writers concurrently (fan-out).",
        sub_agents=writers,
    )
