"""Verification loop: Verifier -> QualityGate -> Fixer, repeated by a LoopAgent.

Owner: Person C

- merge_writer_outputs (fan-in): collects the three writers' JSON into
  state["questions"] before the loop starts.
- Verifier (LLM + SymPy tool): independently translates every unverified
  question into a SymPy check and calls verify_answer with the writer's
  claimed answer. It does NOT trust the writer's working.
- QualityGate (deterministic BaseAgent): ends the loop (escalate) when no
  question is failing, so stopping never depends on the LLM.
- Fixer (LLM): rewrites only the failed questions using the SymPy feedback.
"""
from __future__ import annotations

import json
from typing import AsyncGenerator, Optional

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent
from google.adk.events import Event, EventActions
from google.genai import types

from mathset.agents.writers import NUM_WRITERS
from mathset.config import MAIN_MODEL_ID, MAX_FIX_ROUNDS, make_model
from mathset.tools.sympy_check import verify_answer
from mathset.utils import extract_json, is_blocked, skip_if_blocked

_QUESTION_FIELDS = ("id", "skill", "difficulty", "check_type", "question",
                    "worked_solution", "final_answer")


def _clean_question(q: dict) -> Optional[dict]:
    if not isinstance(q, dict) or not q.get("question") or not q.get("final_answer"):
        return None
    out = {k: q.get(k) for k in _QUESTION_FIELDS}
    out["id"] = str(out["id"])
    if not isinstance(out["worked_solution"], list):
        out["worked_solution"] = [str(out["worked_solution"] or "")]
    out["final_answer"] = str(out["final_answer"])
    return out


def merge_writer_outputs(callback_context) -> Optional[types.Content]:
    """before_agent_callback on the loop: fan-in of the parallel writers."""
    state = callback_context.state
    if is_blocked(state):
        return types.Content(role="model", parts=[types.Part(text="(skipped)")])
    plan_ids = [it["id"] for it in (state.get("plan") or {}).get("items", [])]
    by_id: dict[str, dict] = {}
    for i in range(1, NUM_WRITERS + 1):
        parsed = extract_json(state.get(f"writer_{i}_raw"))
        if isinstance(parsed, dict):
            parsed = [parsed]
        for q in parsed or []:
            clean = _clean_question(q)
            if clean and clean["id"] in plan_ids:
                by_id[clean["id"]] = clean
    state["questions"] = [by_id[i] for i in plan_ids if i in by_id]
    state["missing_questions"] = [i for i in plan_ids if i not in by_id]
    state["verification"] = {}
    state["fix_rounds"] = 0
    if not state["questions"]:
        return types.Content(role="model", parts=[types.Part(text="No questions to verify.")])
    return None


def pending_questions(state) -> list[dict]:
    done = state.get("verification") or {}
    return [q for q in state.get("questions") or [] if q["id"] not in done]


def failed_questions(state) -> list[dict]:
    done = state.get("verification") or {}
    return [q for q in state.get("questions") or []
            if q["id"] in done and not done[q["id"]].get("passed")]


# ---------------------------------------------------------------- Verifier
def _verifier_instruction(ctx) -> str:
    todo = [{k: q[k] for k in ("id", "check_type", "question", "final_answer")}
            for q in pending_questions(ctx.state)]
    return f"""You are the Verifier. You check maths answers with a computer algebra tool.

For EACH question below, call the tool verify_answer exactly once:
- question_id: the question's id
- check_type: the question's check_type
- expression: YOUR OWN translation of the question into a SymPy expression.
  Work it out from the question text only. Do not copy the writer's working.
    solve -> the equation, e.g. "x^2 - 5x + 6 = 0"
             simultaneous equations -> all equations separated by ";",
             e.g. "2x + 3y = 12; x - y = 1", with variable = the unknown asked for
    evaluate -> the calculation, e.g. "(3/4) + (2/3)"
    equivalent -> the original expression to simplify/expand/factorise
    differentiate -> f(x) ;  integrate -> the integrand
  Use ^ for powers, * for products, sqrt(), pi, and single-letter variables only.
- variable: the variable (use "x" for numeric questions)
- claimed_answer: the question's final_answer, copied exactly.

If the tool returns an error about the expression format, fix the expression and
call it again for that question (at most twice). Do not judge answers yourself.
When all questions are checked, reply with one line per question: "<id>: PASS" or
"<id>: FAIL - <reason>".

Questions:
{json.dumps(todo, indent=2)}"""


def _skip_verifier(callback_context) -> Optional[types.Content]:
    if is_blocked(callback_context.state) or not pending_questions(callback_context.state):
        return types.Content(role="model", parts=[types.Part(text="Nothing to verify.")])
    return None


def _mark_unchecked(callback_context) -> Optional[types.Content]:
    """after_agent_callback: a question the model forgot to check counts as failed."""
    state = callback_context.state
    verification = dict(state.get("verification") or {})
    for q in pending_questions(state):
        verification[q["id"]] = {"passed": False, "error": "verifier did not call the tool"}
    state["verification"] = verification
    return None


def build_verifier_agent() -> LlmAgent:
    return LlmAgent(
        name="verifier",
        model=make_model(MAIN_MODEL_ID, temperature=0.0),
        description="Checks every final answer with the SymPy verify_answer tool.",
        instruction=_verifier_instruction,
        include_contents="none",
        tools=[verify_answer],
        before_agent_callback=_skip_verifier,
        after_agent_callback=_mark_unchecked,
    )


# ---------------------------------------------------------------- Quality gate
class QualityGate(BaseAgent):
    """Deterministic stop condition for the loop: escalate when nothing failed."""

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        failed = failed_questions(state)
        done = not failed or state.get("fix_rounds", 0) >= MAX_FIX_ROUNDS
        msg = ("All questions passed verification." if not failed
               else f"{len(failed)} question(s) failed: {', '.join(q['id'] for q in failed)}")
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(role="model", parts=[types.Part(text=msg)]),
            actions=EventActions(escalate=done),
        )


# ---------------------------------------------------------------- Fixer
def _fixer_instruction(ctx) -> str:
    verification = ctx.state.get("verification") or {}
    broken = []
    for q in failed_questions(ctx.state):
        broken.append({**q, "sympy_feedback": verification.get(q["id"])})
    return f"""You are the Fixer. SymPy found problems in these maths questions.

For each one, either correct the final answer and the worked solution, or, if the
question itself is flawed or ambiguous, rewrite the question (same skill, same
difficulty, same check_type, same id) so that it has one clear answer.
"sympy_feedback.computed" is what the computer algebra system calculated from the
Verifier's reading of the question; if "error" is present, the problem may be the
wording, so make the question clearer.

Write maths with ^, *, sqrt(), pi and single-letter variables.

Reply with ONLY a JSON list of the corrected questions, same fields as the input
(without sympy_feedback).

Questions to fix:
{json.dumps(broken, indent=2)}"""


def _skip_fixer(callback_context) -> Optional[types.Content]:
    if not failed_questions(callback_context.state):
        return types.Content(role="model", parts=[types.Part(text="Nothing to fix.")])
    return None


def _apply_fixes(callback_context) -> Optional[types.Content]:
    state = callback_context.state
    fixed = extract_json(state.get("fixer_raw"))
    if isinstance(fixed, dict):
        fixed = [fixed]
    by_id = {}
    for q in fixed or []:
        clean = _clean_question(q)
        if clean:
            by_id[clean["id"]] = clean
    questions, verification = [], dict(state.get("verification") or {})
    for q in state.get("questions") or []:
        if q["id"] in by_id and not verification.get(q["id"], {}).get("passed"):
            fixed_q = by_id[q["id"]]
            # The plan stays fixed: the Fixer may not change skill, difficulty or check type.
            for key in ("skill", "difficulty", "check_type"):
                fixed_q[key] = q.get(key)
            questions.append(fixed_q)
            verification.pop(q["id"], None)   # re-verify in the next round
        else:
            questions.append(q)
    state["questions"] = questions
    state["verification"] = verification
    state["fix_rounds"] = state.get("fix_rounds", 0) + 1
    return None


def build_fixer_agent() -> LlmAgent:
    return LlmAgent(
        name="fixer",
        model=make_model(MAIN_MODEL_ID, temperature=0.2),
        description="Rewrites questions that failed SymPy verification.",
        instruction=_fixer_instruction,
        include_contents="none",
        output_key="fixer_raw",
        before_agent_callback=_skip_fixer,
        after_agent_callback=_apply_fixes,
    )


def build_verification_loop() -> LoopAgent:
    return LoopAgent(
        name="verification_loop",
        description="Verify -> stop if all pass -> fix failures -> verify again.",
        sub_agents=[
            build_verifier_agent(),
            QualityGate(name="quality_gate", description="Stops the loop when all answers pass."),
            build_fixer_agent(),
        ],
        max_iterations=MAX_FIX_ROUNDS + 1,
        before_agent_callback=merge_writer_outputs,
    )
