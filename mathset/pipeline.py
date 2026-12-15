"""Builds the full multi-agent system and runs it.

Owner: Person A

Orchestration (Lecture 4):
  SequentialAgent "mathset_pipeline"
    1. guardrail            (LlmAgent, Safeguard model + deterministic pre-check)
    2. planner              (LlmAgent)
    3. writer_team          (ParallelAgent: writer_1 | writer_2 | writer_3)   <- concurrent fan-out
    4. verification_loop    (LoopAgent: verifier -> quality_gate -> fixer)    <- fan-in + maker-checker loop
    5. exporter             (LlmAgent, human-in-the-loop approval + export tool)
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from google.adk.agents import SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from mathset.agents.exporter import build_exporter_agent
from mathset.agents.guardrail import build_guardrail_agent
from mathset.agents.planner import build_planner_agent
from mathset.agents.verifier import build_verification_loop
from mathset.agents.writers import build_writer_team

APP_NAME = "mathset"


def build_root_agent() -> SequentialAgent:
    return SequentialAgent(
        name="mathset_pipeline",
        description="Generates a verified maths practice set from a tutor's request.",
        sub_agents=[
            build_guardrail_agent(),
            build_planner_agent(),
            build_writer_team(),
            build_verification_loop(),
            build_exporter_agent(),
        ],
    )


@dataclass
class RunResult:
    state: dict
    seconds: float
    events: int = 0
    tool_calls: list = field(default_factory=list)      # (agent, tool name)
    tool_errors: list = field(default_factory=list)     # (agent, tool name, error)
    final_text: str = ""


async def run_pipeline(request: str, auto_approve: bool = False, verbose: bool = True) -> RunResult:
    session_service = InMemorySessionService()
    runner = Runner(app_name=APP_NAME, agent=build_root_agent(), session_service=session_service)
    user_id, session_id = "tutor", str(uuid.uuid4())
    await session_service.create_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id,
        state={"request": request, "auto_approve": auto_approve},
    )
    message = types.Content(role="user", parts=[types.Part(text=request)])

    result = RunResult(state={}, seconds=0.0)
    start = time.perf_counter()
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
        result.events += 1
        for call in event.get_function_calls() or []:
            result.tool_calls.append((event.author, call.name))
            if verbose:
                print(f"  [{event.author}] -> tool {call.name}({_short(call.args)})")
        for resp in event.get_function_responses() or []:
            payload = resp.response or {}
            if isinstance(payload, dict) and payload.get("error"):
                result.tool_errors.append((event.author, resp.name, payload["error"]))
            if verbose:
                print(f"  [{event.author}] <- {resp.name}: {_short(payload)}")
        if event.content and event.content.parts and not event.get_function_calls():
            text = "".join(p.text or "" for p in event.content.parts if not getattr(p, "thought", False))
            if text.strip():
                result.final_text = text
                if verbose:
                    print(f"[{event.author}] {_short(text, 300)}")
    result.seconds = time.perf_counter() - start

    session = await session_service.get_session(app_name=APP_NAME, user_id=user_id, session_id=session_id)
    result.state = dict(session.state)
    return result


def _short(obj, limit: int = 160) -> str:
    text = str(obj).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."
