"""Small shared helpers: robust JSON extraction from model output and
callbacks that stop the pipeline once the guardrail has blocked a request."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from google.genai import types

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str | None) -> Any:
    """Parse the first JSON object/array in a model reply.

    Models often wrap JSON in ``` fences or add a sentence around it, so we
    try the fenced block first, then the outermost {...} or [...] span.
    Returns None when nothing parses.
    """
    if not text:
        return None
    candidates = [m.group(1) for m in _FENCE.finditer(text)]
    candidates.append(text)
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        for open_c, close_c in (("{", "}"), ("[", "]")):
            start, end = cand.find(open_c), cand.rfind(close_c)
            if start != -1 and end > start:
                try:
                    return json.loads(cand[start : end + 1])
                except json.JSONDecodeError:
                    continue
    return None


def is_blocked(state) -> bool:
    guard = state.get("guard") or {}
    return guard.get("allowed") is False


def skip_if_blocked(callback_context) -> Optional[types.Content]:
    """before_agent_callback: skip this agent when the request was blocked."""
    if is_blocked(callback_context.state):
        return types.Content(
            role="model",
            parts=[types.Part(text="(skipped: request blocked by guardrail)")],
        )
    return None
