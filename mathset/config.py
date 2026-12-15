"""Configuration and model factory for the Lehmus AI server.

Owner: Person A

All secrets come from environment variables (.env), never from the code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

LEHMUS_API_KEY = os.getenv("LEHMUS_API_KEY", "")
LEHMUS_API_BASE = os.getenv("LEHMUS_API_BASE", "https://api.lehmus-ai.oulu.fi/v1")
# LiteLLM provider prefix. "openai/" uses the OpenAI-compatible chat endpoint.
# If Lehmus only accepts /v1/responses, set this to "openai/responses/".
LEHMUS_MODEL_PREFIX = os.getenv("LEHMUS_MODEL_PREFIX", "openai/")

# API model ids from the Moodle model table.
MAIN_MODEL_ID = os.getenv("MAIN_MODEL_ID", "jwwqblcgkizlhxjjbkcp")        # Gemma4 31B
WRITER_MODEL_ID = os.getenv("WRITER_MODEL_ID", MAIN_MODEL_ID)
GUARD_MODEL_ID = os.getenv("GUARD_MODEL_ID", "gpt-oss-safeguard-20b")     # GPT OSS Safeguard 20B

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "output"))

MAX_QUESTIONS = 12
MIN_QUESTIONS = 3
MAX_FIX_ROUNDS = 3


def make_model(model_id: str, temperature: float = 0.2) -> LiteLlm:
    """Return an ADK model object that talks to Lehmus through LiteLLM."""
    if not LEHMUS_API_KEY:
        raise RuntimeError(
            "LEHMUS_API_KEY is not set. Copy .env.example to .env and add the key."
        )
    return LiteLlm(
        model=f"{LEHMUS_MODEL_PREFIX}{model_id}",
        api_base=LEHMUS_API_BASE,
        api_key=LEHMUS_API_KEY,
        temperature=temperature,
    )
