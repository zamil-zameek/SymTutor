"""Configuration and model factory for any OpenAI-compatible LLM server.

All secrets come from environment variables (.env), never from the code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

def _env(name: str, default: str = "") -> str:
    return os.getenv(f"LLM_{name}") or default


LLM_API_KEY = _env("API_KEY")
LLM_API_BASE = _env("API_BASE", "http://localhost:8000/v1")
# LiteLLM provider prefix. "openai/" uses the OpenAI-compatible chat endpoint;
# use "openai/responses/" for servers that only offer /v1/responses.
LLM_MODEL_PREFIX = _env("MODEL_PREFIX", "openai/")

# Model ids on the server (tested with Gemma 4 31B and GPT OSS Safeguard 20B).
MAIN_MODEL_ID = os.getenv("MAIN_MODEL_ID", "gemma-4-31b")
WRITER_MODEL_ID = os.getenv("WRITER_MODEL_ID", MAIN_MODEL_ID)
GUARD_MODEL_ID = os.getenv("GUARD_MODEL_ID", "gpt-oss-safeguard-20b")

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "output"))

MAX_QUESTIONS = 12
MIN_QUESTIONS = 3
MAX_FIX_ROUNDS = 3


def make_model(model_id: str, temperature: float = 0.2) -> LiteLlm:
    """Return an ADK model object that talks to the LLM server through LiteLLM."""
    if not LLM_API_KEY:
        raise RuntimeError(
            "LLM_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return LiteLlm(
        model=f"{LLM_MODEL_PREFIX}{model_id}",
        api_base=LLM_API_BASE,
        api_key=LLM_API_KEY,
        temperature=temperature,
    )
