"""Shared OpenAI-compatible client factory.

Every agent talks to the LLM through this one place, so the backend can be
swapped (CLōD, OpenAI, OpenRouter, Infero, a local server...) purely through
environment variables, without touching agent code.

Environment variables:
    LLM_BASE_URL   OpenAI-compatible base URL (default: https://api.clod.io/v1)
    LLM_API_KEY    API key (falls back to CLOD_API_KEY for backwards compatibility)
    STUDENT_MODEL  / OUTCOMES_MODEL / VERIFIER_MODEL   optional per-agent model overrides
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_BASE_URL = "https://api.clod.io/v1"


def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("CLOD_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key: set LLM_API_KEY (or CLOD_API_KEY) in your environment or .env file."
        )
    return OpenAI(
        base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
        api_key=api_key,
        max_retries=2,
        timeout=60,
    )


def get_model(env_var: str, default: str) -> str:
    return os.getenv(env_var) or default
