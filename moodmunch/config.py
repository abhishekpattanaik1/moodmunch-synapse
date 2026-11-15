"""Central configuration. All settings come from environment variables (or .env).

On Streamlit Cloud, put the same keys in the app's Secrets; app.py copies them
into the environment before anything here is read.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

# Every provider below speaks the OpenAI chat-completions protocol, so a single
# `openai` SDK client covers all of them (including a local Ollama server).
PRESETS = {
    "openai": {"base_url": None, "model": "gpt-4o-mini", "key_env": "OPENAI_API_KEY"},
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "key_env": "GROQ_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash-lite",
        "key_env": "GEMINI_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "llama3.2:3b", "key_env": None},
    "custom": {"base_url": None, "model": "", "key_env": None},
}


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_base_url: Optional[str]
    llm_api_key: Optional[str]
    llm_timeout: float
    openweather_api_key: Optional[str]
    weather_mode: str  # "live" or "fixture"
    default_city: Optional[str]
    db_path: str
    max_revisions: int


def get_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    preset = PRESETS.get(provider, {})
    model = os.getenv("LLM_MODEL") or preset.get("model", "")
    base_url = os.getenv("LLM_BASE_URL") or preset.get("base_url")
    key_env = preset.get("key_env")
    api_key = os.getenv("LLM_API_KEY") or (os.getenv(key_env) if key_env else None)
    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL") or os.getenv("LLM_BASE_URL") or base_url
        model = os.getenv("LLM_MODEL") or os.getenv("OLLAMA_MODEL") or model
        api_key = api_key or "ollama"  # Ollama ignores the key but the SDK needs one
    return Settings(
        llm_provider=provider,
        llm_model=model,
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_timeout=float(os.getenv("LLM_TIMEOUT", "45")),
        openweather_api_key=os.getenv("OPENWEATHER_API_KEY") or None,
        weather_mode=os.getenv("WEATHER_MODE", "live").strip().lower(),
        default_city=os.getenv("DEFAULT_CITY") or None,
        db_path=os.getenv("DB_PATH") or str(ROOT / "data" / "moodmunch.db"),
        max_revisions=int(os.getenv("MAX_REVISIONS", "2")),
    )
