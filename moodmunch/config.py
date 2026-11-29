"""Settings precedence: environment > Streamlit/local secrets > .env > defaults.

Streamlit supplies its secrets mapping on local and Community Cloud runs.
CLI runs read the project's .streamlit/secrets.toml directly.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

ROOT = Path(__file__).resolve().parent.parent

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
        "model": "gemini-flash-lite-latest",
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
    # "llm" = deterministic checks + LLM semantic review (default);
    # "structural" = deterministic checks only (ablation: measures the LLM Critic's marginal value).
    critic_mode: str = "llm"
    langsmith_tracing: bool = False
    langsmith_api_key: Optional[str] = None
    langsmith_project: str = "MoodMunch"
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_from: Optional[str] = None
    smtp_username: Optional[str] = None
    smtp_password: Optional[str] = None
    llm_fallback_provider: str = "cohere"
    cohere_api_key: Optional[str] = None
    cohere_model: str = "command-a-plus-05-2026"


def get_settings(secrets: Optional[Mapping[str, Any]] = None) -> Settings:
    try:
        from dotenv import dotenv_values
    except ImportError:  # python-dotenv is optional at runtime
        values = {}
    else:
        values = dict(dotenv_values(ROOT / ".env"))
    if secrets is None:
        path = ROOT / ".streamlit" / "secrets.toml"
        if path.exists():
            with path.open("rb") as stream:
                secrets = tomllib.load(stream)
    values.update({k: str(v) for k, v in (secrets or {}).items()
                   if isinstance(v, (str, int, float, bool))})
    configured_weather_key = (values.get("OPENWEATHER_API_KEY") or "").strip()
    values.update(os.environ)

    def setting(key: str, default: Optional[str] = None) -> Optional[str]:
        return values.get(key, default)

    provider = setting("LLM_PROVIDER", "openrouter").strip().lower()
    if provider not in PRESETS:
        raise ValueError("Unsupported LLM_PROVIDER; configure a supported LLM provider such as openrouter")
    fallback_provider = setting("LLM_FALLBACK_PROVIDER", "cohere").strip().lower()
    if fallback_provider not in {"cohere", "none"}:
        raise ValueError("LLM_FALLBACK_PROVIDER must be cohere or none")
    preset = PRESETS[provider]
    model = setting("LLM_MODEL") or preset.get("model", "")
    base_url = setting("LLM_BASE_URL") or preset.get("base_url")
    key_env = preset.get("key_env")
    api_key = setting("LLM_API_KEY") or (setting(key_env) if key_env else None)
    if provider == "ollama":
        base_url = setting("OLLAMA_BASE_URL") or setting("LLM_BASE_URL") or base_url
        model = setting("LLM_MODEL") or setting("OLLAMA_MODEL") or model
        api_key = api_key or "ollama"  # Ollama ignores the key but the SDK needs one
    return Settings(
        llm_provider=provider,
        llm_model=model,
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_timeout=float(setting("LLM_TIMEOUT", "45")),
        openweather_api_key=(setting("OPENWEATHER_API_KEY") or "").strip() or configured_weather_key or None,
        weather_mode=setting("WEATHER_MODE", "live").strip().lower(),
        default_city=setting("DEFAULT_CITY") or None,
        db_path=setting("DB_PATH") or str(ROOT / "data" / "moodmunch.db"),
        max_revisions=int(setting("MAX_REVISIONS", "2")),
        smtp_host=setting("SMTP_HOST") or None,
        smtp_port=int(setting("SMTP_PORT", "587")),
        smtp_from=setting("SMTP_FROM") or None,
        smtp_username=setting("SMTP_USERNAME") or None,
        smtp_password=setting("SMTP_PASSWORD") or None,
        llm_fallback_provider=fallback_provider,
        cohere_api_key=setting("COHERE_API_KEY") or None,
        cohere_model=setting("COHERE_MODEL") or "command-a-plus-05-2026",
        critic_mode=(setting("CRITIC_MODE", "llm") or "llm").strip().lower(),
        langsmith_tracing=setting("LANGSMITH_TRACING", "false").strip().lower() in {"true", "1", "yes"},
        langsmith_api_key=setting("LANGSMITH_API_KEY") or None,
        langsmith_project=setting("LANGSMITH_PROJECT") or "MoodMunch",
    )
