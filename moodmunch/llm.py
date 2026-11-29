"""One tiny LLM client for every provider.

OpenAI, Groq, Gemini, OpenRouter and a local Ollama server all expose the
OpenAI chat-completions protocol, so we use the single `openai` SDK with a
different base_url. All chat understanding requires a configured LLM provider.
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Dict, List, Optional

from .config import Settings, get_settings


class LLMError(RuntimeError):
    pass


class LLMResponseError(LLMError):
    """The provider responded without a usable JSON object."""


def extract_json(text: str, required_key: Optional[str] = None) -> Dict[str, Any]:
    """Pull a JSON object out of a model reply (handles code fences and chatter)."""
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and (required_key is None or required_key in obj):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (required_key is None or required_key in obj):
            return obj
    raise LLMResponseError("model did not return the requested JSON object")


class LLMClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self._client = None
        self.calls = 0
        self.failures = 0
        self.errors: List[str] = []  # provider error messages (infra failures: credits, rate limits, outages)
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def enabled(self) -> bool:
        return True

    @property
    def label(self) -> str:
        return f"{self.s.llm_provider}:{self.s.llm_model}"

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # imported lazily

            self._client = OpenAI(
                api_key=self.s.llm_api_key or "missing-key",
                base_url=self.s.llm_base_url,
                timeout=self.s.llm_timeout,
                max_retries=1,
            )
        return self._client

    def complete(
        self,
        system: Optional[str] = None,
        user: Optional[str] = None,
        *,
        messages: Optional[List[Dict[str, str]]] = None,
        json_mode: bool = False,
        max_tokens: int = 600,
        temperature: float = 0.2,
    ) -> str:
        msgs = list(messages or [])
        if system:
            msgs.insert(0, {"role": "system", "content": system})
        if user:
            msgs.append({"role": "user", "content": user})
        if self.s.llm_provider == "openrouter" and self.s.llm_model == "openrouter/free":
            # The router can choose reasoning models that need tokens before emitting JSON.
            max_tokens = max(max_tokens, 4096)
        if self.s.llm_provider == "cohere" and json_mode:
            # The compatibility endpoint may emit reasoning ahead of the object.
            max_tokens = max(max_tokens, 4096)
        kwargs = dict(model=self.s.llm_model, messages=msgs, temperature=temperature,
                      max_tokens=max_tokens)
        if self.s.llm_provider == "cohere":
            kwargs["reasoning_effort"] = "none"
        client = self._get_client()
        self.calls += 1
        try:
            if json_mode:
                try:
                    resp = client.chat.completions.create(
                        **kwargs, response_format={"type": "json_object"}
                    )
                except Exception as exc:
                    if getattr(exc, "status_code", None) != 400:
                        raise
                    # Some providers reject the response_format option.
                    resp = client.chat.completions.create(**kwargs)
            else:
                resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.failures += 1
            self.errors.append(str(exc)[:300])
            raise LLMError(str(exc)) from exc
        usage = getattr(resp, "usage", None)
        if usage:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        return resp.choices[0].message.content or ""

    def chat_message(self, messages: List[Dict[str, Any]], *, tools: Optional[List[Dict[str, Any]]] = None,
                     max_tokens: int = 600, temperature: float = 0.2) -> Any:
        """Raw chat call returning the provider message (used for tool calling); same usage accounting."""
        kwargs: Dict[str, Any] = dict(model=self.s.llm_model, messages=messages, temperature=temperature,
                                      max_tokens=max_tokens)
        if tools:
            kwargs["tools"] = tools
        self.calls += 1
        try:
            resp = self._get_client().chat.completions.create(**kwargs)
        except Exception as exc:
            self.failures += 1
            self.errors.append(str(exc)[:300])
            raise LLMError(str(exc)) from exc
        usage = getattr(resp, "usage", None)
        if usage:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        return resp.choices[0].message

    def complete_json(self, system: str, user: str, *, required_key: Optional[str] = None,
                      **kw: Any) -> Dict[str, Any]:
        return extract_json(self.complete(system, user, json_mode=True, **kw), required_key)


_clients: Dict[Any, LLMClient] = {}


def get_cohere_fallback(settings: Settings) -> Optional[LLMClient]:
    if settings.llm_fallback_provider != "cohere" or not settings.cohere_api_key:
        return None
    return get_llm(replace(settings, llm_provider="cohere", llm_model=settings.cohere_model,
                           llm_base_url="https://api.cohere.ai/compatibility/v1",
                           llm_api_key=settings.cohere_api_key))


def get_llm(settings: Optional[Settings] = None) -> LLMClient:
    settings = settings or get_settings()
    if settings not in _clients:
        _clients[settings] = LLMClient(settings)
    return _clients[settings]
