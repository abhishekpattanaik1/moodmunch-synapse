"""One tiny LLM client for every provider.

OpenAI, Groq, Gemini, OpenRouter and a local Ollama server all expose the
OpenAI chat-completions protocol, so we use the single `openai` SDK with a
different base_url. `LLM_PROVIDER=mock` disables the LLM entirely and the
agents fall back to deterministic rules (used by tests and offline demos).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .config import Settings, get_settings


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> Dict[str, Any]:
    """Pull a JSON object out of a model reply (handles code fences and chatter)."""
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise LLMError("model did not return valid JSON")


class LLMClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self._client = None
        self.calls = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def enabled(self) -> bool:
        return self.s.llm_provider != "mock"

    @property
    def label(self) -> str:
        return "rules only (no LLM)" if not self.enabled else f"{self.s.llm_provider}:{self.s.llm_model}"

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # imported lazily so mock mode needs no SDK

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
        if not self.enabled:
            raise LLMError("LLM disabled (LLM_PROVIDER=mock)")
        msgs = list(messages or [])
        if system:
            msgs.insert(0, {"role": "system", "content": system})
        if user:
            msgs.append({"role": "user", "content": user})
        kwargs = dict(model=self.s.llm_model, messages=msgs, temperature=temperature,
                      max_tokens=max_tokens)
        client = self._get_client()
        self.calls += 1
        try:
            if json_mode:
                try:
                    resp = client.chat.completions.create(
                        **kwargs, response_format={"type": "json_object"}
                    )
                except Exception:  # some local models reject response_format
                    resp = client.chat.completions.create(**kwargs)
            else:
                resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.failures += 1
            raise LLMError(str(exc)) from exc
        usage = getattr(resp, "usage", None)
        if usage:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        return resp.choices[0].message.content or ""

    def complete_json(self, system: str, user: str, **kw: Any) -> Dict[str, Any]:
        return extract_json(self.complete(system, user, json_mode=True, **kw))


_clients: Dict[Any, LLMClient] = {}


def get_llm(settings: Optional[Settings] = None) -> LLMClient:
    settings = settings or get_settings()
    if settings not in _clients:
        _clients[settings] = LLMClient(settings)
    return _clients[settings]
