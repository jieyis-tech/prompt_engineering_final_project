from __future__ import annotations

"""
LLM interface abstraction.

For generality we only provide:
- a simple OpenAI Chat Completions example, and
- a Dummy client for local testing.

You can build other providers (local models, LiteLLM, etc.) on top of this.
"""

from typing import List
import os
import time
import logging

logger = logging.getLogger(__name__)

_TRANSIENT_CODES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5
_BASE_DELAY = 2.0


class LLMClient:
    def generate(
        self,
        prompt: str,
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 512,
        stop: List[str] | None = None,
        system_prompt: str = "",
    ) -> List[str]:
        raise NotImplementedError


class DummyLLM(LLMClient):
    def generate(
        self,
        prompt: str,
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 512,
        stop: List[str] | None = None,
        system_prompt: str = "",
    ) -> List[str]:
        return [f"(dummy answer) The answer is 42." for _ in range(n)]


class OpenAIChatLLM(LLMClient):
    """
    Chat Completions example based on openai==1.x.
    Requires environment variable OPENAI_API_KEY.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:  # pragma: no cover - depends on env
            raise RuntimeError("Please install openai first: pip install openai") from e
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("Please set OPENAI_API_KEY in your environment first.")
        self._client = OpenAI()
        self.model = model

    def generate(
        self,
        prompt: str,
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 512,
        stop: List[str] | None = None,
        system_prompt: str = "",
    ) -> List[str]:
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict = dict(
            model=self.model,
            messages=messages,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if stop:
            kwargs["stop"] = stop
        resp = self._client.chat.completions.create(**kwargs)
        return [choice.message.content or "" for choice in resp.choices]


class TogetherChatLLM(LLMClient):
    """
    Together.ai Chat Completions.
    Requires environment variable TOGETHER_API_KEY (do NOT hard‑code keys).
    Example models: MiniMaxAI/MiniMax-M2.5, moonshotai/Kimi-K2.5.

    Uses n>1 in a single API call for speed (Together.ai supports n up to 128).
    """

    def __init__(self, model: str = "MiniMaxAI/MiniMax-M2.5"):
        try:
            from together import Together  # type: ignore
        except Exception as e:
            raise RuntimeError("Please install together first: pip install together") from e
        api_key = os.getenv("TOGETHER_API_KEY")
        if not api_key:
            raise RuntimeError("Please set TOGETHER_API_KEY in your environment (do not hard‑code it).")
        self._client = Together(api_key=api_key, timeout=90.0)
        self.model = model

    @staticmethod
    def _is_transient(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if status and int(status) in _TRANSIENT_CODES:
            return True
        msg = str(exc).lower()
        return any(s in msg for s in ("503", "502", "429", "service unavailable",
                                       "rate limit", "too many requests"))

    def generate(
        self,
        prompt: str,
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 512,
        stop: List[str] | None = None,
        system_prompt: str = "",
    ) -> List[str]:
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict = dict(
            model=self.model,
            messages=messages,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if stop:
            kwargs["stop"] = stop

        for attempt in range(_MAX_RETRIES):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                return [choice.message.content or "" for choice in resp.choices]
            except Exception as e:
                if attempt < _MAX_RETRIES - 1 and self._is_transient(e):
                    delay = _BASE_DELAY * (2 ** attempt)
                    logger.warning("Transient error (attempt %d/%d), retrying in %.1fs: %s",
                                   attempt + 1, _MAX_RETRIES, delay, e)
                    time.sleep(delay)
                    continue
                raise


def get_llm(provider: str = "dummy", model: str = "gpt-4o-mini") -> LLMClient:
    """
    Simple factory:
    - provider='dummy'   : local dummy model;
    - provider='openai'  : OpenAI Chat;
    - provider='together': Together.ai (e.g. MiniMaxAI/MiniMax-M2.5, moonshotai/Kimi-K2.5).
    """
    provider = provider.lower()
    if provider == "dummy":
        return DummyLLM()
    if provider == "openai":
        return OpenAIChatLLM(model=model)
    if provider == "together":
        return TogetherChatLLM(model=model)
    raise ValueError(f"Unknown provider: {provider}. Supported: dummy, openai, together")

