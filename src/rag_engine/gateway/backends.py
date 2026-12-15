"""LLM backends for the gateway (ISS-004).

A backend is anything implementing the :class:`Backend` protocol:
``complete(messages, parameters) -> BackendResponse``. Two implementations
ship with the gateway:

- :class:`FakeBackend` — deterministic, offline, for tests.
- :class:`OpenAICompatibleBackend` — stdlib-only HTTP client for any
  OpenAI-compatible endpoint (hosted APIs and local servers such as
  Ollama/vLLM both speak this protocol). No SDK dependency is required.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

# A chat message: {"role": "system"|"user"|"assistant", "content": str}
Message = Mapping[str, str]


def estimate_tokens(text: str) -> int:
    """Whitespace token estimate used by the fake backend and cost fallback."""
    return len(text.split())


def messages_text(messages: Sequence[Message]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


class BackendResponse(BaseModel):
    """Raw completion returned by a backend, before gateway tracing/caching."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(..., description="Completion text.")
    model: str = Field(..., description="Model identifier that produced the completion.")
    input_tokens: int = Field(0, ge=0, description="Prompt tokens as reported/estimated by the backend.")
    output_tokens: int = Field(0, ge=0, description="Completion tokens as reported/estimated by the backend.")
    cost_usd: float = Field(0.0, ge=0.0, description="Backend-estimated cost in USD (0 for local/fake by default).")


class Backend(Protocol):
    """Uniform interface over hosted and local models."""

    model: str

    def complete(self, messages: Sequence[Message], parameters: Mapping) -> BackendResponse:
        """Return a completion for ``messages`` under ``parameters``."""
        ...


class FakeBackend:
    """Deterministic offline backend for tests (no network access).

    ``response_text`` pins the completion; otherwise the last user message
    is echoed. Token counts are whitespace estimates and cost is
    ``tokens * price_usd_per_token`` so traces carry non-zero cost by default.
    """

    def __init__(
        self,
        model: str = "fake-model",
        response_text: str | None = None,
        price_usd_per_token: float = 1e-6,
    ) -> None:
        self.model = model
        self.response_text = response_text
        self.price_usd_per_token = price_usd_per_token
        self.call_count = 0

    def complete(self, messages: Sequence[Message], parameters: Mapping) -> BackendResponse:
        self.call_count += 1
        if self.response_text is not None:
            text = self.response_text
        else:
            last = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
            text = f"echo: {last}"
        input_tokens = estimate_tokens(messages_text(messages))
        output_tokens = estimate_tokens(text)
        return BackendResponse(
            text=text,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=(input_tokens + output_tokens) * self.price_usd_per_token,
        )


class OpenAICompatibleBackend:
    """HTTP backend for OpenAI-compatible `/chat/completions` endpoints.

    Uses only the stdlib. ``opener`` is injectable for offline tests.
    Cost is computed from ``price_usd_per_token`` because compatible
    endpoints report token usage but not price.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        price_usd_per_token: float = 0.0,
        timeout_s: float = 60.0,
        opener: Callable | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.price_usd_per_token = price_usd_per_token
        self.timeout_s = timeout_s
        self._opener = opener or urllib.request.urlopen

    def complete(self, messages: Sequence[Message], parameters: Mapping) -> BackendResponse:
        payload: dict = {"model": self.model, "messages": [dict(m) for m in messages]}
        payload.update(parameters)
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        with self._opener(request, timeout=self.timeout_s) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or estimate_tokens(messages_text(messages)))
        output_tokens = int(usage.get("completion_tokens") or estimate_tokens(text))
        return BackendResponse(
            text=text,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=(input_tokens + output_tokens) * self.price_usd_per_token,
        )
