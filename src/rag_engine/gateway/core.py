"""Unified LLM gateway: caching, tracing, and structured output (ISS-004).

``LLMGateway.generate(messages, schema=None)`` works over any
:class:`~rag_engine.gateway.backends.Backend`. Every call — cache hit or
miss — appends a :class:`~rag_engine.schemas.TraceEvent` with token counts,
latency, and cost, and cache hits are served at zero cost.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from rag_engine.gateway.backends import Backend, BackendResponse, Message
from rag_engine.gateway.cache import DiskCache
from rag_engine.gateway.prompts import PromptRecord
from rag_engine.schemas import TraceEvent, _stable_hash

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class GenerationResult(BaseModel):
    """One gateway completion, with its trace coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(..., description="Raw completion text.")
    model: str = Field(..., description="Model that produced the completion.")
    prompt_hash: str = Field(..., description="SHA-256[:16] of the serialised messages.")
    input_tokens: int = Field(0, ge=0)
    output_tokens: int = Field(0, ge=0)
    cost_usd: float = Field(0.0, ge=0.0, description="0.0 when served from cache.")
    latency_ms: float = Field(0.0, ge=0.0)
    cache_hit: bool = False
    parsed: BaseModel | None = Field(None, description="Validated object when ``schema`` was given.")


class LLMGateway:
    """Caching, tracing front-end over a single backend."""

    def __init__(
        self,
        backend: Backend,
        cache_dir: Path | str | None = None,
        run_id: str = "gateway",
    ) -> None:
        self.backend = backend
        self.cache = DiskCache(cache_dir) if cache_dir is not None else None
        self.run_id = run_id
        self.traces: list[TraceEvent] = []

    def _cache_key(
        self,
        prompt_hash: str,
        parameters: Mapping[str, Any],
        schema_json: dict | None,
    ) -> str:
        effective = dict(parameters)
        if schema_json is not None:
            effective["__schema__"] = schema_json
        return _stable_hash(
            {"model": self.backend.model, "prompt_hash": prompt_hash, "parameters": effective}
        )

    @staticmethod
    def _parse(text: str, schema: type[SchemaT] | None) -> BaseModel | None:
        if schema is None:
            return None
        return schema.model_validate(json.loads(text))

    def generate(
        self,
        messages: Sequence[Message],
        schema: type[SchemaT] | None = None,
        *,
        parameters: Mapping[str, Any] | None = None,
        prompt: PromptRecord | None = None,
    ) -> GenerationResult:
        """Complete ``messages``, serving identical repeats from disk cache.

        When ``schema`` (a Pydantic model class) is given, the completion
        text must be JSON validating against it; the validated object is
        returned as ``result.parsed``.
        """
        params: dict[str, Any] = dict(parameters or {})
        message_list = [dict(m) for m in messages]
        prompt_hash = _stable_hash({"messages": message_list})
        schema_json = schema.model_json_schema() if schema is not None else None
        key = self._cache_key(prompt_hash, params, schema_json)
        metadata: dict[str, str] = {}
        if prompt is not None:
            metadata = {
                "prompt_name": prompt.name,
                "prompt_version": str(prompt.version),
                "prompt_content_hash": prompt.content_hash,
                "prompt_path": prompt.path,
            }

        start = time.perf_counter()
        cached = self.cache.get(key) if self.cache is not None else None
        if cached is not None:
            latency_ms = (time.perf_counter() - start) * 1000
            result = GenerationResult(
                text=cached["text"],
                model=cached["model"],
                prompt_hash=prompt_hash,
                input_tokens=cached["input_tokens"],
                output_tokens=cached["output_tokens"],
                cost_usd=0.0,
                latency_ms=latency_ms,
                cache_hit=True,
                parsed=self._parse(cached["text"], schema),
            )
        else:
            response: BackendResponse = self.backend.complete(message_list, params)
            latency_ms = (time.perf_counter() - start) * 1000
            result = GenerationResult(
                text=response.text,
                model=response.model,
                prompt_hash=prompt_hash,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=response.cost_usd,
                latency_ms=latency_ms,
                cache_hit=False,
                parsed=self._parse(response.text, schema),
            )
            if self.cache is not None:
                self.cache.put(
                    key,
                    {
                        "text": response.text,
                        "model": response.model,
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "cost_usd": response.cost_usd,
                    },
                )

        self.traces.append(
            TraceEvent(
                run_id=self.run_id,
                stage="gateway",
                model=result.model,
                prompt_hash=prompt_hash,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cost_usd=result.cost_usd,
                latency_ms=result.latency_ms,
                cache_hit=result.cache_hit,
                metadata=metadata,
            )
        )
        return result
