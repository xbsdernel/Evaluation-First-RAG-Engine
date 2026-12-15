"""LLM gateway package (ISS-004): backends, disk cache, prompt store, gateway."""

from rag_engine.gateway.backends import (
    Backend,
    BackendResponse,
    FakeBackend,
    OpenAICompatibleBackend,
)
from rag_engine.gateway.cache import DiskCache
from rag_engine.gateway.core import GenerationResult, LLMGateway
from rag_engine.gateway.prompts import PromptRecord, PromptStore, content_hash

__all__ = [
    "Backend",
    "BackendResponse",
    "DiskCache",
    "FakeBackend",
    "GenerationResult",
    "LLMGateway",
    "OpenAICompatibleBackend",
    "PromptRecord",
    "PromptStore",
    "content_hash",
]
