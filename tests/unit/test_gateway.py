"""ISS-004: LLM gateway tests — all offline via the fake backend."""

from __future__ import annotations

import hashlib
import io
import json

import pytest
from pydantic import BaseModel

from rag_engine.gateway import (
    FakeBackend,
    LLMGateway,
    OpenAICompatibleBackend,
    PromptStore,
)

MESSAGES = [{"role": "user", "content": "hello world"}]


class Answer(BaseModel):
    answer: str
    score: float


def test_identical_call_served_from_cache_at_zero_cost(tmp_path) -> None:
    backend = FakeBackend()
    gateway = LLMGateway(backend, cache_dir=tmp_path)
    first = gateway.generate(MESSAGES)
    second = gateway.generate(MESSAGES)
    assert backend.call_count == 1
    assert not first.cache_hit and first.cost_usd > 0
    assert second.cache_hit and second.cost_usd == 0.0
    assert second.text == first.text
    assert second.input_tokens == first.input_tokens


def test_cache_persists_across_gateway_instances(tmp_path) -> None:
    LLMGateway(FakeBackend(), cache_dir=tmp_path).generate(MESSAGES)
    backend2 = FakeBackend()
    result = LLMGateway(backend2, cache_dir=tmp_path).generate(MESSAGES)
    assert result.cache_hit and backend2.call_count == 0


def test_different_parameters_miss_cache(tmp_path) -> None:
    backend = FakeBackend()
    gateway = LLMGateway(backend, cache_dir=tmp_path)
    gateway.generate(MESSAGES, parameters={"temperature": 0.0})
    gateway.generate(MESSAGES, parameters={"temperature": 1.0})
    assert backend.call_count == 2


def test_trace_records_tokens_latency_and_cost_every_call(tmp_path) -> None:
    gateway = LLMGateway(FakeBackend(), cache_dir=tmp_path, run_id="run-42")
    gateway.generate(MESSAGES)
    gateway.generate(MESSAGES)
    assert len(gateway.traces) == 2
    miss, hit = gateway.traces
    for event in (miss, hit):
        assert event.run_id == "run-42"
        assert event.stage == "gateway"
        assert event.model == "fake-model"
        assert event.prompt_hash
        assert event.input_tokens is not None and event.input_tokens > 0
        assert event.output_tokens is not None and event.output_tokens > 0
        assert event.latency_ms >= 0
        assert event.cost_usd is not None
    assert miss.cost_usd > 0 and not miss.cache_hit
    assert hit.cost_usd == 0.0 and hit.cache_hit


def test_schema_output_is_validated(tmp_path) -> None:
    backend = FakeBackend(response_text='{"answer": "yes", "score": 0.9}')
    result = LLMGateway(backend, cache_dir=tmp_path).generate(MESSAGES, schema=Answer)
    assert isinstance(result.parsed, Answer)
    assert result.parsed.answer == "yes"


def test_schema_mismatch_raises(tmp_path) -> None:
    backend = FakeBackend(response_text='{"nope": 1}')
    with pytest.raises(Exception):  # pydantic ValidationError on JSON parse/validate
        LLMGateway(backend, cache_dir=tmp_path).generate(MESSAGES, schema=Answer)


def test_prompt_versions_and_content_hashes_in_trace(tmp_path) -> None:
    store = PromptStore(tmp_path / "prompts")
    v1 = store.save("grader", "grade this")
    v2 = store.save("grader", "grade this v2")
    assert (v1.version, v2.version) == (1, 2)
    expected = hashlib.sha256(b"grade this v2").hexdigest()[:16]
    assert v2.content_hash == expected
    assert store.load("grader").content_hash == expected
    assert store.load("grader", version=1).text == "grade this"

    gateway = LLMGateway(FakeBackend(), cache_dir=tmp_path / "cache")
    gateway.generate(MESSAGES, prompt=v2)
    metadata = gateway.traces[-1].metadata
    assert metadata["prompt_content_hash"] == expected
    assert metadata["prompt_version"] == "2"


def test_prompt_versions_are_immutable(tmp_path) -> None:
    store = PromptStore(tmp_path)
    store.save("p", "one", version=1)
    with pytest.raises(ValueError):
        store.save("p", "overwrite", version=1)


def test_openai_compatible_backend_parses_response_offline() -> None:
    payload = {
        "choices": [{"message": {"content": "hi there"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    seen = {}

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data.decode())
        return FakeResponse(json.dumps(payload).encode())

    backend = OpenAICompatibleBackend(
        "http://localhost:11434/v1", model="local-model", opener=opener,
        price_usd_per_token=1e-6,
    )
    response = backend.complete(MESSAGES, {"temperature": 0})
    assert response.text == "hi there"
    assert (response.input_tokens, response.output_tokens) == (3, 2)
    assert response.cost_usd == pytest.approx(5e-6)
    assert seen["url"].endswith("/chat/completions")
    assert seen["body"]["model"] == "local-model"
