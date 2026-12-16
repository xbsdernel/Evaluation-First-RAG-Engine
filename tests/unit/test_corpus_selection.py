"""ISS-006 machinery tests (FakeBackend fixtures only — no real selection evidence)."""

from __future__ import annotations

import json

import pytest

from rag_engine.corpus import (
    ClosedBookProbe,
    CorpusCandidate,
    ProbeQuestion,
    load_candidates,
    render_decision_adr,
    select_winner,
)
from rag_engine.gateway import FakeBackend, LLMGateway


def _candidate(cid: str, eligible: bool = True) -> CorpusCandidate:
    return CorpusCandidate(
        candidate_id=cid,
        name=f"Candidate {cid}",
        source_repo=f"owner/{cid}",
        license_name="MIT",
        license_text="MIT License\n\nfinder keeper text",
        license_eligible=eligible,
        formats=["markdown"],
    )


QUESTIONS = [
    ProbeQuestion(question_id="q1", question="Capital of France?", required_keywords=["paris"]),
    ProbeQuestion(question_id="q2", question="Chemical symbol for water?", required_keywords=["h2o", "oxygen"]),
]


def test_probe_runs_through_gateway_closed_book(tmp_path) -> None:
    backend = FakeBackend(response_text="Paris; H2O and oxygen")
    gateway = LLMGateway(backend, cache_dir=tmp_path)
    result = ClosedBookProbe(gateway).run(_candidate("a"), QUESTIONS)
    assert result.n_questions == 2
    assert result.accuracy == 1.0
    assert backend.call_count == 2
    assert all(t.stage == "gateway" for t in gateway.traces)


def test_probe_repeat_uses_gateway_cache(tmp_path) -> None:
    backend = FakeBackend(response_text="paris")
    gateway = LLMGateway(backend, cache_dir=tmp_path)
    probe = ClosedBookProbe(gateway)
    probe.run(_candidate("a"), QUESTIONS)
    calls_after_first = backend.call_count
    probe.run(_candidate("a"), QUESTIONS)
    assert backend.call_count == calls_after_first  # served from disk cache


def test_gate_g0_picks_poorest_eligible(tmp_path) -> None:
    from rag_engine.corpus import ProbeResult

    candidates = [_candidate("rich"), _candidate("poor"), _candidate("blocked", eligible=False)]
    results = [
        ProbeResult(candidate_id="rich", n_questions=20, accuracy=0.9),
        ProbeResult(candidate_id="poor", n_questions=20, accuracy=0.2),
        ProbeResult(candidate_id="blocked", n_questions=20, accuracy=0.05),
    ]
    decision = select_winner(candidates, results)
    assert decision.winner_id == "poor"  # lowest accuracy among ELIGIBLE
    assert decision.gate_g0 == "pass"


def test_gate_g0_no_eligible_raises() -> None:
    from rag_engine.corpus import ProbeResult

    with pytest.raises(ValueError):
        select_winner(
            [_candidate("x", eligible=False)],
            [ProbeResult(candidate_id="x", n_questions=20, accuracy=0.1)],
        )


def test_decision_adr_contains_license_scores_and_g0() -> None:
    from rag_engine.corpus import ProbeResult

    candidates = [_candidate("poor")]
    results = [ProbeResult(candidate_id="poor", n_questions=20, accuracy=0.2)]
    decision = select_winner(candidates, results)
    adr = render_decision_adr(decision, candidates, results, adr_number=3, date="2026-12-16")
    assert "finder keeper text" in adr  # winner license text verbatim
    assert "Gate G0" in adr and "poor" in adr
    assert "0.200" in adr


def test_load_candidates_roundtrip(tmp_path) -> None:
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps([_candidate("a").model_dump()]), encoding="utf-8")
    loaded = load_candidates(path)
    assert loaded[0].candidate_id == "a"
    assert loaded[0].license_eligible is True
