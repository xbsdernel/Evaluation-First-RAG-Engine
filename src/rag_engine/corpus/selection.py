"""Corpus selection: rubric, closed-book probe, and Gate G0 (ISS-006).

The probe asks the gateway the same 20 questions per candidate with NO
retrieval context (closed-book by construction), scores answers against
required keywords, and Gate G0 selects the eligible candidate with the
poorest closed-book accuracy. This module is the machinery; a real
selection additionally requires (a) a human-approved candidate shortlist
with license texts and (b) a real backend behind the gateway. Scores
produced with `FakeBackend` are test fixtures, never selection evidence.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rag_engine.gateway import LLMGateway

# One-day rubric dimensions (weights sum to 1.0 applied by callers if they
# want an aggregate; Gate G0 itself uses closed-book accuracy directly).
RUBRIC_DIMENSIONS = ("license", "size", "structure", "recency", "closed_book")


class CorpusCandidate(BaseModel):
    """One shortlisted corpus candidate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str = Field(..., description="Short stable id, e.g. 'cand-a'.")
    name: str
    source_repo: str = Field(..., description="GitHub 'owner/repo' the snapshot is fetched from (ISS-007).")
    license_name: str
    license_text: str = Field("", description="License text; REQUIRED verbatim in the decision ADR.")
    license_eligible: bool = Field(..., description="Human/legal call: may this corpus be used?")
    n_documents: int | None = Field(None, ge=0)
    size_bytes: int | None = Field(None, ge=0)
    formats: list[str] = Field(default_factory=list, description="e.g. markdown, rst, html")
    recency: str = Field("", description="Last-content-update note (date or commit).")
    structure_notes: str = ""


class ProbeQuestion(BaseModel):
    """One closed-book probe question with a deterministic keyword rubric."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: str
    question: str
    required_keywords: list[str] = Field(..., min_length=1)


class QuestionScore(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: str
    score: float = Field(..., ge=0.0, le=1.0, description="Fraction of required keywords present.")
    answer: str


class ProbeResult(BaseModel):
    """Closed-book probe outcome for one candidate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    n_questions: int = Field(..., ge=0)
    accuracy: float = Field(..., ge=0.0, le=1.0, description="Mean per-question score (closed-book).")
    scores: tuple[QuestionScore, ...] = ()
    total_cost_usd: float = Field(0.0, ge=0.0)


def keyword_score(answer: str, required_keywords: Sequence[str]) -> float:
    """Fraction of required keywords appearing in the answer (case-insensitive)."""
    lowered = answer.lower()
    hits = sum(1 for kw in required_keywords if kw.lower() in lowered)
    return hits / len(required_keywords)


Scorer = Callable[[str, Sequence[str]], float]


class ClosedBookProbe:
    """Runs probe questions through the gateway with no retrieval context."""

    def __init__(self, gateway: LLMGateway, scorer: Scorer = keyword_score) -> None:
        self.gateway = gateway
        self.scorer = scorer

    def run(self, candidate: CorpusCandidate, questions: Sequence[ProbeQuestion]) -> ProbeResult:
        traces_before = len(self.gateway.traces)
        scores: list[QuestionScore] = []
        for question in questions:
            result = self.gateway.generate(
                [
                    {"role": "system", "content": "Answer concisely from memory. No retrieval is available."},
                    {"role": "user", "content": question.question},
                ]
            )
            scores.append(
                QuestionScore(
                    question_id=question.question_id,
                    score=self.scorer(result.text, question.required_keywords),
                    answer=result.text,
                )
            )
        new_traces = self.gateway.traces[traces_before:]
        accuracy = sum(s.score for s in scores) / len(scores) if scores else 0.0
        return ProbeResult(
            candidate_id=candidate.candidate_id,
            n_questions=len(scores),
            accuracy=accuracy,
            scores=tuple(scores),
            total_cost_usd=sum(t.cost_usd or 0.0 for t in new_traces),
        )


class SelectionDecision(BaseModel):
    """Gate G0 outcome: poorest closed-book accuracy among eligible candidates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    winner_id: str
    gate_g0: str = Field(..., description="Always 'pass' when a winner is selected under G0.")
    rationale: str
    accuracies: dict[str, float]


def select_winner(
    candidates: Sequence[CorpusCandidate], results: Sequence[ProbeResult]
) -> SelectionDecision:
    """Gate G0: among license-eligible candidates with probe results, lowest accuracy wins."""
    by_id = {r.candidate_id: r for r in results}
    eligible = [c for c in candidates if c.license_eligible and c.candidate_id in by_id]
    if not eligible:
        raise ValueError("Gate G0: no license-eligible candidate has a probe result")
    winner = min(eligible, key=lambda c: (by_id[c.candidate_id].accuracy, c.candidate_id))
    accuracies = {c.candidate_id: by_id[c.candidate_id].accuracy for c in eligible}
    return SelectionDecision(
        winner_id=winner.candidate_id,
        gate_g0="pass",
        rationale=(
            f"Gate G0: {winner.candidate_id} has the poorest closed-book accuracy "
            f"({accuracies[winner.candidate_id]:.3f}) among license-eligible candidates "
            f"{sorted(accuracies)}; accuracies={accuracies}."
        ),
        accuracies=accuracies,
    )


def render_decision_adr(
    decision: SelectionDecision,
    candidates: Sequence[CorpusCandidate],
    results: Sequence[ProbeResult],
    *,
    adr_number: int = 3,
    date: str,
) -> str:
    """Render the ISS-006 decision ADR (winner + license text + all scores + G0 check)."""
    by_id = {c.candidate_id: c for c in candidates}
    result_by_id = {r.candidate_id: r for r in results}
    winner = by_id[decision.winner_id]
    lines = [
        f"# ADR {adr_number:04d} — Corpus selection (closed-book probe)",
        "",
        "- Status: Accepted",
        f"- Date: {date}",
        "- Issue: ISS-006",
        f"- Gate G0: {decision.gate_g0} — {decision.rationale}",
        "",
        "## Context",
        "",
        "Closed-book probe: the same questions per candidate, no retrieval, "
        "scored against a fixed rubric. Gate G0 prefers the corpus current "
        "models have NOT memorised (poorest closed-book accuracy), leaving "
        "headroom for retrieval to matter.",
        "",
        "## Options considered",
        "",
        "| Candidate | Repo | License | License eligible | Closed-book accuracy |",
        "|---|---|---|---|---|",
    ]
    for candidate in candidates:
        accuracy = result_by_id.get(candidate.candidate_id)
        acc = f"{accuracy.accuracy:.3f} (n={accuracy.n_questions})" if accuracy else "no probe result"
        lines.append(
            f"| {candidate.candidate_id} | {candidate.source_repo} | {candidate.license_name} "
            f"| {candidate.license_eligible} | {acc} |"
        )
    lines += [
        "",
        "## Decision",
        "",
        f"Winner: **{winner.candidate_id} — {winner.name}** (`{winner.source_repo}`).",
        "",
        f"Gate G0 explicitly checked: {decision.rationale}",
        "",
        "### Winner license text (verbatim)",
        "",
        winner.license_text or "(MISSING — decision cannot be accepted without the license text)",
        "",
        "## Consequences",
        "",
        "- Snapshot and parsing follow ISS-007/ISS-008 against this corpus only.",
        "- Probe questions, scores, and config hash are recorded with this ADR.",
    ]
    return "\n".join(lines) + "\n"


def load_candidates(path: Path | str) -> list[CorpusCandidate]:
    """Load a candidate shortlist JSON file (list of candidate objects)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [CorpusCandidate.model_validate(item) for item in data]
