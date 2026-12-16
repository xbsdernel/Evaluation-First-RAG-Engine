"""ISS-011: token-length distributions, budget derivation, histogram plot."""

from __future__ import annotations

import pytest

from rag_engine.corpus import (
    RegexTokenizer,
    WhitespaceTokenizer,
    derive_chunk_budget,
    histogram_svg,
    token_length_distribution,
    word_vs_token_counts,
)

TEXTS = ["one two three", "one", "one two three four five six seven"]


def test_distribution_stats() -> None:
    stats = token_length_distribution(TEXTS, WhitespaceTokenizer())
    assert stats.n_blocks == 3
    assert stats.max == 7
    assert stats.p50 == 3.0
    assert stats.mean == pytest.approx(11 / 3)


def test_empty_distribution() -> None:
    stats = token_length_distribution([], WhitespaceTokenizer())
    assert stats.n_blocks == 0 and stats.max == 0


def test_budget_from_percentile() -> None:
    stats = token_length_distribution(TEXTS, WhitespaceTokenizer())
    budget = derive_chunk_budget(stats, percentile=50)
    assert budget.token_budget == 3
    assert budget.capped_by == "percentile"


def test_budget_respects_embedder_and_generator_caps() -> None:
    stats = token_length_distribution(TEXTS, WhitespaceTokenizer())
    by_embedder = derive_chunk_budget(stats, embedder_max_length=5, percentile=99)
    assert by_embedder.token_budget == 5
    assert by_embedder.capped_by == "embedder_max"
    by_generator = derive_chunk_budget(
        stats, embedder_max_length=100, generator_context_tokens=4, percentile=99
    )
    assert by_generator.token_budget == 4
    assert by_generator.capped_by == "generator_context"


def test_unsupported_percentile_raises() -> None:
    stats = token_length_distribution(TEXTS, WhitespaceTokenizer())
    with pytest.raises(ValueError):
        derive_chunk_budget(stats, percentile=80)


def test_word_vs_token_gap_surfaced() -> None:
    counts = word_vs_token_counts(["don't split camelCase identifiers!"], RegexTokenizer())
    assert counts["tokens"] > counts["words"]  # punctuation/subwords inflate token count
    assert counts["tokens_per_word"] > 1.0


def test_histogram_svg_plot() -> None:
    svg = histogram_svg([1, 2, 2, 3, 10], "embedder tokens")
    assert "<svg" in svg and "<rect" in svg
    assert "embedder tokens" in svg
    assert "no blocks" in histogram_svg([], "empty")
