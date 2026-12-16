"""Token-budget analysis across embedder and generator tokenizers (ISS-011).

Note on tokens vs words: a tokenizer token is not a word. Subword tokenizers
(HF WordPiece/BPE) split words into pieces, split numbers and identifiers
into multiple tokens, and attach punctuation to neighbouring pieces, so a
text routinely has more tokens than whitespace-separated words — sometimes
fewer (a common word may be one token, contractions/punctuation merged).
Budgets must therefore be set in tokenizer tokens, never word counts;
``word_vs_token_counts`` exists to surface this gap on real data.

Until embedder/generator models are chosen, tokenizers are used behind the
:class:`Tokenizer` protocol: :class:`WhitespaceTokenizer` and
:class:`RegexTokenizer` are offline proxies, and :class:`HuggingFaceTokenizer`
loads a real HF tokenizer lazily (requires the optional `transformers`
package, intentionally not a core dependency).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from html import escape
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class Tokenizer(Protocol):
    """Minimal tokenizer interface needed for budget analysis."""

    name: str

    def encode(self, text: str) -> list[int]:
        """Encode text to token ids (contents are tokenizer-specific)."""
        ...

    def count(self, text: str) -> int:
        return len(self.encode(text))


class WhitespaceTokenizer:
    """Proxy tokenizer: one token per whitespace-separated word."""

    name = "whitespace-proxy"

    def encode(self, text: str) -> list[int]:
        return [hash(word) % 100000 for word in text.split()]

    def count(self, text: str) -> int:
        return len(text.split())


class RegexTokenizer:
    """Proxy tokenizer: word/punctuation pieces (closer to subword counts)."""

    name = "regex-proxy"
    _pattern = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

    def encode(self, text: str) -> list[int]:
        return [hash(tok) % 100000 for tok in self._pattern.findall(text)]

    def count(self, text: str) -> int:
        return len(self._pattern.findall(text))


class HuggingFaceTokenizer:
    """Adapter over a Hugging Face tokenizer (lazy `transformers` import)."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer  # optional dependency, by design

        self.name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        max_len = getattr(self._tokenizer, "model_max_length", None)
        self.max_length: int | None = int(max_len) if isinstance(max_len, int) and max_len < 10**9 else None

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def count(self, text: str) -> int:
        return len(self.encode(text))


class DistributionStats(BaseModel):
    """Token-length distribution over a set of blocks (emission 0 lengths kept)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tokenizer: str
    n_blocks: int = Field(..., ge=0)
    mean: float = 0.0
    p50: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    max: int = 0


def _percentile(sorted_values: list[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[int(rank)])
    frac = rank - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def token_length_distribution(texts: Sequence[str], tokenizer: Tokenizer) -> DistributionStats:
    """Encode every block and summarise the token-length distribution."""
    lengths = sorted(tokenizer.count(text) for text in texts)
    if not lengths:
        return DistributionStats(tokenizer=tokenizer.name, n_blocks=0)
    return DistributionStats(
        tokenizer=tokenizer.name,
        n_blocks=len(lengths),
        mean=sum(lengths) / len(lengths),
        p50=_percentile(lengths, 50),
        p90=_percentile(lengths, 90),
        p95=_percentile(lengths, 95),
        p99=_percentile(lengths, 99),
        max=lengths[-1],
    )


def word_vs_token_counts(texts: Sequence[str], tokenizer: Tokenizer) -> dict[str, float | int]:
    """Words vs tokens over ``texts``: surfaces the token/word gap (see module note)."""
    words = sum(len(text.split()) for text in texts)
    tokens = sum(tokenizer.count(text) for text in texts)
    return {
        "words": words,
        "tokens": tokens,
        "tokens_per_word": (tokens / words) if words else 0.0,
    }


class ChunkBudget(BaseModel):
    """A justified chunk-length budget in embedder tokens (ISS-011 output)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    token_budget: int = Field(..., ge=1, description="Max tokens per chunk (embedder tokens).")
    percentile_used: float = Field(..., description="Block-length percentile the budget derives from.")
    embedder_max_length: int | None = Field(None, description="Embedder hard cap, if known.")
    generator_context_tokens: int | None = Field(None, description="Generator context window, if known.")
    capped_by: str = Field(..., description="'percentile', 'embedder_max', or 'generator_context'.")
    rationale: str


def derive_chunk_budget(
    embedder_stats: DistributionStats,
    embedder_max_length: int | None = None,
    generator_context_tokens: int | None = None,
    percentile: float = 95.0,
) -> ChunkBudget:
    """Set the chunk budget from the embedder distribution, respecting hard caps.

    Budget = the chosen percentile of block token lengths, capped above by the
    embedder's maximum sequence length and by the generator context window
    (a single chunk must always fit the generator context the embedder cap
    alone would allow). The binding constraint is recorded in ``capped_by``.
    """
    value = {
        50.0: embedder_stats.p50,
        90.0: embedder_stats.p90,
        95.0: embedder_stats.p95,
        99.0: embedder_stats.p99,
    }.get(percentile)
    if value is None:
        raise ValueError(f"Unsupported percentile {percentile}; use 50, 90, 95, or 99")
    budget = max(1, int(value))
    capped_by = "percentile"
    for cap, label in (
        (embedder_max_length, "embedder_max"),
        (generator_context_tokens, "generator_context"),
    ):
        if cap is not None and budget > cap:
            budget = max(1, cap)
            capped_by = label
    return ChunkBudget(
        token_budget=budget,
        percentile_used=percentile,
        embedder_max_length=embedder_max_length,
        generator_context_tokens=generator_context_tokens,
        capped_by=capped_by,
        rationale=(
            f"Budget is p{percentile:.0f} of embedder block tokens "
            f"({embedder_stats.tokenizer}), capped by embedder max "
            f"{embedder_max_length} and generator context {generator_context_tokens}."
        ),
    )


def histogram_svg(lengths: Sequence[int], title: str, bins: int = 20) -> str:
    """Dependency-free SVG histogram of token lengths (the ISS-011 plot)."""
    if not lengths:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="120"><text x="10" y="20">{escape(title)}: no blocks</text></svg>'
    lo, hi = min(lengths), max(lengths)
    width = max(1, hi - lo + 1)
    counts = [0] * bins
    for value in lengths:
        bucket = min(bins - 1, (value - lo) * bins // width)
        counts[bucket] += 1
    peak = max(counts) or 1
    bar_w = 600 / bins
    bars = "".join(
        f'<rect x="{10 + i * bar_w:.1f}" y="{100 - (c / peak) * 80:.1f}" '
        f'width="{bar_w - 1:.1f}" height="{(c / peak) * 80:.1f}" fill="steelblue"/>'
        for i, c in enumerate(counts)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="120">'
        f"<title>{escape(title)}</title>"
        f'<text x="10" y="15">{escape(title)} (n={len(lengths)}, min={lo}, max={hi})</text>'
        f"{bars}</svg>"
    )
