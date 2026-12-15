# ADR 0001 — Record architecture decisions

- Status: Accepted
- Date: 2026-12-15
- Issue: ISS-005

## Context

This project makes many small, consequential choices (corpus, chunking,
fusion, hardware, thresholds). Without a written record, later issues
re-litigate settled questions or silently contradict them, and a reported
result cannot be traced back to the reasoning that produced it.

## Options considered

1. **Architecture Decision Records (this format)** — one numbered Markdown
   file per decision under `docs/decisions/`, immutable once accepted;
   supersede by writing a new ADR that references the old one.
2. **Free-form notes in the README** — rejected: grows unbounded, decisions
   interleave with usage docs, and superseded reasoning is lost.
3. **Issue/PR discussion only** — rejected: discussion is not indexed next
   to the code it governs and rots when issues close.

## Decision

Use option 1. Every consequential decision gets `docs/decisions/NNNN-<slug>.md`
with the sections: Context, Options considered, Decision, Consequences.
Accepted ADRs are never edited in place — a changed decision is a new ADR
that supersedes the old one. ADR 0002 (training hardware) was written
before this template existed; 0001 is reserved for this record-decisions
decision itself.

## Consequences

- Positive: decisions are reviewable in PRs, greppable beside the code, and
  each carries its trade-offs and revisit triggers.
- Negative: small writing overhead per decision; mitigated by keeping ADRs
  short (one screen where possible).
- Follow-up: corpus selection (ISS-006) and other epic decisions each add
  their own numbered ADR.
