# Experiment note — <run_id>

Copy this file to `experiments/<run_id>.md` before starting a run.
**Hypothesis and Stop rule must be filled in before any run starts**;
the remaining fields are completed after the run and logged via
`ExperimentTracker` (see `src/rag_engine/evaluation/tracker.py`).

## Hypothesis (required before the run)

What do we expect to happen, and why? One or two sentences, falsifiable.

## Stop rule (required before the run)

What outcome ends this experiment: success threshold, failure threshold,
budget (wall-clock / GPU-hours / USD), or max runs. No runaway sweeps.

## Config hash

- Config hash (SHA-256[:16], from `ExperimentRun`):
- Git commit:
- Key parameters (model, data snapshot, seed, retrieval/generation settings):

## Result

Numbers only, each linked to its run ID in `experiments/runs.jsonl`,
with uncertainty where the harness reports it.

## Decision

Ship / iterate / abandon, and what happens next (next experiment or ADR).
