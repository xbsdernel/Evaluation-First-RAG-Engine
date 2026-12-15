# ADR 0002 — Training hardware: local RTX 3060 first, cloud as overflow

- Status: Accepted (ISS-003)
- Date: 2026-12-15
- Note: `0001-record-decisions.md` is reserved by ISS-005; this ADR was
  written first chronologically, hence the higher number.

## Context

Encoder fine-tuning (E2, ISS-025) and cross-encoder distillation (E3,
ISS-031) need a CUDA GPU. The dev host has an NVIDIA GeForce RTX 3060
(6 GB, driver 546.30 / CUDA 12.3) already owned. Training runs are short
compared with final benchmark sweeps, so wall-clock cost matters more than
peak throughput at this stage.

## Options considered

| Option | VRAM | Cost (approx.) | Notes |
|---|---|---|---|
| Local RTX 3060 (owned) | 6 GB | ~$0.04/hr electricity (see below) | No rental, data stays local, matches `Dockerfile.cuda` (cu121) |
| Rent cloud A100 40 GB | 40 GB | ~$1–2/hr on-demand (market estimate, not a quote) | Fast, large batches, per-run billing and setup time |
| Rent cloud T4/L4 | 16 GB | ~$0.35–0.60/hr (market estimate, not a quote) | Middle ground if 6 GB is too small |

Local electricity estimate: ~0.25 kW whole-system draw under training load
× $0.15/kWh ≈ $0.04/hr. Cloud figures are order-of-magnitude on-demand
market ranges recorded for comparison, not vendor quotes.

## Decision

Train locally on the RTX 3060 first via the `train` compose service
(`Dockerfile.cuda`, GPU behind the `gpu` profile). Rent cloud GPU time only
if a run exceeds local memory or time budgets; record any such rental and
its actual cost in the experiment note for that run.

## Consequences

- Positive: near-zero marginal cost, reproducible local environment,
  images tagged by git SHA.
- Negative: 6 GB VRAM caps encoder model size and batch size for ISS-025;
  gradient accumulation / smaller batches may be needed.
- Revisit trigger: an OOM that cannot be fixed by batch/accumulation
  tuning, or a training run projected to exceed ~8 wall-clock hours.
