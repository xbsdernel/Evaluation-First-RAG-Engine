# Evaluation-First RAG Engine

A research-grade Retrieval-Augmented Generation system built around a rigorous measurement-first methodology.

See the full README in the project documentation.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
rag --help
```

## Docker (ISS-003)

Fresh machine to tests passing, two commands:

```bash
docker compose build dev
docker compose run --rm dev
```

GPU readiness inside the training image (needs NVIDIA driver + container toolkit):

```bash
docker compose --profile gpu run --rm train
```

Training-hardware choice and cost per hour: `docs/decisions/0002-training-hardware.md`.

## Decisions and experiment notes (ISS-005)

- Architecture decisions are recorded as ADRs in `docs/decisions/`; start with `docs/decisions/0001-record-decisions.md`.
- Every experiment run starts from `experiments/_template.md` (hypothesis and stop rule filled in before the run).
