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
