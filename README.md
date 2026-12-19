# Evaluation-First RAG Engine

A research-grade Retrieval-Augmented Generation system built around a rigorous measurement-first methodology — no component is promoted until it beats its baseline on a sealed benchmark with statistically validated confidence intervals.

---

## Overview

Most RAG implementations ship retrieval improvements without reliable measurement. This project inverts that order: the evaluation harness, benchmark, and statistical framework are built before any retrieval experiment runs, and every architectural decision is gated by a paired bootstrap significance test.

The system covers the full RAG stack — from corpus ingestion and chunking through hybrid retrieval, encoder fine-tuning, cross-encoder reranking, structured generation, and grounding verification — with an observability layer and a CI evaluation gate that enforces performance thresholds on every pull request.

---

## Key Engineering Features

**Measurement Infrastructure**
- Retrieval metrics (Recall@k, MRR, nDCG@k) implemented from scratch and verified against `ranx` / `pytrec_eval` to 1e-6
- Paired bootstrap confidence intervals and permutation tests with Holm / Benjamini–Hochberg multiple-comparison correction
- Pre-registration enforced: hypothesis and stop rule committed before any experiment run
- Failure waterfall that attributes each lost question to its earliest pipeline stage (parse, retrieval, ranking, context, generation, grounding)

**Corpus and Retrieval**
- Character-offset-preserving parsers for Markdown, reStructuredText, and HTML — offsets survive every transformation and are the basis for relevance judgements
- MinHash-LSH deduplication with a CI leakage test that blocks any test chunk with a near-duplicate in train
- BM25 with technical-text tokenization (camelCase / snake_case splitting, identifier preservation), tuned on the synthetic dev set, parity-checked against Lucene/Pyserini
- Dense bi-encoder baseline with flat (brute-force) exact search as the ANN recall ground truth
- Hybrid retrieval via RRF and score fusion, then LightGBM LambdaRank with document-grouped cross-validation

**Encoder Fine-Tuning**
- InfoNCE with in-batch negatives, mixed precision (bf16/fp16), gradient accumulation
- ANCE-style hard-negative mining with positive-aware false-negative filtering
- Checkpoint-and-resume with deterministic loss curve reproduction
- Vector compression benchmarks: float32, int8, binary (with rescoring), Matryoshka truncation

**Index and Serving**
- FAISS (flat / HNSW / IVF-PQ) and pgvector HNSW backends with recall-versus-QPS curves and filtered-search benchmarks at three selectivity levels
- FastAPI async service with per-stage latency budgets, graceful degradation, and load shedding
- OpenTelemetry spans and Prometheus histograms on every pipeline stage
- Blue-green index lifecycle with shadow comparison, metric gates, and one-command rollback

**Generation and Grounding**
- Structured output via guided decoding (vLLM); answer schema includes `answer`, `quotes[]`, and `abstain`
- LLM-as-judge with human-agreement validation (Cohen's κ), frozen prompt and model version, documented failure modes
- Programmatic quote verifier (fuzzy substring matching after Unicode/whitespace normalization)
- Claim entailment checker with NLI scoring
- Abstention calibration via risk-coverage curves and logistic regression over retriever, reranker, and verifier signals

**Robustness and CI**
- Security robustness suite: indirect prompt injection, corpus poisoning, ACL leakage — attack-success rates measured with and without each defence
- CI evaluation gate using paired bootstrap intervals on a pinned sample; LLM calls are cached so the job is cheap
- Load testing with Locust; p95 latency and error-rate SLOs are checked in CI

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        Query Interface                           │
│                     FastAPI  ·  Redis cache                      │
└───────────────────────────────┬──────────────────────────────────┘
                                │
              ┌─────────────────▼──────────────────┐
              │          Retrieval Policy           │
              │   fixed · rewrite · router (Adaptive-RAG) │
              └──┬───────────────────┬─────────────┘
                 │                   │
    ┌────────────▼──────┐  ┌─────────▼──────────────┐
    │   BM25 Retriever  │  │  Dense Bi-Encoder       │
    │  (bm25s / Lucene) │  │  (fine-tuned encoder)   │
    │  Inverted index   │  │  FAISS · pgvector HNSW  │
    └────────────┬──────┘  └─────────┬──────────────┘
                 └────────┬──────────┘
                          │
              ┌───────────▼───────────┐
              │   Hybrid Fusion       │
              │   RRF · score fusion  │
              │   LambdaMART (LGBM)   │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Cross-Encoder       │
              │   Reranker            │
              │  (distilled student)  │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Context Assembler   │
              │  top-k · merge-adj    │
              │  parent-section       │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Generator           │
              │   vLLM guided decode  │
              │   structured output   │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Grounding Layer     │
              │  quote verifier       │
              │  claim entailment     │
              │  abstention policy    │
              └───────────────────────┘
```

**Offline pipeline (DVC-managed)**

```
Raw snapshot → Parsers (char offsets) → MinHash-LSH dedup
    → Train / test split (leakage tested) → Chunk variants + span map
    → BM25 index · Dense embeddings → FAISS / pgvector indexes
    → Synthetic queries (InPars/Promptagator) → Hard negatives
    → Encoder fine-tuning → LLM teacher labels → Reranker distillation
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.11+, Pydantic v2, `src/` layout |
| **Data versioning** | DVC, MLflow (experiment tracking) |
| **Parsing** | markdown-it-py, docutils, Beautiful Soup |
| **Deduplication** | datasketch (MinHash-LSH) |
| **BM25** | bm25s / Pyserini (Lucene parity) |
| **Embeddings** | Hugging Face Transformers, sentence-transformers |
| **Training** | PyTorch (bf16/fp16 AMP), gradient accumulation, GradCache |
| **Reranking** | Cross-encoder (monoBERT-style); distillation via Margin-MSE |
| **Learned fusion** | LightGBM LambdaRank |
| **ANN indexes** | FAISS (flat / HNSW / IVF-PQ), pgvector |
| **Serving** | FastAPI (async), vLLM (guided decoding), Redis |
| **Storage** | PostgreSQL + pgvector |
| **Observability** | OpenTelemetry, Prometheus |
| **Evaluation** | ranx, pytrec_eval, SciPy bootstrap |
| **CI / infra** | GitHub Actions, Docker / Docker Compose, Locust |
| **Demo** | Streamlit |

---

## Repository Structure

```
.
├── src/
│   └── rag_engine/
│       ├── schemas/          # Pydantic: Doc, Chunk, Span, Qrel, Run, TraceEvent
│       ├── gateway/          # LLM gateway: caching, cost tracing, fake backend
│       ├── corpus/           # Parsers, dedup, splits, span map
│       ├── retrieval/        # BM25, dense, hybrid fusion, policy
│       ├── reranker/         # Cross-encoder, distillation
│       ├── generation/       # Guided decode, context assembly, grounding
│       ├── evaluation/       # Metrics, bootstrap CI, waterfall attribution
│       └── serving/          # FastAPI app, latency budgeting, observability
├── experiments/              # Experiment notes (hypothesis · stop rule · config hash · result · decision)
├── docs/
│   └── decisions/            # Architecture decision records (ADRs)
├── tests/                    # pytest: unit, golden-file, parity, slow, gpu marks
├── data/                     # DVC-managed (raw snapshot, indexes, model outputs)
├── Dockerfile                # CPU service image
├── Dockerfile.cuda           # GPU training image (CUDA, pinned)
├── docker-compose.yml        # Postgres, pgvector, Redis
├── pyproject.toml
└── dvc.yaml                  # Pipeline graph mirrors the S-stage workflow
```

---

## Getting Started

### Prerequisites

- Docker and Docker Compose
- NVIDIA GPU with CUDA 12+ (for training stages only)

### Setup

```bash
# Clone and install
git clone https://github.com/<your-handle>/rag-engine.git
cd rag-engine
pip install -e ".[dev]"

# Pull versioned data artifacts
dvc pull

# Start local dependencies (Postgres + Redis)
docker compose up -d

# Run the test suite
pytest -q                        # unit tests (CPU, offline)
pytest -q -m gpu                 # GPU-dependent tests
```

### Reproduce headline results

```bash
python -m rag_engine.evaluate reproduce --run-id <run_id>
```

Each run ID maps to a frozen config hash and a DVC-tracked artifact set. The reproduce command re-runs evaluation and prints the metric table with bootstrap confidence intervals.

---

## Experimental Scope

The project tracks seven experiment groups (E1–E7) across four retrieval configurations, two encoder variants, two reranker configurations, and three context assemblers. All comparisons use paired bootstrap confidence intervals on the sealed gold benchmark (≥200 verified questions, stratified by type).

| Experiment | Description |
|---|---|
| E1 | Hybrid fusion: RRF, score fusion, LambdaMART vs. individual retrievers |
| E2 | Fine-tuned encoder vs. off-the-shelf baselines |
| E3 | Distilled cross-encoder vs. off-the-shelf reranker |
| E4 | Structured generator: closed-book vs. oracle-context vs. retrieved context |
| E5 | Context assembler ablation: top-k vs. merge-adjacent vs. parent-section |
| E6 | Retrieval policy: fixed pipeline vs. query rewrite vs. router |
| E7 | Abstention calibration: risk-coverage curves across confidence signals |

Negative results are reported. If a component does not beat its baseline after two pre-registered attempts (K2 rule), that result is documented rather than discarded.

---

## Design Principles

- **Measure before you build.** The harness, benchmark, and statistical framework are prerequisites, not afterthoughts.
- **Offset-preserving from the start.** Gold evidence is stored as character spans; chunking is an ablation, not the unit of truth.
- **No data leakage.** Document-grouped splits and a CI leakage test prevent test contamination.
- **Reproducibility over convenience.** Every result links to a run ID, a config hash, and a DVC-pinned artifact set.
- **Honest reporting.** Every comparison shows the paired delta and its bootstrap interval. No means-only tables.

---

## License

See [LICENSE](LICENSE) for terms. The corpus license and redistribution rights are documented in the benchmark dataset card under `docs/`.
