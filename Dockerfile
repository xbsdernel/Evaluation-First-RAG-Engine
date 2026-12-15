# CPU dev image for rag-engine (ISS-003).
# Pinned base image; Python dependencies pinned in requirements.lock.
# Tag with the git SHA at build time, e.g.:
#   docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t rag-engine-dev:<sha> .
FROM python:3.12.12-slim-bookworm

ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision="$GIT_SHA" \
      org.opencontainers.image.title="rag-engine-dev"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.lock ./
RUN pip install --upgrade pip==25.3 \
 && pip install -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
RUN pip install -e . --no-deps

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

CMD ["pytest", "-ra", "-q", "-m", "not slow and not gpu"]
