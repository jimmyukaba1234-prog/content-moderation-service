# Multi-stage container for the moderation service.
#   docker build --target api    -t content-moderation-api .
#   docker build --target worker -t content-moderation-worker .
#   # add the heavy NSFW image models (torch/transformers/nudenet — Linux wheels, CI/Linux):
#   docker build --target worker --build-arg INSTALL_ML=true -t content-moderation-worker .
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# tesseract-ocr: the default OCR provider (OCR_PROVIDER=tesseract).
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Source + runtime assets (Mongo needs no migration step — indexes are ensured at startup).
COPY pyproject.toml README.md ./
COPY app ./app
COPY scripts ./scripts

# Core deps always. INSTALL_ML=true also installs the optional [ml] extra (the NSFW
# classifiers). The extra is heavy and has Linux wheels — built on CI/Linux, not the
# default local build which stays slim.
ARG INSTALL_ML=false
RUN pip install --upgrade pip \
    && pip install . \
    && if [ "$INSTALL_ML" = "true" ]; then pip install ".[ml]"; fi

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser
USER appuser

# ── API: the FastAPI app ──────────────────────────────────────────────────
FROM base AS api
EXPOSE 8000
# PORT is configurable via env; default 8000 to match settings.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

# ── Worker: drains the arq/Redis listing-screening queue ──────────────────
FROM base AS worker
CMD ["arq", "app.jobs.worker.WorkerSettings"]
