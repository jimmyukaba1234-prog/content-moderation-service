# Content Moderation Service

A standalone content moderation microservice built with FastAPI. It checks marketplace content (product listings, chat messages and images) and returns a decision: ALLOW, WARN, REVIEW or REMOVE, with a severity and the reasons behind it.

## Features

- **Text moderation:** a YAML rule engine for prohibited items, contact sharing and scams, plus an optional LLM signal.
- **Image moderation:** OCR with Tesseract and optional NSFW models, with SSRF-safe image fetching and short-lived temp files.
- **Pluggable providers:** local Ollama (qwen2.5), any OpenAI-compatible API such as DeepSeek, an offline mock, or none for a rules-only service.
- **Policy safeguards:** AI signals can raise a decision to review, but rules stay in charge of hard removals.
- **Shadow mode:** run moderation per surface without blocking users, to compare decisions safely.
- **Feedback loop:** record moderator outcomes to tune rules and thresholds.
- **Async jobs:** MongoDB store and job queue, with an optional arq and Redis queue.
- **Evaluation harness:** labelled fixtures and baseline comparisons under tests/eval.

## Tech stack

Python 3.11, FastAPI, Pydantic, MongoDB, Redis (optional), Ollama or OpenAI-compatible LLMs, Tesseract OCR, Docker Compose and GitHub Actions CI.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # safe example values only

uvicorn app.main:app --reload   # http://127.0.0.1:8000/docs
pytest                          # runs fully offline
```

The service runs with no AI credentials. Defaults are TEXT_PROVIDER=mock and every other provider set to none. Set TEXT_PROVIDER=none for a pure rules-only service.

## Local stack

```bash
docker compose up -d mongo
ollama serve && ollama pull qwen2.5:1.5b-instruct
docker compose up api worker
```

To use Redis instead, run docker compose --profile redis up -d redis, set REDIS_URL on the api and worker, and start the worker with arq app.jobs.worker.WorkerSettings.

## API

| Method | Path | Description |
| ------ | ---- | ----------- |
| GET | /health | Liveness probe |
| GET | /ready | Readiness probe (200 or 503) |
| POST | /api/v1/moderate/product | Moderate a product listing |
| POST | /api/v1/moderate/message | Moderate a chat message |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/moderate/message \
  -H 'Content-Type: application/json' \
  -d '{"text": "lets move to whatsapp to finish the deal"}'
```

## Docker

```bash
docker build --target api    -t content-moderation-api .
docker build --target worker -t content-moderation-worker .
docker run -p 8000:8000 content-moderation-api
```

## Configuration

All settings are environment variables. See .env.example for the full list with safe defaults.

## Project layout

```
app/
  api/          HTTP routes
  core/         settings
  domain/       models and enums
  imaging/      image fetching and processing
  jobs/         background worker
  pipeline/     moderation policy
  providers/    LLM and mock providers
  rules/        rule engine and rules.yaml
  store/        MongoDB and in-memory stores
tests/          unit, integration and eval tests
```
