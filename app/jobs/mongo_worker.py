"""Mongo-backed queue worker entrypoint (used when Redis is not configured).

Run with:  python -m app.jobs.mongo_worker

Drains the ``mod_jobs`` collection: claims ready jobs, runs the screening pipeline +
callback, persists results, retries with backoff, and fails terminally after
``WORKER_MAX_TRIES``. Requires ``MONGO_URL`` (the durable store/queue backend).
"""

from __future__ import annotations

import asyncio

from app.api.deps import get_integration_service, get_stores
from app.core.config import get_settings
from app.core.logging import get_logger
from app.jobs.mongo_queue import MongoQueueWorker
from app.store.mongo import ensure_indexes

logger = get_logger("app.jobs.mongo_worker")


async def run() -> None:
    settings = get_settings()
    stores = get_stores()
    if stores.db is None:
        raise RuntimeError(
            "MONGO_URL is required to run the Mongo queue worker (the store backend is in-memory)."
        )
    await ensure_indexes(stores.db)
    worker = MongoQueueWorker(
        stores.db,
        service=get_integration_service(),
        result_store=stores.results,
        max_tries=settings.worker_max_tries,
        lease_seconds=2 * settings.worker_job_timeout_seconds,
    )
    await worker.run_forever()


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(run())
