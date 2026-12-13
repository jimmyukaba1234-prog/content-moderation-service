"""arq worker entrypoint for listing screening.

Run with:  arq app.jobs.worker.WorkerSettings

Only used when REDIS_URL is configured. `on_startup` builds the moderation stack
(pipeline + signed callback client + result store) once and stashes it on the arq ctx,
so each job reuses it. CPU inference is slow, hence a generous job timeout.
"""

from __future__ import annotations

from typing import ClassVar

from arq.connections import RedisSettings

from app.core.config import get_settings
from app.core.logging import get_logger
from app.jobs.tasks import process_listing

log = get_logger("app.jobs.worker")


async def on_startup(ctx: dict) -> None:
    # Imported lazily so importing this module never triggers the full dep graph.
    from app.api.deps import get_integration_service, get_stores

    ctx["service"] = get_integration_service()
    ctx["result_store"] = get_stores().results
    ctx["max_tries"] = get_settings().worker_max_tries
    log.info("worker_startup", extra={"event": "worker_startup"})


async def on_shutdown(ctx: dict) -> None:
    log.info("worker_shutdown", extra={"event": "worker_shutdown"})


def _redis_settings() -> RedisSettings:
    url = get_settings().redis_url or "redis://localhost:6379"
    return RedisSettings.from_dsn(url)


class WorkerSettings:
    functions: ClassVar[list] = [process_listing]
    redis_settings = _redis_settings()
    job_timeout = get_settings().worker_job_timeout_seconds
    max_tries = get_settings().worker_max_tries
    on_startup = staticmethod(on_startup)
    on_shutdown = staticmethod(on_shutdown)
