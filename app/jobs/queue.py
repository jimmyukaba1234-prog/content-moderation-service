"""Listing-screening job queue abstraction.

Two interchangeable backends behind one `enqueue(...)` contract so the route never
branches on configuration:

- `ArqListingQueue` — durable: pushes the job onto an arq (Redis) queue. Idempotency is
  by content hash — the deterministic `moderation_id` is used as arq's `_job_id`, so a
  re-submitted identical snapshot is refused by Redis. Retries + the terminal failed
  state live in the worker task (`app.jobs.tasks`).
- `InProcessListingQueue` — fallback when REDIS_URL is unset: runs the job as a
  background asyncio task via `InProcessJobRunner` (NOT durable). Behaviour matches the
  pre-queue implementation.

`CapturingListingQueue` is a test double.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings

from app.core.logging import get_logger
from app.integration.schemas import ProductModerationEvent
from app.integration.service import IntegrationModerationService
from app.jobs.runner import InProcessJobRunner

logger = get_logger("app.jobs.queue")


@runtime_checkable
class ListingScreeningQueue(Protocol):
    async def enqueue(
        self,
        event: ProductModerationEvent,
        moderation_id: str,
        correlation_id: str | None = None,
    ) -> bool:
        """Schedule listing screening. Returns False if deduplicated/already screened."""
        ...


class InProcessListingQueue:
    """Non-durable fallback: screen in-process via the InProcessJobRunner."""

    def __init__(
        self,
        runner: InProcessJobRunner,
        service: IntegrationModerationService,
        result_store: object | None = None,
    ) -> None:
        self._runner = runner
        self._service = service
        self._result_store = result_store

    async def enqueue(self, event, moderation_id, correlation_id=None) -> bool:
        def _job(ev=event, mid=moderation_id, cid=correlation_id):
            return self._service.run(
                ev, mid, correlation_id=cid, result_store=self._result_store
            )

        return self._runner.submit(moderation_id, _job)


class ArqListingQueue:
    """Durable queue backed by arq/Redis."""

    def __init__(self, *, redis_url: str, result_store: object) -> None:
        self._redis_url = redis_url
        self._result_store = result_store
        self._pool: ArqRedis | None = None

    async def _get_pool(self) -> ArqRedis:
        if self._pool is None:
            self._pool = await create_pool(RedisSettings.from_dsn(self._redis_url))
        return self._pool

    async def aclose(self) -> None:
        if self._pool is not None:
            await self._pool.aclose()
            self._pool = None

    async def enqueue(self, event, moderation_id, correlation_id=None) -> bool:
        # Idempotency by content hash: if we already screened this exact content, skip.
        existing = await self._result_store.result_by_content_hash(  # type: ignore[attr-defined]
            event.resolved_idempotency_key()
        )
        if existing is not None:
            logger.info(
                "listing_already_screened",
                extra={"event": "listing_already_screened", "moderation_id": moderation_id},
            )
            return False
        pool = await self._get_pool()
        # `_job_id=moderation_id` dedupes duplicate enqueues of the same content at the
        # queue level (arq refuses a job whose id is already queued/in-progress).
        job = await pool.enqueue_job(
            "process_listing",
            moderation_id,
            event.model_dump(mode="json"),
            correlation_id,
            _job_id=moderation_id,
        )
        if job is None:
            logger.info(
                "listing_enqueue_deduped",
                extra={"event": "listing_enqueue_deduped", "moderation_id": moderation_id},
            )
            return False
        return True


class CapturingListingQueue:
    """Test double: records enqueues (with content-hash dedup) without running them."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self.enqueued: list[tuple[str, ProductModerationEvent, str | None]] = []

    async def enqueue(self, event, moderation_id, correlation_id=None) -> bool:
        if moderation_id in self._seen:
            return False
        self._seen.add(moderation_id)
        self.enqueued.append((moderation_id, event, correlation_id))
        return True
