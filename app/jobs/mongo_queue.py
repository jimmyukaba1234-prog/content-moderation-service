"""Mongo-backed listing-screening queue (durable, Redis-optional).

When Redis is not configured, listing screening is still durable via the ``mod_jobs``
collection instead of running in-process:

- ``MongoListingQueue.enqueue`` upserts a job doc keyed by ``moderation_id`` (the content
  hash), so a re-submitted identical snapshot is deduped; it also skips if the result
  already exists.
- ``MongoQueueWorker`` atomically **claims** one ready job (``find_one_and_update``, so two
  workers never double-claim), runs the same ``screen_listing`` core the arq task uses,
  and on failure **retries** with backoff (``next_run_at``) up to ``max_tries`` before
  recording a **terminal failed** result. A job stuck in ``processing`` past a lease is
  reclaimed (crash recovery).

Run the worker with:  python -m app.jobs.mongo_worker
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

from pymongo import ReturnDocument

from app.core.logging import get_logger
from app.integration.schemas import ProductModerationEvent
from app.integration.service import IntegrationModerationService
from app.jobs.tasks import record_failed_result, screen_listing

logger = get_logger("app.jobs.mongo_queue")

# Screen callable signature: (event, moderation_id, correlation_id) -> awaitable.
ScreenFn = Callable[[ProductModerationEvent, str, str | None], Awaitable[None]]


def _now() -> datetime:
    return datetime.now(UTC)


class MongoListingQueue:
    """Durable queue on `mod_jobs`. Idempotent by content hash (moderation_id = _id)."""

    def __init__(self, db, result_store: object) -> None:
        self._jobs = db.mod_jobs
        self._result_store = result_store

    async def enqueue(self, event, moderation_id, correlation_id=None) -> bool:
        # Skip if this exact content was already screened.
        existing = await self._result_store.result_by_content_hash(  # type: ignore[attr-defined]
            event.resolved_idempotency_key()
        )
        if existing is not None:
            logger.info(
                "listing_already_screened",
                extra={"event": "listing_already_screened", "moderation_id": moderation_id},
            )
            return False
        now = _now()
        res = await self._jobs.update_one(
            {"_id": moderation_id},
            {
                "$setOnInsert": {
                    "status": "pending",
                    "attempts": 0,
                    "event": event.model_dump(mode="json"),
                    "correlation_id": correlation_id,
                    "next_run_at": now,
                    "claimed_by": None,
                    "claimed_at": None,
                    "error": None,
                    "created_at": now,
                    "updated_at": now,
                }
            },
            upsert=True,
        )
        # Inserted a new job → enqueued; matched an existing one → deduped.
        enqueued = res.upserted_id is not None
        if not enqueued:
            logger.info(
                "listing_enqueue_deduped",
                extra={"event": "listing_enqueue_deduped", "moderation_id": moderation_id},
            )
        return enqueued


class MongoQueueWorker:
    """Polls `mod_jobs`, claims+runs one job at a time, retries, and fails terminally."""

    def __init__(
        self,
        db,
        *,
        service: IntegrationModerationService | None = None,
        result_store: object | None = None,
        max_tries: int = 3,
        lease_seconds: float = 600.0,
        poll_interval_s: float = 1.0,
        worker_id: str = "mongo-worker",
        screen: ScreenFn | None = None,
    ) -> None:
        self._jobs = db.mod_jobs
        self._service = service
        self._result_store = result_store
        self._max_tries = max_tries
        self._lease = lease_seconds
        self._poll = poll_interval_s
        self._worker_id = worker_id
        self._screen = screen  # test override; default uses screen_listing

    async def _run_screen(self, event, moderation_id, correlation_id) -> None:
        if self._screen is not None:
            await self._screen(event, moderation_id, correlation_id)
            return
        await screen_listing(
            self._service, self._result_store, event, moderation_id, correlation_id
        )

    async def claim_one(self) -> dict | None:
        """Atomically claim one ready job (pending & due, or a stale-lease processing one)."""

        now = _now()
        stale_before = now - timedelta(seconds=self._lease)
        return await self._jobs.find_one_and_update(
            {
                "$or": [
                    {"status": "pending", "next_run_at": {"$lte": now}},
                    {"status": "processing", "claimed_at": {"$lte": stale_before}},
                ]
            },
            {"$set": {"status": "processing", "claimed_by": self._worker_id, "claimed_at": now}},
            sort=[("next_run_at", 1)],
            return_document=ReturnDocument.AFTER,
        )

    async def process_one(self) -> bool:
        """Claim and process a single job. Returns False if no job was ready."""

        doc = await self.claim_one()
        if doc is None:
            return False
        moderation_id = doc["_id"]
        correlation_id = doc.get("correlation_id")
        event = ProductModerationEvent.model_validate(doc["event"])
        try:
            await self._run_screen(event, moderation_id, correlation_id)
            await self._jobs.update_one(
                {"_id": moderation_id},
                {"$set": {"status": "done", "error": None, "updated_at": _now()}},
            )
            return True
        except Exception as exc:  # noqa: BLE001 - classify retry vs terminal
            attempts = int(doc.get("attempts", 0)) + 1
            now = _now()
            if attempts < self._max_tries:
                await self._jobs.update_one(
                    {"_id": moderation_id},
                    {
                        "$set": {
                            "status": "pending",
                            "attempts": attempts,
                            "next_run_at": now + timedelta(seconds=2**attempts),
                            "error": str(exc)[:200],
                            "claimed_by": None,
                            "claimed_at": None,
                            "updated_at": now,
                        }
                    },
                )
                logger.warning(
                    "listing_screen_retry",
                    extra={"event": "listing_screen_retry", "moderation_id": moderation_id,
                           "attempts": attempts, "max_tries": self._max_tries},
                )
            else:
                await self._jobs.update_one(
                    {"_id": moderation_id},
                    {"$set": {"status": "failed", "attempts": attempts,
                              "error": str(exc)[:200], "updated_at": now}},
                )
                if self._result_store is not None:
                    await record_failed_result(
                        self._result_store, event, moderation_id, correlation_id, str(exc)
                    )
                logger.error(
                    "listing_screen_failed_terminal",
                    extra={"event": "listing_screen_failed_terminal",
                           "moderation_id": moderation_id, "max_tries": self._max_tries},
                )
            return True

    async def run_forever(self) -> None:  # pragma: no cover - driven by the worker process
        import asyncio

        logger.info("mongo_worker_started", extra={"event": "mongo_worker_started"})
        while True:
            try:
                did = await self.process_one()
            except Exception:
                logger.exception("mongo_worker_iteration_failed")
                did = False
            if not did:
                await asyncio.sleep(self._poll)
