"""Mongo-backed queue tests — against a real local Mongo (skip if unreachable)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from app.integration.schemas import ProductModerationEvent
from app.jobs.mongo_queue import MongoListingQueue, MongoQueueWorker
from app.store.mongo import MongoResultStore
from tests.store.mongo import requires_mongo, run_mongo


def test_queue_selection_three_way(monkeypatch):
    """REDIS_URL -> arq; else MONGO_URL -> Mongo; else in-process."""
    from app.api import deps
    from app.jobs.queue import ArqListingQueue, InProcessListingQueue

    def _clear():
        deps.get_listing_queue.cache_clear()
        deps.get_stores.cache_clear()
        deps.get_integration_service.cache_clear()

    # Offline providers so the in-process branch can build its pipeline without tesseract.
    for k in ("TEXT_PROVIDER", "IMAGE_PROVIDER", "CONSISTENCY_CHECKER", "OCR_PROVIDER"):
        monkeypatch.setenv(k, "none" if k != "TEXT_PROVIDER" else "heuristic")
    from app.core.config import get_settings

    monkeypatch.setenv("REDIS_URL", "redis://localhost:56379")
    monkeypatch.delenv("MONGO_URL", raising=False)
    get_settings.cache_clear()
    _clear()
    assert isinstance(deps.get_listing_queue(), ArqListingQueue)

    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("MONGO_URL", "mongodb://localhost:57017")
    get_settings.cache_clear()
    _clear()
    assert isinstance(deps.get_listing_queue(), MongoListingQueue)

    monkeypatch.delenv("MONGO_URL", raising=False)
    get_settings.cache_clear()
    _clear()
    assert isinstance(deps.get_listing_queue(), InProcessListingQueue)
    get_settings.cache_clear()
    _clear()


def _event(pid: str = "p1", v: int = 1) -> ProductModerationEvent:
    return ProductModerationEvent.model_validate(
        {
            "eventId": "e1",
            "eventType": "product.created",
            "correlationId": "c1",
            "entity": {"id": pid, "contentVersion": v, "title": "t", "description": "d", "images": []},
        }
    )


@requires_mongo
def test_enqueue_then_worker_marks_done():
    async def body(db):
        rs = MongoResultStore(db)
        q = MongoListingQueue(db, rs)
        seen: list[str] = []

        async def screen(ev, mid, cid):
            seen.append(mid)

        w = MongoQueueWorker(db, result_store=rs, screen=screen)
        assert await q.enqueue(_event(), "m1", "c1") is True
        assert await w.process_one() is True
        assert seen == ["m1"]
        doc = await db.mod_jobs.find_one({"_id": "m1"})
        assert doc["status"] == "done"
        # No ready job left.
        assert await w.process_one() is False

    run_mongo(body)


@requires_mongo
def test_enqueue_idempotent_by_content_hash():
    async def body(db):
        q = MongoListingQueue(db, MongoResultStore(db))
        assert await q.enqueue(_event(), "m1", "c1") is True
        assert await q.enqueue(_event(), "m1", "c1") is False  # deduped
        assert await db.mod_jobs.count_documents({"_id": "m1"}) == 1

    run_mongo(body)


@requires_mongo
def test_atomic_claim_no_double_process():
    async def body(db):
        rs = MongoResultStore(db)
        q = MongoListingQueue(db, rs)
        seen: list[str] = []

        async def screen(ev, mid, cid):
            await asyncio.sleep(0.02)
            seen.append(mid)

        w = MongoQueueWorker(db, result_store=rs, screen=screen)
        await q.enqueue(_event(), "m1", "c1")
        r1, r2 = await asyncio.gather(w.process_one(), w.process_one())
        assert {r1, r2} == {True, False}  # exactly one claimed the job
        assert seen == ["m1"]

    run_mongo(body)


@requires_mongo
def test_retry_then_terminal_failed():
    async def body(db):
        rs = MongoResultStore(db)
        q = MongoListingQueue(db, rs)

        async def boom(ev, mid, cid):
            raise RuntimeError("screen exploded")

        # max_tries=1 -> first failure is terminal.
        w = MongoQueueWorker(db, result_store=rs, screen=boom, max_tries=1)
        await q.enqueue(_event(), "m1", "c1")
        assert await w.process_one() is True
        doc = await db.mod_jobs.find_one({"_id": "m1"})
        assert doc["status"] == "failed" and doc["attempts"] == 1
        # A terminal failed result was recorded (safe REVIEW hold).
        res = await rs.get_result("m1")
        assert res and res["decision"] == "REVIEW" and res["evidence"]["status"] == "failed"

    run_mongo(body)


@requires_mongo
def test_retry_reschedules_before_terminal():
    async def body(db):
        rs = MongoResultStore(db)
        q = MongoListingQueue(db, rs)

        async def boom(ev, mid, cid):
            raise RuntimeError("transient")

        w = MongoQueueWorker(db, result_store=rs, screen=boom, max_tries=3)
        await q.enqueue(_event(), "m1", "c1")
        assert await w.process_one() is True
        doc = await db.mod_jobs.find_one({"_id": "m1"})
        assert doc["status"] == "pending" and doc["attempts"] == 1
        # Mongo returns naive-UTC datetimes; compare tz-agnostically. It was backed off.
        nxt = doc["next_run_at"]
        now_naive = datetime.now(UTC).replace(tzinfo=None)
        assert (nxt.replace(tzinfo=None) if nxt.tzinfo else nxt) > now_naive
        # Not due yet -> not reclaimed immediately.
        assert await w.process_one() is False

    run_mongo(body)


@requires_mongo
def test_stale_lease_is_reclaimed():
    async def body(db):
        rs = MongoResultStore(db)
        seen: list[str] = []

        async def screen(ev, mid, cid):
            seen.append(mid)

        now = datetime.now(UTC)
        # A job stuck "processing" with an old lease (crashed worker).
        await db.mod_jobs.insert_one(
            {
                "_id": "m1", "status": "processing", "attempts": 0,
                "event": _event().model_dump(mode="json"), "correlation_id": "c1",
                "next_run_at": now, "claimed_by": "dead", "claimed_at": now - timedelta(hours=1),
                "error": None, "created_at": now, "updated_at": now,
            }
        )
        w = MongoQueueWorker(db, result_store=rs, screen=screen, lease_seconds=600)
        assert await w.process_one() is True  # reclaimed + processed
        assert seen == ["m1"]
        doc = await db.mod_jobs.find_one({"_id": "m1"})
        assert doc["status"] == "done"

    run_mongo(body)
