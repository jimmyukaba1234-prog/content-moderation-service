"""arq/Redis queue tests — run against a real local Redis (localhost:56379)."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from arq.connections import RedisSettings
from arq.worker import Worker

from app.jobs.queue import ArqListingQueue
from app.jobs.tasks import process_listing
from app.store.stores import InMemoryResultStore
from tests.jobs._support import REDIS_URL, StubService, make_event, redis_reachable

pytestmark = pytest.mark.skipif(
    not redis_reachable(), reason="no Redis reachable at localhost:56379"
)


@pytest.fixture(autouse=True)
def _flush_test_redis():
    # Isolate each test: the throwaway Redis may hold jobs from prior runs, which a burst
    # worker would otherwise drain (and re-invoke this test's stub). Flush before each.
    import redis

    client = redis.Redis(host="localhost", port=56379)
    try:
        client.flushdb()
    finally:
        client.close()
    yield


def _run(coro):
    return asyncio.run(coro)


async def _burst(store, service) -> None:
    async def startup(ctx):
        ctx["service"] = service
        ctx["result_store"] = store
        ctx["max_tries"] = 3

    worker = Worker(
        functions=[process_listing],
        redis_settings=RedisSettings.from_dsn(REDIS_URL),
        burst=True,
        poll_delay=0.01,
        max_tries=3,
        keep_result=2,
        on_startup=startup,
    )
    await worker.async_run()  # burst: returns when the queue drains, closes connections


def test_enqueue_then_burst_persists_result():
    store = InMemoryResultStore()
    service = StubService()
    mid = "mod_" + uuid.uuid4().hex[:12]

    async def go():
        q = ArqListingQueue(redis_url=REDIS_URL, result_store=store)
        try:
            assert await q.enqueue(make_event("pburst"), mid, "c1") is True
            await _burst(store, service)
            res = await store.get_result(mid)
            assert res is not None and res["decision"] == "ALLOW"
            assert service.calls == 1
        finally:
            await q.aclose()

    _run(go())


def test_idempotent_enqueue_same_job_id():
    store = InMemoryResultStore()
    mid = "mod_" + uuid.uuid4().hex[:12]

    async def go():
        q = ArqListingQueue(redis_url=REDIS_URL, result_store=store)
        try:
            ev = make_event("pidem")
            first = await q.enqueue(ev, mid, "c1")
            second = await q.enqueue(ev, mid, "c1")
            assert first is True
            assert second is False  # same _job_id refused by arq (content-hash idempotency)
        finally:
            await q.aclose()

    _run(go())


def test_enqueue_skipped_when_already_screened():
    store = InMemoryResultStore()

    async def go():
        ev = make_event("palready")
        # A result already exists for this content hash → enqueue short-circuits.
        await store.save_result(
            moderation_id="mod_existing",
            surface="product",
            entity_id="palready",
            content_version=1,
            content_hash=ev.resolved_idempotency_key(),
            correlation_id="c1",
            decision="ALLOW",
            severity="LOW",
            confidence=1.0,
            reason_codes=[],
            evidence={},
            sources=[],
            policy_version="t",
            model_versions={},
        )
        q = ArqListingQueue(redis_url=REDIS_URL, result_store=store)
        try:
            assert await q.enqueue(ev, "mod_" + uuid.uuid4().hex[:12], "c1") is False
        finally:
            await q.aclose()

    _run(go())
