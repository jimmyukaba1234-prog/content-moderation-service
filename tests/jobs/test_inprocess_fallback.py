"""In-process fallback + task retry/terminal-failed tests (no Redis needed)."""

from __future__ import annotations

import asyncio

import pytest
from arq import Retry

from app.jobs.queue import InProcessListingQueue
from app.jobs.runner import InProcessJobRunner
from app.jobs.tasks import process_listing
from app.store.stores import InMemoryResultStore
from tests.jobs._support import StubService, make_event


def _run(coro):
    return asyncio.run(coro)


def test_inprocess_queue_runs_and_dedupes():
    async def go():
        store = InMemoryResultStore()
        service = StubService()
        q = InProcessListingQueue(InProcessJobRunner(), service, store)
        ev = make_event("pq")
        first = await q.enqueue(ev, "mod_pq", "c1")
        second = await q.enqueue(ev, "mod_pq", "c1")  # same key → deduped
        assert first is True and second is False
        await asyncio.sleep(0.05)  # let the background task finish
        res = await store.get_result("mod_pq")
        assert res is not None and res["decision"] == "ALLOW"
        assert service.calls == 1

    _run(go())


def test_retry_then_terminal_failed():
    async def go():
        store = InMemoryResultStore()
        service = StubService(fail=True)
        ev = make_event("pfail")
        ed = ev.model_dump(mode="json")
        # Non-final try → Retry raised (arq will re-run with backoff).
        with pytest.raises(Retry):
            await process_listing(
                {"service": service, "result_store": store, "job_try": 1, "max_tries": 3},
                "mod_pfail", ed, "c1",
            )
        # Final try → terminal failed state recorded, no raise.
        out = await process_listing(
            {"service": service, "result_store": store, "job_try": 3, "max_tries": 3},
            "mod_pfail", ed, "c1",
        )
        assert out == "mod_pfail"
        res = await store.get_result("mod_pfail")
        assert res is not None
        assert res["decision"] == "REVIEW"
        assert res["evidence"]["status"] == "failed"

    _run(go())


def test_get_listing_queue_is_inprocess_without_redis(monkeypatch):
    from app.api import deps
    from app.core.config import get_settings

    monkeypatch.delenv("REDIS_URL", raising=False)
    get_settings.cache_clear()
    deps.get_stores.cache_clear()
    deps.get_listing_queue.cache_clear()
    try:
        assert isinstance(deps.get_listing_queue(), InProcessListingQueue)
    finally:
        get_settings.cache_clear()
        deps.get_stores.cache_clear()
        deps.get_listing_queue.cache_clear()
