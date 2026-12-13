"""In-memory store tests — same behaviours as the Mongo backend, no database needed."""

from __future__ import annotations

import asyncio

from app.core.config import Settings
from app.store.stores import (
    InMemoryFingerprintStore,
    InMemoryKnownBadStore,
    build_stores,
)


def _run(coro):
    return asyncio.run(coro)


def test_build_stores_defaults_to_memory():
    stores = build_stores(Settings(_env_file=None, mongo_url=""))
    assert stores.backend == "memory"


def test_build_stores_mongo_when_url_set():
    stores = build_stores(
        Settings(_env_file=None, mongo_url="mongodb://localhost:27017", mongo_db="marketplace")
    )
    assert stores.backend == "mongo"


def test_memory_result_roundtrip_and_idempotency():
    stores = build_stores(Settings(_env_file=None))
    s = stores.results

    async def body():
        await s.save_result(moderation_id="m1", surface="message", entity_id="e1",
                            content_hash="hh", decision="HOLD", severity="HIGH", confidence=0.9)
        assert (await s.get_result("m1"))["decision"] == "HOLD"
        await s.save_result(moderation_id="m1", surface="message", entity_id="e1",
                            decision="ALLOW", severity="LOW", confidence=1.0)
        assert (await s.get_result("m1"))["decision"] == "HOLD"  # idempotent
        assert (await s.result_by_content_hash("hh"))["moderation_id"] == "m1"

    _run(body())


def test_memory_fingerprint_cross_seller():
    fp = InMemoryFingerprintStore()

    async def body():
        await fp.add(phash="ffffffffffffffff", surface="product", listing_id="L1", seller_id="A")
        assert await fp.find_cross_seller_duplicate("ffffffffffffffff", "product", "B", 0) == "A"
        assert await fp.find_cross_seller_duplicate("ffffffffffffffff", "product", "A", 0) is None

    _run(body())


def test_memory_known_bad():
    kb = InMemoryKnownBadStore()

    async def body():
        await kb.add(hash_value="0000000000000000", reason="bad")
        assert await kb.matches("0000000000000000") is True
        assert await kb.matches("ffffffffffffffff") is False

    _run(body())
