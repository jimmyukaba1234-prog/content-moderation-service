"""Helpers for the Mongo store tests.

Each test runs its whole body inside ONE `asyncio.run` against a throwaway database that
is dropped afterward, so the motor client lives on a single event loop. If no local Mongo
is reachable the tests skip, so the suite stays green anywhere.

Not a test module itself (no `test_` prefix).
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

TEST_MONGO_URL = os.environ.get("TEST_MONGO_URL", "mongodb://localhost:57017")


def _reachable() -> bool:
    try:
        from pymongo import MongoClient

        MongoClient(TEST_MONGO_URL, serverSelectionTimeoutMS=2000).admin.command("ping")
        return True
    except Exception:
        return False


MONGO_AVAILABLE = _reachable()
requires_mongo = pytest.mark.skipif(not MONGO_AVAILABLE, reason="no local Mongo at TEST_MONGO_URL")


def run_mongo(body) -> None:
    """Run `async body(db)` against a fresh throwaway Mongo database on one event loop."""

    async def _outer() -> None:
        from app.store.mongo import ensure_indexes, make_client

        client = make_client(TEST_MONGO_URL)
        dbname = f"mod_test_{uuid.uuid4().hex[:8]}"
        db = client[dbname]
        await ensure_indexes(db)
        try:
            await body(db)
        finally:
            await client.drop_database(dbname)
            client.close()

    asyncio.run(_outer())
