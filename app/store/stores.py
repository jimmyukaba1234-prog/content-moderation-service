"""Store protocols + MongoDB and in-memory implementations + the factory.

Four stores, each with a shared Protocol and two interchangeable implementations so
callers never branch on the backend:

- ResultStore      — persist/fetch a moderation result (+ idempotency lookup by content
                     hash).
- FingerprintStore — perceptual-hash fingerprints with listing/seller ids; cross-seller
                     near-duplicate lookup (stolen-photo detection).
- KnownBadStore    — admin-confirmed bad hashes with a reason/category.
- FeedbackStore    — admin decisions / appeal outcomes keyed by result id.

`build_stores(settings)` returns MongoDB-backed stores (dedicated ``mod_*`` collections in
Marketplace's Mongo) when `mongo_url` is set, else in-memory stores (with a loud warning logged
at startup). No media is stored. The concrete Mongo impls live in `app.store.mongo`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import imagehash

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger("app.store")


def phash_distance(a: str, b: str) -> int:
    """Hamming distance between two hex perceptual-hash strings (64 on parse error)."""

    if a == b:
        return 0
    try:
        return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)
    except (ValueError, TypeError):
        return 64


# --- Protocols --------------------------------------------------------------------


@runtime_checkable
class ResultStore(Protocol):
    async def save_result(self, **fields) -> None: ...
    async def get_result(self, moderation_id: str) -> dict | None: ...
    async def result_by_content_hash(self, content_hash: str) -> dict | None: ...


@runtime_checkable
class FingerprintStore(Protocol):
    async def add(
        self,
        *,
        phash: str,
        surface: str,
        listing_id: str,
        seller_id: str | None = None,
        sha256: str | None = None,
        reference: str | None = None,
    ) -> None: ...
    async def find_cross_seller_duplicate(
        self, phash: str, surface: str, seller_id: str | None, threshold: int
    ) -> str | None: ...


@runtime_checkable
class KnownBadStore(Protocol):
    async def add(
        self,
        *,
        hash_value: str,
        hash_type: str = "phash",
        category: str = "IMAGE_PROHIBITED",
        reason: str = "",
        added_by: str | None = None,
    ) -> None: ...
    async def matches(self, hash_value: str, hash_type: str = "phash", threshold: int = 0) -> bool: ...


@runtime_checkable
class FeedbackStore(Protocol):
    async def record(
        self,
        *,
        feedback_id: str,
        result_id: str,
        admin_decision: str,
        surface: str | None = None,
        source: str = "reviewer",
        original_decision: str | None = None,
        note: str = "",
        admin_id: str | None = None,
    ) -> None: ...
    async def list_for_result(self, result_id: str) -> list[dict]: ...


# --- In-memory implementations ----------------------------------------------------


class InMemoryResultStore:
    def __init__(self) -> None:
        self._by_id: dict[str, dict] = {}
        self._by_hash: dict[str, str] = {}

    async def save_result(self, **f) -> None:
        mid = f["moderation_id"]
        if mid in self._by_id:
            return
        self._by_id[mid] = {
            "moderation_id": mid,
            "surface": f.get("surface"),
            "entity_id": f.get("entity_id"),
            "content_version": f.get("content_version"),
            "content_hash": f.get("content_hash"),
            "correlation_id": f.get("correlation_id"),
            "decision": f["decision"],
            "severity": f["severity"],
            "confidence": f["confidence"],
            "score": f.get("score"),
            "reason_codes": list(f.get("reason_codes") or []),
            "evidence": dict(f.get("evidence") or {}),
            "sources": list(f.get("sources") or []),
            "policy_version": f.get("policy_version"),
            "model_versions": dict(f.get("model_versions") or {}),
        }
        if f.get("content_hash"):
            self._by_hash.setdefault(f["content_hash"], mid)

    async def get_result(self, moderation_id: str) -> dict | None:
        return self._by_id.get(moderation_id)

    async def result_by_content_hash(self, content_hash: str) -> dict | None:
        mid = self._by_hash.get(content_hash)
        return self._by_id.get(mid) if mid else None


class InMemoryFingerprintStore:
    def __init__(self) -> None:
        self._rows: list[dict] = []

    async def add(self, *, phash, surface, listing_id, seller_id=None, sha256=None, reference=None) -> None:
        self._rows.append(
            {"phash": phash, "surface": surface, "listing_id": listing_id,
             "seller_id": seller_id, "sha256": sha256, "reference": reference}
        )

    async def find_cross_seller_duplicate(self, phash, surface, seller_id, threshold) -> str | None:
        for r in self._rows:
            if r["surface"] != surface:
                continue
            if r["seller_id"] and r["seller_id"] != seller_id and phash_distance(phash, r["phash"]) <= threshold:
                return r["seller_id"]
        return None


class InMemoryKnownBadStore:
    def __init__(self) -> None:
        self._rows: list[dict] = []

    async def add(self, *, hash_value, hash_type="phash", category="IMAGE_PROHIBITED", reason="", added_by=None) -> None:
        self._rows.append({"hash_type": hash_type, "hash_value": hash_value,
                           "category": category, "reason": reason, "added_by": added_by, "active": True})

    async def matches(self, hash_value, hash_type="phash", threshold=0) -> bool:
        for r in self._rows:
            if not r["active"] or r["hash_type"] != hash_type:
                continue
            if phash_distance(hash_value, r["hash_value"]) <= threshold:
                return True
        return False


class InMemoryFeedbackStore:
    def __init__(self) -> None:
        self._rows: list[dict] = []

    async def record(self, *, feedback_id, result_id, admin_decision, surface=None,
                     source="reviewer", original_decision=None, note="", admin_id=None) -> None:
        self._rows.append({"id": feedback_id, "result_id": result_id, "surface": surface,
                           "source": source, "admin_decision": admin_decision,
                           "original_decision": original_decision, "note": note, "admin_id": admin_id})

    async def list_for_result(self, result_id: str) -> list[dict]:
        return [dict(r) for r in self._rows if r["result_id"] == result_id]


# --- Factory ----------------------------------------------------------------------


@dataclass
class Stores:
    results: ResultStore
    fingerprints: FingerprintStore
    known_bad: KnownBadStore
    feedback: FeedbackStore
    backend: str = field(default="memory")
    # Motor database handle when backend == "mongo" (used by the Mongo-backed job
    # queue to reach mod_jobs); None for the in-memory backend.
    db: object | None = field(default=None)


def mongo_stores_for(db) -> Stores:
    """Build Mongo-backed stores against an explicit motor database handle (tests/app)."""

    from app.store.mongo import (  # lazy: avoids a stores<->mongo import cycle
        MongoFeedbackStore,
        MongoFingerprintStore,
        MongoKnownBadStore,
        MongoResultStore,
    )

    return Stores(
        results=MongoResultStore(db),
        fingerprints=MongoFingerprintStore(db),
        known_bad=MongoKnownBadStore(db),
        feedback=MongoFeedbackStore(db),
        backend="mongo",
        db=db,
    )


def build_stores(settings: Settings) -> Stores:
    url = (settings.mongo_url or "").strip()
    if url:
        from app.store.mongo import make_client  # lazy import

        db = make_client(url)[settings.mongo_db]
        logger.info("store_backend_mongo", extra={"event": "store_backend", "backend": "mongo"})
        return mongo_stores_for(db)
    logger.warning(
        "MONGO_URL not set — using in-memory stores; moderation results, fingerprints, "
        "and known-bad data will NOT survive restart",
        extra={"event": "store_backend", "backend": "memory"},
    )
    return Stores(
        results=InMemoryResultStore(),
        fingerprints=InMemoryFingerprintStore(),
        known_bad=InMemoryKnownBadStore(),
        feedback=InMemoryFeedbackStore(),
        backend="memory",
    )
