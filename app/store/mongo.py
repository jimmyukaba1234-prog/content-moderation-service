"""MongoDB (motor) implementations of the store protocols.

Moderation state lives in dedicated ``mod_*`` collections inside Marketplace's existing Mongo:

- ``mod_results``             — one doc per moderation_id (request + result merged)
- ``mod_image_fingerprints``  — perceptual hashes + listing/seller ids (never bytes)
- ``mod_known_bad``           — admin-confirmed bad hashes
- ``mod_feedback``            — admin decisions / appeal outcomes keyed by result id
- ``mod_jobs``                — durable job queue (used by the Mongo-backed queue)

Hamming distance can't run server-side on the hex strings, so cross-seller / known-bad
lookups fetch the surface-scoped (or type-scoped) candidate docs and compare in Python —
same as the previous SQL implementation. A BK-tree / bit-sampling index is the later
optimisation if a collection grows large. No image bytes are ever stored.
"""

from __future__ import annotations

from datetime import UTC, datetime

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.store.stores import phash_distance


def _now() -> datetime:
    return datetime.now(UTC)


def make_client(mongo_url: str) -> AsyncIOMotorClient:
    return AsyncIOMotorClient(mongo_url, serverSelectionTimeoutMS=5000)


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    """Create the mod_* indexes idempotently (safe to call on every startup)."""

    await db.mod_results.create_index("content_hash")
    await db.mod_image_fingerprints.create_index("phash")
    await db.mod_image_fingerprints.create_index("listing_id")
    await db.mod_image_fingerprints.create_index("seller_id")
    await db.mod_image_fingerprints.create_index([("surface", 1), ("created_at", 1)])
    await db.mod_known_bad.create_index([("hash_type", 1), ("hash_value", 1)])
    await db.mod_known_bad.create_index("active")
    await db.mod_feedback.create_index("result_id")
    await db.mod_jobs.create_index("status")
    await db.mod_jobs.create_index("next_run_at")


def _result_doc_to_dict(d: dict) -> dict:
    return {
        "moderation_id": d["_id"],
        "surface": d.get("surface"),
        "entity_id": d.get("entity_id"),
        "content_version": d.get("content_version"),
        "content_hash": d.get("content_hash"),
        "correlation_id": d.get("correlation_id"),
        "decision": d.get("decision"),
        "severity": d.get("severity"),
        "confidence": d.get("confidence"),
        "score": d.get("score"),
        "reason_codes": d.get("reason_codes") or [],
        "evidence": d.get("evidence") or {},
        "sources": d.get("sources") or [],
        "policy_version": d.get("policy_version"),
        "model_versions": d.get("model_versions") or {},
        "status": d.get("status"),
    }


class MongoResultStore:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._c = db.mod_results

    async def save_result(self, **f) -> None:
        mid = f["moderation_id"]
        doc = {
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
            "status": f.get("status"),
            "created_at": _now(),
        }
        # Idempotent: only writes on first insert for this moderation_id.
        await self._c.update_one({"_id": mid}, {"$setOnInsert": doc}, upsert=True)

    async def get_result(self, moderation_id: str) -> dict | None:
        d = await self._c.find_one({"_id": moderation_id})
        return _result_doc_to_dict(d) if d else None

    async def result_by_content_hash(self, content_hash: str) -> dict | None:
        d = await self._c.find_one({"content_hash": content_hash}, sort=[("created_at", -1)])
        return _result_doc_to_dict(d) if d else None


class MongoFingerprintStore:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._c = db.mod_image_fingerprints

    async def add(self, *, phash, surface, listing_id, seller_id=None, sha256=None, reference=None) -> None:
        await self._c.insert_one({
            "phash": phash, "surface": surface, "listing_id": listing_id,
            "seller_id": seller_id, "sha256": sha256, "reference": reference,
            "created_at": _now(),
        })

    async def find_cross_seller_duplicate(self, phash, surface, seller_id, threshold) -> str | None:
        cursor = self._c.find(
            {"surface": surface, "seller_id": {"$nin": [None, seller_id]}},
            {"phash": 1, "seller_id": 1},
        )
        async for row in cursor:
            if phash_distance(phash, row["phash"]) <= threshold:
                return row["seller_id"]
        return None


class MongoKnownBadStore:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._c = db.mod_known_bad

    async def add(self, *, hash_value, hash_type="phash", category="IMAGE_PROHIBITED", reason="", added_by=None) -> None:
        await self._c.insert_one({
            "hash_type": hash_type, "hash_value": hash_value, "category": category,
            "reason": reason, "added_by": added_by, "active": True, "created_at": _now(),
        })

    async def matches(self, hash_value, hash_type="phash", threshold=0) -> bool:
        cursor = self._c.find({"hash_type": hash_type, "active": True}, {"hash_value": 1})
        async for row in cursor:
            if phash_distance(hash_value, row["hash_value"]) <= threshold:
                return True
        return False


class MongoFeedbackStore:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._c = db.mod_feedback

    async def record(self, *, feedback_id, result_id, admin_decision, surface=None,
                     source="reviewer", original_decision=None, note="", admin_id=None) -> None:
        await self._c.update_one(
            {"_id": feedback_id},
            {"$setOnInsert": {
                "result_id": result_id, "surface": surface, "source": source,
                "admin_decision": admin_decision, "original_decision": original_decision,
                "note": note, "admin_id": admin_id, "created_at": _now(),
            }},
            upsert=True,
        )

    async def list_for_result(self, result_id: str) -> list[dict]:
        cursor = self._c.find({"result_id": result_id}).sort("created_at", 1)
        return [
            {"id": d["_id"], "result_id": d["result_id"], "surface": d.get("surface"),
             "source": d.get("source"), "admin_decision": d.get("admin_decision"),
             "original_decision": d.get("original_decision"), "note": d.get("note"),
             "admin_id": d.get("admin_id")}
            async for d in cursor
        ]
