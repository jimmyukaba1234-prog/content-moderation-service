"""Mongo store tests — exercise the live Mongo at TEST_MONGO_URL (mod_* collections)."""

from __future__ import annotations

import io

import imagehash
from PIL import Image

from app.store.stores import mongo_stores_for
from tests.store.mongo import requires_mongo, run_mongo


def _phash_of(seed: int) -> str:
    im = Image.new("RGB", (64, 64))
    px = im.load()
    for y in range(64):
        for x in range(64):
            px[x, y] = ((x * seed) % 256, (y * seed * 3) % 256, ((x + y) * seed) % 256)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return str(imagehash.phash(Image.open(io.BytesIO(buf.getvalue()))))


@requires_mongo
def test_save_and_fetch_result_idempotent():
    async def body(db):
        s = mongo_stores_for(db).results
        await s.save_result(
            moderation_id="mod_1", surface="product", entity_id="p1", content_version=2,
            content_hash="h1", correlation_id="c1", decision="REVIEW", severity="HIGH",
            confidence=0.7, score=0.7, reason_codes=["PRODUCT_COUNTERFEIT"],
            evidence={"n": 1}, sources=["AI"], policy_version="pv1", model_versions={"text": "v1"},
        )
        got = await s.get_result("mod_1")
        assert got and got["decision"] == "REVIEW" and got["reason_codes"] == ["PRODUCT_COUNTERFEIT"]
        assert got["content_hash"] == "h1" and got["policy_version"] == "pv1"
        # idempotent re-save does not error or overwrite
        await s.save_result(moderation_id="mod_1", surface="product", entity_id="p1",
                            decision="ALLOW", severity="LOW", confidence=1.0)
        assert (await s.get_result("mod_1"))["decision"] == "REVIEW"
        # content-hash lookup (idempotency)
        assert (await s.result_by_content_hash("h1"))["moderation_id"] == "mod_1"
        assert await s.result_by_content_hash("nope") is None

    run_mongo(body)


@requires_mongo
def test_fingerprint_cross_seller_duplicate():
    async def body(db):
        fp = mongo_stores_for(db).fingerprints
        ph = _phash_of(7)
        await fp.add(phash=ph, surface="product", listing_id="L1", seller_id="A", reference="cloud://x")
        assert await fp.find_cross_seller_duplicate(ph, "product", "B", 8) == "A"
        assert await fp.find_cross_seller_duplicate(ph, "product", "A", 8) is None
        assert await fp.find_cross_seller_duplicate(_phash_of(99), "product", "B", 8) is None

    run_mongo(body)


@requires_mongo
def test_known_bad_add_and_match():
    async def body(db):
        kb = mongo_stores_for(db).known_bad
        ph = _phash_of(11)
        await kb.add(hash_value=ph, reason="confirmed prohibited", added_by="admin1")
        assert await kb.matches(ph) is True
        assert await kb.matches(_phash_of(123)) is False

    run_mongo(body)


@requires_mongo
def test_feedback_record_and_list():
    async def body(db):
        fb = mongo_stores_for(db).feedback
        await fb.record(feedback_id="fb1", result_id="mod_1", admin_decision="REMOVE",
                       surface="product", source="reviewer", original_decision="REVIEW",
                       note="confirmed counterfeit", admin_id="admin1")
        rows = await fb.list_for_result("mod_1")
        assert len(rows) == 1 and rows[0]["admin_decision"] == "REMOVE" and rows[0]["source"] == "reviewer"
        assert await fb.list_for_result("other") == []

    run_mongo(body)


@requires_mongo
def test_indexes_created():
    async def body(db):
        names = await db.mod_image_fingerprints.index_information()
        # phash, listing_id, seller_id, (surface,created_at) + _id
        assert any("phash" in k for k in names)
        assert any("seller_id" in k for k in names)

    run_mongo(body)
