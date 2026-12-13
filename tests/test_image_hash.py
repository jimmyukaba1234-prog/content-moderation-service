"""Perceptual-hash provider tests — REAL images (Pillow/imagehash) over the durable stores.

In-memory variants need no DB. The Mongo variants prove the fingerprint/known-bad data
survives across provider instances (i.e. a restart) and matches across sellers.
"""

from __future__ import annotations

import asyncio
import io

import imagehash
from PIL import Image

from app.domain.enums import ReasonCode, Source
from app.domain.providers import ImageModerationInput
from app.providers.image_hash import PerceptualHashProvider
from app.store.mongo import MongoFingerprintStore, MongoKnownBadStore
from app.store.stores import InMemoryFingerprintStore, InMemoryKnownBadStore
from tests.imagefixtures import near_duplicate_png, real_photo_png
from tests.store.mongo import requires_mongo, run_mongo


def _run(coro):
    return asyncio.run(coro)


def _phash_hex(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as im:
        return str(imagehash.phash(im))


def _input(data: bytes, seller_id: str | None = "sellerA", ref: str = "https://x/i.png", listing: str = "L1"):
    return ImageModerationInput(
        reference=ref,
        data=data,
        context={"seller_id": seller_id, "listing_id": listing, "surface": "product"},
    )


def _provider(fp=None, kb=None) -> PerceptualHashProvider:
    return PerceptualHashProvider(
        fingerprints=fp or InMemoryFingerprintStore(),
        known_bad=kb or InMemoryKnownBadStore(),
        hamming_threshold=8,
    )


# --- in-memory variant (no DB) ---------------------------------------------------


def test_known_bad_match_is_rule_backed():
    kb = InMemoryKnownBadStore()
    bad = real_photo_png(seed=1)
    _run(kb.add(hash_value=_phash_hex(bad), hash_type="phash"))
    result = _run(_provider(kb=kb).moderate(_input(bad)))
    codes = {v.reason_code for v in result.violations}
    assert ReasonCode.IMAGE_PROHIBITED in codes
    v = next(v for v in result.violations if v.reason_code is ReasonCode.IMAGE_PROHIBITED)
    assert v.source is Source.RULE  # hides regardless of the model gate


def test_cross_seller_duplicate_flagged():
    provider = _provider()
    img = real_photo_png(seed=2)
    _run(provider.moderate(_input(img, seller_id="sellerA")))
    result = _run(provider.moderate(_input(near_duplicate_png(seed=2), seller_id="sellerB")))
    assert ReasonCode.LISTING_DUPLICATE_MANIPULATION in {v.reason_code for v in result.violations}


def test_same_seller_reposting_not_flagged():
    provider = _provider()
    img = real_photo_png(seed=3)
    _run(provider.moderate(_input(img, seller_id="sellerA")))
    result = _run(provider.moderate(_input(img, seller_id="sellerA")))
    assert result.violations == []


def test_distinct_image_no_match():
    kb = InMemoryKnownBadStore()
    _run(kb.add(hash_value=_phash_hex(real_photo_png(seed=4)), hash_type="phash"))
    result = _run(_provider(kb=kb).moderate(_input(real_photo_png(seed=40), seller_id="sellerX")))
    assert result.violations == []


def test_corrupt_bytes_returns_empty_without_raising():
    result = _run(_provider().moderate(_input(b"not an image at all")))
    assert result.violations == []


# --- Mongo variant: durability across instances ("survives restart") -------------


@requires_mongo
def test_cross_seller_duplicate_survives_restart():
    async def body(db):
        img = real_photo_png(seed=7)
        # Instance #1: seller A posts the image → fingerprint persisted in Mongo.
        prov_a = PerceptualHashProvider(
            fingerprints=MongoFingerprintStore(db),
            known_bad=MongoKnownBadStore(db),
            hamming_threshold=8,
        )
        await prov_a.moderate(_input(img, seller_id="sellerA", listing="LA"))
        # Instance #2 — brand-new provider + store objects (as after a restart), same DB.
        prov_b = PerceptualHashProvider(
            fingerprints=MongoFingerprintStore(db),
            known_bad=MongoKnownBadStore(db),
            hamming_threshold=8,
        )
        result = await prov_b.moderate(
            _input(near_duplicate_png(seed=7), seller_id="sellerB", listing="LB")
        )
        assert ReasonCode.LISTING_DUPLICATE_MANIPULATION in {v.reason_code for v in result.violations}

    run_mongo(body)


@requires_mongo
def test_known_bad_from_db_matches():
    async def body(db):
        bad = real_photo_png(seed=11)
        kb = MongoKnownBadStore(db)
        await kb.add(hash_value=_phash_hex(bad), hash_type="phash", reason="test")
        prov = PerceptualHashProvider(
            fingerprints=MongoFingerprintStore(db), known_bad=kb, hamming_threshold=8
        )
        result = await prov.moderate(_input(bad, seller_id="sellerZ"))
        assert ReasonCode.IMAGE_PROHIBITED in {v.reason_code for v in result.violations}

    run_mongo(body)
