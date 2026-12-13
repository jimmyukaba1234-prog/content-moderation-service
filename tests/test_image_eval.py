"""Small deterministic image eval: the default structural+perceptual-hash stack over
synthetic Pillow images. NSFW-model image eval is pending the 'ml' extra / a GPU."""

from __future__ import annotations

import asyncio

from app.core.config import Settings
from app.domain.enums import ReasonCode
from app.domain.providers import ImageModerationInput
from app.providers.registry import build_image_provider
from tests.imagefixtures import near_duplicate_png, real_photo_png


def _stack():
    return build_image_provider(Settings(_env_file=None, image_provider="structural_hash"))


def _mod(provider, data, w, h, seller="s1", ref="https://x/i.png"):
    return asyncio.run(
        provider.moderate(
            ImageModerationInput(reference=ref, data=data, width=w, height=h, context={"seller_id": seller})
        )
    )


def test_normal_photo_is_clean():
    codes = {v.reason_code for v in _mod(_stack(), real_photo_png(seed=5), 128, 128).violations}
    assert codes == set()


def test_degenerate_tiny_image_flagged():
    codes = {v.reason_code for v in _mod(_stack(), real_photo_png(seed=6, size=4), 4, 4).violations}
    assert ReasonCode.LISTING_SPAM in codes


def test_cross_seller_duplicate_flagged_through_stack():
    stack = _stack()  # one instance → shared hash store
    _mod(stack, real_photo_png(seed=7), 128, 128, seller="A")
    codes = {v.reason_code for v in _mod(stack, near_duplicate_png(seed=7), 128, 128, seller="B").violations}
    assert ReasonCode.LISTING_DUPLICATE_MANIPULATION in codes
