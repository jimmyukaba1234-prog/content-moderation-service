"""Heuristic (structural/metadata) image moderation provider tests."""

from __future__ import annotations

import asyncio

from app.domain.enums import ReasonCode
from app.domain.providers import ImageModerationInput
from app.providers.heuristic_image import HeuristicImageModerationProvider


def _run(coro):
    return asyncio.run(coro)


def _moderate(**kw) -> set[ReasonCode]:
    kw.setdefault("reference", "https://cdn.example/products/img.jpg")
    kw.setdefault("mime_type", "image/jpeg")
    provider = HeuristicImageModerationProvider()
    result = _run(provider.moderate(ImageModerationInput(**kw)))
    return {v.reason_code for v in result.violations}


def test_clean_normal_photo_has_no_findings():
    codes = _moderate(data=b"x" * 96_000, width=800, height=600)
    assert codes == set()


def test_extreme_aspect_ratio_flagged():
    codes = _moderate(data=b"x" * 25_000, width=1000, height=50)
    assert ReasonCode.LISTING_SPAM in codes


def test_degenerate_tiny_image_flagged():
    codes = _moderate(data=b"x" * 20, width=4, height=4)
    assert ReasonCode.LISTING_SPAM in codes


def test_well_compressed_high_res_photo_not_flagged():
    # Item 7 regression: a legitimately well-compressed high-resolution JPEG has a very low
    # bytes-per-pixel ratio. The removed heuristic sent these to REVIEW; now a real photo
    # produces NO findings (normal aspect ratio, not degenerate).
    import io

    import numpy as np
    from PIL import Image

    # 2000x1500 low-frequency (blocky) image -> compresses to a small JPEG, like a real
    # photo with large smooth regions.
    y, x = np.mgrid[0:1500, 0:2000]
    arr = np.stack([(x // 64 % 256), (y // 64 % 256), ((x + y) // 64 % 256)], axis=-1).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, "JPEG", quality=20)
    data = buf.getvalue()
    bpp = len(data) / (2000 * 1500)
    assert bpp < 0.02  # would have tripped the old min-bytes-per-pixel floor
    codes = _moderate(data=data, width=2000, height=1500)
    assert codes == set()  # no OTHER_SAFETY_RISK, no findings at all


def test_bytes_per_pixel_heuristic_removed():
    # The old "unusual file size for its dimensions" checks no longer produce findings.
    assert ReasonCode.OTHER_SAFETY_RISK not in _moderate(data=b"x" * 200_000, width=100, height=100)
    assert ReasonCode.OTHER_SAFETY_RISK not in _moderate(data=b"x" * 10, width=200, height=200)


def test_reference_substring_no_longer_flags():
    # The URL-substring "provenance" heuristic was removed; a token in the reference
    # must NOT produce a finding on its own.
    codes = _moderate(
        data=b"x" * 96_000, width=800, height=600,
        reference="https://cdn.example/products/nsfw-photo.jpg",
    )
    assert codes == set()


def test_missing_dimensions_skips_structural_checks_without_crashing():
    codes = _moderate(data=b"x" * 100, width=None, height=None)
    assert codes == set()


def test_metadata_stamped():
    provider = HeuristicImageModerationProvider()
    result = _run(
        provider.moderate(
            ImageModerationInput(
                reference="https://cdn.example/img.jpg", data=b"x" * 1000, width=100, height=100
            )
        )
    )
    assert result.metadata is not None
    assert result.metadata.provider == "heuristic-image"
    assert result.metadata.model == "heuristic-image-v1"
