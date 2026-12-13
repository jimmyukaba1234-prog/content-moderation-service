"""Multimodal consistency checker tests (mock)."""

from __future__ import annotations

import asyncio

from app.consistency.base import ConsistencyInput
from app.consistency.mock import MockConsistencyChecker
from app.domain.content import ModerationListing, ModerationProduct, ModerationSeller
from app.domain.enums import ReasonCode


def _product():
    return ModerationProduct(
        product_id="p1",
        seller=ModerationSeller(seller_id="s1"),
        listing=ModerationListing(title="t", description="d"),
        category="Electronics",
    )


def test_flags_mismatch_when_image_reasons_present():
    checker = MockConsistencyChecker()
    result = asyncio.run(
        checker.check(
            ConsistencyInput(product=_product(), image_reasons=["IMAGE_MISMATCH"])
        )
    )
    assert any(v.reason_code is ReasonCode.PRODUCT_MISREPRESENTED for v in result.violations)


def test_no_findings_when_consistent():
    checker = MockConsistencyChecker()
    result = asyncio.run(checker.check(ConsistencyInput(product=_product())))
    assert result.violations == []
