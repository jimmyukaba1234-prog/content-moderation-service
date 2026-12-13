"""Heuristic multimodal consistency checker tests."""

from __future__ import annotations

import asyncio

from app.consistency.base import ConsistencyInput
from app.consistency.heuristic import HeuristicConsistencyChecker
from app.domain.content import ModerationListing, ModerationProduct, ModerationSeller
from app.domain.enums import ReasonCode


def _run(coro):
    return asyncio.run(coro)


def _product(category: str = "Electronics") -> ModerationProduct:
    return ModerationProduct(
        product_id="p1",
        seller=ModerationSeller(seller_id="s1"),
        listing=ModerationListing(title="Great laptop", description="Fast and reliable"),
        category=category,
    )


def test_no_findings_when_consistent():
    checker = HeuristicConsistencyChecker()
    result = _run(checker.check(ConsistencyInput(product=_product())))
    assert result.violations == []


def test_flags_mismatch_when_image_reasons_present():
    checker = HeuristicConsistencyChecker()
    result = _run(
        checker.check(
            ConsistencyInput(product=_product(), image_reasons=["IMAGE_MISMATCH"])
        )
    )
    assert any(v.reason_code is ReasonCode.PRODUCT_MISREPRESENTED for v in result.violations)


def test_flags_circumvention_text_embedded_in_image():
    checker = HeuristicConsistencyChecker()
    result = _run(
        checker.check(
            ConsistencyInput(
                product=_product(),
                ocr_text="contact me on whatsapp +234 801 234 5678",
            )
        )
    )
    assert any(v.reason_code is ReasonCode.POLICY_EVASION for v in result.violations)
    v = next(v for v in result.violations if v.reason_code is ReasonCode.POLICY_EVASION)
    assert v.confidence >= 0.5


def test_no_circumvention_flag_on_ordinary_ocr_text():
    checker = HeuristicConsistencyChecker()
    result = _run(
        checker.check(ConsistencyInput(product=_product(), ocr_text="Size: Large, 100% cotton"))
    )
    assert result.violations == []


def test_flags_category_keyword_mismatch():
    checker = HeuristicConsistencyChecker()
    result = _run(
        checker.check(
            ConsistencyInput(
                product=_product(category="Electronics"),
                ocr_text="genuine chronograph movement, bezel and caliber inspected",
            )
        )
    )
    assert any(v.reason_code is ReasonCode.PRODUCT_MISREPRESENTED for v in result.violations)


def test_no_category_flag_when_uncertain():
    checker = HeuristicConsistencyChecker()
    # Category not in the small known keyword table -> conservative no-opinion.
    result = _run(
        checker.check(
            ConsistencyInput(product=_product(category="Home & Garden"), ocr_text="some text")
        )
    )
    assert result.violations == []
