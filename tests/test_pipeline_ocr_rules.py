"""OCR text is run through the deterministic RULE layer (off-platform/phone embedded in
an image must be caught as Source.RULE)."""

from __future__ import annotations

import asyncio

from app.domain.content import (
    ModerationImage,
    ModerationListing,
    ModerationProduct,
    ModerationSeller,
    RuleContext,
)
from app.domain.enums import ContentType, ReasonCode, Source
from app.imaging.processor import ImageProcessor
from app.imaging.validator import ImageValidator
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import PolicyEngine
from app.providers.mock_ocr import MockOCRProvider
from app.rules.base import RuleEngine
from app.rules.contact_rules import default_contact_rules
from app.rules.message_rules import default_message_rules
from app.rules.product_rules import default_product_rules
from tests.imagefixtures import FakeFetcher, png_bytes

REF = "https://x/card.png"


def _pipeline(ocr_text: str) -> ModerationPipeline:
    processor = ImageProcessor(
        FakeFetcher(png_bytes(8, 8)),
        ImageValidator(max_dimension=1000),
        ocr_provider=MockOCRProvider(text_map={REF: ocr_text}),
    )
    return ModerationPipeline(
        rule_engine=RuleEngine(
            default_product_rules() + default_message_rules() + default_contact_rules()
        ),
        aggregator=EvidenceAggregator(),
        policy_engine=PolicyEngine(),
        text_provider=None,  # isolate the OCR→rules path
        image_processor=processor,
    )


def _context() -> RuleContext:
    product = ModerationProduct(
        product_id="p1",
        seller=ModerationSeller(seller_id="s1"),
        listing=ModerationListing(title="Nice shoes", description="clean, size 42"),
        images=[ModerationImage(reference=REF)],
    )
    return RuleContext(
        content_type=ContentType.PRODUCT,
        text_fields={"title": "Nice shoes", "description": "clean, size 42"},
        product=product,
    )


def test_off_platform_text_in_image_caught_by_rules():
    pipe = _pipeline("Best price! pay directly to my account, call 08031234567")
    result = asyncio.run(pipe.run(_context()))
    codes = {v.reason_code for v in result.violations}
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes
    # It came from the deterministic rule layer (rule-backed).
    offp = next(v for v in result.violations if v.reason_code is ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT)
    assert Source.RULE in offp.sources()


def test_clean_image_text_produces_no_rule_findings():
    pipe = _pipeline("Genuine leather shoes, size 42, brand new")
    result = asyncio.run(pipe.run(_context()))
    assert result.decision.value == "ALLOW"
