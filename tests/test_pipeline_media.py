"""Full product pipeline with image + OCR + vision + consistency (all mocked)."""

from __future__ import annotations

import asyncio
import os

from app.consistency.mock import MockConsistencyChecker
from app.domain.content import (
    ModerationImage,
    ModerationListing,
    ModerationProduct,
    ModerationSeller,
)
from app.domain.enums import Decision, ReasonCode
from app.domain.requests import ModerateProductRequest
from app.imaging.processor import ImageProcessor
from app.imaging.validator import ImageValidator
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import PolicyEngine
from app.providers.mock_image import MockImageModerationProvider
from app.providers.mock_ocr import MockOCRProvider
from app.providers.mock_text import MockTextModerationProvider
from app.providers.mock_vision import MockVisionLanguageProvider
from app.resolver.mock import MockContentResolver
from app.rules.base import RuleEngine
from app.rules.message_rules import default_message_rules
from app.rules.product_rules import default_product_rules
from app.services.product import ProductModerationService
from tests.imagefixtures import FakeFetcher, png_bytes

IMAGE_REF = "https://example.invalid/prohibited-item.png"


def _product_with_image() -> ModerationProduct:
    return ModerationProduct(
        product_id="prod_image",
        seller=ModerationSeller(seller_id="s1"),
        listing=ModerationListing(
            title="Nice watch", description="A lovely watch", price=99.0
        ),
        images=[ModerationImage(reference=IMAGE_REF)],
        category="Watches",
    )


def _media_service():
    fetcher = FakeFetcher(png_bytes(4, 4))
    processor = ImageProcessor(
        fetcher,
        ImageValidator(max_dimension=12000),
        image_provider=MockImageModerationProvider(),
        ocr_provider=MockOCRProvider(text_map={IMAGE_REF: "first copy watch"}),
        vision_provider=MockVisionLanguageProvider(),
    )
    pipeline = ModerationPipeline(
        rule_engine=RuleEngine(default_product_rules() + default_message_rules()),
        aggregator=EvidenceAggregator(),
        policy_engine=PolicyEngine(),
        text_provider=MockTextModerationProvider(),
        image_processor=processor,
        consistency_checker=MockConsistencyChecker(),
    )
    resolver = MockContentResolver()
    resolver.add(_product_with_image())
    return ProductModerationService(resolver, pipeline), fetcher


def test_full_media_pipeline_combines_all_signals():
    service, fetcher = _media_service()
    result = asyncio.run(service.moderate(ModerateProductRequest(product_id="prod_image")))

    codes = {v.reason_code for v in result.violations}
    # Image provider flagged the image...
    assert ReasonCode.IMAGE_PROHIBITED in codes
    # ...and OCR text ("first copy") was fed back into text moderation.
    assert ReasonCode.PRODUCT_COUNTERFEIT in codes

    # Model-only findings (image/OCR/text), all Source.AI below the 0.85 hide-threshold,
    # are capped at WARN by the precision gate — they flag + audit but do not hide the
    # listing. Hiding requires rule/hash backing or a model finding >= threshold.
    assert result.decision is Decision.WARN

    providers = {m.provider for m in result.model_results}
    assert {"mock-image", "mock-ocr", "mock-text"} <= providers

    # Temporary local copy cleaned up.
    assert fetcher.last_path is not None
    assert not os.path.exists(fetcher.last_path)
