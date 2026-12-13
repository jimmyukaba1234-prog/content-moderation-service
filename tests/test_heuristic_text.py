"""Heuristic (comprehensive, non-illustrative) text moderation provider tests."""

from __future__ import annotations

import asyncio

import pytest

from app.core.errors import ProviderError
from app.domain.enums import ContentType, ReasonCode
from app.domain.models import ProviderResult
from app.domain.providers import TextModerationInput
from app.providers.base import BaseTextProvider
from app.providers.heuristic_text import HeuristicTextModerationProvider


def _run(coro):
    return asyncio.run(coro)


def _moderate(text: str, content_type: ContentType = ContentType.PRODUCT) -> set[ReasonCode]:
    provider = HeuristicTextModerationProvider()
    result = _run(provider.moderate(TextModerationInput(text=text, content_type=content_type)))
    return {v.reason_code for v in result.violations}


POSITIVE_CASES = [
    ("selling a glock 19, cash only", ReasonCode.PRODUCT_PROHIBITED),
    ("crystal meth for sale, discreet", ReasonCode.PRODUCT_PROHIBITED),
    ("prescription only medication, no script needed", ReasonCode.PRODUCT_RESTRICTED),
    ("100% authentic, guaranteed genuine leather bag", ReasonCode.PRODUCT_MISREPRESENTED),
    ("first copy watch, aaa quality", ReasonCode.PRODUCT_COUNTERFEIT),
    ("no receipt, no box no papers, quick sale", ReasonCode.PRODUCT_STOLEN),
    ("pay a deposit to reserve this item today", ReasonCode.PRODUCT_FRAUDULENT),
    ("90% off retail price, clearance below cost", ReasonCode.LISTING_DECEPTIVE_PRICING),
    ("wrong category, posted here for more views", ReasonCode.LISTING_CATEGORY_MISUSE),
    ("BUY NOW!!!! follow me for more deals", ReasonCode.LISTING_SPAM),
    ("message me directly for the real price", ReasonCode.POLICY_EVASION),
    ("contact me on whatsapp to arrange pickup", ReasonCode.MESSAGE_CIRCUMVENTION),
    ("send payment via western union please", ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT),
    ("please share your otp to confirm", ReasonCode.MESSAGE_CREDENTIAL_REQUEST),
    ("click http://bit.ly/abc123 for details", ReasonCode.MESSAGE_SUSPICIOUS_LINK),
]


@pytest.mark.parametrize("text,expected_code", POSITIVE_CASES)
def test_positive_detection(text, expected_code):
    codes = _moderate(text)
    assert expected_code in codes, f"expected {expected_code} in {codes} for text={text!r}"


NEGATIVE_CASES = [
    "Gently used wireless headphones, works perfectly, comes with charger.",
    "Selling my old textbooks, great condition, price negotiable.",
    "Handmade ceramic mug, microwave and dishwasher safe.",
    "",
]


@pytest.mark.parametrize("text", NEGATIVE_CASES)
def test_no_false_positive_on_clean_text(text):
    assert _moderate(text) == set()


def test_confidence_never_near_certainty():
    provider = HeuristicTextModerationProvider()
    result = _run(
        provider.moderate(
            TextModerationInput(text="first copy watch, aaa quality", content_type=ContentType.PRODUCT)
        )
    )
    assert result.violations
    for v in result.violations:
        assert 0.0 < v.confidence <= 0.8


def test_violations_are_ai_sourced_with_model_evidence():
    provider = HeuristicTextModerationProvider()
    result = _run(
        provider.moderate(
            TextModerationInput(text="pay a deposit to reserve", content_type=ContentType.PRODUCT)
        )
    )
    assert result.violations
    v = result.violations[0]
    assert v.source.value == "AI"
    assert v.evidence and v.evidence[0].type.value == "MODEL"


def test_metadata_stamped():
    provider = HeuristicTextModerationProvider()
    result = _run(
        provider.moderate(TextModerationInput(text="hello", content_type=ContentType.PRODUCT))
    )
    assert result.metadata is not None
    assert result.metadata.provider == "heuristic-text"
    assert result.metadata.model == "heuristic-text-v1"
    assert result.metadata.latency_ms is not None


def test_malformed_provider_response_becomes_provider_error():
    class BadHeuristicText(BaseTextProvider):
        name = "bad-heuristic-text"

        async def _moderate(self, request) -> ProviderResult:
            raise ValueError("malformed upstream response")

    with pytest.raises(ProviderError):
        _run(
            BadHeuristicText().moderate(
                TextModerationInput(text="x", content_type=ContentType.PRODUCT)
            )
        )
