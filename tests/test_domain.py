"""Domain enum, model, taxonomy, and provider-interface tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.domain.enums import (
    Category,
    ContentType,
    Decision,
    EvidenceType,
    ReasonCode,
    Severity,
    Source,
)
from app.domain.models import (
    Evidence,
    ModelResult,
    ModerationResult,
    OCRResult,
    ProviderResult,
    Violation,
)
from app.domain.providers import (
    ImageModerationProvider,
    OCRProvider,
    TextModerationProvider,
    VisionLanguageProvider,
)
from app.domain.taxonomy import REASON_CATEGORIES, reason_category


def test_decision_values():
    assert {d.value for d in Decision} == {
        "ALLOW",
        "WARN",
        "HOLD",
        "REVIEW",
        "REMOVE",
        "RESTRICT",
        "SUSPEND",
    }


def test_severity_and_source_values():
    assert {s.value for s in Severity} == {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert {s.value for s in Source} == {
        "RULE",
        "AI",
        "USER_REPORT",
        "HUMAN_REVIEW",
        "SYSTEM",
    }


def test_content_and_evidence_type_values():
    assert {c.value for c in ContentType} == {"PRODUCT", "MESSAGE"}
    assert {e.value for e in EvidenceType} == {
        "TEXT",
        "IMAGE",
        "OCR",
        "RULE",
        "MODEL",
        "USER_REPORT",
        "SYSTEM",
    }


def test_every_reason_code_is_categorized():
    # Taxonomy must cover every reason code.
    for code in ReasonCode:
        assert code in REASON_CATEGORIES
        assert isinstance(reason_category(code), Category)


def test_expected_reason_codes_present():
    for name in (
        "PRODUCT_PROHIBITED",
        "PRODUCT_COUNTERFEIT",
        "PRODUCT_STOLEN",
        "MESSAGE_CREDENTIAL_REQUEST",
        "MESSAGE_OFF_PLATFORM_PAYMENT",
        "IMAGE_SEXUAL",
        "CHILD_SAFETY",
        "POLICY_EVASION",
    ):
        assert hasattr(ReasonCode, name)


def test_orphan_codes_removed_to_planned():
    # Account/Transaction/REPEATED_VIOLATION codes have no producer and were moved to
    # docs/PLANNED_CODES.md (activate with Phase 5 enforcement).
    for name in ("ACCOUNT_IMPERSONATION", "PAYMENT_FRAUD", "REPEATED_VIOLATION"):
        assert not hasattr(ReasonCode, name)


def test_valid_violation():
    v = Violation(
        reason_code=ReasonCode.LISTING_DECEPTIVE_PRICING,
        severity=Severity.MEDIUM,
        confidence=0.98,
        source=Source.RULE,
        description="example",
    )
    assert v.confidence == 0.98
    assert v.sources() == {Source.RULE}


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2.0])
def test_confidence_boundaries_rejected(bad):
    with pytest.raises(ValidationError):
        Violation(
            reason_code=ReasonCode.OTHER_SAFETY_RISK,
            severity=Severity.LOW,
            confidence=bad,
            source=Source.AI,
        )


@pytest.mark.parametrize("good", [0.0, 0.5, 1.0])
def test_confidence_boundaries_accepted(good):
    v = Violation(
        reason_code=ReasonCode.OTHER_SAFETY_RISK,
        severity=Severity.LOW,
        confidence=good,
        source=Source.AI,
    )
    assert v.confidence == good


def test_invalid_enum_rejected():
    with pytest.raises(ValidationError):
        Violation(
            reason_code="NOT_A_CODE",
            severity=Severity.LOW,
            confidence=0.5,
            source=Source.AI,
        )


def test_evidence_optional_fields():
    e = Evidence(type=EvidenceType.OCR, source=Source.SYSTEM)
    assert e.description is None
    assert e.confidence is None
    assert e.metadata == {}


def test_moderation_result_minimal_and_defaults():
    result = ModerationResult(
        decision=Decision.ALLOW, severity=Severity.LOW, confidence=1.0
    )
    assert result.violations == []
    assert result.model_results == []
    assert result.policy_version is None


def test_provider_result_and_ocr_result():
    pr = ProviderResult(provider="example", model="m1")
    assert pr.violations == []
    ocr = OCRResult(provider="example", text="hello")
    assert ocr.text == "hello"


def test_model_result_allows_model_field():
    mr = ModelResult(provider="p", model="m")
    assert mr.model == "m"


def test_provider_interfaces_are_protocols():
    class DummyText:
        async def moderate(self, request):
            return ProviderResult(provider="dummy")

    assert isinstance(DummyText(), TextModerationProvider)
    assert ImageModerationProvider is not None
    assert OCRProvider is not None
    assert VisionLanguageProvider is not None
