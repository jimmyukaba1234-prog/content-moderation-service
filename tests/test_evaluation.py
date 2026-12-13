"""Evaluation-hook tests."""

from __future__ import annotations

from datetime import UTC, datetime

from app.domain.enums import Decision, ReasonCode, Severity, Source
from app.domain.models import ModelResult, ModerationResult, Violation
from app.observability.evaluation import evaluation_record


def test_evaluation_record_extracts_measurable_fields():
    result = ModerationResult(
        decision=Decision.REVIEW,
        severity=Severity.HIGH,
        confidence=0.8,
        violations=[
            Violation(
                reason_code=ReasonCode.PRODUCT_MISREPRESENTED,
                severity=Severity.HIGH,
                confidence=0.8,
                source=Source.AI,
            )
        ],
        model_results=[ModelResult(provider="mock-text", model="m", latency_ms=1.2)],
        policy_version="ts-1.0.0",
        moderation_id="abc",
        created_at=datetime.now(UTC),
    )
    record = evaluation_record(result)
    assert record["decision"] == "REVIEW"
    assert record["reason_codes"] == ["PRODUCT_MISREPRESENTED"]
    assert record["policy_version"] == "ts-1.0.0"
    assert record["models"][0]["provider"] == "mock-text"
    assert record["models"][0]["latency_ms"] == 1.2
