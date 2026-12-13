"""Evidence aggregation tests."""

from __future__ import annotations

from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, Violation
from app.pipeline.aggregator import EvidenceAggregator


def _v(reason, severity, confidence, source, ev_desc):
    return Violation(
        reason_code=reason,
        severity=severity,
        confidence=confidence,
        source=source,
        evidence=[Evidence(type=EvidenceType.RULE, source=source, description=ev_desc)],
    )


def test_distinct_reason_codes_stay_separate():
    agg = EvidenceAggregator()
    out = agg.aggregate(
        [
            _v(ReasonCode.LISTING_SPAM, Severity.MEDIUM, 0.7, Source.RULE, "a"),
            _v(ReasonCode.PRODUCT_STOLEN, Severity.HIGH, 0.8, Source.AI, "b"),
        ]
    )
    assert len(out.violations) == 2
    assert len(out.evidence) == 2


def test_same_reason_code_merged_keeping_highest_confidence():
    agg = EvidenceAggregator()
    out = agg.aggregate(
        [
            _v(ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH, 0.8, Source.RULE, "rule"),
            _v(ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH, 0.9, Source.AI, "ai"),
        ]
    )
    assert len(out.violations) == 1
    merged = out.violations[0]
    assert merged.confidence == 0.9
    # Both contributing sources preserved (backing for the policy engine).
    assert merged.sources() == {Source.RULE, Source.AI}
    # Evidence from both is retained.
    assert len(merged.evidence) == 2


def test_output_ordered_by_severity_then_confidence():
    agg = EvidenceAggregator()
    out = agg.aggregate(
        [
            _v(ReasonCode.LISTING_SPAM, Severity.LOW, 0.9, Source.RULE, "low"),
            _v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.6, Source.RULE, "crit"),
        ]
    )
    assert out.violations[0].reason_code == ReasonCode.PRODUCT_PROHIBITED


def test_empty_input():
    agg = EvidenceAggregator()
    out = agg.aggregate([])
    assert out.violations == []
    assert out.evidence == []
