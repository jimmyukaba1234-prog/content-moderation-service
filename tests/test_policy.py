"""Policy decision engine tests — the core of Phase 2A.

The engine is deterministic; these tests pin the decision matrix and the safeguards.
"""

from __future__ import annotations

from app.domain.enums import Decision, ReasonCode, Severity, Source
from app.domain.models import Violation
from app.pipeline.policy import DEFAULT_POLICY_VERSION, PolicyEngine


def _v(reason, severity, confidence, source=Source.RULE):
    return Violation(
        reason_code=reason, severity=severity, confidence=confidence, source=source
    )


def _decide(violations, **kw):
    return PolicyEngine().decide(violations, **kw)


def test_no_violations_allow():
    result = _decide([])
    assert result.decision is Decision.ALLOW
    assert result.severity is Severity.LOW
    assert result.policy_version == DEFAULT_POLICY_VERSION


def test_low_severity_warns():
    result = _decide([_v(ReasonCode.LISTING_MISSING_REQUIRED, Severity.LOW, 1.0)])
    assert result.decision is Decision.WARN


def test_medium_high_confidence_restricts():
    result = _decide([_v(ReasonCode.LISTING_SPAM, Severity.MEDIUM, 0.9)])
    assert result.decision is Decision.RESTRICT


def test_medium_mid_confidence_warns():
    result = _decide([_v(ReasonCode.LISTING_SPAM, Severity.MEDIUM, 0.6)])
    assert result.decision is Decision.WARN


def test_high_severity_high_confidence_holds():
    result = _decide([_v(ReasonCode.PRODUCT_STOLEN, Severity.HIGH, 0.9)])
    assert result.decision is Decision.HOLD


def test_high_severity_mid_confidence_reviews():
    result = _decide([_v(ReasonCode.PRODUCT_STOLEN, Severity.HIGH, 0.6)])
    assert result.decision is Decision.REVIEW


def test_critical_content_high_confidence_removes():
    result = _decide([_v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.95)])
    assert result.decision is Decision.REMOVE


# NOTE: the account/transaction -> SUSPEND branch is reserved (dormant): its reason codes
# were moved to docs/PLANNED_CODES.md (no producer until Phase 5 enforcement), so there is
# no code mapping to Category.ACCOUNT/TRANSACTION to exercise it today. The branch stays in
# the policy engine for when those codes are reintroduced with producers.


def test_low_confidence_is_ambiguous_review_even_when_critical():
    result = _decide([_v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.3)])
    assert result.decision is Decision.REVIEW


def test_ai_alone_cannot_cause_irreversible_enforcement():
    # Critical + high confidence but AI-only => capped at REVIEW (not REMOVE/SUSPEND).
    result = _decide(
        [_v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.97, source=Source.AI)]
    )
    assert result.decision is Decision.REVIEW


def test_ai_with_rule_backing_can_remove():
    # Same AI finding, now backed by a deterministic rule at the governing severity.
    result = _decide(
        [
            _v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.97, source=Source.AI),
            _v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.9, source=Source.RULE),
        ]
    )
    assert result.decision is Decision.REMOVE


def test_high_confidence_prohibited_is_restrictive():
    result = _decide([_v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.95)])
    assert result.decision in {
        Decision.REMOVE,
        Decision.RESTRICT,
        Decision.SUSPEND,
        Decision.HOLD,
    }


def test_multiple_findings_take_highest_severity():
    result = _decide(
        [
            _v(ReasonCode.LISTING_MISSING_REQUIRED, Severity.LOW, 1.0),
            _v(ReasonCode.PRODUCT_STOLEN, Severity.HIGH, 0.9),
        ]
    )
    assert result.severity is Severity.HIGH
    assert result.decision is Decision.HOLD


def test_policy_version_override_recorded():
    result = _decide(
        [_v(ReasonCode.LISTING_SPAM, Severity.LOW, 1.0)], policy_version="custom-1"
    )
    assert result.policy_version == "custom-1"


# --- model-hide gate (precision fix) ---


def test_model_only_below_threshold_does_not_hide():
    # A model-only HIGH finding at 0.75 would be REVIEW (hidden); the gate caps it to
    # WARN (visible) because it is model-only and below the 0.85 threshold.
    result = _decide(
        [_v(ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH, 0.75, source=Source.AI)]
    )
    assert result.decision is Decision.WARN
    # The worst-signal severity is still reported for transparency.
    assert result.severity is Severity.HIGH


def test_model_above_threshold_may_hide():
    result = _decide(
        [_v(ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH, 0.9, source=Source.AI)]
    )
    assert result.decision is Decision.HOLD


def test_rule_backed_below_threshold_still_hides():
    # Rule-backed findings are exempt from the model-hide threshold entirely.
    result = _decide(
        [_v(ReasonCode.PRODUCT_STOLEN, Severity.HIGH, 0.6, source=Source.RULE)]
    )
    assert result.decision is Decision.REVIEW


def test_rule_backed_finding_hides_even_when_model_only_finding_is_governing():
    # Model-only CRITICAL@0.8 (sub-threshold) alongside a rule MEDIUM@0.9: the model
    # cannot drive a hide, but the rule-backed finding still HOLDs/RESTRICTs at its level.
    result = _decide(
        [
            _v(ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.8, source=Source.AI),
            _v(ReasonCode.LISTING_SPAM, Severity.MEDIUM, 0.9, source=Source.RULE),
        ]
    )
    assert result.decision is Decision.RESTRICT  # from the rule-backed MEDIUM@0.9


def test_per_surface_threshold_config():
    engine = PolicyEngine(model_hide_thresholds={"PRODUCT": 0.95, "MESSAGE": 0.6})
    finding = [_v(ReasonCode.MESSAGE_SCAM, Severity.HIGH, 0.7, source=Source.AI)]
    # 0.7 is below the strict PRODUCT bar (0.95) → WARN...
    assert engine.decide(finding, surface="PRODUCT").decision is Decision.WARN
    # ...but above the looser MESSAGE bar (0.6) → may hide (REVIEW).
    assert engine.decide(finding, surface="MESSAGE").decision is Decision.REVIEW


# --- severe categories + child safety + hash-backed (decision a) ---


def test_severe_category_hides_at_lower_bar():
    # A model-only sexual finding at 0.6 would normally WARN (< 0.85), but the severe
    # threshold (0.5) lets it hide pending review.
    result = _decide([_v(ReasonCode.IMAGE_SEXUAL, Severity.MEDIUM, 0.6, source=Source.AI)])
    assert result.decision is Decision.REVIEW


def test_severe_category_below_severe_bar_still_warns():
    result = _decide([_v(ReasonCode.IMAGE_SEXUAL, Severity.MEDIUM, 0.4, source=Source.AI)])
    assert result.decision is Decision.WARN


def test_child_safety_always_escalates_even_model_only_low_confidence():
    # Model-only, low confidence, low severity — still escalates to a hide.
    result = _decide([_v(ReasonCode.CHILD_SAFETY, Severity.LOW, 0.2, source=Source.AI)])
    assert result.decision is Decision.REVIEW


def test_non_severe_image_model_finding_still_capped_to_warn():
    # The uniform gate still applies to ordinary image model findings below threshold.
    result = _decide([_v(ReasonCode.IMAGE_PROHIBITED, Severity.HIGH, 0.8, source=Source.AI)])
    assert result.decision is Decision.WARN


def test_perceptual_hash_match_is_rule_backed_and_hides():
    # A known-bad perceptual-hash match is emitted as Source.RULE; rule-backed findings
    # hide regardless of the model-hide threshold, even at low confidence.
    result = _decide([_v(ReasonCode.IMAGE_PROHIBITED, Severity.HIGH, 0.5, source=Source.RULE)])
    assert result.decision is Decision.REVIEW


def test_system_sourced_outage_finding_hides_to_review():
    # Decision (b): the LLM-outage finding is Source.SYSTEM @ 0.3 → REVIEW (hidden), not WARN.
    result = _decide([_v(ReasonCode.OTHER_SAFETY_RISK, Severity.LOW, 0.3, source=Source.SYSTEM)])
    assert result.decision is Decision.REVIEW
