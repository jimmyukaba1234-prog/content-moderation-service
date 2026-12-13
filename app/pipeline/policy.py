"""Policy decision engine — the heart of the moderation service.

Deterministic. Takes aggregated violations and produces a `ModerationResult` with a
`Decision`. It only *reports*; it never executes enforcement or mutates anything.

Design principles (from the Marketplace T&S policy):
- Severity drives the base outcome; confidence gates how far we escalate.
- Ambiguous / low-confidence findings go to REVIEW rather than auto-enforcing.
- AI confidence alone never triggers an *irreversible* decision (REMOVE/SUSPEND):
  those require deterministic (RULE) or human (HUMAN_REVIEW/SYSTEM) backing at the
  governing severity; otherwise the decision is capped at REVIEW.
- Critical findings may bypass ordinary warning progression.
- Enforcement scope is kept as small as necessary: content violations lean toward
  REMOVE; account/transaction violations toward account-level SUSPEND.
- The policy version is always recorded on the result.

Base decision matrix (confidence >= AMBIGUOUS):

    severity   | MED confidence (0.5–0.85) | HIGH confidence (>=0.85)
    -----------+---------------------------+--------------------------
    LOW        | WARN                      | WARN
    MEDIUM     | WARN                      | RESTRICT
    HIGH       | REVIEW                    | HOLD
    CRITICAL   | REVIEW                    | REMOVE (content) / SUSPEND (account,txn)

Any governing confidence < AMBIGUOUS => REVIEW, regardless of severity.
"""

from __future__ import annotations

from collections.abc import Iterable

from app.domain.enums import Category, Decision, ReasonCode, Severity, Source
from app.domain.models import Evidence, ModerationResult, Violation
from app.domain.taxonomy import reason_category
from app.pipeline.aggregator import SEVERITY_ORDER

DEFAULT_POLICY_VERSION = "ts-1.0.0"

# Confidence thresholds.
AMBIGUOUS_CONFIDENCE = 0.5
HIGH_CONFIDENCE = 0.85

# Decisions that are (practically) irreversible and therefore require non-AI backing.
IRREVERSIBLE_DECISIONS = {Decision.REMOVE, Decision.SUSPEND}

# Sources that count as backing for an irreversible decision.
BACKING_SOURCES = {Source.RULE, Source.HUMAN_REVIEW, Source.SYSTEM}

# Decisions under which content (e.g. a message) may still be delivered. Centralized
# here so the delivery policy lives with the rest of the decision logic and can be
# changed in one place.
DELIVERABLE_DECISIONS = {Decision.ALLOW, Decision.WARN}

# Decisions that hide a listing from buyers. ALLOW and WARN both map to `approved`
# (visible) on the Marketplace side, so anything else removes it from buyers' view.
HIDE_DECISIONS = {
    Decision.REVIEW,
    Decision.HOLD,
    Decision.RESTRICT,
    Decision.REMOVE,
    Decision.SUSPEND,
}

# Default confidence a MODEL-ONLY finding needs before it may hide a listing. Below it,
# a model-only finding is capped at WARN (visible + logged). Per-surface overrides come
# from config; rule/human/system-backed findings are exempt from this gate entirely.
DEFAULT_MODEL_HIDE_THRESHOLD = 0.85


def is_deliverable(decision: Decision) -> bool:
    """Whether content with this decision may be delivered (e.g. a message)."""

    return decision in DELIVERABLE_DECISIONS


def _to_reason_codes(values: Iterable[str | ReasonCode]) -> set[ReasonCode]:
    """Coerce a config list of code names into a set of ReasonCodes (unknowns ignored)."""

    out: set[ReasonCode] = set()
    for v in values:
        if isinstance(v, ReasonCode):
            out.add(v)
            continue
        try:
            out.add(ReasonCode(str(v).strip().upper()))
        except ValueError:
            continue  # unknown code name in config → skip, do not crash
    return out


class PolicyEngine:
    def __init__(
        self,
        policy_version: str = DEFAULT_POLICY_VERSION,
        *,
        model_hide_thresholds: dict[str, float] | None = None,
        model_hide_threshold_default: float = DEFAULT_MODEL_HIDE_THRESHOLD,
        severe_hide_reason_codes: Iterable[str] | None = None,
        severe_model_hide_threshold: float = 0.5,
        always_escalate_reason_codes: Iterable[str] | None = None,
    ) -> None:
        self.policy_version = policy_version
        # Per-surface (content-type) confidence thresholds for the model-hide gate.
        self._model_hide_thresholds = dict(model_hide_thresholds or {})
        self._model_hide_threshold_default = model_hide_threshold_default
        # Severe categories hide at a lower bar; child-safety codes always escalate.
        self._severe_codes = _to_reason_codes(
            severe_hide_reason_codes
            if severe_hide_reason_codes is not None
            else [ReasonCode.IMAGE_SEXUAL, ReasonCode.IMAGE_SENSITIVE]
        )
        self._severe_threshold = severe_model_hide_threshold
        self._always_escalate = _to_reason_codes(
            always_escalate_reason_codes
            if always_escalate_reason_codes is not None
            else [ReasonCode.CHILD_SAFETY]
        )

    def decide(
        self,
        violations: list[Violation],
        evidence: list[Evidence] | None = None,
        *,
        policy_version: str | None = None,
        surface: str | None = None,
    ) -> ModerationResult:
        version = policy_version or self.policy_version
        evidence = evidence or []

        if not violations:
            return ModerationResult(
                decision=Decision.ALLOW,
                severity=Severity.LOW,
                confidence=1.0,
                violations=[],
                evidence=evidence,
                policy_version=version,
            )

        governing = self._governing(violations)
        decision = self._base_decision(
            governing.severity, governing.confidence, governing.reason_code
        )

        # Safeguard: never let AI confidence alone trigger irreversible enforcement.
        if decision in IRREVERSIBLE_DECISIONS and not self._has_backing(
            violations, governing.severity
        ):
            decision = Decision.REVIEW

        # Precision gate: a hiding decision must be justified by a finding that is either
        # rule/human/system-backed OR a model finding at/above the per-surface threshold.
        # A model-only finding below the threshold is capped at WARN (visible + logged),
        # so a small over-flagging model can never hide a listing on its own.
        if decision in HIDE_DECISIONS:
            decision = self._gate_hide(decision, violations, surface)

        # Severe-category override: sexual/child-safety findings hide at a lower bar
        # (child safety always), even if the ordinary gate would have capped them.
        decision = self._apply_severe(decision, violations)

        return ModerationResult(
            decision=decision,
            severity=governing.severity,
            confidence=governing.confidence,
            violations=violations,
            evidence=evidence,
            policy_version=version,
        )

    # --- internals ---

    def _gate_hide(
        self, decision: Decision, violations: list[Violation], surface: str | None
    ) -> Decision:
        threshold = self._model_hide_thresholds.get(
            surface or "", self._model_hide_threshold_default
        )
        eligible = [v for v in violations if self._hide_eligible(v, threshold)]
        if not eligible:
            # Only model-only, sub-threshold findings exist → do not hide.
            return Decision.WARN
        gov = self._governing(eligible)
        gated = self._base_decision(gov.severity, gov.confidence, gov.reason_code)
        if gated in IRREVERSIBLE_DECISIONS and not self._has_backing(eligible, gov.severity):
            gated = Decision.REVIEW
        return gated if gated in HIDE_DECISIONS else Decision.WARN

    def _hide_eligible(self, v: Violation, threshold: float) -> bool:
        """A finding may drive a hide if it has non-model backing OR clears the bar.

        Severe categories (e.g. sexual content) use a lower threshold than the general
        gate, so an unbacked model finding there hides at lower confidence.
        """

        if v.sources() & BACKING_SOURCES:
            return True
        bar = self._severe_threshold if v.reason_code in self._severe_codes else threshold
        return v.confidence >= bar

    def _apply_severe(self, decision: Decision, violations: list[Violation]) -> Decision:
        """Force a hide (>= REVIEW) for severe findings that clear their bar, and always
        for child-safety findings. Never downgrades an existing higher hide."""

        escalate = False
        for v in violations:
            if v.reason_code in self._always_escalate:
                escalate = True
                break
            if v.reason_code in self._severe_codes and (
                (v.sources() & BACKING_SOURCES) or v.confidence >= self._severe_threshold
            ):
                escalate = True
        if escalate and decision not in HIDE_DECISIONS:
            return Decision.REVIEW
        return decision

    @staticmethod
    def _governing(violations: list[Violation]) -> Violation:
        """Highest severity wins; ties broken by confidence."""

        return max(
            violations,
            key=lambda v: (SEVERITY_ORDER[v.severity], v.confidence),
        )

    @staticmethod
    def _base_decision(
        severity: Severity, confidence: float, reason_code: ReasonCode
    ) -> Decision:
        if confidence < AMBIGUOUS_CONFIDENCE:
            return Decision.REVIEW

        high = confidence >= HIGH_CONFIDENCE

        if severity is Severity.LOW:
            return Decision.WARN
        if severity is Severity.MEDIUM:
            return Decision.RESTRICT if high else Decision.WARN
        if severity is Severity.HIGH:
            return Decision.HOLD if high else Decision.REVIEW

        # CRITICAL
        if not high:
            return Decision.REVIEW
        category = reason_category(reason_code)
        if category in {Category.ACCOUNT, Category.TRANSACTION}:
            return Decision.SUSPEND
        return Decision.REMOVE

    @staticmethod
    def _has_backing(violations: list[Violation], governing_severity: Severity) -> bool:
        """True if a non-AI source backs a violation at the governing severity."""

        target = SEVERITY_ORDER[governing_severity]
        for v in violations:
            if SEVERITY_ORDER[v.severity] != target:
                continue
            if v.sources() & BACKING_SOURCES:
                return True
        return False
