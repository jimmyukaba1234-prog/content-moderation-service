"""Deterministic message rules.

Fast, pattern-based checks intended to run before any AI on the (future) synchronous
message path. Patterns are illustrative, not exhaustive — they demonstrate the shape
of high-signal deterministic checks (credential harvesting, off-platform payment,
suspicious links, obvious scam bait).
"""

from __future__ import annotations

import re
from typing import ClassVar

from app.domain.content import RuleContext
from app.domain.enums import ContentType, EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, Violation
from app.rules.base import Rule


def _msg_violation(
    reason_code: ReasonCode,
    severity: Severity,
    confidence: float,
    description: str,
) -> Violation:
    return Violation(
        reason_code=reason_code,
        severity=severity,
        confidence=confidence,
        source=Source.RULE,
        description=description,
        evidence=[
            Evidence(
                type=EvidenceType.TEXT,
                source=Source.RULE,
                description=description,
                confidence=confidence,
            )
        ],
    )


class CredentialRequestRule(Rule):
    """Detects requests for credentials / one-time codes."""

    id = "message.credential_request"
    content_types: ClassVar[set[ContentType]] = {ContentType.MESSAGE}

    _PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(p, re.IGNORECASE)
        for p in (
            r"\b(your |the )?(password|pass code|passcode)\b",
            r"\b(otp|one[- ]?time (code|pin|password))\b",
            r"\b(cvv|card verification|security code)\b",
            r"\bpin\b",
        )
    ]

    def evaluate(self, context: RuleContext) -> list[Violation]:
        text = context.combined_text
        if any(p.search(text) for p in self._PATTERNS):
            return [
                _msg_violation(
                    ReasonCode.MESSAGE_CREDENTIAL_REQUEST,
                    Severity.HIGH,
                    confidence=0.9,
                    description="Message appears to request credentials or a one-time code.",
                )
            ]
        return []


class OffPlatformPaymentRule(Rule):
    """Detects solicitation of off-platform payment."""

    id = "message.off_platform_payment"
    content_types: ClassVar[set[ContentType]] = {ContentType.MESSAGE}

    _PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(p, re.IGNORECASE)
        for p in (
            r"\b(western union|moneygram)\b",
            r"\b(cash ?app|zelle|venmo|paypal friends)\b",
            r"\b(gift ?cards?)\b",
            r"\b(bank transfer|wire transfer|iban)\b",
            r"\bpay (me )?(outside|off[- ]?platform|directly)\b",
        )
    ]

    def evaluate(self, context: RuleContext) -> list[Violation]:
        text = context.combined_text
        if any(p.search(text) for p in self._PATTERNS):
            return [
                _msg_violation(
                    ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT,
                    Severity.MEDIUM,
                    confidence=0.85,
                    description="Message solicits off-platform payment.",
                )
            ]
        return []


class SuspiciousLinkRule(Rule):
    """Detects links to raw IPs or common URL shorteners."""

    id = "message.suspicious_link"
    content_types: ClassVar[set[ContentType]] = {ContentType.MESSAGE}

    _IP_URL = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
    _SHORTENER = re.compile(
        r"https?://(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly)/", re.IGNORECASE
    )

    def evaluate(self, context: RuleContext) -> list[Violation]:
        text = context.combined_text
        if self._IP_URL.search(text) or self._SHORTENER.search(text):
            return [
                _msg_violation(
                    ReasonCode.MESSAGE_SUSPICIOUS_LINK,
                    Severity.MEDIUM,
                    confidence=0.7,
                    description="Message contains a suspicious link (raw IP or shortener).",
                )
            ]
        return []


class ScamBaitRule(Rule):
    """Detects obvious scam/prize bait phrasing."""

    id = "message.scam_bait"
    content_types: ClassVar[set[ContentType]] = {ContentType.MESSAGE}

    _PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(p, re.IGNORECASE)
        for p in (
            r"\byou('| ha)ve won\b",
            r"\bclaim your (prize|reward|gift)\b",
            r"\bverify your account (or|to avoid)\b",
            r"\bact now\b",
        )
    ]

    def evaluate(self, context: RuleContext) -> list[Violation]:
        text = context.combined_text
        if any(p.search(text) for p in self._PATTERNS):
            return [
                _msg_violation(
                    ReasonCode.MESSAGE_SCAM,
                    Severity.MEDIUM,
                    confidence=0.7,
                    description="Message contains scam/prize-bait phrasing.",
                )
            ]
        return []


def default_message_rules() -> list[Rule]:
    return [
        CredentialRequestRule(),
        OffPlatformPaymentRule(),
        SuspiciousLinkRule(),
        ScamBaitRule(),
    ]
