"""Deterministic product/listing rules.

Intentionally small and illustrative — NOT an exhaustive keyword blacklist. The
prohibited-term map exists only to demonstrate the shape of a rule and to exercise
the pipeline end-to-end. Real detection is the job of AI providers and a curated
policy list in later phases.
"""

from __future__ import annotations

import re
from typing import ClassVar

from app.domain.content import RuleContext
from app.domain.enums import ContentType, EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, Violation
from app.rules.base import Rule


def _rule_violation(
    reason_code: ReasonCode,
    severity: Severity,
    confidence: float,
    description: str,
    *,
    reference: str | None = None,
) -> Violation:
    return Violation(
        reason_code=reason_code,
        severity=severity,
        confidence=confidence,
        source=Source.RULE,
        description=description,
        evidence=[
            Evidence(
                type=EvidenceType.RULE,
                source=Source.RULE,
                description=description,
                reference=reference,
                confidence=confidence,
            )
        ],
    )


class RequiredContentRule(Rule):
    """Flags missing required listing content (title or description)."""

    id = "product.required_content"
    content_types: ClassVar[set[ContentType]] = {ContentType.PRODUCT}

    def evaluate(self, context: RuleContext) -> list[Violation]:
        product = context.product
        if product is None:
            return []
        listing = product.listing
        missing: list[str] = []
        if not (listing.title or "").strip():
            missing.append("title")
        if not (listing.description or "").strip():
            missing.append("description")
        if not missing:
            return []
        return [
            _rule_violation(
                ReasonCode.LISTING_MISSING_REQUIRED,
                Severity.LOW,
                confidence=1.0,
                description=f"Missing required listing content: {', '.join(missing)}.",
                reference=",".join(missing),
            )
        ]


class InvalidPriceRule(Rule):
    """Flags a non-positive price where a price is present."""

    id = "product.invalid_price"
    content_types: ClassVar[set[ContentType]] = {ContentType.PRODUCT}

    def evaluate(self, context: RuleContext) -> list[Violation]:
        product = context.product
        if product is None or product.listing.price is None:
            return []
        if product.listing.price <= 0:
            return [
                _rule_violation(
                    ReasonCode.LISTING_INVALID_PRICE,
                    Severity.LOW,
                    confidence=1.0,
                    description=f"Invalid price: {product.listing.price}.",
                )
            ]
        return []


# Illustrative only — a handful of obviously-prohibited terms mapped to reason codes.
_PROHIBITED_TERMS: dict[str, tuple[ReasonCode, Severity]] = {
    "cocaine": (ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL),
    "heroin": (ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL),
    "methamphetamine": (ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL),
    "counterfeit": (ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH),
    "replica rolex": (ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH),
    "stolen": (ReasonCode.PRODUCT_STOLEN, Severity.HIGH),
}


class ProhibitedTermRule(Rule):
    """Flags obviously-prohibited terms in the listing text (illustrative)."""

    id = "product.prohibited_term"
    content_types: ClassVar[set[ContentType]] = {ContentType.PRODUCT}

    def evaluate(self, context: RuleContext) -> list[Violation]:
        text = context.combined_text.lower()
        if not text:
            return []
        violations: list[Violation] = []
        for term, (reason_code, severity) in _PROHIBITED_TERMS.items():
            if re.search(rf"\b{re.escape(term)}\b", text):
                violations.append(
                    _rule_violation(
                        reason_code,
                        severity,
                        confidence=0.9,
                        description=f"Prohibited term detected: '{term}'.",
                        reference=term,
                    )
                )
        return violations


class ListingSpamRule(Rule):
    """Flags spammy listings: many links or shouty/repetitive text."""

    id = "product.listing_spam"
    content_types: ClassVar[set[ContentType]] = {ContentType.PRODUCT}

    _URL = re.compile(r"https?://", re.IGNORECASE)

    def evaluate(self, context: RuleContext) -> list[Violation]:
        text = context.combined_text
        if not text:
            return []
        link_count = len(self._URL.findall(text))
        if link_count >= 3:
            return [
                _rule_violation(
                    ReasonCode.LISTING_SPAM,
                    Severity.MEDIUM,
                    confidence=0.75,
                    description=f"Listing contains {link_count} links.",
                )
            ]
        return []


def default_product_rules() -> list[Rule]:
    return [
        RequiredContentRule(),
        InvalidPriceRule(),
        ProhibitedTermRule(),
        ListingSpamRule(),
    ]
