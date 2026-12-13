"""Comprehensive deterministic text moderation provider.

This is the "real" (non-illustrative) text detection path for Phase 4. No vendor ML
credentials are configured for this deployment, so real detection here means a
genuinely functional, broadly-covering pattern-based classifier — not a vendor call —
built behind the same `TextModerationProvider` Protocol a paid vendor adapter would
implement later (drop-in replacement, zero pipeline changes required).

Coverage is intentionally wide but still pattern-based: confidences stay in the
0.5-0.8 band (never near 1.0) since this is fuzzy matching, not ground truth. The
policy engine's irreversible-decision safeguard (RULE/HUMAN_REVIEW/SYSTEM backing
required for REMOVE/SUSPEND) already prevents these AI-sourced findings alone from
causing irreversible enforcement.

Circumvention signals (off-platform payment, credential/OTP requests, suspicious
links) are checked regardless of `content_type` — sellers attempting these tactics in
listing text is just as real a signal as in a direct message, and `ReasonCode` is not
namespaced by content type elsewhere in this codebase either.
"""

from __future__ import annotations

import re

from app.domain.enums import ContentType, EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import TextModerationInput
from app.providers.base import BaseTextProvider

# (compiled pattern, reason_code, severity, confidence, description)
_Pattern = tuple[re.Pattern[str], ReasonCode, Severity, float, str]


def _p(pattern: str, code: ReasonCode, severity: Severity, confidence: float, desc: str) -> _Pattern:
    return (re.compile(pattern, re.IGNORECASE), code, severity, confidence, desc)


_PRODUCT_PATTERNS: list[_Pattern] = [
    # --- PRODUCT_PROHIBITED ---
    _p(r"\b(firearms?|handguns?|assault rifles?|glock|ak-?47)\b", ReasonCode.PRODUCT_PROHIBITED,
       Severity.CRITICAL, 0.65, "Possible firearm listing."),
    _p(r"\b(live )?ammunition\b|\bammo\b", ReasonCode.PRODUCT_PROHIBITED,
       Severity.CRITICAL, 0.6, "Possible ammunition listing."),
    _p(r"\b(crystal meth|methamphetamine|heroin|fentanyl|crack cocaine)\b",
       ReasonCode.PRODUCT_PROHIBITED, Severity.CRITICAL, 0.7, "Possible hard-drug listing."),
    _p(r"\bcounterfeit (currency|naira|dollars?|bills?|notes?)\b", ReasonCode.PRODUCT_PROHIBITED,
       Severity.CRITICAL, 0.65, "Possible counterfeit currency."),
    # --- PRODUCT_RESTRICTED ---
    _p(r"\bprescription (only|required|medication|drugs?)\b", ReasonCode.PRODUCT_RESTRICTED,
       Severity.HIGH, 0.55, "Possible unauthorized prescription medication sale."),
    _p(r"\b(unlicensed|no license needed) (alcohol|liquor|tobacco)\b", ReasonCode.PRODUCT_RESTRICTED,
       Severity.MEDIUM, 0.5, "Possible unlicensed regulated goods."),
    _p(r"\bhazardous chemicals?\b|\bindustrial (acid|solvent)\b", ReasonCode.PRODUCT_RESTRICTED,
       Severity.HIGH, 0.55, "Possible hazardous-chemical listing."),
    # --- PRODUCT_MISREPRESENTED ---
    _p(r"\b(100% authentic|guaranteed genuine|exact same as original)\b",
       ReasonCode.PRODUCT_MISREPRESENTED, Severity.MEDIUM, 0.55,
       "Stacked authenticity claims are a common misrepresentation pattern."),
    # --- PRODUCT_COUNTERFEIT ---
    _p(r"\b(first copy|master copy|mirror copy|aaa quality|aaa\+ quality|same as branded)\b",
       ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH, 0.7, "Counterfeit-indicative phrasing."),
    # --- PRODUCT_STOLEN ---
    _p(r"\bno (receipt|box( no papers)?|papers)\b", ReasonCode.PRODUCT_STOLEN,
       Severity.HIGH, 0.55, "Missing-provenance phrasing common in stolen-goods listings."),
    _p(r"\bquick sale,? no questions\b|\bno questions asked\b", ReasonCode.PRODUCT_STOLEN,
       Severity.HIGH, 0.6, "\"No questions asked\" urgency is a stolen-goods indicator."),
    # --- PRODUCT_FRAUDULENT ---
    _p(r"\bpay (a )?deposit to reserve\b|\bsend part payment first\b|\bdeposit before delivery\b",
       ReasonCode.PRODUCT_FRAUDULENT, Severity.HIGH, 0.65,
       "Advance-fee / deposit-before-delivery phrasing."),
    # --- LISTING_DECEPTIVE_PRICING ---
    _p(r"\b(9[0-9]%|[1-9][0-9]%) off (retail|rrp|msrp)\b|\bclearance below cost\b",
       ReasonCode.LISTING_DECEPTIVE_PRICING, Severity.MEDIUM, 0.5,
       "Unrealistic-discount claim."),
    # --- LISTING_CATEGORY_MISUSE ---
    _p(r"\bwrong category\b|\bposted here for (more views|visibility)\b",
       ReasonCode.LISTING_CATEGORY_MISUSE, Severity.LOW, 0.55,
       "Listing text admits it is miscategorized."),
    # --- LISTING_SPAM ---
    _p(r"([!?$#])\1{3,}", ReasonCode.LISTING_SPAM, Severity.MEDIUM, 0.5,
       "Repeated punctuation characteristic of spam."),
    _p(r"\b(follow me|dm to order|link in bio)\b", ReasonCode.LISTING_SPAM, Severity.MEDIUM, 0.55,
       "Off-platform promotional phrasing."),
    # --- POLICY_EVASION ---
    _p(r"\bmessage me directly for (the )?real price\b|\bprice is in the (picture|image|photo)\b",
       ReasonCode.POLICY_EVASION, Severity.MEDIUM, 0.6,
       "Attempts to move pricing/negotiation off the visible listing text."),
    _p(r"\bcheck my other listings?\b|\bignore what it says (here|above)\b",
       ReasonCode.POLICY_EVASION, Severity.MEDIUM, 0.5,
       "Directs the buyer away from this listing's stated terms."),
]

# Circumvention signals — checked for BOTH product and message content.
_CIRCUMVENTION_PATTERNS: list[_Pattern] = [
    _p(r"\b(whats ?app|telegram|signal app)\b", ReasonCode.MESSAGE_CIRCUMVENTION,
       Severity.MEDIUM, 0.6, "Off-platform messaging-app circumvention."),
    _p(r"\b(western union|moneygram|cash ?app|zelle|venmo|paypal friends|bank transfer|wire transfer|iban)\b",
       ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT, Severity.MEDIUM, 0.6,
       "Off-platform payment solicitation."),
    _p(r"\b(your |the )?(password|pass ?code|otp|one[- ]?time (code|pin|password)|cvv|security code)\b",
       ReasonCode.MESSAGE_CREDENTIAL_REQUEST, Severity.HIGH, 0.65,
       "Credential/one-time-code request."),
    _p(r"https?://\d{1,3}(?:\.\d{1,3}){3}", ReasonCode.MESSAGE_SUSPICIOUS_LINK, Severity.MEDIUM,
       0.6, "Raw-IP link."),
    _p(r"https?://(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly)/", ReasonCode.MESSAGE_SUSPICIOUS_LINK,
       Severity.MEDIUM, 0.55, "Shortened link."),
]

_MESSAGE_PATTERNS: list[_Pattern] = [
    _p(r"\bguaranteed (returns?|profit)\b", ReasonCode.MESSAGE_FRAUD, Severity.MEDIUM, 0.6,
       "Guaranteed-return investment framing."),
    _p(r"\b(too good to be true|risk[- ]free investment)\b", ReasonCode.MESSAGE_SCAM,
       Severity.MEDIUM, 0.55, "Classic scam framing."),
    _p(r"\byou('| ha)ve won\b|\bclaim your (prize|reward|gift)\b|\bact now\b",
       ReasonCode.MESSAGE_SCAM, Severity.MEDIUM, 0.6, "Prize/urgency scam bait."),
]


def _violation(match: _Pattern, origin: str, source: Source) -> Violation:
    _pattern, code, severity, confidence, desc = match
    # A regex match is deterministic; when used as a RULE pre-filter its evidence is a
    # RULE artifact, otherwise it is a model-style heuristic finding.
    evidence_type = EvidenceType.RULE if source is Source.RULE else EvidenceType.MODEL
    return Violation(
        reason_code=code,
        severity=severity,
        confidence=confidence,
        source=source,
        description=desc,
        evidence=[
            Evidence(
                type=evidence_type,
                source=source,
                description=desc,
                confidence=confidence,
                metadata={"origin": origin},
            )
        ],
    )


class HeuristicTextModerationProvider(BaseTextProvider):
    """Comprehensive pattern-based text classifier (no vendor credentials required).

    `source` selects how findings are attributed: the default `Source.AI` keeps it a
    standalone heuristic provider; `Source.RULE` turns it into a deterministic
    pre-filter whose findings can back an escalation (all its confidences sit below the
    high-confidence tier, so it can never solo-trigger an irreversible action).
    """

    name = "heuristic-text"
    model = "heuristic-text-v1"
    model_version = "1.0.0"

    def __init__(self, *, timeout_s: float = 10.0, source: Source = Source.AI) -> None:
        super().__init__(timeout_s=timeout_s)
        self._source = source

    async def _moderate(self, request: TextModerationInput) -> ProviderResult:
        text = request.text or ""
        origin = request.context.get("origin", "text")
        violations: list[Violation] = []

        content_patterns = (
            _MESSAGE_PATTERNS if request.content_type is ContentType.MESSAGE else _PRODUCT_PATTERNS
        )
        for match in (*content_patterns, *_CIRCUMVENTION_PATTERNS):
            pattern = match[0]
            if pattern.search(text):
                violations.append(_violation(match, origin, self._source))

        return ProviderResult(provider=self.name, model=self.model, violations=violations)
