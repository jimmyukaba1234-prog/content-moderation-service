"""Offline, deterministic mock text moderation provider.

Requires no credentials and makes no network calls. It maps a small, *illustrative*
set of phrases to Marketplace reason codes to demonstrate the AI text path end-to-end — it
is NOT a real classifier and NOT an exhaustive word list. Real detection arrives with
a commercial/self-hosted adapter that subclasses `BaseTextProvider`.

Findings are emitted with `Source.AI`; the policy engine's safeguards ensure AI alone
never triggers irreversible enforcement.
"""

from __future__ import annotations

import re

from app.domain.enums import ContentType, EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import TextModerationInput
from app.providers.base import BaseTextProvider

# (compiled pattern, reason_code, severity, confidence)
_MESSAGE_PATTERNS: list[tuple[re.Pattern[str], ReasonCode, Severity, float]] = [
    (re.compile(r"\b(whats ?app|telegram|signal app)\b", re.IGNORECASE),
     ReasonCode.MESSAGE_CIRCUMVENTION, Severity.MEDIUM, 0.6),
    (re.compile(r"\bguaranteed (returns?|profit)\b", re.IGNORECASE),
     ReasonCode.MESSAGE_FRAUD, Severity.MEDIUM, 0.65),
    (re.compile(r"\b(too good to be true|risk[- ]free investment)\b", re.IGNORECASE),
     ReasonCode.MESSAGE_SCAM, Severity.MEDIUM, 0.6),
]

_PRODUCT_PATTERNS: list[tuple[re.Pattern[str], ReasonCode, Severity, float]] = [
    (re.compile(r"\b(first copy|master copy|replica)\b", re.IGNORECASE),
     ReasonCode.PRODUCT_COUNTERFEIT, Severity.HIGH, 0.7),
    (re.compile(r"\b(100% authentic|guaranteed genuine)\b", re.IGNORECASE),
     ReasonCode.PRODUCT_MISREPRESENTED, Severity.MEDIUM, 0.55),
]


class MockTextModerationProvider(BaseTextProvider):
    name = "mock-text"
    model = "mock-text-heuristic"
    model_version = "0.1.0"

    async def _moderate(self, request: TextModerationInput) -> ProviderResult:
        patterns = (
            _MESSAGE_PATTERNS
            if request.content_type is ContentType.MESSAGE
            else _PRODUCT_PATTERNS
        )
        text = request.text or ""
        violations: list[Violation] = []
        for pattern, reason_code, severity, confidence in patterns:
            if pattern.search(text):
                violations.append(
                    Violation(
                        reason_code=reason_code,
                        severity=severity,
                        confidence=confidence,
                        source=Source.AI,
                        description=f"Mock text model flagged {reason_code.value}.",
                        evidence=[
                            Evidence(
                                type=EvidenceType.MODEL,
                                source=Source.AI,
                                description=f"Pattern match for {reason_code.value}.",
                                confidence=confidence,
                                metadata={"origin": request.context.get("origin", "text")},
                            )
                        ],
                    )
                )
        return ProviderResult(provider=self.name, model=self.model, violations=violations)
