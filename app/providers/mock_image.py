"""Offline, deterministic mock image moderation provider.

Produces findings based on hints in the image *reference* string (e.g. a URL segment)
so tests are deterministic without real vision. No network, no credentials. Uncertain
classifications are emitted with modest confidence so the policy engine — not the
provider — decides.
"""

from __future__ import annotations

from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import ImageModerationInput
from app.providers.base import BaseImageProvider

# Substring in the reference -> (reason_code, severity, confidence)
_REFERENCE_SIGNALS: dict[str, tuple[ReasonCode, Severity, float]] = {
    "prohibited": (ReasonCode.IMAGE_PROHIBITED, Severity.HIGH, 0.8),
    "weapon": (ReasonCode.IMAGE_PROHIBITED, Severity.HIGH, 0.75),
    "nsfw": (ReasonCode.IMAGE_SENSITIVE, Severity.MEDIUM, 0.7),
    "sensitive": (ReasonCode.IMAGE_SENSITIVE, Severity.MEDIUM, 0.6),
    "misleading": (ReasonCode.IMAGE_MISLEADING, Severity.MEDIUM, 0.55),
}


class MockImageModerationProvider(BaseImageProvider):
    name = "mock-image"
    model = "mock-image-heuristic"
    model_version = "0.1.0"

    async def _moderate(self, request: ImageModerationInput) -> ProviderResult:
        ref = (request.reference or "").lower()
        violations: list[Violation] = []
        for token, (reason_code, severity, confidence) in _REFERENCE_SIGNALS.items():
            if token in ref:
                violations.append(
                    Violation(
                        reason_code=reason_code,
                        severity=severity,
                        confidence=confidence,
                        source=Source.AI,
                        description=f"Mock image model flagged {reason_code.value}.",
                        evidence=[
                            Evidence(
                                type=EvidenceType.IMAGE,
                                source=Source.AI,
                                description=f"Image signal: {reason_code.value}.",
                                reference=request.reference,
                                confidence=confidence,
                            )
                        ],
                    )
                )
        return ProviderResult(provider=self.name, model=self.model, violations=violations)
