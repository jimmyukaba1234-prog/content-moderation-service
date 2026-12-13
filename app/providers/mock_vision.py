"""Offline, deterministic mock vision-language provider.

Demonstrates the multimodal interface: it "reasons" over the image reference plus
listing context (title/description/category). Deterministic and credential-free.
Emits low/medium-confidence observations only — the policy engine decides.
"""

from __future__ import annotations

from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import VisionLanguageInput
from app.providers.base import BaseVisionProvider


class MockVisionLanguageProvider(BaseVisionProvider):
    name = "mock-vision"
    model = "mock-vlm"
    model_version = "0.1.0"

    async def _analyze(self, request: VisionLanguageInput) -> ProviderResult:
        ref = (request.reference or "").lower()
        violations: list[Violation] = []
        # Illustrative: a reference hinting at a mismatch with the listing.
        if "mismatch" in ref:
            violations.append(
                Violation(
                    reason_code=ReasonCode.IMAGE_MISMATCH,
                    severity=Severity.MEDIUM,
                    confidence=0.6,
                    source=Source.AI,
                    description="Mock VLM: image appears inconsistent with the listing.",
                    evidence=[
                        Evidence(
                            type=EvidenceType.IMAGE,
                            source=Source.AI,
                            description="Image/listing inconsistency observed.",
                            reference=request.reference,
                            confidence=0.6,
                        )
                    ],
                )
            )
        return ProviderResult(provider=self.name, model=self.model, violations=violations)
