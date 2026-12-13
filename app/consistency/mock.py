"""Mock multimodal consistency checker.

Deterministic and offline. Emits a low-confidence IMAGE_MISMATCH observation when the
image findings already hint at a mismatch, or when OCR text clearly contradicts the
listing category token. Illustrative only — real reasoning is a later-phase concern.
"""

from __future__ import annotations

from app.consistency.base import ConsistencyChecker, ConsistencyInput, ConsistencyResult
from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, Violation


class MockConsistencyChecker(ConsistencyChecker):
    name = "mock-consistency"

    async def check(self, request: ConsistencyInput) -> ConsistencyResult:
        result = ConsistencyResult()
        if "IMAGE_MISMATCH" in request.image_reasons:
            result.violations.append(
                Violation(
                    reason_code=ReasonCode.PRODUCT_MISREPRESENTED,
                    severity=Severity.MEDIUM,
                    confidence=0.55,
                    source=Source.AI,
                    description="Mock consistency: image findings suggest listing mismatch.",
                    evidence=[
                        Evidence(
                            type=EvidenceType.MODEL,
                            source=Source.AI,
                            description="Cross-signal inconsistency (image vs listing).",
                            confidence=0.55,
                        )
                    ],
                )
            )
        return result
