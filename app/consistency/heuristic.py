"""Real multimodal consistency checker.

Compares OCR-extracted image text and image-provider findings against the listing's
own declared text/category. Two genuinely useful signals beyond the illustrative mock:

1. Contact/payment circumvention text embedded IN an image (a known evasion tactic,
   since it bypasses text-only moderation entirely) — this is the concrete payoff of
   wiring OCR through to consistency checking.
2. A conservative category/keyword cross-check — kept deliberately narrow to avoid
   false positives; when uncertain it emits nothing, consistent with "never fabricate
   confidence."
"""

from __future__ import annotations

import re

from app.consistency.base import ConsistencyChecker, ConsistencyInput, ConsistencyResult
from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, Violation

_CIRCUMVENTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(whats ?app|telegram|signal app)\b",
        r"\b(western union|moneygram|cash ?app|zelle|venmo|bank transfer|wire transfer|iban)\b",
        r"\b(otp|one[- ]?time (code|pin|password)|cvv)\b",
        r"\+?\d[\d\s().-]{7,}\d",  # phone-number-like sequences
    )
]

# Deliberately small and conservative — only flag a category/keyword contradiction
# when the OCR text or image findings strongly suggest a DIFFERENT well-known
# category than the one declared. Absence of a match means "no opinion", not "clean".
_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "electronics": ("laptop", "smartphone", "television", "processor", "gpu"),
    "fashion": ("dress", "handbag", "sneakers", "jewelry"),
    "vehicles": ("engine", "chassis", "odometer", "vin number"),
    "watches": ("movement", "caliber", "bezel", "chronograph"),
}


class HeuristicConsistencyChecker(ConsistencyChecker):
    name = "heuristic-consistency"

    async def check(self, request: ConsistencyInput) -> ConsistencyResult:
        result = ConsistencyResult()

        if "IMAGE_MISMATCH" in request.image_reasons:
            result.violations.append(
                Violation(
                    reason_code=ReasonCode.PRODUCT_MISREPRESENTED,
                    severity=Severity.MEDIUM,
                    confidence=0.55,
                    source=Source.AI,
                    description="Image findings suggest a listing mismatch.",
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

        ocr_text = request.ocr_text or ""
        if ocr_text and any(p.search(ocr_text) for p in _CIRCUMVENTION_PATTERNS):
            result.violations.append(
                Violation(
                    reason_code=ReasonCode.POLICY_EVASION,
                    severity=Severity.HIGH,
                    confidence=0.7,
                    source=Source.AI,
                    description=(
                        "Contact/payment circumvention text detected embedded in a "
                        "product image — a known evasion tactic that bypasses "
                        "text-only moderation."
                    ),
                    evidence=[
                        Evidence(
                            type=EvidenceType.OCR,
                            source=Source.AI,
                            description="Circumvention pattern found in image OCR text.",
                            confidence=0.7,
                        )
                    ],
                )
            )

        category = (request.product.category or "").strip().lower()
        declared_keywords = _CATEGORY_KEYWORDS.get(category)
        if declared_keywords and ocr_text:
            ocr_lower = ocr_text.lower()
            for other_category, keywords in _CATEGORY_KEYWORDS.items():
                if other_category == category:
                    continue
                if any(kw in ocr_lower for kw in keywords) and not any(
                    kw in ocr_lower for kw in declared_keywords
                ):
                    result.violations.append(
                        Violation(
                            reason_code=ReasonCode.PRODUCT_MISREPRESENTED,
                            severity=Severity.LOW,
                            confidence=0.4,
                            source=Source.AI,
                            description=(
                                f"Image text suggests '{other_category}' while the "
                                f"listing is categorized as '{category}'."
                            ),
                            evidence=[
                                Evidence(
                                    type=EvidenceType.OCR,
                                    source=Source.AI,
                                    description="Category/keyword cross-check mismatch.",
                                    confidence=0.4,
                                )
                            ],
                        )
                    )
                    break

        return result
