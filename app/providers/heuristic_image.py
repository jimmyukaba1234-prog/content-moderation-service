"""Structural/metadata image analysis provider.

This is NOT pixel-content classification (no nudity/weapon/logo detection — that is the
NSFW model providers and perceptual-hash provider). What it does is genuine analysis of
the REAL sniffed dimensions: aspect-ratio anomalies and degenerate/placeholder-sized
images are cheap signals that a listing image is not an ordinary product photo.

All findings are deliberately low/medium confidence — this is heuristic triage, not
proof — so the policy engine's normal thresholds decide the outcome. (The previous
URL-substring "provenance" heuristic was removed: Cloudinary references are random
public_ids, so it never fired. The bytes-per-pixel "unusual file size" heuristic was
also removed: a well-compressed high-resolution JPEG legitimately has a very low
bytes-per-pixel ratio, so it produced false positives that sent real photos to REVIEW.)
"""

from __future__ import annotations

from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import ImageModerationInput
from app.providers.base import BaseImageProvider

_EXTREME_ASPECT_RATIO = 10.0
_DEGENERATE_MAX_DIMENSION = 8


def _finding(
    code: ReasonCode, severity: Severity, confidence: float, description: str, reference: str
) -> Violation:
    return Violation(
        reason_code=code,
        severity=severity,
        confidence=confidence,
        source=Source.AI,
        description=description,
        evidence=[
            Evidence(
                type=EvidenceType.IMAGE,
                source=Source.AI,
                description=description,
                reference=reference,
                confidence=confidence,
            )
        ],
    )


class HeuristicImageModerationProvider(BaseImageProvider):
    """Structural analysis of real image bytes/dimensions (no ML vision model)."""

    name = "heuristic-image"
    model = "heuristic-image-v1"
    model_version = "1.0.0"

    async def _moderate(self, request: ImageModerationInput) -> ProviderResult:
        violations: list[Violation] = []
        ref = request.reference or ""
        width, height = request.width, request.height

        if width and height and width > 0 and height > 0:
            if min(width, height) <= _DEGENERATE_MAX_DIMENSION:
                violations.append(
                    _finding(
                        ReasonCode.LISTING_SPAM,
                        Severity.LOW,
                        0.4,
                        "Degenerate image dimensions consistent with a tracking "
                        "pixel or placeholder rather than a product photo.",
                        ref,
                    )
                )
            else:
                ratio = max(width, height) / min(width, height)
                if ratio > _EXTREME_ASPECT_RATIO:
                    violations.append(
                        _finding(
                            ReasonCode.LISTING_SPAM,
                            Severity.LOW,
                            0.45,
                            "Anomalous aspect ratio suggests a banner/ad image "
                            "rather than a product photo.",
                            ref,
                        )
                    )

        return ProviderResult(provider=self.name, model=self.model, violations=violations)
