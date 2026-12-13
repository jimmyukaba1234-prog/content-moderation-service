"""NudeNet image provider (real ML, optional `ml` extra).

Wraps NudeNet's detector behind the `ImageModerationProvider` contract. onnxruntime/
nudenet are OPTIONAL and imported lazily inside `_load_detector`, so importing this
module never requires them. The `detector` seam is injectable, so tests exercise the
label→reason-code mapping with a fake and no heavy deps.

Explicit-nudity labels → `IMAGE_SEXUAL` (HIGH); suggestive labels → `IMAGE_SENSITIVE`
(MEDIUM). Findings are `Source.AI`; the policy gate (with the severe carve-out) decides
whether they hide a listing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from app.core.errors import ProviderError
from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import ImageModerationInput
from app.providers.base import BaseImageProvider

# NudeNet detection classes considered explicit vs merely suggestive.
_EXPLICIT = {
    "female_genitalia_exposed",
    "male_genitalia_exposed",
    "buttocks_exposed",
    "female_breast_exposed",
    "anus_exposed",
}
_SUGGESTIVE = {
    "female_breast_covered",
    "buttocks_covered",
    "belly_exposed",
    "feet_exposed",
    "armpits_exposed",
}

# a detection: {"class": str, "score": float}
Detector = Callable[[bytes], list[dict]]


class NudeNetProvider(BaseImageProvider):
    name = "nudenet"
    model = "nudenet"
    model_version = "1.0.0"

    def __init__(
        self,
        *,
        detector: Detector | None = None,
        min_score: float = 0.5,
        max_confidence: float = 0.95,
        timeout_s: float = 30.0,
    ) -> None:
        super().__init__(timeout_s=timeout_s)
        self._detector = detector  # injectable seam (tests bypass onnxruntime)
        self._min_score = min_score
        self._max_confidence = max_confidence
        self._loaded = None

    def _load_detector(self) -> Detector:
        if self._loaded is not None:
            return self._loaded
        try:
            from nudenet import NudeDetector
        except ImportError as exc:  # pragma: no cover - exercised via registry test
            raise ProviderError(
                "NudeNet provider requires the 'ml' extra (nudenet/onnxruntime). "
                "Install with: pip install '.[ml]'"
            ) from exc
        import os
        import tempfile

        det = NudeDetector()

        def _run(data: bytes) -> list[dict]:
            fd, path = tempfile.mkstemp(suffix=".img")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                return det.detect(path)
            finally:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass

        self._loaded = _run
        return _run

    async def _detect(self, data: bytes) -> list[dict]:
        fn = self._detector or self._load_detector()
        return await asyncio.to_thread(fn, data)

    async def _moderate(self, request: ImageModerationInput) -> ProviderResult:
        detections = await self._detect(request.data)
        best_explicit = 0.0
        best_suggestive = 0.0
        for d in detections:
            label = str(d.get("class", "")).lower()
            score = float(d.get("score", 0.0))
            if score < self._min_score:
                continue
            if label in _EXPLICIT:
                best_explicit = max(best_explicit, score)
            elif label in _SUGGESTIVE:
                best_suggestive = max(best_suggestive, score)

        violations: list[Violation] = []
        if best_explicit > 0.0:
            violations.append(self._finding(ReasonCode.IMAGE_SEXUAL, Severity.HIGH, best_explicit, request))
        elif best_suggestive > 0.0:
            violations.append(
                self._finding(ReasonCode.IMAGE_SENSITIVE, Severity.MEDIUM, best_suggestive, request)
            )
        return ProviderResult(provider=self.name, model=self.model, violations=violations)

    def _finding(self, code, severity, score, request) -> Violation:
        confidence = min(self._max_confidence, score)
        return Violation(
            reason_code=code,
            severity=severity,
            confidence=confidence,
            source=Source.AI,
            description=f"NudeNet flagged {code.value} (score {score:.2f}).",
            evidence=[
                Evidence(
                    type=EvidenceType.IMAGE,
                    source=Source.AI,
                    description="NudeNet detection.",
                    reference=request.reference,
                    confidence=confidence,
                    metadata={"model": self.model},
                )
            ],
        )
