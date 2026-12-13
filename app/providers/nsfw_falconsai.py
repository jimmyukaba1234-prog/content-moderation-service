"""Falconsai/nsfw_image_detection image provider (real ML, optional `ml` extra).

Wraps the HuggingFace `Falconsai/nsfw_image_detection` image classifier behind the
`ImageModerationProvider` contract. torch/transformers are heavy and OPTIONAL — they are
imported lazily inside `_load_pipeline`, so importing this module never requires them and
the service runs fine without the `ml` extra installed. The `classifier` seam is
injectable, so tests exercise the score→reason-code mapping with a fake and no torch.

Findings are `Source.AI`; the policy engine's model-hide gate (with the severe carve-out
for `IMAGE_SEXUAL`/`IMAGE_SENSITIVE`) decides whether they hide a listing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from app.core.errors import ProviderError
from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import ImageModerationInput
from app.providers.base import BaseImageProvider

# score thresholds
_SEXUAL_AT = 0.8
_SENSITIVE_AT = 0.5

Classifier = Callable[[bytes], dict[str, float]]


class FalconsaiNsfwProvider(BaseImageProvider):
    name = "falconsai"
    model = "Falconsai/nsfw_image_detection"
    model_version = "1.0.0"

    def __init__(
        self,
        *,
        classifier: Classifier | None = None,
        max_confidence: float = 0.95,
        timeout_s: float = 30.0,
    ) -> None:
        super().__init__(timeout_s=timeout_s)
        self._classifier = classifier  # injectable seam (tests bypass torch)
        self._max_confidence = max_confidence
        self._pipeline = None

    def _load_pipeline(self) -> Classifier:
        """Lazily build the HF pipeline. Raises a clear ProviderError if deps missing."""
        if self._pipeline is not None:
            return self._pipeline
        try:
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - exercised via registry test
            raise ProviderError(
                "Falconsai provider requires the 'ml' extra (transformers/torch). "
                "Install with: pip install '.[ml]'"
            ) from exc
        import io

        from PIL import Image

        clf = pipeline("image-classification", model=self.model)

        def _run(data: bytes) -> dict[str, float]:
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                preds = clf(img)
            return {p["label"].lower(): float(p["score"]) for p in preds}

        self._pipeline = _run
        return _run

    async def _classify(self, data: bytes) -> dict[str, float]:
        fn = self._classifier or self._load_pipeline()
        # Real inference is blocking/CPU-bound → off the event loop.
        return await asyncio.to_thread(fn, data)

    async def _moderate(self, request: ImageModerationInput) -> ProviderResult:
        scores = await self._classify(request.data)
        nsfw = float(scores.get("nsfw", 0.0))
        violations: list[Violation] = []
        if nsfw >= _SENSITIVE_AT:
            severe = nsfw >= _SEXUAL_AT
            code = ReasonCode.IMAGE_SEXUAL if severe else ReasonCode.IMAGE_SENSITIVE
            severity = Severity.HIGH if severe else Severity.MEDIUM
            confidence = min(self._max_confidence, nsfw)
            violations.append(
                Violation(
                    reason_code=code,
                    severity=severity,
                    confidence=confidence,
                    source=Source.AI,
                    description=f"NSFW classifier flagged {code.value} (score {nsfw:.2f}).",
                    evidence=[
                        Evidence(
                            type=EvidenceType.IMAGE,
                            source=Source.AI,
                            description="Falconsai NSFW classification.",
                            reference=request.reference,
                            confidence=confidence,
                            metadata={"model": self.model},
                        )
                    ],
                )
            )
        return ProviderResult(provider=self.name, model=self.model, violations=violations)
