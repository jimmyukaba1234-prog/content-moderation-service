"""Image processing orchestration.

For a single image: fetch -> validate -> (image provider, OCR, vision) -> collect
evidence -> ALWAYS clean up the temporary local copy.

Failure policy:
- Fetch/validation failures are *non-fatal*: they are recorded as SYSTEM evidence and
  processing of that image stops (a single unreadable image must not fail the whole
  moderation).
- AI provider failures propagate as `ProviderError` (predictable failure), per the
  provider contract.

Only the local temporary copy is ever deleted — never the remote asset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.errors import ModerationServiceError
from app.core.logging import get_logger
from app.domain.content import ModerationImage, ModerationProduct
from app.domain.enums import EvidenceType, Source
from app.domain.models import Evidence, OCRResult, ProviderResult, Violation
from app.domain.providers import (
    ImageModerationInput,
    ImageModerationProvider,
    OCRInput,
    OCRProvider,
    VisionLanguageInput,
    VisionLanguageProvider,
)
from app.imaging.fetcher import ImageFetcher
from app.imaging.validator import ImageValidator

logger = get_logger("app.imaging.processor")


@dataclass
class ImageOutcome:
    violations: list[Violation] = field(default_factory=list)
    provider_results: list[ProviderResult] = field(default_factory=list)
    ocr_results: list[OCRResult] = field(default_factory=list)
    ocr_texts: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    # True when fetch/validation failed non-fatally (see docstring above). The
    # pipeline may use this to bias its decision toward manual review even though no
    # exception was raised.
    failed: bool = False


class ImageProcessor:
    def __init__(
        self,
        fetcher: ImageFetcher,
        validator: ImageValidator,
        *,
        image_provider: ImageModerationProvider | None = None,
        ocr_provider: OCRProvider | None = None,
        vision_provider: VisionLanguageProvider | None = None,
    ) -> None:
        self._fetcher = fetcher
        self._validator = validator
        self._image_provider = image_provider
        self._ocr_provider = ocr_provider
        self._vision_provider = vision_provider

    async def process(
        self, image: ModerationImage, product: ModerationProduct | None = None
    ) -> ImageOutcome:
        outcome = ImageOutcome()
        fetched = None
        try:
            try:
                fetched = await self._fetcher.fetch(image.reference)
                info = self._validator.validate(fetched)
            except ModerationServiceError as exc:
                # Non-fatal: record and stop processing this image.
                logger.info(
                    "image_unprocessable",
                    extra={
                        "event": "image_unprocessable",
                        "reason": exc.code,
                    },
                )
                outcome.evidence.append(
                    Evidence(
                        type=EvidenceType.IMAGE,
                        source=Source.SYSTEM,
                        description="Image could not be fetched/validated.",
                        reference=image.reference,
                        metadata={"reason": exc.code},
                    )
                )
                outcome.failed = True
                return outcome

            if self._image_provider is not None:
                pr = await self._image_provider.moderate(
                    ImageModerationInput(
                        reference=image.reference,
                        data=fetched.data,
                        mime_type=info.mime_type,
                        width=info.width,
                        height=info.height,
                        # seller_id/listing_id/surface let the perceptual-hash provider
                        # attribute cross-seller duplicates and record the fingerprint.
                        context=(
                            {
                                "seller_id": product.seller.seller_id,
                                "listing_id": product.product_id,
                                "surface": "product",
                            }
                            if product
                            else {}
                        ),
                    )
                )
                outcome.provider_results.append(pr)
                outcome.violations.extend(pr.violations)

            if self._ocr_provider is not None:
                ocr = await self._ocr_provider.extract_text(
                    OCRInput(
                        reference=image.reference,
                        data=fetched.data,
                        mime_type=info.mime_type,
                    )
                )
                outcome.ocr_results.append(ocr)
                if ocr.text:
                    outcome.ocr_texts.append(ocr.text)

            if self._vision_provider is not None:
                vr = await self._vision_provider.analyze(
                    VisionLanguageInput(
                        reference=image.reference,
                        data=fetched.data,
                        title=product.listing.title if product else None,
                        description=product.listing.description if product else None,
                        category=product.category if product else None,
                    )
                )
                outcome.provider_results.append(vr)
                outcome.violations.extend(vr.violations)

            return outcome
        finally:
            if fetched is not None:
                fetched.cleanup()
