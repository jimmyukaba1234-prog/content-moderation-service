"""Moderation pipeline orchestration.

Stages:

    rules
      -> text provider (title/description or message body)
      -> image processing per image (fetch/validate/image-provider/OCR/vision)
      -> OCR text fed back into text moderation
      -> multimodal consistency check
      -> evidence aggregation
      -> policy engine
      -> ModerationResult

All AI dependencies are injectable and optional. With none configured the pipeline
runs on deterministic rules alone and makes no external calls. The pipeline makes no
enforcement decisions.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

from app.consistency.base import ConsistencyChecker, ConsistencyInput
from app.core.errors import ModerationServiceError, PipelineError, ProviderError
from app.core.logging import get_logger
from app.domain.content import RuleContext
from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import (
    Evidence,
    ModelResult,
    ModerationResult,
    OCRResult,
    ProviderResult,
    Violation,
)
from app.domain.providers import TextModerationInput, TextModerationProvider
from app.imaging.processor import ImageOutcome, ImageProcessor
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.policy import PolicyEngine
from app.rules.base import RuleEngine

logger = get_logger("app.pipeline")


class ModerationPipeline:
    def __init__(
        self,
        rule_engine: RuleEngine,
        aggregator: EvidenceAggregator,
        policy_engine: PolicyEngine,
        *,
        text_provider: TextModerationProvider | None = None,
        image_processor: ImageProcessor | None = None,
        consistency_checker: ConsistencyChecker | None = None,
        image_max_count: int = 10,
        image_max_concurrency: int = 4,
    ) -> None:
        self.rule_engine = rule_engine
        self.aggregator = aggregator
        self.policy_engine = policy_engine
        self.text_provider = text_provider
        self.image_processor = image_processor
        self.consistency_checker = consistency_checker
        self.image_max_count = image_max_count
        self.image_max_concurrency = max(1, image_max_concurrency)

    async def run(
        self,
        context: RuleContext,
        *,
        policy_version: str | None = None,
        deterministic_only: bool = False,
    ) -> ModerationResult:
        """Run the pipeline.

        `deterministic_only=True` runs ONLY the deterministic rule engine (no text LLM,
        image, OCR, or consistency stages). It is the fast, synchronous pre-delivery path
        for messages: it stays well within the ~1.5s budget and can only block delivery on
        a RULE-backed finding. The full (model) pass runs asynchronously afterwards.
        """

        violations: list[Violation] = self._run_rules(context)
        extra_evidence: list[Evidence] = []
        provider_results: list[ProviderResult] = []
        ocr_results: list[OCRResult] = []

        try:
            if not deterministic_only:
                violations += await self._run_text(context, provider_results)
                image_reasons, ocr_texts = await self._run_images(
                    context, violations, provider_results, ocr_results, extra_evidence
                )
                violations += await self._run_ocr_text(context, ocr_texts, provider_results)
                violations += self._run_ocr_rules(context, ocr_texts)
                violations += await self._run_consistency(
                    context, ocr_texts, image_reasons, extra_evidence
                )
        except ModerationServiceError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise PipelineError() from exc

        aggregated = self.aggregator.aggregate(violations)
        result = self.policy_engine.decide(
            aggregated.violations,
            aggregated.evidence + extra_evidence,
            policy_version=policy_version,
            surface=context.content_type.value,
        )

        result.model_results = self._model_results(provider_results, ocr_results)
        result.moderation_id = uuid4().hex
        result.created_at = datetime.now(UTC)
        logger.info(
            "moderation_completed",
            extra={
                "event": "moderation_completed",
                "moderation_id": result.moderation_id,
                "content_type": context.content_type.value,
                "decision": result.decision.value,
                "severity": result.severity.value,
                "violation_count": len(result.violations),
                "providers": [m.provider for m in result.model_results],
            },
        )
        return result

    # --- stages ---

    def _run_rules(self, context: RuleContext) -> list[Violation]:
        try:
            rule_results = self.rule_engine.run(context)
        except ModerationServiceError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise PipelineError() from exc
        return [v for rr in rule_results for v in rr.violations]

    async def _run_text(
        self, context: RuleContext, provider_results: list[ProviderResult]
    ) -> list[Violation]:
        text = context.combined_text
        if self.text_provider is None or not text:
            return []
        result = await self._guard_provider(
            self.text_provider.moderate(
                TextModerationInput(text=text, content_type=context.content_type)
            )
        )
        provider_results.append(result)
        return list(result.violations)

    async def _run_images(
        self,
        context: RuleContext,
        violations: list[Violation],
        provider_results: list[ProviderResult],
        ocr_results: list[OCRResult],
        extra_evidence: list[Evidence],
    ) -> tuple[list[str], list[str]]:
        image_reasons: list[str] = []
        ocr_texts: list[str] = []
        if self.image_processor is None or context.product is None:
            return image_reasons, ocr_texts

        images = context.product.images
        if len(images) > self.image_max_count:
            logger.warning(
                "image_count_exceeded",
                extra={
                    "event": "image_count_exceeded",
                    "submitted": len(images),
                    "processed": self.image_max_count,
                },
            )
            images = images[: self.image_max_count]

        semaphore = asyncio.Semaphore(self.image_max_concurrency)

        async def _process_one(image) -> ImageOutcome:
            # Bounded concurrency + fault isolation. Two distinct failure shapes:
            #  - fetch/validation failure: ImageProcessor.process() already handles
            #    this non-fatally (returns an outcome with `.failed = True` and SYSTEM
            #    evidence, no exception) — we still add a review-biasing violation
            #    here so a broken/unreachable image never results in silent approval.
            #  - a PROVIDER failure (crash/timeout): fatal to that one image's
            #    processing and raises — but must never abort the other images in
            #    this product, nor the whole moderation run. Isolate it here.
            async with semaphore:
                try:
                    outcome = await self._guard(
                        self.image_processor.process(image, context.product)
                    )
                except ModerationServiceError as exc:
                    logger.info(
                        "image_processing_failed",
                        extra={
                            "event": "image_processing_failed",
                            "reason": getattr(exc, "code", "unknown"),
                        },
                    )
                    return ImageOutcome(
                        violations=[self._unverified_violation(image, exc)]
                    )
                if outcome.failed:
                    outcome.violations = [
                        *outcome.violations,
                        self._unverified_violation(image, None),
                    ]
                return outcome

        outcomes = await asyncio.gather(*(_process_one(image) for image in images))
        for outcome in outcomes:
            violations.extend(outcome.violations)
            provider_results.extend(outcome.provider_results)
            ocr_results.extend(outcome.ocr_results)
            ocr_texts.extend(outcome.ocr_texts)
            extra_evidence.extend(outcome.evidence)
            image_reasons.extend(v.reason_code.value for v in outcome.violations)
        return image_reasons, ocr_texts

    async def _run_ocr_text(
        self,
        context: RuleContext,
        ocr_texts: list[str],
        provider_results: list[ProviderResult],
    ) -> list[Violation]:
        if self.text_provider is None or not ocr_texts:
            return []
        combined = "\n".join(ocr_texts)
        result = await self._guard_provider(
            self.text_provider.moderate(
                TextModerationInput(
                    text=combined,
                    content_type=context.content_type,
                    context={"origin": "ocr"},
                )
            )
        )
        provider_results.append(result)
        return list(result.violations)

    def _run_ocr_rules(self, context: RuleContext, ocr_texts: list[str]) -> list[Violation]:
        """Run the deterministic rule engine over OCR-extracted image text.

        Phone numbers, off-platform payment/NUBAN phrases, and prohibited terms embedded
        IN an image (to dodge text-only moderation) are caught here as Source.RULE
        findings — rule-backed, so they hide via the policy gate.
        """
        if not ocr_texts:
            return []
        combined = "\n".join(ocr_texts)
        if not combined.strip():
            return []
        ocr_context = RuleContext(
            content_type=context.content_type,
            text_fields={"ocr": combined},
            product=context.product,
            message=context.message,
        )
        try:
            rule_results = self.rule_engine.run(ocr_context)
        except ModerationServiceError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise PipelineError() from exc
        return [v for rr in rule_results for v in rr.violations]

    async def _run_consistency(
        self,
        context: RuleContext,
        ocr_texts: list[str],
        image_reasons: list[str],
        extra_evidence: list[Evidence],
    ) -> list[Violation]:
        if self.consistency_checker is None or context.product is None:
            return []
        result = await self._guard(
            self.consistency_checker.check(
                ConsistencyInput(
                    product=context.product,
                    ocr_text="\n".join(ocr_texts),
                    image_reasons=image_reasons,
                )
            )
        )
        extra_evidence.extend(result.evidence)
        return list(result.violations)

    # --- helpers ---

    @staticmethod
    def _unverified_violation(image, exc: Exception | None) -> Violation:
        reason = getattr(exc, "code", None) or "fetch_or_validate_failed"
        return Violation(
            reason_code=ReasonCode.OTHER_SAFETY_RISK,
            severity=Severity.LOW,
            confidence=0.3,
            source=Source.SYSTEM,
            description=(
                "One or more product images could not be fully verified; "
                "recommend manual review."
            ),
            evidence=[
                Evidence(
                    type=EvidenceType.SYSTEM,
                    source=Source.SYSTEM,
                    description="Image processing failure.",
                    reference=image.reference,
                    metadata={"reason": reason},
                )
            ],
        )

    @staticmethod
    def _model_results(
        provider_results: list[ProviderResult], ocr_results: list[OCRResult]
    ) -> list[ModelResult]:
        models: list[ModelResult] = []
        for pr in provider_results:
            meta = pr.metadata
            models.append(
                ModelResult(
                    provider=pr.provider,
                    model=pr.model,
                    model_version=meta.model_version if meta else None,
                    latency_ms=meta.latency_ms if meta else None,
                    created_at=meta.created_at if meta else None,
                )
            )
        for ocr in ocr_results:
            meta = ocr.metadata
            models.append(
                ModelResult(
                    provider=ocr.provider,
                    latency_ms=meta.latency_ms if meta else None,
                    created_at=meta.created_at if meta else None,
                )
            )
        return models

    @staticmethod
    async def _guard(awaitable):
        """Convert unexpected provider exceptions into a structured ProviderError."""

        try:
            return await awaitable
        except ModerationServiceError:
            raise
        except Exception as exc:
            raise ProviderError() from exc

    @classmethod
    async def _guard_provider(cls, awaitable) -> ProviderResult:
        return await cls._guard(awaitable)
