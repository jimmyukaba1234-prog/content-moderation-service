"""Integration moderation service (async product path).

Maps a Marketplace product snapshot to the internal moderation domain, runs the existing
pipeline, builds the callback payload, and posts it back. The `moderationId` is derived
deterministically from the idempotency key so a duplicate inbound request yields the
same id (and the job runner drops the duplicate work).

This service performs NO enforcement and mutates NO Marketplace state — it only analyzes and
reports, exactly like the synchronous endpoints.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from app.core.logging import get_logger
from app.domain.content import (
    ModerationImage,
    ModerationListing,
    ModerationProduct,
    ModerationRegion,
    ModerationSeller,
    RuleContext,
)
from app.domain.enums import ContentType
from app.domain.models import ModerationResult
from app.integration.callback import CallbackResult, MarketplaceCallbackClient
from app.integration.schemas import (
    CallbackEntity,
    ModerationCallback,
    ProductEntity,
    ProductModerationEvent,
)
from app.integration.shadow import resolve_effective_decision
from app.pipeline.pipeline import ModerationPipeline

logger = get_logger("app.integration.service")


def _moderation_id(idempotency_key: str) -> str:
    digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:24]
    return f"mod_{digest}"


def _to_product(entity: ProductEntity) -> ModerationProduct:
    region = None
    loc = entity.location or {}
    if loc.get("city") or loc.get("state") or loc.get("region_id"):
        region = ModerationRegion(
            region_id=str(loc.get("region_id") or loc.get("state") or "unknown"),
            name=loc.get("city"),
            country_code=loc.get("country_code"),
        )
    return ModerationProduct(
        product_id=entity.id,
        # Owner identity: prefer userId (the audit found product.sellerId is populated
        # with the user id in Marketplace; userId is the reliable owner reference).
        seller=ModerationSeller(seller_id=entity.userId or entity.sellerId or "unknown"),
        listing=ModerationListing(
            title=entity.title,
            description=entity.description,
            price=entity.price,
            currency=entity.currency,
            condition=entity.condition,
        ),
        region=region,
        images=[ModerationImage(reference=u) for u in entity.images],
        category=entity.category,
        metadata={
            "sellerId": entity.sellerId,
            "shopId": entity.shopId,
            "contentVersion": entity.contentVersion,
            "tags": entity.tags,
        },
    )


class IntegrationModerationService:
    def __init__(
        self,
        pipeline: ModerationPipeline,
        callback_client: MarketplaceCallbackClient,
        shadow_surfaces: tuple[str, ...] | list[str] = (),
    ) -> None:
        self._pipeline = pipeline
        self._callback_client = callback_client
        # Surfaces running in observe-only mode. Default empty = enforce (so a service
        # constructed without wiring behaves as before). Production passes the config.
        self._shadow_surfaces = tuple(shadow_surfaces)

    def moderation_id_for(self, event: ProductModerationEvent) -> str:
        return _moderation_id(event.resolved_idempotency_key())

    def build_callback(
        self, event: ProductModerationEvent, moderation_id: str, result: ModerationResult
    ) -> ModerationCallback:
        sources = sorted({s for v in result.violations for s in v.sources()}, key=lambda s: s.value)
        # Shadow mode is a boundary concern: the real verdict is still persisted (see
        # `_persist`), but a shadowed product surface reports an effective ALLOW with the
        # engine's recommendation carried alongside, so Marketplace never changes visibility.
        effective, shadow, recommended = resolve_effective_decision(
            "product", result.decision, self._shadow_surfaces
        )
        return ModerationCallback(
            moderationId=moderation_id,
            correlationId=event.correlationId,
            entity=CallbackEntity(
                type=event.entity.type,
                id=event.entity.id,
                contentVersion=event.entity.contentVersion,
            ),
            decision=effective,
            severity=result.severity,
            confidence=result.confidence,
            violations=result.violations,
            evidence=result.evidence,
            sources=sources,
            policyVersion=result.policy_version,
            models=result.model_results,
            automated=True,
            createdAt=result.created_at or datetime.now(UTC),
            shadow=shadow,
            recommendedDecision=recommended,
        )

    async def run(
        self,
        event: ProductModerationEvent,
        moderation_id: str,
        *,
        correlation_id: str | None = None,
        result_store: object | None = None,
    ) -> CallbackResult:
        """Execute the moderation job and post the callback. Returns delivery status.

        If `result_store` is provided (the durable path), the decision is persisted
        BEFORE the callback is sent, so the result survives even if callback delivery
        fails. No media/bytes are persisted — only decision + reason codes + evidence
        metadata.
        """

        product = _to_product(event.entity)
        context = RuleContext(
            content_type=ContentType.PRODUCT,
            text_fields={
                "title": product.listing.title or "",
                "description": product.listing.description or "",
            },
            product=product,
        )
        result = await self._pipeline.run(
            context, policy_version=event.policyVersionHint
        )
        logger.info(
            "integration_moderated",
            extra={
                "event": "integration_moderated",
                "moderation_id": moderation_id,
                "correlation_id": correlation_id or event.correlationId,
                "entity_type": event.entity.type,
                "entity_id": event.entity.id,
                "content_version": event.entity.contentVersion,
                "decision": result.decision.value,
                "severity": result.severity.value,
            },
        )
        if result_store is not None:
            await self._persist(event, moderation_id, correlation_id, result, result_store)
        callback = self.build_callback(event, moderation_id, result)
        return await self._callback_client.send(
            callback, correlation_id=correlation_id or event.correlationId
        )

    @staticmethod
    async def _persist(
        event: ProductModerationEvent,
        moderation_id: str,
        correlation_id: str | None,
        result: ModerationResult,
        result_store: object,
    ) -> None:
        sources = sorted({s.value for v in result.violations for s in v.sources()})
        await result_store.save_result(  # type: ignore[attr-defined]
            moderation_id=moderation_id,
            surface="product",
            entity_id=event.entity.id,
            content_version=event.entity.contentVersion,
            content_hash=event.resolved_idempotency_key(),
            correlation_id=correlation_id or event.correlationId,
            decision=result.decision.value,
            severity=result.severity.value,
            confidence=result.confidence,
            score=None,
            reason_codes=[v.reason_code.value for v in result.violations],
            evidence={"evidence": [e.model_dump(mode="json") for e in result.evidence]},
            sources=sources,
            policy_version=result.policy_version,
            model_versions={
                m.provider: (m.model_version or m.model)
                for m in result.model_results
                if m.provider
            },
        )
