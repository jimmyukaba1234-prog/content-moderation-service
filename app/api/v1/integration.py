"""Internal integration endpoints (Marketplace → moderation).

HMAC-protected, async. `POST /product` accepts a full product snapshot, acknowledges
with `202 { moderationId, status: "accepted" }`, and runs the pipeline in the
background; the result is delivered to Marketplace via the signed callback (see
`app.integration.callback`). The 202 asserts acceptance only — never completion.

These routes are internal-only and must not be exposed through the public gateway.
"""

from __future__ import annotations

import hashlib

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_integration_service, get_listing_queue, get_message_service
from app.core.config import Settings, get_settings
from app.domain.requests import ModerateMessageRequest
from app.integration.schemas import (
    AcceptedResponse,
    MessageModerationEvent,
    MessageModerationResult,
    ProductModerationEvent,
)
from app.integration.service import IntegrationModerationService
from app.integration.shadow import resolve_effective_decision
from app.jobs.queue import ListingScreeningQueue
from app.security.fastapi import require_integration_hmac
from app.services.message import MessageModerationService

router = APIRouter(
    prefix="/integration",
    tags=["integration"],
    dependencies=[Depends(require_integration_hmac)],
)


@router.post("/product", status_code=202, response_model=AcceptedResponse)
async def moderate_product_async(
    request: Request,
    event: ProductModerationEvent,
    service: IntegrationModerationService = Depends(get_integration_service),
    queue: ListingScreeningQueue = Depends(get_listing_queue),
) -> AcceptedResponse:
    moderation_id = service.moderation_id_for(event)
    correlation_id = event.correlationId or request.headers.get("x-correlation-id")

    # Durable arq/Redis queue when configured, else the in-process runner. The queue
    # dedupes by content hash (the deterministic moderation_id). 202 asserts acceptance.
    await queue.enqueue(event, moderation_id, correlation_id)
    return AcceptedResponse(moderationId=moderation_id, correlationId=correlation_id)


def _message_moderation_id(idempotency_key: str) -> str:
    return "mod_" + hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:24]


@router.post("/message", response_model=MessageModerationResult)
async def moderate_message_sync(
    request: Request,
    event: MessageModerationEvent,
    service: MessageModerationService = Depends(get_message_service),
    settings: Settings = Depends(get_settings),
) -> MessageModerationResult:
    """Synchronous pre-delivery message moderation. Returns the decision inline; the
    caller (realtime/seller) acts on `deliver`. Deterministic `moderationId` from the
    idempotency key so retries do not create distinct decisions."""
    correlation_id = event.correlationId or request.headers.get("x-correlation-id")
    moderation_id = _message_moderation_id(event.resolved_idempotency_key())

    req = ModerateMessageRequest(
        text=event.text,
        message_id=event.messageId,
        sender_id=event.senderId,
        conversation_id=event.conversationId,
        policy_version=event.policyVersionHint,
        metadata={"region": event.region} if event.region else {},
    )
    # mode="rules" = fast deterministic-only pre-delivery pass (no LLM); "full" runs the
    # model too (used asynchronously after delivery). Default "full".
    deterministic_only = (event.mode or "full").strip().lower() == "rules"
    resp = await service.moderate(req, deterministic_only=deterministic_only)
    result = resp.result
    sources = sorted({s for v in result.violations for s in v.sources()}, key=lambda s: s.value)
    # Shadow mode: a shadowed message surface always delivers (effective ALLOW) and carries
    # the recommendation; the caller records it but never blocks/retracts.
    effective, shadow, recommended = resolve_effective_decision(
        "message", result.decision, settings.shadow_surfaces
    )
    return MessageModerationResult(
        moderationId=moderation_id,
        correlationId=correlation_id,
        decision=effective,
        severity=result.severity,
        confidence=result.confidence,
        deliver=True if shadow else resp.deliver,
        reasonCodes=[v.reason_code.value for v in result.violations],
        sources=sources,
        policyVersion=result.policy_version,
        createdAt=result.created_at,
        shadow=shadow,
        recommendedDecision=recommended,
    )
