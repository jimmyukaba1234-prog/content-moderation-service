"""Message moderation service.

Builds a message `RuleContext` from the request and runs the pipeline. Derives a
`deliver` hint from the decision for the (future) realtime caller — ALLOW/WARN
deliver; anything more restrictive does not. This service advises only; the realtime
service remains the actor.
"""

from __future__ import annotations

from app.domain.content import ModerationMessage, RuleContext
from app.domain.enums import ContentType
from app.domain.requests import ModerateMessageRequest
from app.domain.responses import MessageModerationResponse
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import is_deliverable


class MessageModerationService:
    def __init__(self, pipeline: ModerationPipeline) -> None:
        self._pipeline = pipeline

    async def moderate(
        self, request: ModerateMessageRequest, *, deterministic_only: bool = False
    ) -> MessageModerationResponse:
        message = ModerationMessage(
            body=request.text,
            message_id=request.message_id,
            sender_id=request.sender_id,
            conversation_id=request.conversation_id,
            metadata=request.metadata,
        )
        context = RuleContext(
            content_type=ContentType.MESSAGE,
            text_fields={"body": request.text},
            message=message,
        )
        # deterministic_only = the fast rules-only pre-delivery pass (no LLM); the caller
        # runs the full model pass asynchronously after delivery.
        result = await self._pipeline.run(
            context, policy_version=request.policy_version, deterministic_only=deterministic_only
        )
        return MessageModerationResponse(
            result=result,
            deliver=is_deliverable(result.decision),
        )
