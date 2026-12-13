"""Admin-feedback endpoint (Marketplace → moderation).

HMAC-protected. Marketplace posts a reviewer decision or an appeal outcome for a prior
moderation result; the service records it (keyed by result id) in the FeedbackStore —
Mongo when configured, in-memory otherwise. Multiple feedback events may reference
the same result id (reviewer decision, then appeal outcome). No raw content is stored.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from app.api.deps import get_stores
from app.integration.schemas import FeedbackAck, FeedbackEvent
from app.security.fastapi import require_integration_hmac
from app.store.stores import Stores

router = APIRouter(tags=["feedback"], dependencies=[Depends(require_integration_hmac)])


@router.post("/feedback", response_model=FeedbackAck)
async def record_feedback(
    event: FeedbackEvent,
    stores: Stores = Depends(get_stores),
) -> FeedbackAck:
    # A fresh id per event: a result can accrue several feedback events (reviewer +
    # appeal); result_id is the lookup key, not a uniqueness constraint.
    feedback_id = f"fb_{uuid.uuid4().hex[:24]}"
    await stores.feedback.record(
        feedback_id=feedback_id,
        result_id=event.resultId,
        admin_decision=event.adminDecision,
        surface=event.surface,
        source=event.source,
        original_decision=event.originalDecision,
        note=event.note,
        admin_id=event.adminId,
    )
    return FeedbackAck(status="recorded", resultId=event.resultId, feedbackId=feedback_id)
