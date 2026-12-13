"""Outbound API response models."""

from __future__ import annotations

from pydantic import BaseModel

from app.domain.models import ModerationResult


class MessageModerationResponse(BaseModel):
    """Message moderation outcome.

    `deliver` is a convenience derived from the decision for the (future) realtime
    caller: ALLOW/WARN deliver; anything more restrictive does not. The realtime
    service remains the actor — this service only advises.
    """

    result: ModerationResult
    deliver: bool
