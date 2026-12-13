"""Wire contracts for the Marketplace ↔ moderation integration (Phase 1).

Inbound: `ProductModerationEvent` — a full product snapshot pushed by Marketplace (seller-
service). We prefer the snapshot over synchronous reads, so no resolver call is needed
on the hot path.

Outbound: `ModerationCallback` — the result posted back to Marketplace (admin-service). It
carries only the moderation engine's decision + provenance; it never asserts Marketplace
state.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import Decision, Severity, Source
from app.domain.models import Evidence, ModelResult, Violation


class ProductEntity(BaseModel):
    """Normalized product snapshot carried by the event."""

    type: str = "product"
    id: str = Field(min_length=1)
    contentVersion: int = Field(ge=1)
    userId: str | None = None
    sellerId: str | None = None
    shopId: str | None = None
    title: str | None = None
    description: str | None = None
    category: str | None = None
    price: float | None = None
    currency: str | None = None
    condition: str | None = None
    tags: list[str] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)
    location: dict = Field(default_factory=dict)


class ProductModerationEvent(BaseModel):
    """Inbound async moderation request (full snapshot)."""

    eventId: str = Field(min_length=1)
    eventType: str = "product.created"
    correlationId: str | None = None
    idempotencyKey: str | None = None
    entity: ProductEntity
    policyVersionHint: str | None = None

    def resolved_idempotency_key(self) -> str:
        return self.idempotencyKey or f"{self.entity.type}:{self.entity.id}:v{self.entity.contentVersion}"


class MessageModerationEvent(BaseModel):
    """Inbound SYNCHRONOUS message-moderation request (Phase 3).

    Message moderation is pre-delivery, so unlike the async product path this is
    decided inline. Carries only what policy needs; no raw content is persisted here.
    """

    text: str = Field(min_length=1)
    messageId: str | None = None
    senderId: str | None = None
    conversationId: str | None = None
    contentType: str = "text"
    region: str | None = None
    correlationId: str | None = None
    idempotencyKey: str | None = None
    policyVersionHint: str | None = None
    # "rules" = fast deterministic-only pre-delivery pass (no LLM); "full" = the complete
    # pass incl. the model (run asynchronously after delivery). Default "full" is
    # backward-compatible with the existing synchronous caller.
    mode: str = "full"

    def resolved_idempotency_key(self) -> str:
        if self.idempotencyKey:
            return self.idempotencyKey
        if self.messageId:
            return f"message:{self.messageId}"
        import hashlib

        digest = hashlib.sha256(
            f"{self.senderId or ''}:{self.conversationId or ''}:{self.text}".encode()
        ).hexdigest()[:24]
        return f"message:{digest}"


class MessageModerationResult(BaseModel):
    """Synchronous message-moderation response."""

    model_config = ConfigDict(protected_namespaces=())

    moderationId: str
    correlationId: str | None = None
    decision: Decision
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    deliver: bool
    reasonCodes: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    policyVersion: str | None = None
    createdAt: datetime | None = None
    # Shadow (observe-only) mode: when true, `decision` is the EFFECTIVE decision (ALLOW)
    # and `recommendedDecision` is what the engine would have enforced. The caller must
    # never block/retract on a shadow result — it records the recommendation only.
    shadow: bool = False
    recommendedDecision: Decision | None = None


class AcceptedResponse(BaseModel):
    """202 acknowledgement — the job was accepted, NOT completed."""

    moderationId: str
    status: str = "accepted"
    correlationId: str | None = None


class FeedbackEvent(BaseModel):
    """Inbound admin-feedback event (Marketplace → moderation), keyed by result id.

    Carries a reviewer decision or an appeal outcome for a prior moderation result, so
    the moderation service can accumulate ground-truth labels (for future few-shot /
    calibration). Multiple feedback events may reference the same `resultId` (e.g. a
    reviewer decision followed by an appeal outcome). No raw content is required.
    """

    resultId: str = Field(min_length=1)
    adminDecision: str = Field(min_length=1, description="The admin's final label/decision.")
    surface: str | None = None
    source: str = Field(default="reviewer", description='"reviewer" or "appeal".')
    originalDecision: str | None = None
    note: str = ""
    adminId: str | None = None
    correlationId: str | None = None


class FeedbackAck(BaseModel):
    status: str = "recorded"
    resultId: str
    feedbackId: str


class CallbackEntity(BaseModel):
    type: str
    id: str
    contentVersion: int


class ModerationCallback(BaseModel):
    """Result payload posted back to Marketplace. Mirrors §9 of the blueprint."""

    model_config = ConfigDict(protected_namespaces=())

    moderationId: str
    correlationId: str | None = None
    entity: CallbackEntity
    decision: Decision
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    violations: list[Violation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    policyVersion: str | None = None
    models: list[ModelResult] = Field(default_factory=list)
    automated: bool = True
    createdAt: datetime | None = None
    # Shadow (observe-only) mode: when true, `decision` is the EFFECTIVE decision (ALLOW)
    # and `recommendedDecision` is what the engine would have enforced. Marketplace stores the
    # recommendation (moderationShadow) and must NOT change moderationStatus on a shadow
    # callback. `violations`/`severity`/`confidence` remain the real, computed values.
    shadow: bool = False
    recommendedDecision: Decision | None = None
