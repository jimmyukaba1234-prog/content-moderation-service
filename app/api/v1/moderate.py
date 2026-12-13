"""Moderation endpoints (internal, for exercising the domain).

Thin handlers: they delegate straight to the service layer. No business logic lives
here. These endpoints are NOT connected to Marketplace and perform no enforcement.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_message_service, get_product_service
from app.domain.models import ModerationResult
from app.domain.requests import ModerateMessageRequest, ModerateProductRequest
from app.domain.responses import MessageModerationResponse
from app.services.message import MessageModerationService
from app.services.product import ProductModerationService

router = APIRouter(prefix="/moderate", tags=["moderation"])


@router.post("/product", response_model=ModerationResult)
async def moderate_product(
    request: ModerateProductRequest,
    service: ProductModerationService = Depends(get_product_service),
) -> ModerationResult:
    return await service.moderate(request)


@router.post("/message", response_model=MessageModerationResponse)
async def moderate_message(
    request: ModerateMessageRequest,
    service: MessageModerationService = Depends(get_message_service),
) -> MessageModerationResponse:
    return await service.moderate(request)
