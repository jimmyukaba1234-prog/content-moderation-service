"""API v1 router.

Phase 2A wires in the moderation endpoints (backed by the standalone moderation core
and a mock content resolver — no Marketplace integration):

    POST /api/v1/moderate/product
    POST /api/v1/moderate/message

Still reserved for later phases:

    POST /api/v1/moderate/report
    GET  /api/v1/moderations/{moderation_id}
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.feedback import router as feedback_router
from app.api.v1.integration import router as integration_router
from app.api.v1.moderate import router as moderate_router

router = APIRouter(prefix="/v1")
router.include_router(moderate_router)
router.include_router(integration_router)
router.include_router(feedback_router)
