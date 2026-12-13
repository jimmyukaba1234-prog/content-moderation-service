"""Health and readiness endpoints.

`/health` is a pure liveness probe: it never touches external services.
`/ready` runs any registered readiness checks; in Phase 1 there are none, so it
reports ready. When all checks pass it returns 200; otherwise 503.
"""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from app.core.config import get_settings
from app.health.checks import run_readiness_checks
from app.health.schemas import HealthResponse, ReadinessCheckStatus, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def ready(response: Response) -> ReadinessResponse:
    results = await run_readiness_checks()
    all_ok = all(r.ok for r in results)
    response.status_code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if all_ok else "not_ready",
        checks=[
            ReadinessCheckStatus(name=r.name, ok=r.ok, detail=r.detail) for r in results
        ],
    )
