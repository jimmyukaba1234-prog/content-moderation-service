"""Response schemas for the health and readiness endpoints."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str
    version: str
    environment: str


class ReadinessCheckStatus(BaseModel):
    name: str
    ok: bool
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: str  # "ready" | "not_ready"
    checks: list[ReadinessCheckStatus] = []
