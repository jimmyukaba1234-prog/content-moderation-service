"""FastAPI dependency enforcing raw-body HMAC on internal integration routes.

Fails closed: if no secret is configured, or the timestamp/signature is missing,
expired, or wrong, the request is rejected with a generic 401 (never revealing which
check failed, never logging secret/signature material). There is NO development bypass.
"""

from __future__ import annotations

from fastapi import Request

from app.core.config import get_settings
from app.core.errors import HmacAuthError
from app.security.hmac import parse_timestamp, verify


async def require_integration_hmac(request: Request) -> None:
    settings = get_settings()
    secret = settings.moderation_hmac_secret
    if not secret:
        # Fail closed when unconfigured — never accept unsigned internal traffic.
        raise HmacAuthError()

    raw = await request.body()  # cached; the handler re-reads the same bytes
    timestamp_ms = parse_timestamp(request.headers.get("x-timestamp"))
    signature = request.headers.get("x-signature")
    if timestamp_ms is None or not verify(
        raw,
        timestamp_ms=timestamp_ms,
        signature=signature,
        secret=secret,
        tolerance_seconds=settings.moderation_hmac_tolerance_seconds,
    ):
        raise HmacAuthError()
