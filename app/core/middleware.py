"""Lightweight request/correlation id middleware.

Assigns a correlation id to every request so that logs emitted anywhere during the
request lifecycle (and, in later phases, provider calls within the moderation
pipeline) can be tied together. Honours an inbound `X-Request-ID` header when present
and echoes the id back on the response.

This is deliberately not distributed tracing — just a single correlation id.
"""

from __future__ import annotations

import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import request_id_ctx

REQUEST_ID_HEADER = "X-Request-ID"


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        incoming = request.headers.get(REQUEST_ID_HEADER)
        request_id = incoming or uuid.uuid4().hex
        request.state.request_id = request_id
        token = request_id_ctx.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
