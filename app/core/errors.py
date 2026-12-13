"""Consistent error handling for the API.

Goals:
- Structured, predictable error responses.
- Never leak stack traces or internal details to API consumers.
- Never place secrets in error output.

Kept deliberately small: one base exception plus a handful of handlers. Extend by
subclassing `ModerationServiceError` as new failure modes appear in later phases.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger, request_id_ctx

logger = get_logger("app.errors")


class ModerationServiceError(Exception):
    """Base class for expected, handled service errors.

    Carries a machine-readable `code`, an HTTP `status_code`, and a safe
    human-readable `message`. `details` is optional structured context that is safe
    to return to the caller (never secrets).
    """

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"
    message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Any | None = None,
    ) -> None:
        self.message = message or self.message
        self.code = code or self.code
        self.status_code = status_code or self.status_code
        self.details = details
        super().__init__(self.message)


class ContentNotFoundError(ModerationServiceError):
    """The requested content could not be found by the resolver."""

    status_code = status.HTTP_404_NOT_FOUND
    code = "content_not_found"
    message = "The requested content was not found."


class ResolverError(ModerationServiceError):
    """The content resolver failed (upstream/dependency error).

    Deliberately opaque to callers — never surface upstream internals or secrets.
    """

    status_code = status.HTTP_502_BAD_GATEWAY
    code = "resolver_error"
    message = "Failed to resolve content for moderation."


class ProviderError(ModerationServiceError):
    """An AI/model provider failed during moderation."""

    status_code = status.HTTP_502_BAD_GATEWAY
    code = "provider_error"
    message = "A moderation provider failed."


class PipelineError(ModerationServiceError):
    """An unexpected failure within the moderation pipeline."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = "pipeline_error"
    message = "The moderation pipeline failed to complete."


class ImageFetchError(ModerationServiceError):
    """Failed to download an image (HTTP error, timeout, oversized, wrong type).

    Handled resiliently inside the image processor (recorded as evidence) — a single
    unfetchable image should not fail the whole moderation.
    """

    status_code = status.HTTP_502_BAD_GATEWAY
    code = "image_fetch_error"
    message = "Failed to fetch image."


class ImageValidationError(ModerationServiceError):
    """A downloaded image failed validation (format/dimensions/corrupt)."""

    status_code = status.HTTP_400_BAD_REQUEST
    code = "image_validation_error"
    message = "Image failed validation."


class HmacAuthError(ModerationServiceError):
    """Inbound internal request failed HMAC authentication.

    Deliberately generic — never reveals whether the timestamp, signature, or headers
    were at fault, and never echoes any secret or signature material.
    """

    status_code = status.HTTP_401_UNAUTHORIZED
    code = "hmac_auth_failed"
    message = "Invalid or missing request signature."


def _error_body(code: str, message: str, details: Any | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    request_id = request_id_ctx.get()
    if request_id:
        body["request_id"] = request_id
    return body


def register_error_handlers(app: FastAPI) -> None:
    """Attach exception handlers producing the structured error envelope."""

    @app.exception_handler(ModerationServiceError)
    async def _handle_service_error(_: Request, exc: ModerationServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Pydantic's error list is safe to surface: it describes the request shape,
        # not internal state. jsonable via exc.errors().
        return JSONResponse(
            status_code=422,  # Unprocessable Content
            content=_error_body(
                "validation_error",
                "Request validation failed.",
                details=exc.errors(),
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body("http_error", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Log the real error server-side; return an opaque message to the client.
        logger.exception("unhandled_exception", extra={"event": "unhandled_exception"})
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_body("internal_error", "An unexpected error occurred."),
        )
