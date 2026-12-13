"""FastAPI application entry point.

Wires configuration, structured logging, the request-id middleware, error handlers,
and routers into a single app. Run locally with:

    uvicorn app.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging, get_logger
from app.core.middleware import RequestIDMiddleware
from app.health.router import router as health_router

DESCRIPTION = (
    "Standalone Trust & Safety / Content Moderation microservice. "
    "Phase 1 — foundation only: health/readiness, domain contracts, and provider "
    "interfaces. No AI, enforcement, or Marketplace integration is implemented yet."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger = get_logger("app.main")
    settings: Settings = app.state.settings
    logger.info(
        "service_startup",
        extra={"event": "service_startup", "environment": settings.environment},
    )
    if not (settings.mongo_url or "").strip():
        logger.warning(
            "MONGO_URL not set — using in-memory stores; moderation results, "
            "fingerprints, and known-bad data will NOT survive restart",
            extra={"event": "inmemory_stores"},
        )
    else:
        # Ensure the mod_* collection indexes exist (idempotent).
        from app.store.mongo import ensure_indexes, make_client

        try:
            await ensure_indexes(make_client(settings.mongo_url)[settings.mongo_db])
        except Exception:  # noqa: BLE001 - index creation must not block startup
            logger.warning("mongo_ensure_indexes_failed", extra={"event": "mongo_index_warn"})
    yield
    logger.info("service_shutdown", extra={"event": "service_shutdown"})


def create_app() -> FastAPI:
    """Application factory. Keeps construction explicit and testable."""

    settings = get_settings()
    configure_logging(
        service=settings.app_name,
        environment=settings.environment,
        level=settings.log_level,
    )

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        debug=settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = settings

    app.add_middleware(RequestIDMiddleware)
    register_error_handlers(app)

    # Liveness/readiness at the root; versioned API under /api.
    app.include_router(health_router)
    app.include_router(api_router)

    return app


app = create_app()
