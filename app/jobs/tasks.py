"""arq worker task for listing screening.

`screen_listing` is the testable core (no arq/Redis): run the pipeline + callback via
the IntegrationModerationService and persist the result.

`process_listing` is the arq entrypoint: it wraps the core with arq's retry semantics —
`Retry(defer=2**job_try)` on unexpected failure, and after `max_tries` a TERMINAL failed
result is recorded (decision REVIEW with a `failed` marker + the error) so an item is
never left pending forever. The service + result store come from the worker ctx
(set in `WorkerSettings.on_startup`).
"""

from __future__ import annotations

from arq import Retry

from app.core.logging import get_logger
from app.integration.schemas import ProductModerationEvent
from app.integration.service import IntegrationModerationService

log = get_logger("app.jobs.tasks")


async def screen_listing(
    service: IntegrationModerationService,
    result_store: object,
    event: ProductModerationEvent,
    moderation_id: str,
    correlation_id: str | None,
) -> None:
    """Testable core: moderate the listing, persist the result, send the callback."""

    await service.run(
        event, moderation_id, correlation_id=correlation_id, result_store=result_store
    )


async def record_failed_result(
    result_store: object,
    event: ProductModerationEvent,
    moderation_id: str,
    correlation_id: str | None,
    error: str,
) -> None:
    """Persist a terminal failed state — REVIEW (safe hold) marked as a screening failure."""

    await result_store.save_result(  # type: ignore[attr-defined]
        moderation_id=moderation_id,
        surface="product",
        entity_id=event.entity.id,
        content_version=event.entity.contentVersion,
        content_hash=event.resolved_idempotency_key(),
        correlation_id=correlation_id or event.correlationId,
        decision="REVIEW",
        severity="LOW",
        confidence=0.0,
        score=None,
        reason_codes=["OTHER_SAFETY_RISK"],
        evidence={"status": "failed", "error": error[:200]},
        sources=["SYSTEM"],
        policy_version=None,
        model_versions={},
    )


async def process_listing(
    ctx: dict,
    moderation_id: str,
    event_dict: dict,
    correlation_id: str | None,
) -> str:
    """arq task entrypoint."""

    service: IntegrationModerationService = ctx["service"]
    result_store = ctx["result_store"]
    event = ProductModerationEvent.model_validate(event_dict)
    try:
        await screen_listing(service, result_store, event, moderation_id, correlation_id)
        return moderation_id
    except Exception as exc:
        job_try = ctx.get("job_try", 1)
        max_tries = ctx.get("max_tries") or 3
        if job_try < max_tries:
            backoff = 2**job_try
            log.warning(
                "listing_screen_retry",
                extra={
                    "event": "listing_screen_retry",
                    "moderation_id": moderation_id,
                    "job_try": job_try,
                    "max_tries": max_tries,
                    "defer_s": backoff,
                },
            )
            raise Retry(defer=backoff) from exc
        log.error(
            "listing_screen_failed_terminal",
            extra={
                "event": "listing_screen_failed_terminal",
                "moderation_id": moderation_id,
                "max_tries": max_tries,
                "error_type": type(exc).__name__,
            },
        )
        await record_failed_result(
            result_store, event, moderation_id, correlation_id, str(exc)
        )
        return moderation_id
