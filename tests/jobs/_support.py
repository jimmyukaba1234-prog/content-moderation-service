"""Shared helpers for the jobs/queue tests (not collected — no test_ prefix)."""

from __future__ import annotations

import os
import socket

from app.integration.callback import CallbackResult
from app.integration.schemas import ProductModerationEvent

REDIS_URL = os.environ.get("TEST_REDIS_URL", "redis://localhost:56379")


def redis_reachable() -> bool:
    try:
        with socket.create_connection(("localhost", 56379), timeout=0.5):
            return True
    except OSError:
        return False


def make_event(pid: str = "p1", version: int = 1) -> ProductModerationEvent:
    return ProductModerationEvent.model_validate(
        {
            "eventId": "e1",
            "eventType": "product.created",
            "correlationId": "c1",
            "entity": {
                "id": pid,
                "contentVersion": version,
                "userId": "u1",
                "title": "t",
                "description": "d",
                "images": [],
            },
        }
    )


class StubService:
    """Stands in for IntegrationModerationService — persists a result, no pipeline/network."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def moderation_id_for(self, event) -> str:
        return "mod_" + event.entity.id

    async def run(self, event, moderation_id, *, correlation_id=None, result_store=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("stub failure")
        if result_store is not None:
            await result_store.save_result(
                moderation_id=moderation_id,
                surface="product",
                entity_id=event.entity.id,
                content_version=event.entity.contentVersion,
                content_hash=event.resolved_idempotency_key(),
                correlation_id=correlation_id,
                decision="ALLOW",
                severity="LOW",
                confidence=1.0,
                score=None,
                reason_codes=[],
                evidence={},
                sources=[],
                policy_version="test-1",
                model_versions={},
            )
        return CallbackResult(delivered=True, attempts=1, status_code=200)
