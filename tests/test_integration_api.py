"""API tests for the HMAC-protected async integration endpoint."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_integration_service, get_listing_queue
from app.integration.callback import CallbackResult
from app.integration.service import IntegrationModerationService
from app.jobs.queue import CapturingListingQueue
from app.main import create_app
from app.security.hmac import sign
from tests.test_integration_service import _pipeline

SECRET = "integration-test-secret-1234567890"


class _FakeCallback:
    async def send(self, payload, *, correlation_id=None):
        return CallbackResult(delivered=True, attempts=1, status_code=200)


@pytest.fixture()
def app_and_runner(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("MODERATION_HMAC_SECRET", SECRET)
    get_settings.cache_clear()

    queue = CapturingListingQueue()
    service = IntegrationModerationService(_pipeline(), _FakeCallback())

    app = create_app()
    app.dependency_overrides[get_listing_queue] = lambda: queue
    app.dependency_overrides[get_integration_service] = lambda: service
    try:
        yield app, queue
    finally:
        get_settings.cache_clear()


def _event_body(pid="p1", version=1) -> bytes:
    return json.dumps(
        {
            "eventId": "evt_1",
            "eventType": "product.created",
            "correlationId": "corr_api_1",
            "entity": {
                "id": pid, "contentVersion": version, "userId": "u1",
                "title": "Nice item", "description": "A fine listing", "price": 10.0,
                "currency": "NGN", "images": [],
            },
        }
    ).encode("utf-8")


def _signed(raw: bytes, secret: str = SECRET, ts: int | None = None) -> dict:
    ts = ts if ts is not None else int(time.time() * 1000)
    return {
        "content-type": "application/json",
        "x-timestamp": str(ts),
        "x-signature": sign(raw, timestamp_ms=ts, secret=secret),
        "x-correlation-id": "corr_api_1",
    }


def test_valid_signature_returns_202_and_schedules_job(app_and_runner):
    app, queue = app_and_runner
    raw = _event_body()
    with TestClient(app) as c:
        resp = c.post("/api/v1/integration/product", content=raw, headers=_signed(raw))
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "accepted"
    assert body["moderationId"].startswith("mod_")
    assert body["correlationId"] == "corr_api_1"
    assert len(queue.enqueued) == 1


def test_duplicate_request_same_moderation_id_and_deduped(app_and_runner):
    app, queue = app_and_runner
    raw = _event_body(pid="p1", version=1)
    with TestClient(app) as c:
        r1 = c.post("/api/v1/integration/product", content=raw, headers=_signed(raw))
        r2 = c.post("/api/v1/integration/product", content=raw, headers=_signed(raw))
    assert r1.json()["moderationId"] == r2.json()["moderationId"]
    assert len(queue.enqueued) == 1  # second enqueue deduped by content hash


def test_missing_signature_rejected(app_and_runner):
    app, _ = app_and_runner
    raw = _event_body()
    with TestClient(app) as c:
        resp = c.post("/api/v1/integration/product", content=raw,
                      headers={"content-type": "application/json"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "hmac_auth_failed"


def test_bad_signature_rejected(app_and_runner):
    app, _ = app_and_runner
    raw = _event_body()
    headers = _signed(raw)
    headers["x-signature"] = "sha256=" + "0" * 64
    with TestClient(app) as c:
        resp = c.post("/api/v1/integration/product", content=raw, headers=headers)
    assert resp.status_code == 401


def test_expired_timestamp_rejected(app_and_runner):
    app, _ = app_and_runner
    raw = _event_body()
    old = int(time.time() * 1000) - 60_000  # 60s in the past → outside ±30s
    with TestClient(app) as c:
        resp = c.post("/api/v1/integration/product", content=raw, headers=_signed(raw, ts=old))
    assert resp.status_code == 401


def test_tampered_body_rejected(app_and_runner):
    app, _ = app_and_runner
    raw = _event_body()
    headers = _signed(raw)  # signature over original
    tampered = _event_body(pid="p2")  # different bytes
    with TestClient(app) as c:
        resp = c.post("/api/v1/integration/product", content=tampered, headers=headers)
    assert resp.status_code == 401


def test_disabled_when_secret_unset(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.delenv("MODERATION_HMAC_SECRET", raising=False)
    get_settings.cache_clear()
    app = create_app()
    raw = _event_body()
    try:
        with TestClient(app) as c:
            # Even a well-formed signature can't pass when no secret is configured.
            resp = c.post("/api/v1/integration/product", content=raw, headers=_signed(raw))
        assert resp.status_code == 401
    finally:
        get_settings.cache_clear()
