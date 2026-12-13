"""Tests for the HMAC-protected POST /api/v1/feedback endpoint."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_stores
from app.core.config import Settings, get_settings
from app.main import create_app
from app.security.hmac import sign
from app.store.stores import build_stores

SECRET = "feedback-test-secret-1234567890"


@pytest.fixture()
def app_and_stores(monkeypatch):
    monkeypatch.setenv("MODERATION_HMAC_SECRET", SECRET)
    get_settings.cache_clear()
    stores = build_stores(Settings(_env_file=None))  # in-memory (no MONGO_URL)
    app = create_app()
    app.dependency_overrides[get_stores] = lambda: stores
    try:
        yield app, stores
    finally:
        get_settings.cache_clear()


def _signed_post(client: TestClient, body: dict):
    raw = json.dumps(body).encode("utf-8")
    ts = int(time.time() * 1000)
    return client.post(
        "/api/v1/feedback",
        content=raw,
        headers={
            "content-type": "application/json",
            "x-timestamp": str(ts),
            "x-signature": sign(raw, timestamp_ms=ts, secret=SECRET),
        },
    )


def test_feedback_recorded_keyed_by_result_id(app_and_stores):
    app, stores = app_and_stores
    with TestClient(app) as client:
        resp = _signed_post(
            client,
            {"resultId": "mod_abc", "adminDecision": "APPROVED", "source": "reviewer",
             "originalDecision": "REVIEW", "note": "mis-flagged", "surface": "product"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "recorded" and body["resultId"] == "mod_abc"
    import asyncio
    rows = asyncio.run(stores.feedback.list_for_result("mod_abc"))
    assert len(rows) == 1 and rows[0]["admin_decision"] == "APPROVED"


def test_multiple_feedback_events_per_result(app_and_stores):
    app, stores = app_and_stores
    with TestClient(app) as client:
        _signed_post(client, {"resultId": "mod_x", "adminDecision": "REVIEW", "source": "reviewer"})
        _signed_post(client, {"resultId": "mod_x", "adminDecision": "APPROVED", "source": "appeal"})
    import asyncio
    rows = asyncio.run(stores.feedback.list_for_result("mod_x"))
    assert {r["source"] for r in rows} == {"reviewer", "appeal"}


def test_feedback_rejects_unsigned(app_and_stores):
    app, _ = app_and_stores
    with TestClient(app) as client:
        resp = client.post("/api/v1/feedback", json={"resultId": "m", "adminDecision": "APPROVED"})
    assert resp.status_code == 401


def test_feedback_missing_fields_422(app_and_stores):
    app, _ = app_and_stores
    with TestClient(app) as client:
        resp = _signed_post(client, {"resultId": "m"})  # no adminDecision
    assert resp.status_code == 422
