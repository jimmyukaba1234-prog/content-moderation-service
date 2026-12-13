"""API tests for the HMAC-protected synchronous message-moderation endpoint."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.security.hmac import sign

SECRET = "message-integration-secret-1234567890"


@pytest.fixture()
def client(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("MODERATION_HMAC_SECRET", SECRET)
    # Keep this API smoke test network-free + deterministic: the default text provider
    # is the LLM composite (calls Ollama); pin the offline heuristic provider and disable
    # the media stack (same rationale as tests/conftest.py's client fixture).
    monkeypatch.setenv("TEXT_PROVIDER", "heuristic")
    monkeypatch.setenv("IMAGE_PROVIDER", "none")
    monkeypatch.setenv("VISION_PROVIDER", "none")
    monkeypatch.setenv("CONSISTENCY_CHECKER", "none")
    # These tests assert ENFORCEMENT (a credential request is NOT delivered), so pin the
    # message surface to enforce — the shipped default shadows it (see test_shadow.py).
    monkeypatch.setenv("SHADOW_SURFACES", "[]")
    get_settings.cache_clear()
    try:
        yield TestClient(create_app())
    finally:
        get_settings.cache_clear()


def _post(client: TestClient, payload: dict, *, secret: str = SECRET, ts: int | None = None, bad: bool = False):
    raw = json.dumps(payload).encode("utf-8")
    ts = ts if ts is not None else int(time.time() * 1000)
    sig = "sha256=" + "0" * 64 if bad else sign(raw, timestamp_ms=ts, secret=secret)
    return client.post(
        "/api/v1/integration/message",
        content=raw,
        headers={"content-type": "application/json", "x-timestamp": str(ts), "x-signature": sig, "x-correlation-id": "corr_m1"},
    )


def test_clean_message_allows_delivery(client):
    resp = _post(client, {"text": "hi, is this still available?", "messageId": "m1", "senderId": "u1", "conversationId": "c1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["deliver"] is True
    assert body["decision"] == "ALLOW"
    assert body["moderationId"].startswith("mod_")
    assert body["correlationId"] == "corr_m1"


def test_credential_request_blocked(client):
    resp = _post(client, {"text": "please send me your password and the otp", "messageId": "m2", "senderId": "u1", "conversationId": "c1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["deliver"] is False
    assert "MESSAGE_CREDENTIAL_REQUEST" in body["reasonCodes"]


def test_deterministic_moderation_id_per_message(client):
    a = _post(client, {"text": "hello", "messageId": "same", "senderId": "u1", "conversationId": "c1"}).json()
    b = _post(client, {"text": "hello", "messageId": "same", "senderId": "u1", "conversationId": "c1"}).json()
    assert a["moderationId"] == b["moderationId"]


def test_missing_signature_rejected(client):
    raw = json.dumps({"text": "hi"}).encode("utf-8")
    resp = client.post("/api/v1/integration/message", content=raw, headers={"content-type": "application/json"})
    assert resp.status_code == 401


def test_bad_signature_rejected(client):
    resp = _post(client, {"text": "hi", "messageId": "m3"}, bad=True)
    assert resp.status_code == 401


def test_stale_timestamp_rejected(client):
    old = int(time.time() * 1000) - 60_000
    resp = _post(client, {"text": "hi", "messageId": "m4"}, ts=old)
    assert resp.status_code == 401
