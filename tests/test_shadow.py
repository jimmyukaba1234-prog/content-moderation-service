"""Per-surface shadow (observe-only) mode.

Covers the config default, the boundary resolver, the product callback, and the
synchronous message endpoint. A shadowed surface must report an effective ALLOW with the
real verdict carried as `recommendedDecision`, while still persisting the real decision.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.domain.enums import Decision
from app.integration.service import IntegrationModerationService
from app.integration.shadow import resolve_effective_decision
from app.main import create_app
from app.security.hmac import sign
from tests.test_integration_service import _event, _FakeCallback, _pipeline

SECRET = "shadow-test-secret-1234567890"


# ── config + resolver ─────────────────────────────────────────────


def test_default_shadows_both_surfaces(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.delenv("SHADOW_SURFACES", raising=False)
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.is_shadow("product") is True
        assert settings.is_shadow("message") is True
        assert settings.is_shadow("PRODUCT") is True  # case-insensitive
    finally:
        get_settings.cache_clear()


def test_resolver_shadow_forces_allow_and_carries_recommendation():
    eff, shadow, rec = resolve_effective_decision("product", Decision.REMOVE, ["product", "message"])
    assert eff is Decision.ALLOW and shadow is True and rec is Decision.REMOVE


def test_resolver_enforce_is_passthrough():
    eff, shadow, rec = resolve_effective_decision("message", Decision.HOLD, ["product"])
    assert eff is Decision.HOLD and shadow is False and rec is None


# ── product callback ──────────────────────────────────────────────


def test_product_callback_shadow_reports_allow_with_recommendation():
    fake = _FakeCallback()
    svc = IntegrationModerationService(_pipeline(), fake, shadow_surfaces=("product",))
    ev = _event(title="Pure cocaine for sale", desc="discreet")
    mid = svc.moderation_id_for(ev)
    asyncio.run(svc.run(ev, mid, correlation_id="corr_shadow"))
    cb = fake.last
    # Effective decision is ALLOW (Marketplace won't hide), but the real verdict is recommended
    # and the violations/severity are preserved for observability.
    assert cb.decision is Decision.ALLOW
    assert cb.shadow is True
    assert cb.recommendedDecision is Decision.REMOVE
    assert any(v.reason_code.value == "PRODUCT_PROHIBITED" for v in cb.violations)


def test_product_callback_enforce_passthrough():
    fake = _FakeCallback()
    svc = IntegrationModerationService(_pipeline(), fake, shadow_surfaces=())
    ev = _event(title="Pure cocaine for sale", desc="discreet")
    mid = svc.moderation_id_for(ev)
    asyncio.run(svc.run(ev, mid))
    cb = fake.last
    assert cb.decision is Decision.REMOVE and cb.shadow is False and cb.recommendedDecision is None


def test_persisted_decision_is_the_real_verdict_even_in_shadow():
    """Shadow changes only the callback's effective decision, never what is stored."""

    saved: dict = {}

    class _Store:
        async def save_result(self, **kwargs):
            saved.update(kwargs)

    fake = _FakeCallback()
    svc = IntegrationModerationService(_pipeline(), fake, shadow_surfaces=("product",))
    ev = _event(title="Pure cocaine for sale", desc="discreet")
    mid = svc.moderation_id_for(ev)
    asyncio.run(svc.run(ev, mid, result_store=_Store()))
    assert saved["decision"] == "REMOVE"          # stored verdict is real
    assert fake.last.decision is Decision.ALLOW    # callback is shadowed


# ── message endpoint ──────────────────────────────────────────────


@pytest.fixture()
def shadow_client(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("MODERATION_HMAC_SECRET", SECRET)
    monkeypatch.setenv("TEXT_PROVIDER", "heuristic")
    monkeypatch.setenv("IMAGE_PROVIDER", "none")
    monkeypatch.setenv("VISION_PROVIDER", "none")
    monkeypatch.setenv("CONSISTENCY_CHECKER", "none")
    monkeypatch.setenv("SHADOW_SURFACES", '["message"]')  # shadow messages only
    get_settings.cache_clear()
    try:
        yield TestClient(create_app())
    finally:
        get_settings.cache_clear()


def _post(client: TestClient, payload: dict):
    raw = json.dumps(payload).encode("utf-8")
    ts = int(time.time() * 1000)
    sig = sign(raw, timestamp_ms=ts, secret=SECRET)
    return client.post(
        "/api/v1/integration/message",
        content=raw,
        headers={"content-type": "application/json", "x-timestamp": str(ts), "x-signature": sig},
    )


def test_shadowed_message_delivers_but_recommends_block(shadow_client):
    # A credential request would normally be blocked; in shadow it still delivers.
    resp = _post(shadow_client, {"text": "please send me your password and the otp",
                                 "messageId": "m1", "senderId": "u1", "conversationId": "c1", "mode": "rules"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["deliver"] is True          # never blocked in shadow
    assert body["decision"] == "ALLOW"      # effective decision
    assert body["shadow"] is True
    assert body["recommendedDecision"] in {"HOLD", "REVIEW", "REMOVE", "RESTRICT", "SUSPEND"}
    assert "MESSAGE_CREDENTIAL_REQUEST" in body["reasonCodes"]  # reason codes still surface
