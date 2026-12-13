"""Callback client tests: delivery, non-retryable errors, retry→dead-letter, disabled."""

from __future__ import annotations

import asyncio

import httpx

from app.domain.enums import Decision, Severity
from app.integration.callback import MarketplaceCallbackClient
from app.integration.schemas import CallbackEntity, ModerationCallback


def _payload() -> ModerationCallback:
    return ModerationCallback(
        moderationId="mod_test",
        correlationId="corr_1",
        entity=CallbackEntity(type="product", id="p1", contentVersion=1),
        decision=Decision.ALLOW,
        severity=Severity.LOW,
        confidence=1.0,
        policyVersion="ts-1.0.0",
    )


def _client(handler, **kw):
    async def noop_sleep(_s):
        return None

    return MarketplaceCallbackClient(
        base_url="http://marketplace.invalid",
        path="/internal/moderation/v1/results",
        secret="secret",
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        sleep=noop_sleep,
        now_ms=lambda: 1_700_000_000_000,
        **kw,
    )


def test_delivered_on_2xx_signs_request():
    seen = {}

    def handler(request):
        seen["sig"] = request.headers.get("x-signature")
        seen["ts"] = request.headers.get("x-timestamp")
        seen["idem"] = request.headers.get("x-idempotency-key")
        return httpx.Response(200, json={"applied": True})

    result = asyncio.run(_client(handler).send(_payload()))
    assert result.delivered is True and result.attempts == 1
    assert seen["sig"].startswith("sha256=")
    assert seen["idem"] == "mod_test"


def test_client_error_not_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": "bad"})

    result = asyncio.run(_client(handler).send(_payload()))
    assert result.delivered is False and result.dead_letter is False
    assert result.reason == "client_error" and calls["n"] == 1


def test_retries_then_dead_letter_on_5xx():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503)

    result = asyncio.run(_client(handler, max_attempts=4).send(_payload()))
    assert result.delivered is False and result.dead_letter is True
    assert result.attempts == 4 and calls["n"] == 4


def test_disabled_when_no_url_or_secret():
    async def noop_sleep(_s):
        return None

    client = MarketplaceCallbackClient(
        base_url="", path="/x", secret="", sleep=noop_sleep, now_ms=lambda: 0
    )
    result = asyncio.run(client.send(_payload()))
    assert result.delivered is False and result.reason == "callback_disabled"
