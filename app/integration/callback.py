"""Signed moderation-result callback client (moderation → Marketplace).

Posts the `ModerationCallback` to Marketplace's admin-service, signing the **exact bytes**
sent (raw-body HMAC). Bounded retry with exponential backoff on transient failures
(5xx / timeout); a client error (4xx auth/schema) is not retried; exhausting retries
records a dead-letter outcome rather than silently dropping the result.

Never logs the secret, signature, or full body.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

from app.core.logging import get_logger
from app.integration.schemas import ModerationCallback
from app.security.hmac import sign

logger = get_logger("app.integration.callback")

Sleep = Callable[[float], Awaitable[None]]


@dataclass
class CallbackResult:
    delivered: bool
    attempts: int
    status_code: int | None = None
    dead_letter: bool = False
    reason: str | None = None


class MarketplaceCallbackClient:
    def __init__(
        self,
        *,
        base_url: str,
        path: str,
        secret: str,
        max_attempts: int = 5,
        backoff_base_seconds: float = 1.0,
        backoff_max_seconds: float = 30.0,
        timeout_seconds: float = 10.0,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
        sleep: Sleep | None = None,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self._base_url = base_url
        self._path = path
        self._secret = secret
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base_seconds
        self._backoff_max = backoff_max_seconds
        self._timeout = timeout_seconds
        self._client_factory = client_factory
        self._sleep = sleep
        self._now_ms = now_ms or (lambda: int(time.time() * 1000))

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=self._timeout)

    async def _do_sleep(self, seconds: float) -> None:
        if self._sleep is not None:
            await self._sleep(seconds)
        else:
            import asyncio

            await asyncio.sleep(seconds)

    def _backoff(self, attempt: int) -> float:
        return min(self._backoff_max, self._backoff_base * (2 ** (attempt - 1)))

    async def send(
        self, payload: ModerationCallback, *, correlation_id: str | None = None
    ) -> CallbackResult:
        if not self._base_url or not self._secret:
            logger.info(
                "callback_disabled",
                extra={"event": "callback_disabled", "moderation_id": payload.moderationId},
            )
            return CallbackResult(delivered=False, attempts=0, reason="callback_disabled")

        raw = payload.model_dump_json().encode("utf-8")
        url = self._base_url.rstrip("/") + self._path

        last_status: int | None = None
        for attempt in range(1, self._max_attempts + 1):
            ts = self._now_ms()
            headers = {
                "content-type": "application/json",
                "x-timestamp": str(ts),
                "x-signature": sign(raw, timestamp_ms=ts, secret=self._secret),
                "x-idempotency-key": payload.moderationId,
            }
            if correlation_id:
                headers["x-correlation-id"] = correlation_id
            try:
                async with self._new_client() as client:
                    resp = await client.post(url, content=raw, headers=headers)
                last_status = resp.status_code
                if 200 <= resp.status_code < 300:
                    logger.info(
                        "callback_delivered",
                        extra={
                            "event": "callback_delivered",
                            "moderation_id": payload.moderationId,
                            "status_code": resp.status_code,
                            "attempts": attempt,
                        },
                    )
                    return CallbackResult(True, attempt, resp.status_code)
                if 400 <= resp.status_code < 500 and resp.status_code not in (408, 429):
                    # Auth/schema error — not retryable. Not a dead-letter (config/bug).
                    logger.warning(
                        "callback_rejected",
                        extra={
                            "event": "callback_rejected",
                            "moderation_id": payload.moderationId,
                            "status_code": resp.status_code,
                        },
                    )
                    return CallbackResult(False, attempt, resp.status_code, reason="client_error")
                # 5xx / 408 / 429 → retryable
            except httpx.HTTPError:
                last_status = None  # transient — retry

            if attempt < self._max_attempts:
                await self._do_sleep(self._backoff(attempt))

        logger.error(
            "callback_dead_letter",
            extra={
                "event": "callback_dead_letter",
                "moderation_id": payload.moderationId,
                "attempts": self._max_attempts,
                "status_code": last_status,
            },
        )
        return CallbackResult(False, self._max_attempts, last_status, dead_letter=True)
