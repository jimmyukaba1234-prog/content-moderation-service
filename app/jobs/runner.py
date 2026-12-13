"""Job-runner abstraction for asynchronous moderation.

Marketplace has NO durable queue today, so Phase 1 runs moderation jobs **in-process**. This
is deliberately behind an interface so a durable backend (e.g. an outbox + worker) can
replace it later without touching callers. It is **not** durable: jobs are lost on
process restart — cross-restart reliability is provided by Marketplace's reconciliation
(re-submission), not by this runner.

Idempotency: `submit(key, …)` drops a job whose key was already seen in this process,
so a duplicate inbound request does not spawn duplicate work.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, Protocol

from app.core.logging import get_logger

logger = get_logger("app.jobs")

CoroFactory = Callable[[], Coroutine[Any, Any, Any]]


class JobRunner(Protocol):
    def submit(self, key: str, coro_factory: CoroFactory) -> bool:
        """Schedule a job. Returns False if deduplicated (key already seen)."""
        ...


class InProcessJobRunner:
    """Runs jobs as background asyncio tasks. NOT durable."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._tasks: set[asyncio.Task[Any]] = set()

    def submit(self, key: str, coro_factory: CoroFactory) -> bool:
        if key in self._seen:
            logger.info("job_deduplicated", extra={"event": "job_deduplicated", "job_key": key})
            return False
        self._seen.add(key)
        task = asyncio.create_task(self._guard(key, coro_factory))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def _guard(self, key: str, coro_factory: CoroFactory) -> None:
        try:
            await coro_factory()
        except Exception:
            logger.exception("job_failed", extra={"event": "job_failed", "job_key": key})


class CapturingJobRunner:
    """Test double: records submissions without executing them."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self.submitted: list[tuple[str, CoroFactory]] = []

    def submit(self, key: str, coro_factory: CoroFactory) -> bool:
        if key in self._seen:
            return False
        self._seen.add(key)
        self.submitted.append((key, coro_factory))
        return True
