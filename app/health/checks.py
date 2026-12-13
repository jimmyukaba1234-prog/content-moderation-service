"""Readiness check registry.

Phase 1 has no external dependencies, so no checks are registered and `/ready`
reports ready immediately. The registry exists so later phases (Redis, Marketplace API,
provider reachability) can add checks with a single `register_readiness_check(...)`
call — no rewrite of the endpoint required.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str | None = None


# A readiness check is any async callable returning a CheckResult.
ReadinessCheck = Callable[[], Awaitable[CheckResult]]

_checks: list[ReadinessCheck] = []


def register_readiness_check(check: ReadinessCheck) -> None:
    """Register an async readiness check. Intended for use by later phases."""

    _checks.append(check)


def clear_readiness_checks() -> None:
    """Remove all registered checks (primarily for tests)."""

    _checks.clear()


async def run_readiness_checks() -> list[CheckResult]:
    """Run all registered checks and return their results."""

    return [await check() for check in _checks]
