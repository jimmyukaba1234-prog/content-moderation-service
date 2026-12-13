"""Provider base classes and the guarded-call helper.

Every external provider call goes through `guarded_call`, which enforces a timeout,
measures latency, and converts any failure into a structured `ProviderError` (never
leaking stack traces, credentials, or raw payloads). Concrete providers implement a
private `_...` method; the public method stamps `ProviderMetadata` and returns.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from time import perf_counter
from typing import TypeVar

from app.core.errors import ModerationServiceError, ProviderError
from app.core.logging import get_logger
from app.domain.models import OCRResult, ProviderMetadata, ProviderResult
from app.domain.providers import (
    ImageModerationInput,
    OCRInput,
    TextModerationInput,
    VisionLanguageInput,
)

logger = get_logger("app.providers")

T = TypeVar("T")


async def guarded_call(
    func: Callable[[], Awaitable[T]],
    *,
    provider: str,
    operation: str,
    timeout_s: float,
) -> tuple[T, float]:
    """Run an async provider operation with timeout, latency, and safe errors.

    Returns (result, latency_ms). Raises ProviderError on timeout or any failure.
    Existing ModerationServiceErrors pass through unchanged.
    """

    start = perf_counter()
    try:
        result = await asyncio.wait_for(func(), timeout=timeout_s)
    except TimeoutError as exc:
        latency_ms = (perf_counter() - start) * 1000
        logger.warning(
            "provider_timeout",
            extra={
                "event": "provider_timeout",
                "provider": provider,
                "operation": operation,
                "latency": round(latency_ms, 1),
            },
        )
        raise ProviderError(
            f"Provider '{provider}' timed out.",
            details={"provider": provider, "operation": operation, "reason": "timeout"},
        ) from exc
    except ModerationServiceError:
        raise
    except Exception as exc:
        latency_ms = (perf_counter() - start) * 1000
        logger.warning(
            "provider_error",
            extra={
                "event": "provider_error",
                "provider": provider,
                "operation": operation,
                "error_type": type(exc).__name__,
            },
        )
        raise ProviderError(
            f"Provider '{provider}' failed.",
            details={"provider": provider, "operation": operation, "reason": "exception"},
        ) from exc

    latency_ms = (perf_counter() - start) * 1000
    logger.info(
        "provider_call",
        extra={
            "event": "provider_call",
            "provider": provider,
            "operation": operation,
            "latency": round(latency_ms, 1),
            "success": True,
        },
    )
    return result, latency_ms


def _now() -> datetime:
    return datetime.now(UTC)


class BaseTextProvider(ABC):
    name: str = "text-provider"
    model: str | None = None
    model_version: str | None = None

    def __init__(self, *, timeout_s: float = 10.0) -> None:
        self.timeout_s = timeout_s

    @abstractmethod
    async def _moderate(self, request: TextModerationInput) -> ProviderResult:
        ...

    async def moderate(self, request: TextModerationInput) -> ProviderResult:
        result, latency_ms = await guarded_call(
            lambda: self._moderate(request),
            provider=self.name,
            operation="text.moderate",
            timeout_s=self.timeout_s,
        )
        result.provider = result.provider or self.name
        result.metadata = ProviderMetadata(
            provider=self.name,
            model=self.model,
            model_version=self.model_version,
            latency_ms=latency_ms,
            created_at=_now(),
        )
        return result


class BaseImageProvider(ABC):
    name: str = "image-provider"
    model: str | None = None
    model_version: str | None = None

    def __init__(self, *, timeout_s: float = 10.0) -> None:
        self.timeout_s = timeout_s

    @abstractmethod
    async def _moderate(self, request: ImageModerationInput) -> ProviderResult:
        ...

    async def moderate(self, request: ImageModerationInput) -> ProviderResult:
        result, latency_ms = await guarded_call(
            lambda: self._moderate(request),
            provider=self.name,
            operation="image.moderate",
            timeout_s=self.timeout_s,
        )
        result.provider = result.provider or self.name
        result.metadata = ProviderMetadata(
            provider=self.name,
            model=self.model,
            model_version=self.model_version,
            latency_ms=latency_ms,
            created_at=_now(),
        )
        return result


class BaseOCRProvider(ABC):
    name: str = "ocr-provider"
    model: str | None = None

    def __init__(self, *, timeout_s: float = 10.0) -> None:
        self.timeout_s = timeout_s

    @abstractmethod
    async def _extract_text(self, request: OCRInput) -> OCRResult:
        ...

    async def extract_text(self, request: OCRInput) -> OCRResult:
        result, latency_ms = await guarded_call(
            lambda: self._extract_text(request),
            provider=self.name,
            operation="ocr.extract_text",
            timeout_s=self.timeout_s,
        )
        result.provider = result.provider or self.name
        result.metadata = ProviderMetadata(
            provider=self.name,
            model=self.model,
            latency_ms=latency_ms,
            confidence=result.confidence,
            created_at=_now(),
        )
        return result


class BaseVisionProvider(ABC):
    name: str = "vision-provider"
    model: str | None = None
    model_version: str | None = None

    def __init__(self, *, timeout_s: float = 10.0) -> None:
        self.timeout_s = timeout_s

    @abstractmethod
    async def _analyze(self, request: VisionLanguageInput) -> ProviderResult:
        ...

    async def analyze(self, request: VisionLanguageInput) -> ProviderResult:
        result, latency_ms = await guarded_call(
            lambda: self._analyze(request),
            provider=self.name,
            operation="vision.analyze",
            timeout_s=self.timeout_s,
        )
        result.provider = result.provider or self.name
        result.metadata = ProviderMetadata(
            provider=self.name,
            model=self.model,
            model_version=self.model_version,
            latency_ms=latency_ms,
            created_at=_now(),
        )
        return result
