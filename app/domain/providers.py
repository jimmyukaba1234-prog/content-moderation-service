"""Provider interfaces and their typed inputs.

Contracts only — structural typing via `typing.Protocol`. No vendor SDKs are
installed and no provider makes real network calls in tests. Concrete providers live
under `app/providers/` (mocks in this phase) and map vendor output into the
normalized `ProviderResult` / `OCRResult` so the pipeline never sees vendor shapes.

Inputs are lightweight dataclasses (not pydantic) because they can carry raw image
bytes, which we never want to serialize or log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from app.domain.enums import ContentType
from app.domain.models import OCRResult, ProviderResult


@dataclass
class TextModerationInput:
    text: str
    content_type: ContentType
    context: dict = field(default_factory=dict)


@dataclass
class ImageModerationInput:
    reference: str
    data: bytes
    mime_type: str | None = None
    width: int | None = None
    height: int | None = None
    context: dict = field(default_factory=dict)


@dataclass
class OCRInput:
    reference: str
    data: bytes
    mime_type: str | None = None


@dataclass
class VisionLanguageInput:
    reference: str
    data: bytes
    title: str | None = None
    description: str | None = None
    category: str | None = None
    prompt: str | None = None


@runtime_checkable
class TextModerationProvider(Protocol):
    """Classifies / flags textual content (titles, descriptions, messages)."""

    async def moderate(self, request: TextModerationInput) -> ProviderResult:
        ...


@runtime_checkable
class ImageModerationProvider(Protocol):
    """Analyzes image bytes for policy violations."""

    async def moderate(self, request: ImageModerationInput) -> ProviderResult:
        ...


@runtime_checkable
class OCRProvider(Protocol):
    """Extracts text embedded within an image."""

    async def extract_text(self, request: OCRInput) -> OCRResult:
        ...


@runtime_checkable
class VisionLanguageProvider(Protocol):
    """Multimodal reasoning over an image plus listing context."""

    async def analyze(self, request: VisionLanguageInput) -> ProviderResult:
        ...
