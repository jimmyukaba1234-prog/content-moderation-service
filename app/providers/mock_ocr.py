"""Offline, deterministic mock OCR provider.

Returns text from an injectable reference->text map (default empty). No network, no
credentials. Extracted text is fed back into text moderation by the pipeline, so this
provider itself makes no policy judgments.
"""

from __future__ import annotations

from app.domain.models import OCRResult
from app.domain.providers import OCRInput
from app.providers.base import BaseOCRProvider


class MockOCRProvider(BaseOCRProvider):
    name = "mock-ocr"
    model = "mock-ocr"

    def __init__(self, *, text_map: dict[str, str] | None = None, timeout_s: float = 10.0) -> None:
        super().__init__(timeout_s=timeout_s)
        self._text_map = dict(text_map or {})

    async def _extract_text(self, request: OCRInput) -> OCRResult:
        text = self._text_map.get(request.reference, "")
        return OCRResult(
            provider=self.name,
            reference=request.reference,
            text=text,
            confidence=0.9 if text else None,
        )
