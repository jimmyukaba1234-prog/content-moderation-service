"""Provider base, text/OCR mocks, and guarded-call behavior."""

from __future__ import annotations

import asyncio

import pytest

from app.core.errors import ProviderError
from app.domain.enums import ContentType, ReasonCode
from app.domain.models import OCRResult, ProviderResult
from app.domain.providers import OCRInput, TextModerationInput
from app.providers.base import BaseOCRProvider, BaseTextProvider
from app.providers.mock_ocr import MockOCRProvider
from app.providers.mock_text import MockTextModerationProvider


def _run(coro):
    return asyncio.run(coro)


def _text(text, content_type=ContentType.MESSAGE):
    return TextModerationInput(text=text, content_type=content_type)


def test_mock_text_flags_message_circumvention():
    provider = MockTextModerationProvider()
    result = _run(provider.moderate(_text("let's move to whatsapp to finish")))
    codes = {v.reason_code for v in result.violations}
    assert ReasonCode.MESSAGE_CIRCUMVENTION in codes


def test_mock_text_flags_product_counterfeit():
    provider = MockTextModerationProvider()
    result = _run(provider.moderate(_text("first copy handbag", ContentType.PRODUCT)))
    assert any(v.reason_code is ReasonCode.PRODUCT_COUNTERFEIT for v in result.violations)


def test_mock_text_clean_returns_no_violations():
    provider = MockTextModerationProvider()
    result = _run(provider.moderate(_text("hello, is this available?")))
    assert result.violations == []


def test_text_provider_stamps_metadata():
    provider = MockTextModerationProvider()
    result = _run(provider.moderate(_text("hi")))
    assert result.metadata is not None
    assert result.metadata.provider == "mock-text"
    assert result.metadata.latency_ms is not None
    assert result.metadata.model == "mock-text-heuristic"


def test_guarded_call_converts_timeout_to_provider_error():
    class SlowText(BaseTextProvider):
        name = "slow-text"

        async def _moderate(self, request):
            await asyncio.sleep(0.2)
            return ProviderResult(provider=self.name)

    provider = SlowText(timeout_s=0.01)
    with pytest.raises(ProviderError):
        _run(provider.moderate(_text("x")))


def test_guarded_call_converts_failure_to_provider_error():
    class BadText(BaseTextProvider):
        name = "bad-text"

        async def _moderate(self, request):
            raise ValueError("malformed upstream response")

    provider = BadText()
    with pytest.raises(ProviderError):
        _run(provider.moderate(_text("x")))


def test_mock_ocr_success_and_empty():
    ref = "https://example.invalid/img.png"
    provider = MockOCRProvider(text_map={ref: "call me on +1 555 0100"})
    ok = _run(provider.extract_text(OCRInput(reference=ref, data=b"x")))
    assert ok.text == "call me on +1 555 0100"
    assert ok.metadata is not None and ok.metadata.provider == "mock-ocr"

    empty = _run(provider.extract_text(OCRInput(reference="other", data=b"x")))
    assert empty.text == ""


def test_ocr_failure_becomes_provider_error():
    class BadOCR(BaseOCRProvider):
        name = "bad-ocr"

        async def _extract_text(self, request) -> OCRResult:
            raise RuntimeError("ocr engine crash")

    with pytest.raises(ProviderError):
        _run(BadOCR().extract_text(OCRInput(reference="r", data=b"x")))
