"""Image sniffing, validation, fetching, and processing tests."""

from __future__ import annotations

import asyncio
import os

import httpx
import pytest

from app.core.errors import ImageFetchError, ImageValidationError, ProviderError
from app.domain.content import ModerationImage
from app.domain.enums import EvidenceType, ReasonCode
from app.domain.providers import ImageModerationInput
from app.imaging.fetcher import HttpxImageFetcher
from app.imaging.info import sniff_image
from app.imaging.processor import ImageProcessor
from app.imaging.validator import ImageValidator
from app.providers.base import BaseImageProvider
from app.providers.mock_image import MockImageModerationProvider
from app.providers.mock_ocr import MockOCRProvider
from tests.imagefixtures import FakeFetcher, corrupt_bytes, gif_bytes, jpeg_bytes, png_bytes


def _run(coro):
    return asyncio.run(coro)


# --- sniffing ---


def test_sniff_png_gif_jpeg_dimensions():
    assert sniff_image(png_bytes(20, 10)).format == "PNG"
    assert (sniff_image(png_bytes(20, 10)).width, sniff_image(png_bytes(20, 10)).height) == (20, 10)
    assert sniff_image(gif_bytes(7, 5)).format == "GIF"
    assert (sniff_image(jpeg_bytes(30, 40)).width, sniff_image(jpeg_bytes(30, 40)).height) == (30, 40)


def test_sniff_corrupt_raises():
    with pytest.raises(ImageValidationError):
        sniff_image(corrupt_bytes())


def test_sniff_unknown_raises():
    with pytest.raises(ImageValidationError):
        sniff_image(b"this is definitely not an image")


# --- validation ---


def test_validator_accepts_valid_png():
    info = ImageValidator(max_dimension=1000).validate(_fetched(png_bytes(10, 10)))
    assert info.format == "PNG"


def test_validator_rejects_oversized_dimensions():
    with pytest.raises(ImageValidationError):
        ImageValidator(max_dimension=100).validate(_fetched(png_bytes(500, 500)))


def test_validator_rejects_unsupported_format():
    validator = ImageValidator(max_dimension=1000, allowed_formats=("PNG",))
    with pytest.raises(ImageValidationError):
        validator.validate(_fetched(gif_bytes(5, 5)))


def _fetched(data: bytes):
    from app.imaging.fetcher import FetchedImage

    return FetchedImage(data=data, declared_mime="image/png")


# --- fetching (httpx MockTransport, no network) ---


async def _fake_resolver(host: str) -> list[str]:
    # A stable public-looking IP so SSRF DNS validation doesn't block test hostnames
    # like "x" that don't real-DNS-resolve. Individual SSRF behavior is covered by
    # tests/test_ssrf.py.
    return ["93.184.216.34"]


def _fetcher(handler, *, max_bytes=1_000_000, allowed=("image/png",), resolver=_fake_resolver, **kw):
    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    return HttpxImageFetcher(
        max_bytes=max_bytes,
        timeout_s=5.0,
        allowed_mime_types=allowed,
        client_factory=factory,
        resolver=resolver,
        **kw,
    )


def test_fetch_success_and_cleanup():
    data = png_bytes(2, 2)

    def handler(request):
        return httpx.Response(200, content=data, headers={"content-type": "image/png"})

    fetched = _run(_fetcher(handler).fetch("https://x/img.png"))
    assert fetched.data == data
    assert fetched.declared_mime == "image/png"
    assert fetched.path and os.path.exists(fetched.path)
    fetched.cleanup()
    assert fetched.path is None


def test_fetch_http_error_raises():
    def handler(request):
        return httpx.Response(404)

    with pytest.raises(ImageFetchError):
        _run(_fetcher(handler).fetch("https://x/missing.png"))


def test_fetch_oversized_raises():
    def handler(request):
        return httpx.Response(200, content=b"0123456789", headers={"content-type": "image/png"})

    with pytest.raises(ImageFetchError):
        _run(_fetcher(handler, max_bytes=5).fetch("https://x/big.png"))


def test_fetch_invalid_mime_raises():
    def handler(request):
        return httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"})

    with pytest.raises(ImageFetchError):
        _run(_fetcher(handler).fetch("https://x/page.html"))


def test_fetch_timeout_raises():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ImageFetchError):
        _run(_fetcher(handler).fetch("https://x/slow.png"))


# --- processor ---


def test_processor_runs_image_and_ocr_providers():
    ref = "https://x/prohibited-item.png"
    processor = ImageProcessor(
        FakeFetcher(png_bytes(4, 4)),
        ImageValidator(max_dimension=1000),
        image_provider=MockImageModerationProvider(),
        ocr_provider=MockOCRProvider(text_map={ref: "contact me on whatsapp"}),
    )
    outcome = _run(processor.process(ModerationImage(reference=ref)))
    assert any(v.reason_code is ReasonCode.IMAGE_PROHIBITED for v in outcome.violations)
    assert outcome.ocr_texts == ["contact me on whatsapp"]


def test_processor_cleans_temp_file_on_success():
    fetcher = FakeFetcher(png_bytes(2, 2))
    processor = ImageProcessor(fetcher, ImageValidator(max_dimension=1000))
    _run(processor.process(ModerationImage(reference="https://x/a.png")))
    assert fetcher.last_path is not None
    assert not os.path.exists(fetcher.last_path)  # cleaned up


def test_processor_cleans_temp_file_on_provider_failure():
    class BadImage(BaseImageProvider):
        name = "bad-image"

        async def _moderate(self, request: ImageModerationInput):
            raise RuntimeError("vision crash")

    fetcher = FakeFetcher(png_bytes(2, 2))
    processor = ImageProcessor(
        fetcher, ImageValidator(max_dimension=1000), image_provider=BadImage()
    )
    with pytest.raises(ProviderError):
        _run(processor.process(ModerationImage(reference="https://x/a.png")))
    assert fetcher.last_path is not None
    assert not os.path.exists(fetcher.last_path)  # cleaned up even on failure


def test_processor_records_evidence_on_fetch_failure_without_raising():
    fetcher = FakeFetcher(b"", raise_error=ImageFetchError("boom"))
    processor = ImageProcessor(
        fetcher,
        ImageValidator(max_dimension=1000),
        image_provider=MockImageModerationProvider(),
    )
    outcome = _run(processor.process(ModerationImage(reference="https://x/broken.png")))
    assert outcome.violations == []
    assert outcome.evidence and outcome.evidence[0].type is EvidenceType.IMAGE
