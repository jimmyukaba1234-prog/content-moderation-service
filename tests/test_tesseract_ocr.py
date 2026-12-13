"""Tesseract-backed OCR provider tests (subprocess execution is faked; no real
tesseract binary is required to run this test file)."""

from __future__ import annotations

import asyncio

import pytest

from app.core.errors import ProviderError
from app.domain.providers import OCRInput
from app.providers.tesseract_ocr import TesseractOCRProvider


def _run(coro):
    return asyncio.run(coro)


class _FakeProc:
    def __init__(self, stdout: bytes = b"", returncode: int | None = 0, hang: bool = False):
        self._stdout = stdout
        # Mirrors real asyncio.subprocess.Process: None means "still running".
        self.returncode = None if hang else returncode
        self._hang = hang
        self.killed = False

    async def communicate(self):
        if self._hang:
            await asyncio.sleep(10)
        return self._stdout, b""

    def kill(self):
        self.killed = True

    async def wait(self):
        self.returncode = -9
        return self.returncode


def _patch_subprocess(monkeypatch, proc: _FakeProc):
    async def _fake_create_subprocess_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(
        "app.providers.tesseract_ocr.asyncio.create_subprocess_exec",
        _fake_create_subprocess_exec,
    )


def test_successful_extraction(monkeypatch):
    proc = _FakeProc(stdout=b"hello world", returncode=0)
    _patch_subprocess(monkeypatch, proc)
    provider = TesseractOCRProvider()
    result = _run(provider.extract_text(OCRInput(reference="r1", data=b"fake-image-bytes")))
    assert result.text == "hello world"
    assert result.confidence == 0.7
    assert result.provider == "tesseract-ocr"


def test_empty_output(monkeypatch):
    proc = _FakeProc(stdout=b"", returncode=0)
    _patch_subprocess(monkeypatch, proc)
    provider = TesseractOCRProvider()
    result = _run(provider.extract_text(OCRInput(reference="r1", data=b"x")))
    assert result.text == ""
    assert result.confidence is None


def test_nonzero_exit_raises_provider_error(monkeypatch):
    proc = _FakeProc(stdout=b"", returncode=1)
    _patch_subprocess(monkeypatch, proc)
    provider = TesseractOCRProvider()
    with pytest.raises(ProviderError):
        _run(provider.extract_text(OCRInput(reference="r1", data=b"x")))


def test_timeout_kills_subprocess_and_raises_provider_error(monkeypatch):
    proc = _FakeProc(hang=True)
    _patch_subprocess(monkeypatch, proc)
    provider = TesseractOCRProvider(timeout_s=0.05)
    with pytest.raises(ProviderError):
        _run(provider.extract_text(OCRInput(reference="r1", data=b"x")))
    assert proc.killed is True


def test_temp_file_cleaned_up(monkeypatch, tmp_path):
    seen_paths = []

    async def _fake_create_subprocess_exec(*args, **kwargs):
        seen_paths.append(args[1])  # tesseract <path> stdout ...
        return _FakeProc(stdout=b"text", returncode=0)

    monkeypatch.setattr(
        "app.providers.tesseract_ocr.asyncio.create_subprocess_exec",
        _fake_create_subprocess_exec,
    )
    provider = TesseractOCRProvider()
    _run(provider.extract_text(OCRInput(reference="r1", data=b"x")))
    assert seen_paths
    import os

    assert not os.path.exists(seen_paths[0])
