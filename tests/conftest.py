"""Shared pytest fixtures.

Tests use FastAPI's TestClient and require no external services, databases, queues,
AI providers, or Marketplace connectivity.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app


def _clear_dep_caches() -> None:
    """Drop the lru_cached dependency builders so each test rewires providers/stores
    under its own environment. Without this, the first test to build the pipeline pins
    the provider stack (e.g. the LLM composite) for the whole process, poisoning later
    tests that pin the offline heuristic provider."""

    from app.api import deps

    for name in (
        "_build_pipeline", "_build_resolver", "get_product_service", "get_message_service",
        "_build_callback_client", "get_integration_service", "get_job_runner",
        "get_stores", "get_listing_queue",
    ):
        fn = getattr(deps, name, None)
        cache_clear = getattr(fn, "cache_clear", None)
        if cache_clear:
            cache_clear()


@pytest.fixture(autouse=True)
def _offline_ocr_default(monkeypatch):
    # The default OCR provider is now "tesseract" (shipped in the Docker image), but the
    # test host has no tesseract binary — so pin OCR off for the suite. Tests that
    # exercise tesseract resolution override this explicitly (e.g. via monkeypatch of
    # shutil.which and an explicit ocr_provider kwarg).
    monkeypatch.setenv("OCR_PROVIDER", "none")
    get_settings.cache_clear()
    _clear_dep_caches()
    yield
    get_settings.cache_clear()
    _clear_dep_caches()


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    # API-level smoke tests must stay network-free (see module docstring). The text
    # slot now defaults to the LLM composite (which calls Ollama) and the image/OCR/
    # consistency stack defaults to fetch-capable providers — so pin the offline
    # heuristic text provider and disable the media stack here. The network-dependent
    # providers have their own dedicated tests (test_llm_text.py with a fake backend,
    # test_imaging.py, test_pipeline_media.py, test_heuristic_*.py).
    monkeypatch.setenv("TEXT_PROVIDER", "heuristic")
    monkeypatch.setenv("IMAGE_PROVIDER", "none")
    monkeypatch.setenv("OCR_PROVIDER", "none")
    monkeypatch.setenv("VISION_PROVIDER", "none")
    monkeypatch.setenv("CONSISTENCY_CHECKER", "none")
    get_settings.cache_clear()
    try:
        yield TestClient(create_app())
    finally:
        get_settings.cache_clear()
