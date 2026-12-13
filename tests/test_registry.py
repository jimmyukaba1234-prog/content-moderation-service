"""Provider registry / factory tests."""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.domain.enums import Source
from app.providers.composite_image import CompositeImageModerationProvider
from app.providers.composite_text import CompositeTextModerationProvider
from app.providers.heuristic_image import HeuristicImageModerationProvider
from app.providers.heuristic_text import HeuristicTextModerationProvider
from app.providers.image_hash import PerceptualHashProvider
from app.providers.llm_text import (
    LLMTextModerationProvider,
    OllamaBackend,
    OpenAICompatibleBackend,
)
from app.providers.registry import (
    build_image_provider,
    build_llm_text_provider,
    build_registry,
)
from app.providers.tesseract_ocr import TesseractOCRProvider


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_default_text_is_llm_composite_image_structural_hash():
    # Default text slot is the LLM composite; image slot is the structural + perceptual
    # -hash composite. (OCR default is tesseract but pinned off in tests — see conftest.)
    registry = build_registry(_settings())
    assert isinstance(registry.text_provider, CompositeTextModerationProvider)
    assert isinstance(registry.image_provider, CompositeImageModerationProvider)
    assert registry.has_image_stack is True


def test_image_structural_hash_pairs_heuristic_and_phash():
    provider = build_image_provider(_settings(image_provider="structural_hash"))
    assert isinstance(provider, CompositeImageModerationProvider)
    kinds = {type(p) for p in provider._providers}
    assert HeuristicImageModerationProvider in kinds
    assert PerceptualHashProvider in kinds


def test_image_phash_name_resolves():
    assert isinstance(build_image_provider(_settings(image_provider="phash")), PerceptualHashProvider)


def test_image_ml_names_require_ml_extra():
    # torch/transformers/nudenet are NOT installed → fail fast with a clear message.
    import pytest as _pytest

    for name in ("falconsai", "nudenet", "ml"):
        with _pytest.raises(ValueError):
            build_image_provider(_settings(image_provider=name))


def test_default_ocr_is_tesseract_when_binary_present(monkeypatch):
    # With OCR_PROVIDER unset the code default is "tesseract"; verify it resolves when the
    # binary is present. (The suite otherwise pins OCR off — no tesseract on the host.)
    monkeypatch.delenv("OCR_PROVIDER", raising=False)
    monkeypatch.setattr("app.providers.registry.shutil.which", lambda name: "/usr/bin/tesseract")
    registry = build_registry(Settings(_env_file=None))
    assert isinstance(registry.ocr_provider, TesseractOCRProvider)


def test_llm_composite_pairs_rule_prefilter_with_llm():
    composite = build_llm_text_provider(_settings())
    children = composite._providers
    prefilter = children[0]
    llm = children[1]
    assert isinstance(prefilter, HeuristicTextModerationProvider)
    assert prefilter._source is Source.RULE  # deterministic pre-filter
    assert isinstance(llm, LLMTextModerationProvider)
    # Default backend is Ollama with no fallback.
    assert isinstance(llm._primary, OllamaBackend)
    assert llm._fallback is None


def test_llm_openai_backend_falls_back_to_ollama():
    composite = build_llm_text_provider(
        _settings(llm_text_backend="openai", llm_openai_base_url="https://api.deepseek.com/v1", llm_openai_api_key="x")
    )
    llm = composite._providers[1]
    assert isinstance(llm._primary, OpenAICompatibleBackend)
    assert isinstance(llm._fallback, OllamaBackend)


def test_text_llm_name_resolves():
    registry = build_registry(_settings(text_provider="llm"))
    assert isinstance(registry.text_provider, CompositeTextModerationProvider)


def test_per_model_confidence_cap_applied():
    # The 7b model gets its configured (higher) cap...
    composite_7b = build_llm_text_provider(_settings(llm_ollama_model="qwen2.5:7b-instruct"))
    assert composite_7b._providers[1]._max_confidence == 0.85
    # ...and a model with no per-model entry falls back to the default cap.
    composite_other = build_llm_text_provider(
        _settings(llm_ollama_model="some-other-model", llm_text_max_confidence=0.6)
    )
    assert composite_other._providers[1]._max_confidence == 0.6


def test_all_mock_providers():
    registry = build_registry(
        _settings(
            text_provider="mock",
            image_provider="mock",
            ocr_provider="mock",
            vision_provider="mock",
        )
    )
    assert registry.text_provider is not None
    assert registry.image_provider is not None
    assert registry.ocr_provider is not None
    assert registry.vision_provider is not None
    assert registry.has_image_stack is True


def test_all_disabled():
    registry = build_registry(
        _settings(
            text_provider="none",
            image_provider="none",
            ocr_provider="none",
            vision_provider="none",
        )
    )
    assert registry.text_provider is None
    assert registry.has_image_stack is False


def test_unknown_provider_name_raises():
    with pytest.raises(ValueError):
        build_registry(_settings(text_provider="definitely-not-a-provider"))


def test_case_insensitive_and_whitespace():
    registry = build_registry(_settings(text_provider="  MOCK  "))
    assert registry.text_provider is not None


def test_heuristic_name_resolves_for_text_and_image():
    registry = build_registry(_settings(text_provider="heuristic", image_provider="heuristic"))
    assert isinstance(registry.text_provider, HeuristicTextModerationProvider)
    assert isinstance(registry.image_provider, HeuristicImageModerationProvider)


def test_tesseract_ocr_requires_binary_on_path(monkeypatch):
    monkeypatch.setattr("app.providers.registry.shutil.which", lambda name: None)
    with pytest.raises(ValueError):
        build_registry(_settings(ocr_provider="tesseract"))


def test_tesseract_ocr_succeeds_when_binary_present(monkeypatch):
    monkeypatch.setattr("app.providers.registry.shutil.which", lambda name: "/usr/bin/tesseract")
    registry = build_registry(_settings(ocr_provider="tesseract"))
    assert isinstance(registry.ocr_provider, TesseractOCRProvider)
