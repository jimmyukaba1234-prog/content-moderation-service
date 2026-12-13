"""Provider registry / factory.

Resolves configured provider *names* into concrete instances, so the rest of the app
never references a vendor. Supported names in this phase: "none"/"disabled" and
"mock". Unknown names raise `ValueError` (invalid configuration). Real vendor adapters
register additional names here later.
"""

from __future__ import annotations

import importlib
import shutil
from dataclasses import dataclass

from app.core.config import Settings
from app.domain.enums import Source
from app.domain.providers import (
    ImageModerationProvider,
    OCRProvider,
    TextModerationProvider,
    VisionLanguageProvider,
)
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
from app.providers.mock_image import MockImageModerationProvider
from app.providers.mock_ocr import MockOCRProvider
from app.providers.mock_text import MockTextModerationProvider
from app.providers.mock_vision import MockVisionLanguageProvider
from app.providers.tesseract_ocr import TesseractOCRProvider

_DISABLED = {"none", "disabled", ""}


@dataclass
class ProviderRegistry:
    text_provider: TextModerationProvider | None = None
    image_provider: ImageModerationProvider | None = None
    ocr_provider: OCRProvider | None = None
    vision_provider: VisionLanguageProvider | None = None

    @property
    def has_image_stack(self) -> bool:
        return any(
            (self.image_provider, self.ocr_provider, self.vision_provider)
        )


def _resolve(name: str, builders: dict[str, object], slot: str):
    key = (name or "none").strip().lower()
    if key in _DISABLED:
        return None
    builder = builders.get(key)
    if builder is None:
        raise ValueError(
            f"Unknown {slot} provider '{name}'. Supported: "
            f"{['none', *builders.keys()]}."
        )
    return builder()


def build_llm_text_provider(settings: Settings) -> CompositeTextModerationProvider:
    """Compose the deterministic regex RULE pre-filter with the LLM provider.

    Primary backend per `llm_text_backend`; an OpenAI-compatible primary automatically
    falls back to local Ollama. The regex pre-filter always runs, so the text slot
    still produces deterministic findings even if the LLM is unreachable.
    """

    ollama = OllamaBackend(
        model=settings.llm_ollama_model,
        timeout_s=settings.llm_text_timeout_seconds,
        base_url=settings.llm_ollama_url,
    )
    if (settings.llm_text_backend or "ollama").strip().lower() == "openai":
        primary: OllamaBackend | OpenAICompatibleBackend = OpenAICompatibleBackend(
            model=settings.llm_openai_model,
            timeout_s=settings.llm_text_timeout_seconds,
            base_url=settings.llm_openai_base_url,
            api_key=settings.llm_openai_api_key,
        )
        fallback: OllamaBackend | None = ollama
    else:
        primary = ollama
        fallback = None

    llm = LLMTextModerationProvider(
        primary,
        fallback=fallback,
        # Cap is resolved for the PRIMARY model (per-model config, fallback default).
        max_confidence=settings.resolve_llm_max_confidence(primary.model),
        fail_mode=settings.llm_text_fail_mode,
    )
    prefilter = HeuristicTextModerationProvider(
        timeout_s=settings.provider_timeout_seconds, source=Source.RULE
    )
    return CompositeTextModerationProvider([prefilter, llm])


def _require_ml(module: str) -> None:
    """Fail fast with an actionable message if an optional ML dependency is missing."""
    if importlib.util.find_spec(module) is None:
        raise ValueError(
            f"Image provider requires the 'ml' extra ({module} not installed). "
            "Install with: pip install '.[ml]'  (heavy: torch/transformers/nudenet)."
        )


def build_image_provider(settings: Settings, stores=None):
    """Resolve the image provider name into a concrete instance.

    Names: none/disabled, mock, heuristic (structural only), phash (perceptual only),
    structural_hash (heuristic + phash, the default), falconsai, nudenet, ml
    (falconsai + nudenet). ML names fail fast if the 'ml' extra is not installed.

    `stores` (an `app.store.stores.Stores`) backs the perceptual-hash provider's
    fingerprint + known-bad lookups; pass the app-wide stores so detection is shared
    (and durable under Mongo). When omitted, a store set is built from `settings`.
    """
    name = (settings.image_provider or "none").strip().lower()
    if name in _DISABLED:
        return None
    timeout = settings.provider_timeout_seconds
    threshold = settings.image_phash_hamming_threshold

    if stores is None:
        from app.store.stores import build_stores

        stores = build_stores(settings)

    def _phash() -> PerceptualHashProvider:
        return PerceptualHashProvider(
            fingerprints=stores.fingerprints,
            known_bad=stores.known_bad,
            hamming_threshold=threshold,
            timeout_s=timeout,
        )

    def _falconsai():
        _require_ml("transformers")
        from app.providers.nsfw_falconsai import FalconsaiNsfwProvider

        return FalconsaiNsfwProvider(timeout_s=timeout)

    def _nudenet():
        _require_ml("nudenet")
        from app.providers.nsfw_nudenet import NudeNetProvider

        return NudeNetProvider(timeout_s=timeout)

    builders = {
        "mock": lambda: MockImageModerationProvider(timeout_s=timeout),
        "heuristic": lambda: HeuristicImageModerationProvider(timeout_s=timeout),
        "phash": _phash,
        "structural_hash": lambda: CompositeImageModerationProvider(
            [HeuristicImageModerationProvider(timeout_s=timeout), _phash()]
        ),
        "falconsai": _falconsai,
        "nudenet": _nudenet,
        "ml": lambda: CompositeImageModerationProvider([_falconsai(), _nudenet()]),
    }
    builder = builders.get(name)
    if builder is None:
        raise ValueError(f"Unknown image provider '{settings.image_provider}'. Supported: {['none', *builders]}.")
    return builder()


def _build_tesseract(timeout: float) -> TesseractOCRProvider:
    if shutil.which("tesseract") is None:
        raise ValueError(
            "OCR provider 'tesseract' is configured but no tesseract binary was "
            "found on PATH. Install the tesseract-ocr system package, or set "
            "OCR_PROVIDER=none/mock."
        )
    return TesseractOCRProvider(timeout_s=timeout)


def build_registry(settings: Settings, stores=None) -> ProviderRegistry:
    timeout = settings.provider_timeout_seconds

    text = _resolve(
        settings.text_provider,
        {
            "mock": lambda: MockTextModerationProvider(timeout_s=timeout),
            "heuristic": lambda: HeuristicTextModerationProvider(timeout_s=timeout),
            "llm": lambda: build_llm_text_provider(settings),
        },
        "text",
    )
    image = build_image_provider(settings, stores)
    ocr = _resolve(
        settings.ocr_provider,
        {
            "mock": lambda: MockOCRProvider(timeout_s=timeout),
            "tesseract": lambda: _build_tesseract(timeout),
        },
        "ocr",
    )
    vision = _resolve(
        settings.vision_provider,
        {"mock": lambda: MockVisionLanguageProvider(timeout_s=timeout)},
        "vision",
    )
    return ProviderRegistry(
        text_provider=text,
        image_provider=image,
        ocr_provider=ocr,
        vision_provider=vision,
    )
