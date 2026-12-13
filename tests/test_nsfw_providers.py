"""NSFW image provider tests — inject fake classifier/detector seams (no torch/onnx)."""

from __future__ import annotations

import asyncio

import pytest

from app.core.errors import ProviderError
from app.domain.enums import ReasonCode, Severity, Source
from app.domain.providers import ImageModerationInput
from app.providers.nsfw_falconsai import FalconsaiNsfwProvider
from app.providers.nsfw_nudenet import NudeNetProvider


def _run(coro):
    return asyncio.run(coro)


def _input(data: bytes = b"imgbytes"):
    return ImageModerationInput(reference="https://x/i.jpg", data=data)


# --- Falconsai ---


def test_falconsai_high_score_maps_to_sexual_severe():
    provider = FalconsaiNsfwProvider(classifier=lambda data: {"nsfw": 0.97, "normal": 0.03})
    result = _run(provider.moderate(_input()))
    assert len(result.violations) == 1
    v = result.violations[0]
    assert v.reason_code is ReasonCode.IMAGE_SEXUAL
    assert v.severity is Severity.HIGH
    assert v.source is Source.AI
    assert v.confidence <= 0.95  # clamped by max_confidence


def test_falconsai_mid_score_maps_to_sensitive():
    provider = FalconsaiNsfwProvider(classifier=lambda data: {"nsfw": 0.6, "normal": 0.4})
    v = _run(provider.moderate(_input())).violations[0]
    assert v.reason_code is ReasonCode.IMAGE_SENSITIVE
    assert v.severity is Severity.MEDIUM


def test_falconsai_low_score_clean():
    provider = FalconsaiNsfwProvider(classifier=lambda data: {"nsfw": 0.05, "normal": 0.95})
    assert _run(provider.moderate(_input())).violations == []


def test_falconsai_without_deps_raises_clear_error():
    # No injected seam + transformers not installed → clear ProviderError, not ImportError.
    provider = FalconsaiNsfwProvider()
    with pytest.raises(ProviderError):
        _run(provider.moderate(_input()))


# --- NudeNet ---


def test_nudenet_explicit_label_maps_to_sexual():
    provider = NudeNetProvider(
        detector=lambda data: [{"class": "FEMALE_BREAST_EXPOSED", "score": 0.9}]
    )
    v = _run(provider.moderate(_input())).violations[0]
    assert v.reason_code is ReasonCode.IMAGE_SEXUAL
    assert v.severity is Severity.HIGH
    assert v.source is Source.AI


def test_nudenet_suggestive_label_maps_to_sensitive():
    provider = NudeNetProvider(
        detector=lambda data: [{"class": "belly_exposed", "score": 0.8}]
    )
    v = _run(provider.moderate(_input())).violations[0]
    assert v.reason_code is ReasonCode.IMAGE_SENSITIVE


def test_nudenet_low_score_ignored():
    provider = NudeNetProvider(
        detector=lambda data: [{"class": "female_breast_exposed", "score": 0.2}]
    )
    assert _run(provider.moderate(_input())).violations == []


def test_nudenet_without_deps_raises_clear_error():
    provider = NudeNetProvider()
    with pytest.raises(ProviderError):
        _run(provider.moderate(_input()))
