"""Dependency-wiring tests for app.api.deps (consistency checker + image processor)."""

from __future__ import annotations

from app.api.deps import _build_consistency_checker, _build_image_processor
from app.consistency.heuristic import HeuristicConsistencyChecker
from app.consistency.mock import MockConsistencyChecker
from app.core.config import Settings
from app.imaging.processor import ImageProcessor
from app.providers.registry import build_registry


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_consistency_checker_heuristic_name():
    checker = _build_consistency_checker(_settings(consistency_checker="heuristic"))
    assert isinstance(checker, HeuristicConsistencyChecker)


def test_consistency_checker_mock_name_still_works():
    checker = _build_consistency_checker(_settings(consistency_checker="mock"))
    assert isinstance(checker, MockConsistencyChecker)


def test_consistency_checker_none_by_default_setting():
    checker = _build_consistency_checker(_settings(consistency_checker="none"))
    assert checker is None


def test_consistency_checker_unknown_name_raises():
    import pytest

    with pytest.raises(ValueError):
        _build_consistency_checker(_settings(consistency_checker="not-a-real-checker"))


def test_image_processor_built_when_image_stack_enabled():
    settings = _settings(image_provider="heuristic")
    registry = build_registry(settings)
    processor = _build_image_processor(settings, registry)
    assert isinstance(processor, ImageProcessor)


def test_image_processor_none_when_image_stack_disabled():
    settings = _settings(image_provider="none", ocr_provider="none", vision_provider="none")
    registry = build_registry(settings)
    processor = _build_image_processor(settings, registry)
    assert processor is None
