"""Configuration tests: defaults and environment overrides."""

from __future__ import annotations

from app.core.config import Settings, get_settings


def test_defaults():
    settings = Settings(_env_file=None)
    assert settings.app_name == "content-moderation-service"
    assert settings.environment == "development"
    assert settings.port == 8000
    assert settings.debug is False
    # Reserved future values are unset in Phase 1.
    assert settings.marketplace_api_url is None
    assert settings.internal_api_key is None


def test_env_override(monkeypatch):
    monkeypatch.setenv("PORT", "9001")
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DEBUG", "true")
    settings = Settings(_env_file=None)
    assert settings.port == 9001
    assert settings.environment == "production"
    assert settings.debug is True
    assert settings.is_production is True


def test_get_settings_is_cached():
    a = get_settings()
    b = get_settings()
    assert a is b
