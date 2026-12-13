"""API-level tests exercising the AI provider integration."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.deps import get_product_service
from app.main import create_app
from tests.test_pipeline_media import _media_service


def test_product_response_includes_provider_metadata(client):
    # Default app enables the offline heuristic text provider (Phase 4).
    resp = client.post("/api/v1/moderate/product", json={"product_id": "prod_clean"})
    assert resp.status_code == 200
    providers = {m["provider"] for m in resp.json()["model_results"]}
    assert "heuristic-text" in providers


def test_message_ai_flags_circumvention(client):
    resp = client.post(
        "/api/v1/moderate/message",
        json={"text": "let's move to whatsapp to finish the deal"},
    )
    assert resp.status_code == 200
    body = resp.json()
    codes = {v["reason_code"] for v in body["result"]["violations"]}
    assert "MESSAGE_CIRCUMVENTION" in codes
    # MEDIUM @ 0.6 confidence => WARN => still deliverable.
    assert body["deliver"] is True


def test_runs_without_ai_when_all_providers_disabled():
    # A registry built from an all-"none" config yields a rules-only pipeline.
    from app.core.config import Settings
    from app.pipeline.aggregator import EvidenceAggregator
    from app.pipeline.pipeline import ModerationPipeline
    from app.pipeline.policy import PolicyEngine
    from app.providers.registry import build_registry
    from app.resolver.mock import MockContentResolver
    from app.rules.base import RuleEngine
    from app.rules.message_rules import default_message_rules
    from app.rules.product_rules import default_product_rules
    from app.services.product import ProductModerationService

    settings = Settings(
        _env_file=None,
        text_provider="none",
        image_provider="none",
        ocr_provider="none",
        vision_provider="none",
    )
    registry = build_registry(settings)
    assert registry.text_provider is None and not registry.has_image_stack

    pipeline = ModerationPipeline(
        rule_engine=RuleEngine(default_product_rules() + default_message_rules()),
        aggregator=EvidenceAggregator(),
        policy_engine=PolicyEngine(),
        text_provider=registry.text_provider,
    )
    service = ProductModerationService(MockContentResolver(), pipeline)

    app = create_app()
    app.dependency_overrides[get_product_service] = lambda: service
    with TestClient(app) as c:
        resp = c.post("/api/v1/moderate/product", json={"product_id": "prod_clean"})
    assert resp.status_code == 200
    assert resp.json()["decision"] == "ALLOW"
    assert resp.json()["model_results"] == []


def test_image_pipeline_via_api_override():
    # Inject a fully-mocked media pipeline (with image/OCR/vision) through the API.
    service, _ = _media_service()
    app = create_app()
    app.dependency_overrides[get_product_service] = lambda: service
    with TestClient(app) as c:
        resp = c.post("/api/v1/moderate/product", json={"product_id": "prod_image"})
    assert resp.status_code == 200
    body = resp.json()
    # Model-only findings below the hide-threshold are capped at WARN by the precision
    # gate (flag + audit, but visible); the IMAGE_PROHIBITED finding is still reported.
    assert body["decision"] == "WARN"
    codes = {v["reason_code"] for v in body["violations"]}
    assert "IMAGE_PROHIBITED" in codes
