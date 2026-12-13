"""End-to-end pipeline tests using mocks (no external calls)."""

from __future__ import annotations

import asyncio

import pytest

from app.core.errors import ProviderError
from app.domain.enums import Decision, ReasonCode, Severity, Source
from app.domain.models import ProviderResult, Violation
from app.domain.requests import ModerateMessageRequest, ModerateProductRequest
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import PolicyEngine
from app.resolver.mock import MockContentResolver
from app.rules.base import RuleEngine
from app.rules.message_rules import default_message_rules
from app.rules.product_rules import default_product_rules
from app.services.message import MessageModerationService
from app.services.product import ProductModerationService


def _rules_only_pipeline(**providers) -> ModerationPipeline:
    return ModerationPipeline(
        rule_engine=RuleEngine(default_product_rules() + default_message_rules()),
        aggregator=EvidenceAggregator(),
        policy_engine=PolicyEngine(),
        **providers,
    )


class _StubTextProvider:
    def __init__(self, result: ProviderResult) -> None:
        self._result = result

    async def moderate(self, request) -> ProviderResult:
        return self._result


class _FailingTextProvider:
    async def moderate(self, request) -> ProviderResult:
        raise RuntimeError("provider exploded")


def test_product_flow_clean_allows():
    service = ProductModerationService(MockContentResolver(), _rules_only_pipeline())
    result = asyncio.run(service.moderate(ModerateProductRequest(product_id="prod_clean")))
    assert result.decision is Decision.ALLOW
    assert result.moderation_id
    assert result.created_at is not None


def test_product_flow_prohibited_removes():
    service = ProductModerationService(MockContentResolver(), _rules_only_pipeline())
    result = asyncio.run(
        service.moderate(ModerateProductRequest(product_id="prod_prohibited"))
    )
    assert result.decision is Decision.REMOVE
    assert any(v.reason_code is ReasonCode.PRODUCT_PROHIBITED for v in result.violations)


def test_message_flow_credential_not_delivered():
    service = MessageModerationService(_rules_only_pipeline())
    resp = asyncio.run(
        service.moderate(ModerateMessageRequest(text="send me your password and otp"))
    )
    assert resp.deliver is False
    assert resp.result.decision in {Decision.HOLD, Decision.REVIEW, Decision.RESTRICT}


def test_message_flow_clean_delivered():
    service = MessageModerationService(_rules_only_pipeline())
    resp = asyncio.run(
        service.moderate(ModerateMessageRequest(text="hi, is this available?"))
    )
    assert resp.deliver is True
    assert resp.result.decision is Decision.ALLOW


def test_pipeline_uses_injected_provider_and_records_model_results():
    # AI-only critical finding => capped at REVIEW; model metadata is recorded.
    ai_result = ProviderResult(
        provider="stub",
        model="stub-1",
        violations=[
            Violation(
                reason_code=ReasonCode.PRODUCT_MISREPRESENTED,
                severity=Severity.CRITICAL,
                confidence=0.97,
                source=Source.AI,
            )
        ],
    )
    pipeline = _rules_only_pipeline(text_provider=_StubTextProvider(ai_result))
    service = ProductModerationService(MockContentResolver(), pipeline)
    result = asyncio.run(service.moderate(ModerateProductRequest(product_id="prod_clean")))
    assert result.decision is Decision.REVIEW
    assert result.model_results and result.model_results[0].provider == "stub"


def test_provider_failure_raises_provider_error():
    pipeline = _rules_only_pipeline(text_provider=_FailingTextProvider())
    service = ProductModerationService(MockContentResolver(), pipeline)
    with pytest.raises(ProviderError):
        asyncio.run(service.moderate(ModerateProductRequest(product_id="prod_clean")))
