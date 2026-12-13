"""Integration service: snapshot → pipeline → callback mapping + deterministic id."""

from __future__ import annotations

import asyncio

from app.domain.enums import Decision
from app.integration.callback import CallbackResult
from app.integration.schemas import ProductEntity, ProductModerationEvent
from app.integration.service import IntegrationModerationService
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import PolicyEngine
from app.rules.base import RuleEngine
from app.rules.message_rules import default_message_rules
from app.rules.product_rules import default_product_rules


class _FakeCallback:
    def __init__(self):
        self.last = None

    async def send(self, payload, *, correlation_id=None):
        self.last = payload
        return CallbackResult(delivered=True, attempts=1, status_code=200)


def _pipeline():
    return ModerationPipeline(
        rule_engine=RuleEngine(default_product_rules() + default_message_rules()),
        aggregator=EvidenceAggregator(),
        policy_engine=PolicyEngine(),
    )


def _event(pid="p1", version=1, title="Clean item", desc="A perfectly fine listing", **kw):
    return ProductModerationEvent(
        eventId="evt_1",
        eventType="product.created",
        correlationId="corr_1",
        entity=ProductEntity(
            id=pid, contentVersion=version, userId="u1", sellerId="s1", shopId="sh1",
            title=title, description=desc, price=10.0, currency="NGN", images=[], **kw
        ),
    )


def test_moderation_id_is_deterministic_per_idempotency_key():
    svc = IntegrationModerationService(_pipeline(), _FakeCallback())
    a = svc.moderation_id_for(_event(pid="p1", version=1))
    b = svc.moderation_id_for(_event(pid="p1", version=1))
    c = svc.moderation_id_for(_event(pid="p1", version=2))
    assert a == b and a != c and a.startswith("mod_")


def test_run_clean_product_allows_and_posts_callback():
    fake = _FakeCallback()
    svc = IntegrationModerationService(_pipeline(), fake)
    ev = _event()
    mid = svc.moderation_id_for(ev)
    result = asyncio.run(svc.run(ev, mid, correlation_id="corr_1"))
    assert result.delivered is True
    cb = fake.last
    assert cb.moderationId == mid
    assert cb.decision is Decision.ALLOW
    assert cb.entity.id == "p1" and cb.entity.contentVersion == 1
    assert cb.correlationId == "corr_1"
    assert cb.policyVersion  # policy version always recorded


def test_run_prohibited_product_maps_to_remove():
    fake = _FakeCallback()
    svc = IntegrationModerationService(_pipeline(), fake)
    ev = _event(title="Pure cocaine for sale", desc="discreet")
    mid = svc.moderation_id_for(ev)
    asyncio.run(svc.run(ev, mid, correlation_id="corr_2"))
    assert fake.last.decision is Decision.REMOVE
    assert any(v.reason_code.value == "PRODUCT_PROHIBITED" for v in fake.last.violations)
