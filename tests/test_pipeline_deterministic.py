"""deterministic_only pipeline mode (item 5: the fast rules-only pre-delivery pass)."""

from __future__ import annotations

import asyncio

from app.domain.content import ModerationMessage, RuleContext
from app.domain.enums import ContentType, ReasonCode, Severity, Source
from app.domain.models import ProviderResult, Violation
from app.domain.providers import TextModerationInput
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import PolicyEngine
from app.providers.base import BaseTextProvider
from app.rules.base import RuleEngine
from app.rules.contact_rules import default_contact_rules
from app.rules.message_rules import default_message_rules


class _RecordingText(BaseTextProvider):
    name = "recording-text"

    def __init__(self) -> None:
        super().__init__(timeout_s=5.0)
        self.calls: list[str] = []

    async def _moderate(self, request: TextModerationInput) -> ProviderResult:
        self.calls.append(request.text)
        return ProviderResult(
            provider=self.name,
            violations=[
                Violation(
                    reason_code=ReasonCode.MESSAGE_SCAM,
                    severity=Severity.HIGH,
                    confidence=0.95,
                    source=Source.AI,
                )
            ],
        )


def _pipeline(text_provider):
    return ModerationPipeline(
        RuleEngine(default_message_rules() + default_contact_rules()),
        EvidenceAggregator(),
        PolicyEngine(),
        text_provider=text_provider,
    )


def _ctx(body: str) -> RuleContext:
    return RuleContext(
        content_type=ContentType.MESSAGE, text_fields={"body": body}, message=ModerationMessage(body=body)
    )


def test_deterministic_only_skips_the_model_but_rules_fire():
    text = _RecordingText()
    pipe = _pipeline(text)
    # A credential-request message: the deterministic RULE layer catches it.
    res = asyncio.run(pipe.run(_ctx("please send me your password and otp"), deterministic_only=True))
    assert text.calls == []  # the LLM/text provider was NOT called
    assert any(v.source is Source.RULE for v in res.violations)
    assert ReasonCode.MESSAGE_CREDENTIAL_REQUEST in {v.reason_code for v in res.violations}
    assert res.decision.value != "ALLOW"  # a RULE-backed finding can block delivery


def test_full_mode_runs_the_model():
    text = _RecordingText()
    pipe = _pipeline(text)
    res = asyncio.run(pipe.run(_ctx("hello is this available")))
    assert text.calls  # the model WAS called in full mode
    assert ReasonCode.MESSAGE_SCAM in {v.reason_code for v in res.violations}


def test_deterministic_only_clean_message_allows():
    text = _RecordingText()
    pipe = _pipeline(text)
    res = asyncio.run(pipe.run(_ctx("hello, is the fridge still available?"), deterministic_only=True))
    assert text.calls == []
    assert res.decision.value == "ALLOW"  # no rule hit, model skipped -> delivered
