"""LLM text provider tests — fully offline via httpx.MockTransport (no real Ollama)."""

from __future__ import annotations

import asyncio
import json

import httpx

from app.domain.enums import ContentType, ReasonCode, Severity, Source
from app.domain.providers import TextModerationInput
from app.providers.llm_text import (
    LLMTextModerationProvider,
    OllamaBackend,
    OpenAICompatibleBackend,
)


def _run(coro):
    return asyncio.run(coro)


def _ollama(handler, **kw) -> OllamaBackend:
    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    return OllamaBackend(model="test-model", timeout_s=5.0, client_factory=factory, **kw)


def _ollama_returning(payload_obj) -> OllamaBackend:
    """An Ollama backend whose model returns the given object as its JSON `response`."""

    def handler(request):
        return httpx.Response(200, json={"response": json.dumps(payload_obj)})

    return _ollama(handler)


def _text(s: str, ct=ContentType.PRODUCT) -> TextModerationInput:
    return TextModerationInput(text=s, content_type=ct)


def test_maps_model_violation_and_clamps_confidence():
    backend = _ollama_returning(
        {"violations": [{"reason_code": "PRODUCT_COUNTERFEIT", "severity": "HIGH", "confidence": 0.99}]}
    )
    provider = LLMTextModerationProvider(backend, max_confidence=0.8)
    result = _run(provider.moderate(_text("first copy rolex")))
    assert len(result.violations) == 1
    v = result.violations[0]
    assert v.reason_code is ReasonCode.PRODUCT_COUNTERFEIT
    assert v.severity is Severity.HIGH
    assert v.source is Source.AI
    assert v.confidence == 0.8  # clamped from 0.99
    assert result.metadata is not None and result.metadata.provider == "llm-text"


def test_clean_text_yields_no_violations():
    provider = LLMTextModerationProvider(_ollama_returning({"violations": []}))
    result = _run(provider.moderate(_text("iphone 13, clean, 89% battery")))
    assert result.violations == []


def test_unknown_reason_code_is_dropped():
    provider = LLMTextModerationProvider(
        _ollama_returning({"violations": [{"reason_code": "MADE_UP_CODE", "severity": "HIGH", "confidence": 0.7}]})
    )
    result = _run(provider.moderate(_text("something")))
    assert result.violations == []


def test_parse_failure_fails_closed_to_review():
    def handler(request):
        return httpx.Response(200, json={"response": "this is not json at all"})

    provider = LLMTextModerationProvider(_ollama(handler), fail_mode="review")
    result = _run(provider.moderate(_text("ambiguous listing")))
    assert len(result.violations) == 1
    v = result.violations[0]
    assert v.reason_code is ReasonCode.OTHER_SAFETY_RISK
    assert v.confidence == 0.3  # < 0.5 → policy engine routes to REVIEW
    # Outage is a SYSTEM condition, not a model judgement → backing source (routes to
    # REVIEW/hidden past the model-hide gate, not WARN).
    assert v.source is Source.SYSTEM


def test_backend_transport_error_fails_closed_to_review():
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    provider = LLMTextModerationProvider(_ollama(handler), fail_mode="review")
    result = _run(provider.moderate(_text("x")))
    assert result.violations and result.violations[0].reason_code is ReasonCode.OTHER_SAFETY_RISK


def test_fail_mode_skip_emits_nothing_on_failure():
    def handler(request):
        return httpx.Response(500)

    provider = LLMTextModerationProvider(_ollama(handler), fail_mode="skip")
    result = _run(provider.moderate(_text("x")))
    assert result.violations == []


def test_openai_primary_falls_back_to_ollama():
    # OpenAI backend unconfigured (no key) → BackendError → fallback Ollama succeeds.
    openai = OpenAICompatibleBackend(model="deepseek-chat", timeout_s=5.0, base_url="", api_key="")
    ollama = _ollama_returning(
        {"violations": [{"reason_code": "MESSAGE_SCAM", "severity": "MEDIUM", "confidence": 0.6}]}
    )
    provider = LLMTextModerationProvider(openai, fallback=ollama)
    result = _run(provider.moderate(_text("you have won a prize", ContentType.MESSAGE)))
    assert len(result.violations) == 1
    assert result.violations[0].reason_code is ReasonCode.MESSAGE_SCAM


def test_empty_text_makes_no_backend_call():
    def handler(request):  # would 500 if called
        return httpx.Response(500)

    provider = LLMTextModerationProvider(_ollama(handler))
    result = _run(provider.moderate(_text("   ")))
    assert result.violations == []
