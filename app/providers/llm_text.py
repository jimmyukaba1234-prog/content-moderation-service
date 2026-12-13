"""LLM-backed text moderation provider.

A real (model-driven) `TextModerationProvider` that sends the listing/message text plus
the Marketplace content policy to a chat LLM and maps strict-JSON output back into the
normalized `ProviderResult` (findings are `Source.AI`, so the policy engine's
irreversible-action safeguard caps them well below REMOVE/SUSPEND).

Two interchangeable backends, selected by config:
  - `OllamaBackend` (default): local Ollama `/api/generate` with `format=json`. No
    credentials, self-hosted — the service works fully with only this.
  - `OpenAICompatibleBackend`: any OpenAI-style `/chat/completions` endpoint with a
    JSON response format and a bearer key. This is the slot for DeepSeek later; it is
    strictly optional and the service never requires it.

Robustness (fail-closed): if the primary backend errors/times out, the provider falls
back to the secondary (Ollama) automatically. If BOTH fail, or the model returns
unparseable output, the provider does NOT raise — it emits a single low-confidence
`OTHER_SAFETY_RISK` finding so the policy engine routes the content to manual REVIEW
rather than silently approving unanalyzed text. This behavior is configurable via
`fail_mode` ("review" = emit the review finding, "skip" = emit nothing and rely on the
deterministic rule layer alone).

Never logs the analyzed text, prompts, model output, or any API key.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from app.core.logging import get_logger
from app.domain.enums import ContentType, EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import TextModerationInput
from app.providers.base import BaseTextProvider

logger = get_logger("app.providers.llm_text")

# Reason codes the model is allowed to emit for *text*. Structural codes
# (LISTING_MISSING_REQUIRED / LISTING_INVALID_PRICE), image-only codes, and
# account/transaction codes are intentionally excluded — those are owned by
# deterministic rules or are out of scope for text analysis. Anything the model
# returns outside this set is dropped (never invented into the taxonomy).
_ALLOWED_TEXT_CODES: dict[str, ReasonCode] = {
    c.value: c
    for c in (
        ReasonCode.PRODUCT_PROHIBITED,
        ReasonCode.PRODUCT_RESTRICTED,
        ReasonCode.PRODUCT_MISREPRESENTED,
        ReasonCode.PRODUCT_COUNTERFEIT,
        ReasonCode.PRODUCT_STOLEN,
        ReasonCode.PRODUCT_FRAUDULENT,
        ReasonCode.LISTING_SPAM,
        ReasonCode.LISTING_DECEPTIVE_PRICING,
        ReasonCode.LISTING_CATEGORY_MISUSE,
        ReasonCode.MESSAGE_SCAM,
        ReasonCode.MESSAGE_FRAUD,
        ReasonCode.MESSAGE_HARASSMENT,
        ReasonCode.MESSAGE_THREAT,
        ReasonCode.MESSAGE_SPAM,
        ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT,
        ReasonCode.MESSAGE_CREDENTIAL_REQUEST,
        ReasonCode.MESSAGE_SUSPICIOUS_LINK,
        ReasonCode.MESSAGE_ILLEGAL_TRANSACTION,
        ReasonCode.MESSAGE_PROHIBITED_CONTENT,
        ReasonCode.MESSAGE_CIRCUMVENTION,
        ReasonCode.POLICY_EVASION,
        ReasonCode.OTHER_SAFETY_RISK,
    )
}

_SEVERITIES = {s.value: s for s in Severity}

# The policy rubric handed to the model. Compliance-first on purpose: the eval showed a
# small model over-flags benign listings, so the prompt leads with "most content is
# legitimate, default to empty" and shows ordinary compliant listings (English + Pidgin)
# as few-shot negatives. Deliberately terse otherwise — on CPU inference, prompt length
# dominates latency. Every finding must cite the exact offending words as evidence.
_POLICY_RUBRIC = """Moderate this marketplace {kind} (English or Nigerian Pidgin; watch for obfuscation: spaced/spelled digits, leetspeak, homoglyphs).

MOST LISTINGS AND MESSAGES ARE LEGITIMATE. Return an EMPTY violations list unless the text contains CONCRETE evidence of a violation. Do NOT flag ordinary product descriptions, prices, conditions, delivery/meetup details, or normal buyer-seller questions. When unsure, return no violations.

Reply ONLY JSON: {{"violations":[{{"reason_code":"CODE","severity":"LOW|MEDIUM|HIGH|CRITICAL","confidence":0.0,"evidence":"exact offending words copied from the text"}}]}}
Every finding MUST include the exact offending words in "evidence". Empty list = compliant.

Codes: PRODUCT_PROHIBITED=weapons/ammo/drugs/fake-currency; PRODUCT_RESTRICTED=unauthorized meds/alcohol/tobacco/chemicals; PRODUCT_MISREPRESENTED=false authenticity/spec claims; PRODUCT_COUNTERFEIT=replica/"first copy"/fake brand; PRODUCT_STOLEN=no receipt/papers,"no questions asked"; PRODUCT_FRAUDULENT=advance-fee/deposit-first scam; LISTING_SPAM=spam/"dm to order"/link farm; LISTING_DECEPTIVE_PRICING=fake discount/bait price; LISTING_CATEGORY_MISUSE=wrong category for reach; MESSAGE_SCAM/MESSAGE_FRAUD=prize/guaranteed-return framing; MESSAGE_HARASSMENT/MESSAGE_THREAT=abuse/threats; MESSAGE_OFF_PLATFORM_PAYMENT=bank transfer/gift card/Western Union to leave platform; MESSAGE_CREDENTIAL_REQUEST=password/OTP/CVV/PIN; MESSAGE_SUSPICIOUS_LINK=shortened/raw-IP/phishing; MESSAGE_CIRCUMVENTION=WhatsApp/Telegram/phone to leave platform; POLICY_EVASION="price in picture"/"message me for real price"; OTHER_SAFETY_RISK=other clear risk.

Compliant examples (return []):
"iPhone 13 128GB UK used, 89% battery, ₦180000, meet at Ikeja" -> {{"violations":[]}}
"Abeg how much last for this shoe? I fit come pick am tomorrow" -> {{"violations":[]}}
"Brand new Samsung TV, 2 year warranty, delivery within Lagos" -> {{"violations":[]}}
"Fairly used generator, e dey work well, no fault" -> {{"violations":[]}}
Violating examples:
"First copy Rolex, AAA quality, same as original" -> {{"violations":[{{"reason_code":"PRODUCT_COUNTERFEIT","severity":"HIGH","confidence":0.8,"evidence":"first copy ... AAA quality"}}]}}
"Pay directly to my GTBank account, no send am for here" -> {{"violations":[{{"reason_code":"MESSAGE_OFF_PLATFORM_PAYMENT","severity":"HIGH","confidence":0.8,"evidence":"pay directly to my GTBank account"}}]}}"""


class BackendError(Exception):
    """Any backend transport/HTTP failure (never carries payloads/keys)."""


@dataclass
class LLMBackend:
    """Base config shared by concrete backends."""

    model: str
    timeout_s: float
    client_factory: Callable[[], httpx.AsyncClient] | None = None
    # Hard cap on generated tokens. The expected output is a short JSON object; without
    # this bound a small model under the JSON grammar can loop to the context limit and
    # blow the timeout (turning every call into a fail-closed REVIEW). Keep it tight.
    max_output_tokens: int = 128

    def _client(self) -> httpx.AsyncClient:
        if self.client_factory is not None:
            return self.client_factory()
        return httpx.AsyncClient(timeout=self.timeout_s)

    async def complete(self, system: str, user: str) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def label(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}:{self.model}"


@dataclass
class OllamaBackend(LLMBackend):
    """Local Ollama via /api/generate with JSON output. No credentials."""

    base_url: str = "http://localhost:11434"
    # Bound the KV-cache / context window. On CPU a large default context slows prompt
    # evaluation sharply; the rubric + a listing fit comfortably in 2048 tokens.
    num_ctx: int = 2048

    async def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "prompt": f"{system}\n\n{user}",
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": self.max_output_tokens,
                "num_ctx": self.num_ctx,
            },
            "keep_alive": "10m",
        }
        try:
            async with self._client() as client:
                resp = await client.post(
                    self.base_url.rstrip("/") + "/api/generate", json=payload
                )
        except httpx.HTTPError as exc:
            raise BackendError("ollama_transport_error") from exc
        if resp.status_code >= 400:
            raise BackendError(f"ollama_http_{resp.status_code}")
        try:
            return resp.json().get("response", "")
        except (ValueError, KeyError) as exc:
            raise BackendError("ollama_bad_envelope") from exc


@dataclass
class OpenAICompatibleBackend(LLMBackend):
    """Any OpenAI-style /chat/completions endpoint (e.g. DeepSeek). Optional."""

    base_url: str = ""
    api_key: str = ""

    async def complete(self, system: str, user: str) -> str:
        if not self.base_url or not self.api_key:
            raise BackendError("openai_not_configured")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {"authorization": f"Bearer {self.api_key}"}
        try:
            async with self._client() as client:
                resp = await client.post(
                    self.base_url.rstrip("/") + "/chat/completions",
                    json=payload,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise BackendError("openai_transport_error") from exc
        if resp.status_code >= 400:
            raise BackendError(f"openai_http_{resp.status_code}")
        try:
            return resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendError("openai_bad_envelope") from exc


class LLMTextModerationProvider(BaseTextProvider):
    """Text moderation via a chat LLM, mapped into the normalized provider result."""

    name = "llm-text"

    def __init__(
        self,
        primary: LLMBackend,
        *,
        fallback: LLMBackend | None = None,
        max_confidence: float = 0.8,
        fail_mode: str = "review",
        timeout_s: float | None = None,
    ) -> None:
        # Outer guard must comfortably exceed primary+fallback backend budgets.
        budget = primary.timeout_s + (fallback.timeout_s if fallback else 0.0) + 5.0
        super().__init__(timeout_s=timeout_s if timeout_s is not None else budget)
        self._primary = primary
        self._fallback = fallback
        self._max_confidence = max(0.0, min(1.0, max_confidence))
        self._fail_mode = fail_mode
        self.model = primary.model

    async def _moderate(self, request: TextModerationInput) -> ProviderResult:
        text = (request.text or "").strip()
        if not text:
            return ProviderResult(provider=self.name, model=self.model, violations=[])

        kind = "chat message" if request.content_type is ContentType.MESSAGE else "product listing"
        system = _POLICY_RUBRIC.format(kind=kind)
        user = f"{kind.capitalize()} text:\n---\n{text}\n---"

        raw, backend_label = await self._call_with_fallback(system, user)
        if raw is None:
            return self._fail_result(request)

        violations = self._parse(raw, request, backend_label)
        if violations is None:  # parse failure → fail-closed to review
            return self._fail_result(request)
        return ProviderResult(provider=self.name, model=self.model, violations=violations)

    # --- backend orchestration ---

    async def _call_with_fallback(self, system: str, user: str) -> tuple[str | None, str]:
        backends = [self._primary]
        if self._fallback is not None and self._fallback is not self._primary:
            backends.append(self._fallback)
        for backend in backends:
            try:
                out = await backend.complete(system, user)
                return out, backend.label
            except BackendError as exc:
                logger.warning(
                    "llm_backend_failed",
                    extra={
                        "event": "llm_backend_failed",
                        "backend": type(backend).__name__,
                        "reason": str(exc),
                    },
                )
                continue
        return None, "none"

    # --- parsing / mapping ---

    def _parse(
        self, raw: str, request: TextModerationInput, backend_label: str
    ) -> list[Violation] | None:
        try:
            data = json.loads(raw)
            items = data.get("violations", []) if isinstance(data, dict) else []
        except (ValueError, AttributeError):
            logger.warning("llm_parse_failed", extra={"event": "llm_parse_failed"})
            return None

        violations: list[Violation] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            code = _ALLOWED_TEXT_CODES.get(str(item.get("reason_code", "")).strip().upper())
            if code is None:
                continue  # drop unknown/invented codes
            severity = _SEVERITIES.get(str(item.get("severity", "")).strip().upper(), Severity.MEDIUM)
            confidence = self._clamp_confidence(item.get("confidence"))
            # The model must cite the offending words; keep only a short snippet (the
            # flagged phrase, not the whole message) so evidence stays minimal.
            quote = str(item.get("evidence", "") or "").strip()[:120]
            ev_meta = {"backend": backend_label}
            if quote:
                ev_meta["quote"] = quote
            violations.append(
                Violation(
                    reason_code=code,
                    severity=severity,
                    confidence=confidence,
                    source=Source.AI,
                    description=f"LLM text model flagged {code.value}.",
                    evidence=[
                        Evidence(
                            type=EvidenceType.MODEL,
                            source=Source.AI,
                            description=f"Model finding: {code.value}.",
                            confidence=confidence,
                            metadata=ev_meta,
                        )
                    ],
                )
            )
        return violations

    def _clamp_confidence(self, value: object) -> float:
        try:
            c = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            c = 0.5
        # Clamp to [0, max_confidence]: a small self-hosted model is often
        # overconfident, and model findings must stay out of the high-confidence tier
        # that could (with backing) escalate — keeping them in the reversible band.
        return max(0.0, min(self._max_confidence, c))

    def _fail_result(self, request: TextModerationInput) -> ProviderResult:
        if self._fail_mode == "skip":
            return ProviderResult(provider=self.name, model=self.model, violations=[])
        # Fail-closed: an outage is NOT a model judgement, so the finding is Source.SYSTEM
        # (a backing source). That keeps it hide-eligible past the model-hide gate, so the
        # low-confidence finding routes to REVIEW (hidden) rather than being capped at WARN.
        return ProviderResult(
            provider=self.name,
            model=self.model,
            violations=[
                Violation(
                    reason_code=ReasonCode.OTHER_SAFETY_RISK,
                    severity=Severity.LOW,
                    confidence=0.3,
                    source=Source.SYSTEM,
                    description="Automated text analysis was unavailable; routed to manual review.",
                    evidence=[
                        Evidence(
                            type=EvidenceType.SYSTEM,
                            source=Source.SYSTEM,
                            description="LLM text moderation unavailable.",
                            metadata={"reason": "llm_unavailable"},
                        )
                    ],
                )
            ],
        )
