"""Domain / API contract models.

Pydantic models describing the *shape* of moderation data exchanged over the API and
passed between pipeline stages. These are NOT persistence models and contain NO
decision logic (that lives in the policy engine).

Fields that only become meaningful in later phases are optional, so an early-phase
producer is never forced to invent values it does not have.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import Decision, EvidenceType, ReasonCode, Severity, Source


class Evidence(BaseModel):
    """A supporting datum for a violation or overall result.

    Prefer `reference` (a pointer such as an image id or field name) over embedding
    raw sensitive content. `confidence` is separate from any severity notion.
    """

    type: EvidenceType
    source: Source
    description: str | None = Field(
        default=None, description="Human-readable, non-sensitive summary."
    )
    reference: str | None = Field(
        default=None,
        description="Pointer to the underlying content; avoid raw sensitive payloads.",
    )
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional normalized confidence."
    )
    metadata: dict = Field(default_factory=dict)


class Violation(BaseModel):
    """A single detected policy violation.

    Confidence is represented separately from severity: severity is *how bad* the
    category is, confidence is *how sure* we are. AI confidence is never treated as
    proof — the policy engine applies safeguards accordingly.
    """

    reason_code: ReasonCode
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0, description="Normalized confidence in [0, 1].")
    source: Source
    description: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    # Populated by the aggregator when violations from multiple sources are merged.
    # Empty means "just `source`". Used by the policy engine's backing safeguard.
    contributing_sources: list[Source] = Field(default_factory=list)

    def sources(self) -> set[Source]:
        """All sources that contributed to this (possibly merged) violation."""

        return set(self.contributing_sources) or {self.source}


class ProviderMetadata(BaseModel):
    """Operational metadata about a single provider call.

    Every field is optional — not all providers expose every field. Captured for
    observability and future benchmarking; never contains secrets or raw payloads.
    """

    model_config = ConfigDict(protected_namespaces=())

    provider: str
    model: str | None = None
    model_version: str | None = None
    latency_ms: float | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    created_at: datetime | None = None


class ProviderResult(BaseModel):
    """Normalized output from a single AI/model provider.

    Each concrete provider adapter is responsible for mapping its vendor-specific
    output into this shape, so the pipeline stays vendor-agnostic.
    """

    model_config = ConfigDict(protected_namespaces=())

    provider: str
    model: str | None = None
    violations: list[Violation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    metadata: ProviderMetadata | None = None
    raw: dict | None = Field(
        default=None, description="Provider-specific structured output, if retained."
    )


class OCRResult(BaseModel):
    """Text extracted from an image by an OCR provider."""

    provider: str
    reference: str | None = None
    text: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: ProviderMetadata | None = None


class ModelResult(BaseModel):
    """Provider metadata attached to a moderation result for traceability/benchmarking."""

    model_config = ConfigDict(protected_namespaces=())

    provider: str
    model: str | None = None
    model_version: str | None = None
    latency_ms: float | None = None
    created_at: datetime | None = None
    raw: dict | None = None


class ModerationResult(BaseModel):
    """The contract returned by the moderation pipeline.

    The service reports this; Marketplace's policy/enforcement layer decides what to *do*
    with it. No field here triggers an action.
    """

    model_config = ConfigDict(protected_namespaces=())

    decision: Decision
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    violations: list[Violation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)

    model_results: list[ModelResult] = Field(default_factory=list)
    policy_version: str | None = None
    moderation_id: str | None = None
    created_at: datetime | None = None
