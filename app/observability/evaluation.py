"""Evaluation hooks.

Extracts a flat, measurable record from a `ModerationResult` so future benchmarking
can compare provider/model outputs against decisions without a heavy ML platform.
Contains only non-sensitive fields (codes, decisions, latencies, provider names).
"""

from __future__ import annotations

from typing import Any

from app.domain.models import ModerationResult


def evaluation_record(result: ModerationResult) -> dict[str, Any]:
    """A benchmarking-friendly summary of a moderation result."""

    return {
        "moderation_id": result.moderation_id,
        "decision": result.decision.value,
        "severity": result.severity.value,
        "confidence": result.confidence,
        "policy_version": result.policy_version,
        "reason_codes": [v.reason_code.value for v in result.violations],
        "created_at": result.created_at.isoformat() if result.created_at else None,
        "models": [
            {
                "provider": m.provider,
                "model": m.model,
                "model_version": m.model_version,
                "latency_ms": m.latency_ms,
            }
            for m in result.model_results
        ],
    }
