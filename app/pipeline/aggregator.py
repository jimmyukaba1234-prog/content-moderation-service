"""Evidence aggregation.

Combines violations from all sources (rules + any AI providers) into a normalized
set. Violations sharing a reason code are merged: the highest severity/confidence
wins, their evidence is concatenated, and the set of contributing sources is
preserved (so the policy engine can tell whether a deterministic/human signal backs
an AI one). The aggregator makes NO enforcement decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.enums import Severity
from app.domain.models import Evidence, Violation

SEVERITY_ORDER: dict[Severity, int] = {
    Severity.LOW: 0,
    Severity.MEDIUM: 1,
    Severity.HIGH: 2,
    Severity.CRITICAL: 3,
}


@dataclass
class AggregatedEvidence:
    violations: list[Violation] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)


class EvidenceAggregator:
    def aggregate(self, violations: list[Violation]) -> AggregatedEvidence:
        merged: dict[str, Violation] = {}
        all_evidence: list[Evidence] = []

        for v in violations:
            all_evidence.extend(v.evidence)
            key = v.reason_code.value
            existing = merged.get(key)
            if existing is None:
                merged[key] = v.model_copy(
                    deep=True,
                    update={"contributing_sources": sorted(v.sources(), key=lambda s: s.value)},
                )
                continue
            merged[key] = self._merge(existing, v)

        ordered = sorted(
            merged.values(),
            key=lambda x: (SEVERITY_ORDER[x.severity], x.confidence),
            reverse=True,
        )
        return AggregatedEvidence(violations=ordered, evidence=all_evidence)

    @staticmethod
    def _merge(a: Violation, b: Violation) -> Violation:
        """Merge two violations with the same reason code."""

        # Winner (higher severity, then confidence) supplies severity/confidence/desc.
        winner, other = (
            (a, b)
            if (SEVERITY_ORDER[a.severity], a.confidence)
            >= (SEVERITY_ORDER[b.severity], b.confidence)
            else (b, a)
        )
        sources = a.sources() | b.sources()
        return winner.model_copy(
            deep=True,
            update={
                "evidence": [*a.evidence, *b.evidence],
                "contributing_sources": sorted(sources, key=lambda s: s.value),
                "description": winner.description or other.description,
            },
        )
