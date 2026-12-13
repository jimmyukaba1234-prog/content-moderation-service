"""Contact / off-platform deterministic rule (ported + adapted from the WayaGram rules
layer) for the Marketplace moderation pipeline.

A single `Rule` that runs a YAML-configured regex/keyword/NUBAN rule set — plus
co-occurrence combinations — over the text AND its de-obfuscated variants (see
`normalize.build_variants`), then maps the hits to `Source.RULE` Marketplace `Violation`s.
Because findings are RULE-sourced they provide the deterministic backing the policy
engine's model-hide gate requires: an off-platform-payment phrase can hide a listing
even when the LLM says nothing, and a bare bank-account/phone number combined with a
weak off-platform intent adds up to a strong finding.

Applies to BOTH products and messages: sellers push contact/payment off-platform in
listing text just as buyers/sellers do in chat.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import yaml

from app.domain.content import RuleContext
from app.domain.enums import ContentType, EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, Violation
from app.rules.base import Rule
from app.rules.normalize import build_variants
from app.rules.nuban import find_valid_accounts

DEFAULT_RULES_PATH = Path(__file__).with_name("rules.yaml")
_FLAG_MAP = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}


@dataclass
class _Rule:
    id: str
    code: str
    kind: str  # "regex" | "keyword" | "nuban"
    confidence: float
    evidence: str
    reason_code: str | None = None
    severity: str | None = None
    regex: re.Pattern[str] | None = None
    keywords: tuple[str, ...] = ()


@dataclass
class _Combination:
    id: str
    require_all: list[tuple[str, ...]]
    emit: str
    confidence: float
    evidence: str
    reason_code: str | None = None
    severity: str | None = None


@dataclass
class _Hit:
    code: str
    confidence: float
    evidence: str
    reason_code: str | None
    severity: str | None = None


@dataclass
class _EngineResult:
    hits: list[_Hit] = field(default_factory=list)


class ContactRulesEngine:
    """YAML-driven rules over normalised text variants, with combinations."""

    def __init__(self, config: dict) -> None:
        self.version: str = config.get("version", "contact-rules-unversioned")
        self._rules = [self._build(r) for r in config.get("rules", [])]
        self._combinations = [self._build_combo(c) for c in config.get("combinations", [])]

    @staticmethod
    def _build(raw: dict) -> _Rule:
        kind = raw["type"]
        common = {
            "id": raw["id"],
            "code": raw["code"],
            "confidence": float(raw["confidence"]),
            "evidence": raw.get("evidence", ""),
            "reason_code": raw.get("reason_code"),
            "severity": raw.get("severity"),
        }
        if kind == "regex":
            flags = 0
            for f in raw.get("flags", []):
                flags |= _FLAG_MAP.get(f, 0)
            return _Rule(kind="regex", regex=re.compile(raw["pattern"], flags), **common)
        if kind == "keyword":
            return _Rule(kind="keyword", keywords=tuple(k.lower() for k in raw["keywords"]), **common)
        if kind == "nuban":
            return _Rule(kind="nuban", **common)
        raise ValueError(f"unknown rule type: {kind!r}")

    @staticmethod
    def _build_combo(raw: dict) -> _Combination:
        return _Combination(
            id=raw["id"],
            require_all=[tuple(group) for group in raw["require_all"]],
            emit=raw["emit"],
            confidence=float(raw["confidence"]),
            evidence=raw.get("evidence", ""),
            reason_code=raw.get("reason_code"),
            severity=raw.get("severity"),
        )

    def _match(self, rule: _Rule, variants: list[str], lowered: list[str]) -> bool:
        if rule.kind == "regex" and rule.regex is not None:
            return any(rule.regex.search(v) for v in variants)
        if rule.kind == "keyword":
            return any(kw in low for kw in rule.keywords for low in lowered)
        if rule.kind == "nuban":
            return any(find_valid_accounts(v) for v in variants)
        return False

    def evaluate(self, text: str) -> _EngineResult:
        variants = build_variants(text)
        lowered = [v.lower() for v in variants]
        best: dict[str, _Hit] = {}

        def _record(code: str, confidence: float, evidence: str, reason_code, severity) -> None:
            existing = best.get(code)
            if existing is None or confidence > existing.confidence:
                best[code] = _Hit(code, confidence, evidence, reason_code, severity)

        for rule in self._rules:
            if self._match(rule, variants, lowered):
                _record(rule.code, rule.confidence, rule.evidence, rule.reason_code, rule.severity)

        for combo in self._combinations:
            if all(any(code in best for code in group) for group in combo.require_all):
                _record(combo.emit, combo.confidence, combo.evidence, combo.reason_code, combo.severity)

        # Only hits that map to a Marketplace reason code become violations; intermediate
        # signals (phone number, soft intent, bank name) are combination fuel only.
        return _EngineResult(hits=[h for h in best.values() if h.reason_code])


@lru_cache
def get_contact_rules_engine() -> ContactRulesEngine:
    with open(DEFAULT_RULES_PATH) as fh:
        return ContactRulesEngine(yaml.safe_load(fh))


class ContactOffPlatformRule(Rule):
    """Deterministic off-platform contact/payment detection for products and messages."""

    id = "shared.contact_off_platform"
    content_types: ClassVar[set[ContentType]] = {ContentType.PRODUCT, ContentType.MESSAGE}

    def __init__(self, engine: ContactRulesEngine | None = None) -> None:
        self._engine = engine or get_contact_rules_engine()

    def evaluate(self, context: RuleContext) -> list[Violation]:
        text = context.combined_text
        if not text:
            return []
        violations: list[Violation] = []
        for hit in self._engine.evaluate(text).hits:
            reason_code = ReasonCode(hit.reason_code)
            severity = Severity(hit.severity) if hit.severity else Severity.MEDIUM
            violations.append(
                Violation(
                    reason_code=reason_code,
                    severity=severity,
                    confidence=hit.confidence,
                    source=Source.RULE,
                    description=hit.evidence,
                    evidence=[
                        Evidence(
                            type=EvidenceType.RULE,
                            source=Source.RULE,
                            description=hit.evidence,
                            confidence=hit.confidence,
                            metadata={"rule_version": self._engine.version, "code": hit.code},
                        )
                    ],
                )
            )
        return violations


def default_contact_rules() -> list[Rule]:
    return [ContactOffPlatformRule()]
