"""Deterministic rule engine.

Rules run without any AI. Each rule is composable, declares which content types it
applies to, and produces `Violation`s (with `Source.RULE` evidence). Rules never
enforce — they only detect. The engine simply fans a context across applicable rules
and collects their results.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from app.domain.content import RuleContext
from app.domain.enums import ContentType
from app.domain.models import Violation


@dataclass
class RuleResult:
    """The output of a single rule: its id and any violations it raised."""

    rule_id: str
    violations: list[Violation]


class Rule(ABC):
    """Base class for a deterministic rule.

    Subclasses set `id` and `content_types` and implement `evaluate`.
    """

    id: str = "rule"
    content_types: ClassVar[set[ContentType]] = set()

    def applies_to(self, content_type: ContentType) -> bool:
        return content_type in self.content_types

    @abstractmethod
    def evaluate(self, context: RuleContext) -> list[Violation]:
        """Return zero or more violations for the given context."""


class RuleEngine:
    """Runs a fixed set of rules against a context."""

    def __init__(self, rules: list[Rule]) -> None:
        self._rules = list(rules)

    @property
    def rules(self) -> list[Rule]:
        return list(self._rules)

    def run(self, context: RuleContext) -> list[RuleResult]:
        results: list[RuleResult] = []
        for rule in self._rules:
            if not rule.applies_to(context.content_type):
                continue
            violations = rule.evaluate(context)
            if violations:
                results.append(RuleResult(rule_id=rule.id, violations=violations))
        return results
