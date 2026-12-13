"""Composite text moderation provider.

Runs several text providers and concatenates their findings into one
`ProviderResult`. The default production stack pairs a cheap deterministic regex
pre-filter (emitting `Source.RULE` findings — real backing the policy engine can use)
with the LLM provider (`Source.AI`). The evidence aggregator later merges findings that
share a reason code, so when the regex and the model agree the combined violation
carries both sources.

Each child runs through its own guarded `.moderate()` (own timeout + error handling),
so one slow/failing child never breaks the other. Child provider/model metadata is
preserved on each finding's evidence; the composite reports a single combined model
result to the pipeline.
"""

from __future__ import annotations

from app.domain.models import ProviderResult, Violation
from app.domain.providers import TextModerationInput, TextModerationProvider
from app.providers.base import BaseTextProvider


class CompositeTextModerationProvider(BaseTextProvider):
    name = "composite-text"

    def __init__(
        self, providers: list[TextModerationProvider], *, timeout_s: float | None = None
    ) -> None:
        if not providers:
            raise ValueError("CompositeTextModerationProvider requires at least one provider.")
        # The composite runs children sequentially, so its outer guard must exceed the
        # SUM of the children's own budgets — otherwise it would cancel a slow child
        # (e.g. an LLM mid-inference) and raise instead of letting the child's own
        # fail-closed handling produce a finding.
        if timeout_s is None:
            timeout_s = sum(getattr(p, "timeout_s", 10.0) for p in providers) + 10.0
        super().__init__(timeout_s=timeout_s)
        self._providers = providers
        self.model = "+".join(getattr(p, "name", "provider") for p in providers)

    async def _moderate(self, request: TextModerationInput) -> ProviderResult:
        violations: list[Violation] = []
        for provider in self._providers:
            result = await provider.moderate(request)
            violations.extend(result.violations)
        return ProviderResult(provider=self.name, model=self.model, violations=violations)
