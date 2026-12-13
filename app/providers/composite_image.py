"""Composite image moderation provider.

Runs several image providers over the same image and concatenates their findings into
one `ProviderResult` — e.g. the structural heuristic + perceptual-hash default stack, or
structural + NSFW models. Each child runs through its own guarded `.moderate()` (own
timeout + error handling), and the composite's outer guard exceeds the sum of the
children's budgets so it never cancels a slow child mid-inference.
"""

from __future__ import annotations

from app.domain.models import ProviderResult, Violation
from app.domain.providers import ImageModerationInput, ImageModerationProvider
from app.providers.base import BaseImageProvider


class CompositeImageModerationProvider(BaseImageProvider):
    name = "composite-image"

    def __init__(
        self, providers: list[ImageModerationProvider], *, timeout_s: float | None = None
    ) -> None:
        if not providers:
            raise ValueError("CompositeImageModerationProvider requires at least one provider.")
        if timeout_s is None:
            timeout_s = sum(getattr(p, "timeout_s", 10.0) for p in providers) + 10.0
        super().__init__(timeout_s=timeout_s)
        self._providers = providers
        self.model = "+".join(getattr(p, "name", "provider") for p in providers)

    async def _moderate(self, request: ImageModerationInput) -> ProviderResult:
        violations: list[Violation] = []
        for provider in self._providers:
            result = await provider.moderate(request)
            violations.extend(result.violations)
        return ProviderResult(provider=self.name, model=self.model, violations=violations)
