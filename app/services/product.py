"""Product moderation service.

Resolves content via the injected `ContentResolver`, builds a `RuleContext`, and runs
the pipeline. Uses the mock resolver in this phase; a real Marketplace resolver drops in
without any change here.
"""

from __future__ import annotations

from app.domain.content import RuleContext
from app.domain.enums import ContentType
from app.domain.models import ModerationResult
from app.domain.requests import ModerateProductRequest
from app.pipeline.pipeline import ModerationPipeline
from app.resolver.base import ContentResolver


class ProductModerationService:
    def __init__(self, resolver: ContentResolver, pipeline: ModerationPipeline) -> None:
        self._resolver = resolver
        self._pipeline = pipeline

    async def moderate(self, request: ModerateProductRequest) -> ModerationResult:
        product = await self._resolver.resolve_product(request.product_id)
        context = RuleContext(
            content_type=ContentType.PRODUCT,
            text_fields={
                "title": product.listing.title or "",
                "description": product.listing.description or "",
            },
            product=product,
        )
        return await self._pipeline.run(context, policy_version=request.policy_version)
