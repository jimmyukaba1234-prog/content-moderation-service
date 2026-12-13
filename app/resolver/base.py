"""Content resolver interface.

The resolver is the single seam between the moderation core and the outside world
(Marketplace). Implementations turn an opaque id into a normalized `ModerationProduct`.
Phase 2A ships only a mock; a real `MarketplaceContentResolver` will implement the same
Protocol later and drop in without any pipeline change.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.content import ModerationProduct


@runtime_checkable
class ContentResolver(Protocol):
    async def resolve_product(self, product_id: str) -> ModerationProduct:
        """Resolve a product id to normalized moderation content.

        Implementations should raise `ContentNotFoundError` when the id is unknown
        and `ResolverError` on upstream failure.
        """
        ...
