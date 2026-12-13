"""Normalized moderation content models.

This is the moderation service's *internal* representation of content — deliberately
NOT a mirror of any Marketplace database schema (which we do not have yet). Only fields
genuinely useful to moderation are included. When the real Marketplace API contract
arrives, a `MarketplaceContentResolver` will map Marketplace's shape onto these models; nothing
downstream needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from app.domain.enums import ContentType


class ModerationSeller(BaseModel):
    seller_id: str
    display_name: str | None = None
    account_age_days: int | None = None
    prior_violations: int = 0
    verified: bool | None = None


class ModerationImage(BaseModel):
    reference: str = Field(description="Opaque pointer (e.g. URL). Not downloaded in this phase.")
    image_id: str | None = None
    width: int | None = None
    height: int | None = None


class ModerationRegion(BaseModel):
    region_id: str
    name: str | None = None
    country_code: str | None = None


class ModerationListing(BaseModel):
    title: str | None = None
    description: str | None = None
    price: float | None = None
    currency: str | None = None
    condition: str | None = None


class ModerationProduct(BaseModel):
    product_id: str
    seller: ModerationSeller
    listing: ModerationListing
    region: ModerationRegion | None = None
    images: list[ModerationImage] = Field(default_factory=list)
    category: str | None = None
    metadata: dict = Field(default_factory=dict)


class ModerationMessage(BaseModel):
    body: str
    message_id: str | None = None
    sender_id: str | None = None
    conversation_id: str | None = None
    metadata: dict = Field(default_factory=dict)


@dataclass
class RuleContext:
    """The input a rule (and the pipeline) operates on.

    `text_fields` is the flattened, moderatable text keyed by field name (e.g.
    {"title": ..., "description": ...} or {"body": ...}). Rules that only need text
    can ignore `product`/`message`; richer rules can reach into them.
    """

    content_type: ContentType
    text_fields: dict[str, str] = field(default_factory=dict)
    product: ModerationProduct | None = None
    message: ModerationMessage | None = None

    @property
    def combined_text(self) -> str:
        return "\n".join(v for v in self.text_fields.values() if v)
