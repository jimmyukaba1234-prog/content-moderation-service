"""Inbound API request models. Provider- and Marketplace-agnostic."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModerateProductRequest(BaseModel):
    """Request to moderate a product/listing.

    Only the id and a few optional hints are accepted here; the actual content is
    fetched via the ContentResolver. No Marketplace-specific fields are assumed.
    """

    product_id: str = Field(min_length=1)
    region_id: str | None = None
    policy_version: str | None = None
    metadata: dict = Field(default_factory=dict)


class ModerateMessageRequest(BaseModel):
    """Request to moderate a message before delivery (future synchronous path)."""

    text: str = Field(min_length=1)
    message_id: str | None = None
    sender_id: str | None = None
    conversation_id: str | None = None
    policy_version: str | None = None
    metadata: dict = Field(default_factory=dict)
