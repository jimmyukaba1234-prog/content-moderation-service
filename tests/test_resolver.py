"""Content resolver tests (mock implementation)."""

from __future__ import annotations

import asyncio

import pytest

from app.core.errors import ContentNotFoundError, ResolverError
from app.resolver.base import ContentResolver
from app.resolver.mock import MockContentResolver


def test_mock_satisfies_protocol():
    assert isinstance(MockContentResolver(), ContentResolver)


def test_resolve_known_product():
    resolver = MockContentResolver()
    product = asyncio.run(resolver.resolve_product("prod_clean"))
    assert product.product_id == "prod_clean"
    assert product.seller.seller_id
    assert product.listing.title


def test_missing_product_raises_not_found():
    resolver = MockContentResolver()
    with pytest.raises(ContentNotFoundError):
        asyncio.run(resolver.resolve_product("does_not_exist"))


def test_resolver_failure_raises_resolver_error():
    resolver = MockContentResolver()
    with pytest.raises(ResolverError):
        asyncio.run(resolver.resolve_product("prod_error"))
