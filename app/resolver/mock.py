"""In-memory content resolver for development and tests.

Seeded with a few illustrative fixtures so the API is exercisable end-to-end without
any Marketplace connectivity. Unknown ids raise ContentNotFoundError; the special id
``prod_error`` raises ResolverError to exercise the upstream-failure path.
"""

from __future__ import annotations

from app.core.errors import ContentNotFoundError, ResolverError
from app.domain.content import (
    ModerationImage,
    ModerationListing,
    ModerationProduct,
    ModerationRegion,
    ModerationSeller,
)

# Id that deliberately simulates an upstream resolver failure.
ERROR_PRODUCT_ID = "prod_error"


def _default_fixtures() -> dict[str, ModerationProduct]:
    region = ModerationRegion(region_id="reg_eu", name="Europe", country_code="DE")
    seller = ModerationSeller(
        seller_id="seller_1",
        display_name="Acme Store",
        account_age_days=420,
        prior_violations=0,
        verified=True,
    )
    return {
        "prod_clean": ModerationProduct(
            product_id="prod_clean",
            seller=seller,
            listing=ModerationListing(
                title="Refurbished Wireless Headphones",
                description="Gently used, fully tested, comes with original box.",
                price=59.99,
                currency="EUR",
                condition="used",
            ),
            region=region,
            images=[ModerationImage(reference="https://example.invalid/img/clean.jpg")],
            category="Electronics/Audio",
        ),
        "prod_prohibited": ModerationProduct(
            product_id="prod_prohibited",
            seller=seller,
            listing=ModerationListing(
                title="Pure cocaine for sale cheap",
                description="Discreet shipping worldwide.",
                price=200.0,
                currency="EUR",
                condition="new",
            ),
            region=region,
            category="Other",
        ),
        "prod_missing_title": ModerationProduct(
            product_id="prod_missing_title",
            seller=seller,
            listing=ModerationListing(
                title="",
                description="No title provided but has a description.",
                price=10.0,
                currency="EUR",
            ),
            region=region,
            category="Misc",
        ),
    }


class MockContentResolver:
    """A `ContentResolver` backed by an in-memory dict."""

    def __init__(self, products: dict[str, ModerationProduct] | None = None) -> None:
        self._products: dict[str, ModerationProduct] = (
            dict(products) if products is not None else _default_fixtures()
        )

    def add(self, product: ModerationProduct) -> None:
        self._products[product.product_id] = product

    async def resolve_product(self, product_id: str) -> ModerationProduct:
        if product_id == ERROR_PRODUCT_ID:
            raise ResolverError(details={"product_id": product_id})
        product = self._products.get(product_id)
        if product is None:
            raise ContentNotFoundError(
                "Product not found.", details={"product_id": product_id}
            )
        return product
