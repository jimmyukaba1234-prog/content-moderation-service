"""Reason-code → category mapping and helpers.

Kept separate from the raw `ReasonCode` enum so the enum stays a pure vocabulary.
The category is used by the policy engine to keep enforcement scope proportionate
(e.g. content violations lean toward REMOVE; account/transaction violations toward
account-level RESTRICT/SUSPEND).
"""

from __future__ import annotations

from app.domain.enums import Category, ReasonCode

REASON_CATEGORIES: dict[ReasonCode, Category] = {
    # Product
    ReasonCode.PRODUCT_PROHIBITED: Category.PRODUCT,
    ReasonCode.PRODUCT_RESTRICTED: Category.PRODUCT,
    ReasonCode.PRODUCT_MISREPRESENTED: Category.PRODUCT,
    ReasonCode.PRODUCT_COUNTERFEIT: Category.PRODUCT,
    ReasonCode.PRODUCT_STOLEN: Category.PRODUCT,
    ReasonCode.PRODUCT_FRAUDULENT: Category.PRODUCT,
    # Image
    ReasonCode.IMAGE_PROHIBITED: Category.IMAGE,
    ReasonCode.IMAGE_MISLEADING: Category.IMAGE,
    ReasonCode.IMAGE_MISMATCH: Category.IMAGE,
    ReasonCode.IMAGE_SENSITIVE: Category.IMAGE,
    ReasonCode.IMAGE_SEXUAL: Category.IMAGE,
    # Listing
    ReasonCode.LISTING_SPAM: Category.LISTING,
    ReasonCode.LISTING_DECEPTIVE_PRICING: Category.LISTING,
    ReasonCode.LISTING_DUPLICATE_MANIPULATION: Category.LISTING,
    ReasonCode.LISTING_CATEGORY_MISUSE: Category.LISTING,
    ReasonCode.LISTING_MISSING_REQUIRED: Category.LISTING,
    ReasonCode.LISTING_INVALID_PRICE: Category.LISTING,
    # Message
    ReasonCode.MESSAGE_SCAM: Category.MESSAGE,
    ReasonCode.MESSAGE_FRAUD: Category.MESSAGE,
    ReasonCode.MESSAGE_HARASSMENT: Category.MESSAGE,
    ReasonCode.MESSAGE_THREAT: Category.MESSAGE,
    ReasonCode.MESSAGE_SPAM: Category.MESSAGE,
    ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT: Category.MESSAGE,
    ReasonCode.MESSAGE_CREDENTIAL_REQUEST: Category.MESSAGE,
    ReasonCode.MESSAGE_SUSPICIOUS_LINK: Category.MESSAGE,
    ReasonCode.MESSAGE_ILLEGAL_TRANSACTION: Category.MESSAGE,
    ReasonCode.MESSAGE_PROHIBITED_CONTENT: Category.MESSAGE,
    ReasonCode.MESSAGE_CIRCUMVENTION: Category.MESSAGE,
    # General
    ReasonCode.POLICY_EVASION: Category.GENERAL,
    ReasonCode.OTHER_SAFETY_RISK: Category.GENERAL,
    ReasonCode.CHILD_SAFETY: Category.GENERAL,
    # NOTE: Account/Transaction/REPEATED_VIOLATION codes moved to docs/PLANNED_CODES.md
    # (no producer yet). Category.ACCOUNT / Category.TRANSACTION stay defined so the policy
    # engine's SUSPEND branch is ready when those codes get producers (Phase 5).
}


def reason_category(code: ReasonCode) -> Category:
    """Return the category for a reason code, defaulting to GENERAL."""

    return REASON_CATEGORIES.get(code, Category.GENERAL)


# Sanity guard: every reason code must be categorized. Cheap to assert at import.
_missing = [c for c in ReasonCode if c not in REASON_CATEGORIES]
if _missing:  # pragma: no cover - defensive
    raise RuntimeError(f"Uncategorized reason codes: {_missing}")
