"""Domain enums — the shared vocabulary of the moderation system.

These are contracts only. No decision, scoring, or enforcement logic lives here.
Values are strings so they serialize cleanly over the API and stay stable across
services. Reason codes are intentionally extensible: adding a member must never
change enforcement behavior on its own (behavior lives in the policy engine).
"""

from __future__ import annotations

from enum import Enum


class Decision(str, Enum):
    """Possible moderation outcomes.

    The moderation *service* only ever *reports* a decision. Acting on it
    (restricting, suspending, removing) belongs to Marketplace's enforcement layer in a
    later phase — never to this service.
    """

    ALLOW = "ALLOW"
    WARN = "WARN"
    HOLD = "HOLD"
    REVIEW = "REVIEW"
    REMOVE = "REMOVE"
    RESTRICT = "RESTRICT"
    SUSPEND = "SUSPEND"


class Severity(str, Enum):
    """Severity of a detected violation or an overall result."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Source(str, Enum):
    """Origin of a signal, violation, or piece of evidence."""

    RULE = "RULE"
    AI = "AI"
    USER_REPORT = "USER_REPORT"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    SYSTEM = "SYSTEM"


class EvidenceType(str, Enum):
    """The kind of artifact a piece of evidence represents."""

    TEXT = "TEXT"
    IMAGE = "IMAGE"
    OCR = "OCR"
    RULE = "RULE"
    MODEL = "MODEL"
    USER_REPORT = "USER_REPORT"
    SYSTEM = "SYSTEM"


class ContentType(str, Enum):
    """The kind of content flowing through the pipeline."""

    PRODUCT = "PRODUCT"
    MESSAGE = "MESSAGE"


class Category(str, Enum):
    """High-level grouping of reason codes. Used by the policy engine to keep
    enforcement scope proportionate (e.g. remove content vs. restrict an account)."""

    PRODUCT = "PRODUCT"
    IMAGE = "IMAGE"
    LISTING = "LISTING"
    MESSAGE = "MESSAGE"
    ACCOUNT = "ACCOUNT"
    TRANSACTION = "TRANSACTION"
    GENERAL = "GENERAL"


class ReasonCode(str, Enum):
    """Structured Trust & Safety reason codes.

    Derived from the proposed Marketplace T&S policy taxonomy. Extensible: new codes may
    be added without touching enforcement logic. A handful of structural codes
    (e.g. LISTING_MISSING_REQUIRED) support deterministic rules and are marked below.
    """

    # --- Product ---
    PRODUCT_PROHIBITED = "PRODUCT_PROHIBITED"
    PRODUCT_RESTRICTED = "PRODUCT_RESTRICTED"
    PRODUCT_MISREPRESENTED = "PRODUCT_MISREPRESENTED"
    PRODUCT_COUNTERFEIT = "PRODUCT_COUNTERFEIT"
    PRODUCT_STOLEN = "PRODUCT_STOLEN"
    PRODUCT_FRAUDULENT = "PRODUCT_FRAUDULENT"

    # --- Image ---
    IMAGE_PROHIBITED = "IMAGE_PROHIBITED"
    IMAGE_MISLEADING = "IMAGE_MISLEADING"
    IMAGE_MISMATCH = "IMAGE_MISMATCH"
    IMAGE_SENSITIVE = "IMAGE_SENSITIVE"
    IMAGE_SEXUAL = "IMAGE_SEXUAL"  # severe: sexual content — hides at a lower threshold

    # --- Safety (severe; special policy handling) ---
    # Child safety always escalates (hide + human review), regardless of source/confidence.
    CHILD_SAFETY = "CHILD_SAFETY"

    # --- Listing ---
    LISTING_SPAM = "LISTING_SPAM"
    LISTING_DECEPTIVE_PRICING = "LISTING_DECEPTIVE_PRICING"
    LISTING_DUPLICATE_MANIPULATION = "LISTING_DUPLICATE_MANIPULATION"
    LISTING_CATEGORY_MISUSE = "LISTING_CATEGORY_MISUSE"
    # Structural (deterministic-rule) additions:
    LISTING_MISSING_REQUIRED = "LISTING_MISSING_REQUIRED"
    LISTING_INVALID_PRICE = "LISTING_INVALID_PRICE"

    # --- Message ---
    MESSAGE_SCAM = "MESSAGE_SCAM"
    MESSAGE_FRAUD = "MESSAGE_FRAUD"
    MESSAGE_HARASSMENT = "MESSAGE_HARASSMENT"
    MESSAGE_THREAT = "MESSAGE_THREAT"
    MESSAGE_SPAM = "MESSAGE_SPAM"
    MESSAGE_OFF_PLATFORM_PAYMENT = "MESSAGE_OFF_PLATFORM_PAYMENT"
    MESSAGE_CREDENTIAL_REQUEST = "MESSAGE_CREDENTIAL_REQUEST"
    MESSAGE_SUSPICIOUS_LINK = "MESSAGE_SUSPICIOUS_LINK"
    MESSAGE_ILLEGAL_TRANSACTION = "MESSAGE_ILLEGAL_TRANSACTION"
    MESSAGE_PROHIBITED_CONTENT = "MESSAGE_PROHIBITED_CONTENT"
    MESSAGE_CIRCUMVENTION = "MESSAGE_CIRCUMVENTION"

    # --- General ---
    POLICY_EVASION = "POLICY_EVASION"
    OTHER_SAFETY_RISK = "OTHER_SAFETY_RISK"

    # NOTE: Account (ACCOUNT_*), Transaction (PAYMENT_FRAUD/TRANSACTION_*/DELIVERY_FRAUD),
    # and REPEATED_VIOLATION codes were moved to docs/PLANNED_CODES.md — they have no
    # producer yet and activate with Phase 5 enforcement/risk-escalation. The policy
    # engine's account/transaction -> SUSPEND branch is kept but dormant until then.
