"""Deterministic rule engine tests."""

from __future__ import annotations

from app.domain.content import (
    ModerationListing,
    ModerationProduct,
    ModerationSeller,
    RuleContext,
)
from app.domain.enums import ContentType, ReasonCode
from app.rules.base import RuleEngine
from app.rules.message_rules import default_message_rules
from app.rules.product_rules import default_product_rules


def _product_context(title="A title", description="A description", price=10.0):
    product = ModerationProduct(
        product_id="p1",
        seller=ModerationSeller(seller_id="s1"),
        listing=ModerationListing(title=title, description=description, price=price),
    )
    return RuleContext(
        content_type=ContentType.PRODUCT,
        text_fields={"title": title or "", "description": description or ""},
        product=product,
    )


def _message_context(text: str):
    return RuleContext(content_type=ContentType.MESSAGE, text_fields={"body": text})


def _codes(engine, ctx):
    return {v.reason_code for rr in engine.run(ctx) for v in rr.violations}


def test_clean_product_has_no_violations():
    engine = RuleEngine(default_product_rules())
    assert _codes(engine, _product_context()) == set()


def test_prohibited_term_detected():
    engine = RuleEngine(default_product_rules())
    ctx = _product_context(title="Pure cocaine for sale", description="cheap")
    assert ReasonCode.PRODUCT_PROHIBITED in _codes(engine, ctx)


def test_missing_required_content():
    engine = RuleEngine(default_product_rules())
    ctx = _product_context(title="", description="only description")
    assert ReasonCode.LISTING_MISSING_REQUIRED in _codes(engine, ctx)


def test_invalid_price():
    engine = RuleEngine(default_product_rules())
    ctx = _product_context(price=0)
    assert ReasonCode.LISTING_INVALID_PRICE in _codes(engine, ctx)


def test_credential_request_message():
    engine = RuleEngine(default_message_rules())
    ctx = _message_context("please send me your password and the otp")
    assert ReasonCode.MESSAGE_CREDENTIAL_REQUEST in _codes(engine, ctx)


def test_off_platform_payment_message():
    engine = RuleEngine(default_message_rules())
    ctx = _message_context("let's just pay outside the app via western union")
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in _codes(engine, ctx)


def test_suspicious_link_message():
    engine = RuleEngine(default_message_rules())
    ctx = _message_context("check this http://bit.ly/abcd now")
    assert ReasonCode.MESSAGE_SUSPICIOUS_LINK in _codes(engine, ctx)


def test_clean_message_has_no_violations():
    engine = RuleEngine(default_message_rules())
    assert _codes(engine, _message_context("hi, is this still available?")) == set()


def test_multiple_findings_in_one_message():
    engine = RuleEngine(default_message_rules())
    ctx = _message_context(
        "you have won! send your password and pay via gift cards at http://bit.ly/x"
    )
    codes = _codes(engine, ctx)
    assert ReasonCode.MESSAGE_CREDENTIAL_REQUEST in codes
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes
    assert ReasonCode.MESSAGE_SUSPICIOUS_LINK in codes
    assert ReasonCode.MESSAGE_SCAM in codes


def test_rules_only_run_for_matching_content_type():
    # Product rules must not fire on a message context and vice versa.
    product_engine = RuleEngine(default_product_rules())
    assert product_engine.run(_message_context("your password please")) == []
