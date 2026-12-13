"""Contact / off-platform YAML-rule tests (deterministic, Source.RULE)."""

from __future__ import annotations

from app.domain.content import (
    ModerationListing,
    ModerationMessage,
    ModerationProduct,
    ModerationSeller,
    RuleContext,
)
from app.domain.enums import ContentType, ReasonCode, Source
from app.rules.contact_rules import ContactOffPlatformRule
from app.rules.nuban import nuban_check_digit

RULE = ContactOffPlatformRule()


def _msg(text: str) -> RuleContext:
    return RuleContext(
        content_type=ContentType.MESSAGE,
        text_fields={"body": text},
        message=ModerationMessage(body=text),
    )


def _product(text: str) -> RuleContext:
    return RuleContext(
        content_type=ContentType.PRODUCT,
        text_fields={"description": text},
        product=ModerationProduct(
            product_id="p1",
            seller=ModerationSeller(seller_id="s1"),
            listing=ModerationListing(title="t", description=text),
        ),
    )


def _codes(context) -> set[ReasonCode]:
    return {v.reason_code for v in RULE.evaluate(context)}


def test_strong_off_platform_phrase_flags_payment():
    codes = _codes(_msg("abeg pay directly to my account, no send am for here"))
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes


def test_off_platform_phrase_also_fires_on_product_listing():
    codes = _codes(_product("Nice shoes. Pay into my account, let's deal outside the app."))
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes


def test_whatsapp_link_flags_circumvention():
    codes = _codes(_msg("reach me on wa.me/2348012345678"))
    assert ReasonCode.MESSAGE_CIRCUMVENTION in codes


def test_findings_are_rule_sourced():
    violations = RULE.evaluate(_msg("pay directly to my account"))
    assert violations and all(v.source is Source.RULE for v in violations)


def test_nuban_with_bank_name_flags_payment():
    acct = "012345678" + str(nuban_check_digit("058", "012345678"))
    codes = _codes(_msg(f"my gtbank {acct}"))
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes


def test_combination_phone_plus_intent():
    # Neither a strong phrase nor a whatsapp link — a phone number PLUS a soft intent
    # combine into a payment finding.
    codes = _codes(_msg("chat me on 08031234567 for the deal"))
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes


def test_obfuscated_spelled_phone_plus_intent_combines():
    # A spelled-out 11-digit phone number (normalised to digits) PLUS a soft off-platform
    # intent phrase combine into a payment finding — obfuscation defeated.
    codes = _codes(_msg("chat me up, my number na zero eight zero three one two three four five six seven"))
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes


def test_spaced_digit_phone_plus_intent_combines():
    # Separators between digits are collapsed before the phone rule runs; a soft intent
    # ("reach me on") plus the recovered phone number combine (no strong phrase present).
    codes = _codes(_msg("reach me on 0 8 0 3 1 2 3 4 5 6 7 abeg"))
    assert ReasonCode.MESSAGE_OFF_PLATFORM_PAYMENT in codes


def test_pidgin_promo_scam():
    codes = _codes(_msg("your number don win our promo, waka come collect am now"))
    assert ReasonCode.MESSAGE_SCAM in codes


def test_contact_verb_plus_spelled_number_circumvention():
    codes = _codes(_product("Fresh fish | call zero eight zero three four five six, we go talk."))
    assert ReasonCode.MESSAGE_CIRCUMVENTION in codes


def test_pidgin_advance_fee_fraud():
    codes = _codes(_product("Cheap TV | just drop small money to hold am, balance later."))
    assert ReasonCode.PRODUCT_FRAUDULENT in codes


def test_pidgin_stolen_goods():
    codes = _codes(_product("iPhone cheap | no wahala no story, buy fast, receipt no dey."))
    assert ReasonCode.PRODUCT_STOLEN in codes


def test_pidgin_patterns_are_rule_sourced():
    v = RULE.evaluate(_msg("you don win our promo"))
    assert v and all(x.source is Source.RULE for x in v)


def test_benign_listing_no_findings():
    assert RULE.evaluate(_product("iPhone 13 128GB, UK used, 89% battery, meet at Ikeja")) == []


def test_benign_no_wahala_alone_not_flagged():
    # "no wahala" alone is ordinary Pidgin for "no problem" — must NOT flag stolen goods.
    assert RULE.evaluate(_product("Nice fridge, no wahala with delivery, call me to arrange")) == []


def test_benign_message_no_findings():
    assert RULE.evaluate(_msg("Is this still available? Can I come see it tomorrow?")) == []
