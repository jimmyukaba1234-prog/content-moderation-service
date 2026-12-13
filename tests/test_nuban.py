"""NUBAN check-digit validation tests."""

from __future__ import annotations

from app.rules.nuban import (
    bank_codes_in_text,
    find_valid_accounts,
    is_valid_nuban,
    nuban_check_digit,
    valid_for_any_known_bank,
)

GTB = "058"


def _valid_account(bank_code: str, serial: str = "012345678") -> str:
    return serial + str(nuban_check_digit(bank_code, serial))


def test_valid_nuban_round_trip():
    acct = _valid_account(GTB)
    assert len(acct) == 10
    assert is_valid_nuban(acct, GTB)


def test_wrong_check_digit_rejected():
    acct = _valid_account(GTB)
    bad = acct[:9] + str((int(acct[9]) + 1) % 10)
    assert not is_valid_nuban(bad, GTB)


def test_non_ten_digit_rejected():
    assert not is_valid_nuban("12345", GTB)
    assert not is_valid_nuban("abcdefghij", GTB)


def test_bank_codes_in_text():
    assert "058" in bank_codes_in_text("please use my GTBank account")
    assert bank_codes_in_text("no bank here") == []


def test_find_valid_accounts_requires_bank_hint():
    acct = _valid_account(GTB)
    # With a bank named → found.
    assert acct in find_valid_accounts(f"send to my gtbank {acct}")
    # Same number, no bank named → not returned (a bare 10-digit run is left to intent).
    assert find_valid_accounts(f"reference number {acct}") == []


def test_valid_for_any_known_bank():
    assert valid_for_any_known_bank(_valid_account(GTB))
