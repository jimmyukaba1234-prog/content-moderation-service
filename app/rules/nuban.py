"""NUBAN account-number validation (CBN standard) for the rules layer. Ported from the
WayaGram rules layer.

A Nigerian NUBAN account number is 10 digits: a 9-digit serial plus a check digit
computed from the bank's 3-digit code and the serial (weights 3,7,3 repeating, mod 10).
Validating the check digit means a random 10-digit string no longer false-flags as an
account number — only numbers that are actually well-formed for a real bank do.

When a bank/fintech name appears near the number we validate against THAT bank's code
(a strong, specific signal). Bank codes are reference data (like the algorithm), so they
live here; the human-readable bank *name* keywords used for intent live in rules.yaml.
"""

from __future__ import annotations

import re

# CBN 3-digit institution codes for the major deposit banks. Value = the code; keys are
# name aliases seen in text.
BANK_CODES: dict[str, str] = {
    "access": "044", "citibank": "023", "ecobank": "050", "fidelity": "070",
    "first bank": "011", "firstbank": "011", "fcmb": "214", "gtbank": "058",
    "gtb": "058", "guaranty trust": "058", "heritage": "030", "keystone": "082",
    "polaris": "076", "providus": "101", "stanbic": "221", "sterling": "232",
    "suntrust": "100", "uba": "033", "union bank": "032", "unity": "215",
    "wema": "035", "alat": "035", "zenith": "057", "jaiz": "301",
}

_KNOWN_CODES = set(BANK_CODES.values())
_WEIGHTS = (3, 7, 3, 3, 7, 3, 3, 7, 3, 3, 7, 3)
_TEN_DIGITS = re.compile(r"(?<!\d)\d{10}(?!\d)")


def nuban_check_digit(bank_code: str, serial: str) -> int:
    """Check digit for a 3-digit bank code + 9-digit serial (CBN algorithm)."""
    payload = f"{bank_code}{serial}"  # 12 digits
    total = sum(int(d) * w for d, w in zip(payload, _WEIGHTS, strict=True))
    return (10 - (total % 10)) % 10


def is_valid_nuban(account: str, bank_code: str) -> bool:
    if not (len(account) == 10 and account.isdigit() and len(bank_code) == 3):
        return False
    return nuban_check_digit(bank_code, account[:9]) == int(account[9])


def valid_for_any_known_bank(account: str) -> bool:
    return any(is_valid_nuban(account, code) for code in _KNOWN_CODES)


def bank_codes_in_text(text: str) -> list[str]:
    """Bank codes whose name alias appears in the (lowercased) text."""
    low = text.lower()
    return [code for name, code in BANK_CODES.items() if name in low]


def find_valid_accounts(text: str) -> list[str]:
    """10-digit runs in `text` that pass the NUBAN check for a bank NAMED in the text.

    A bank hint is required on purpose: validating a bare 10-digit string against "any
    bank" passes ~90% of random numbers, so it adds no precision. Bank-specific
    validation passes only ~10% of random strings, so "GTBank … 0123456785" is a strong,
    specific signal while a lone 10-digit run is left to the intent phrases / the model.
    """
    candidates = _TEN_DIGITS.findall(text)
    hinted = bank_codes_in_text(text)
    if not candidates or not hinted:
        return []
    return [acct for acct in candidates if any(is_valid_nuban(acct, c) for c in hinted)]
