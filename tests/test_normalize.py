"""Text-normalisation tests (deobfuscation for the rules layer)."""

from __future__ import annotations

from app.rules.normalize import build_variants


def _joined(text: str) -> str:
    return " || ".join(build_variants(text))


def test_collapses_separators_between_digits():
    variants = build_variants("acct 0 8 0 3 1 2 3 4 5 6")
    assert any("0803123456" in v for v in variants)


def test_spelled_out_digits_english():
    variants = build_variants("zero eight zero three one two three four five six")
    assert any("0803123456" in v for v in variants)


def test_spelled_out_digits_pidgin():
    variants = build_variants("ziro eit ziro tri wan tu tri foh faif siks")
    assert any("0803123456" in v for v in variants)


def test_leetspeak_folds_to_letters():
    v = _joined("reach me on wh@ts@pp or my acc0unt")
    assert "whatsapp" in v
    assert "account" in v


def test_homoglyph_folding():
    # "аccоunt" with Cyrillic а (U+0430) and о (U+043E).
    v = _joined("my аccоunt number")
    assert "account" in v


def test_original_text_always_present_and_deduped():
    variants = build_variants("plain ascii text with no tricks")
    assert variants[0] == "plain ascii text with no tricks"
    assert len(variants) == len(set(variants))


def test_ordinary_prose_not_rewritten_into_a_number():
    # Fewer than 5 spelled digit-tokens in a row → NOT treated as an obfuscated number,
    # so "two"/"three" are left as words and no numerals are introduced.
    variants = build_variants("I have two or three of them for sale")
    assert all(not any(ch.isdigit() for ch in v) for v in variants)
