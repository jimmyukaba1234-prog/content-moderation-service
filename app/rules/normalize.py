"""Text normalisation for the rules layer — defeats obfuscation of off-platform
contact/payment asks before any regex/keyword runs. Ported from the WayaGram rules
layer.

`build_variants(text)` returns the original text plus two normalised variants; the
rules engine runs every rule against all of them and unions the hits. The two
transforms pull in opposite directions, so they are separate variants:

- **deleet** (for phrase/name matching): strip zero-width chars, fold homoglyph
  lookalikes to ASCII, then apply leetspeak (0→o, 1→i, 3→e, 4→a, 5→s, @→a, $→s).
  Turns "wh@ts@pp", "0pay", "acc0unt" into words a keyword can match. It intentionally
  mangles digits — that is what the digit variant is for.
- **digits** (for number matching): strip zero-width + homoglyphs, convert runs of
  spelled-out digits (English and Nigerian-Pidgin variants) to numerals, then collapse
  separators sitting between digits. Turns "0 8 0 3 …" and "zero eight zero three…"
  into a contiguous number a NUBAN/phone rule can see.
"""

from __future__ import annotations

import re
import unicodedata

# Zero-width / invisible characters used to break up keywords and numbers.
_ZERO_WIDTH = dict.fromkeys(
    [
        0x200B,  # zero-width space
        0x200C,  # zero-width non-joiner
        0x200D,  # zero-width joiner
        0x2060,  # word joiner
        0xFEFF,  # BOM / zero-width no-break space
        0x00AD,  # soft hyphen
    ],
    None,
)

# Common Cyrillic/Greek/full-width lookalikes → ASCII (letters and digits), folded to
# lowercase Latin (the rules engine lowercases for keyword matching anyway).
_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "ѕ": "s", "і": "i", "ј": "j",
    "ԁ": "d", "һ": "h", "ԛ": "q", "ѡ": "w", "х": "x", "у": "y", "к": "k", "м": "m",
    "т": "t", "в": "b", "н": "h", "ё": "e", "α": "a", "ο": "o", "ρ": "p", "ѐ": "e",
    "ⅼ": "l", "ӏ": "l", "ｏ": "o", "ａ": "a", "г": "r", "п": "n",
    "А": "a", "В": "b", "Е": "e", "К": "k", "М": "m", "Н": "h", "О": "o", "Р": "p",
    "С": "c", "Т": "t", "У": "y", "Х": "x", "Ѕ": "s", "І": "i", "Ј": "j", "Ν": "n",
    "Α": "a", "Ο": "o", "Ρ": "p", "Ε": "e", "Κ": "k", "Μ": "m",
}

# Leetspeak substitutions.
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s"})

# Spelled-out digits: English + common Nigerian-Pidgin / phonetic spellings.
_DIGIT_WORDS: dict[str, str] = {
    "zero": "0", "oh": "0", "ziro": "0", "zeero": "0",
    "one": "1", "wan": "1", "won": "1",
    "two": "2", "tu": "2", "too": "2", "to": "2",
    "three": "3", "tree": "3", "tri": "3", "trii": "3",
    "four": "4", "for": "4", "foh": "4", "fo": "4",
    "five": "5", "faif": "5", "faiv": "5", "faive": "5",
    "six": "6", "siks": "6", "sikis": "6",
    "seven": "7", "sefen": "7", "seben": "7",
    "eight": "8", "eit": "8", "et": "8", "ait": "8",
    "nine": "9", "nain": "9", "naen": "9",
}

# A digit token in a spelled-out run: a digit word OR a short numeral group.
_DIGIT_TOKEN = r"(?:" + "|".join(sorted(_DIGIT_WORDS, key=len, reverse=True)) + r"|\d{1,4})"
# A run of >=5 such tokens separated by spaces/punctuation is an obfuscated number
# (account = 10, phone = 11); the >=5 floor keeps ordinary prose from being rewritten.
_SPELLED_RUN = re.compile(
    r"\b" + _DIGIT_TOKEN + r"(?:[\s.\-_,]+" + _DIGIT_TOKEN + r"){4,}\b", re.IGNORECASE
)
# Separators sitting strictly between two digits (spaces, dots, dashes, underscores…).
_BETWEEN_DIGITS = re.compile(r"(?<=\d)[\s.\-_,·•]+(?=\d)")


def _strip_invisibles(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH)
    return "".join(_HOMOGLYPHS.get(ch, ch) for ch in text)


def _deleet(text: str) -> str:
    return _strip_invisibles(text).translate(_LEET)


def _rewrite_spelled_run(match: re.Match[str]) -> str:
    run = match.group(0)
    out: list[str] = []
    for tok in re.split(r"[\s.\-_,]+", run):
        low = tok.lower()
        if low in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[low])
        elif tok.isdigit():
            out.append(tok)
        # anything else in the run is a separator remnant → drop
    return "".join(out)


def _digits(text: str) -> str:
    text = _strip_invisibles(text)
    text = _SPELLED_RUN.sub(_rewrite_spelled_run, text)
    text = _BETWEEN_DIGITS.sub("", text)
    return text


def build_variants(text: str) -> list[str]:
    """Original text plus the deleet and digit-normalised variants (deduped)."""
    variants = [text]
    for v in (_deleet(text), _digits(text)):
        if v != text and v not in variants:
            variants.append(v)
    return variants
