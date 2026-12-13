"""Raw-body HMAC signing/verification — fixed vectors and tamper cases."""

from __future__ import annotations

from app.security.hmac import parse_timestamp, sign, verify

SECRET = "test-shared-secret-value-abcdefghijklmnop"
BODY = b'{"a":1,"b":"x"}'
TS = 1_700_000_000_000  # fixed epoch ms


def test_sign_is_deterministic_and_prefixed():
    s1 = sign(BODY, timestamp_ms=TS, secret=SECRET)
    s2 = sign(BODY, timestamp_ms=TS, secret=SECRET)
    assert s1 == s2
    assert s1.startswith("sha256=")
    assert len(s1) == len("sha256=") + 64  # hex sha256


def test_valid_signature_verifies_within_window():
    sig = sign(BODY, timestamp_ms=TS, secret=SECRET)
    assert verify(BODY, timestamp_ms=TS, signature=sig, secret=SECRET, now_ms=TS + 5_000) is True


def test_altered_body_fails():
    sig = sign(BODY, timestamp_ms=TS, secret=SECRET)
    assert verify(b'{"a":2}', timestamp_ms=TS, signature=sig, secret=SECRET, now_ms=TS) is False


def test_altered_timestamp_fails():
    sig = sign(BODY, timestamp_ms=TS, secret=SECRET)
    # Signature was over TS; verifying with a different timestamp recomputes differently.
    assert verify(BODY, timestamp_ms=TS + 1, signature=sig, secret=SECRET, now_ms=TS + 1) is False


def test_expired_timestamp_fails():
    sig = sign(BODY, timestamp_ms=TS, secret=SECRET)
    assert verify(BODY, timestamp_ms=TS, signature=sig, secret=SECRET, now_ms=TS + 31_000) is False


def test_future_timestamp_fails():
    sig = sign(BODY, timestamp_ms=TS, secret=SECRET)
    assert verify(BODY, timestamp_ms=TS, signature=sig, secret=SECRET, now_ms=TS - 31_000) is False


def test_wrong_secret_fails():
    sig = sign(BODY, timestamp_ms=TS, secret=SECRET)
    assert verify(BODY, timestamp_ms=TS, signature=sig, secret="other", now_ms=TS) is False


def test_missing_or_malformed_signature_fails():
    assert verify(BODY, timestamp_ms=TS, signature=None, secret=SECRET, now_ms=TS) is False
    assert verify(BODY, timestamp_ms=TS, signature="deadbeef", secret=SECRET, now_ms=TS) is False


def test_empty_secret_fails_closed():
    sig = sign(BODY, timestamp_ms=TS, secret=SECRET)
    assert verify(BODY, timestamp_ms=TS, signature=sig, secret="", now_ms=TS) is False


def test_parse_timestamp():
    assert parse_timestamp("123") == 123
    assert parse_timestamp(None) is None
    assert parse_timestamp("nope") is None
