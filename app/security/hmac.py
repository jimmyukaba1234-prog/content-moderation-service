"""Raw-body HMAC signing/verification for Marketplace ↔ moderation internal calls.

Signature is computed over the **exact bytes transmitted**, never over a re-serialized
object, so Node and Python never need matching JSON serializers:

    message   = b"{timestamp_ms}." + raw_body_bytes
    signature = "sha256=" + HMAC_SHA256(secret, message).hexdigest()

Both sides sign the exact body bytes they send and verify the exact bytes they receive.
Replay protection = a ±tolerance timestamp window + constant-time comparison. Secrets
and signatures are never logged by callers.
"""

from __future__ import annotations

import hashlib
import hmac as _hmac
import time
from typing import Final

SIGNATURE_PREFIX: Final[str] = "sha256="


def _message(timestamp_ms: int, raw_body: bytes) -> bytes:
    return f"{timestamp_ms}.".encode() + raw_body


def sign(raw_body: bytes, *, timestamp_ms: int, secret: str) -> str:
    """Return the `sha256=<hex>` signature for the given body and timestamp."""

    digest = _hmac.new(
        secret.encode("utf-8"), _message(timestamp_ms, raw_body), hashlib.sha256
    ).hexdigest()
    return f"{SIGNATURE_PREFIX}{digest}"


def verify(
    raw_body: bytes,
    *,
    timestamp_ms: int,
    signature: str | None,
    secret: str,
    tolerance_seconds: int = 30,
    now_ms: int | None = None,
) -> bool:
    """Constant-time verify. False on any malformed/missing/expired/mismatched input.

    `now_ms` is injectable for deterministic tests.
    """

    if not secret or not signature or not signature.startswith(SIGNATURE_PREFIX):
        return False
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    if abs(now - timestamp_ms) > tolerance_seconds * 1000:
        return False
    expected = sign(raw_body, timestamp_ms=timestamp_ms, secret=secret)
    # compare_digest over equal-length hex strings; constant-time.
    return _hmac.compare_digest(expected, signature)


def parse_timestamp(value: str | None) -> int | None:
    """Parse an `x-timestamp` header (epoch ms). None if absent/invalid."""

    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
