"""Perceptual-hash image provider backed by the durable fingerprint + known-bad stores.

Computes a perceptual hash (pHash) of the real downloaded image bytes and checks it
against the stores from `app.store` (MongoDB when MONGO_URL is set, else the
in-memory fallback):

- the **known-bad** store (admin-confirmed, previously-removed images): a match emits
  ``IMAGE_PROHIBITED`` as ``Source.RULE`` so it hides a listing regardless of any model's
  confidence (rule-backed, per the policy gate).
- **other sellers' fingerprints**: the same photo registered under a *different* seller is
  a duplicate/stolen-listing signal (``LISTING_DUPLICATE_MANIPULATION``, also RULE).

Because the stores are durable, cross-seller and known-bad detection survive restarts and
match across sellers. This is NOT content classification (no nudity/weapon detection —
that is the NSFW model providers). It only needs Pillow + imagehash. Never logs raw bytes;
only the short perceptual-hash string appears in evidence metadata. A transient store
error is swallowed (logged) and treated as no-match, so a DB hiccup never fails moderation.
"""

from __future__ import annotations

import hashlib
import io

import imagehash
from PIL import Image

from app.core.logging import get_logger
from app.domain.enums import EvidenceType, ReasonCode, Severity, Source
from app.domain.models import Evidence, ProviderResult, Violation
from app.domain.providers import ImageModerationInput
from app.providers.base import BaseImageProvider
from app.store.stores import FingerprintStore, KnownBadStore

logger = get_logger("app.providers.image_hash")


class PerceptualHashProvider(BaseImageProvider):
    """pHash-based known-bad + cross-seller duplicate detection over the durable stores."""

    name = "phash"
    model = "imagehash-phash"
    model_version = "1.0.0"

    def __init__(
        self,
        *,
        fingerprints: FingerprintStore,
        known_bad: KnownBadStore,
        hamming_threshold: int = 8,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__(timeout_s=timeout_s)
        self._fingerprints = fingerprints
        self._known_bad = known_bad
        self._threshold = hamming_threshold

    def _hash(self, data: bytes) -> str | None:
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                return str(imagehash.phash(img))
        except Exception:  # noqa: BLE001 - any decode failure is non-fatal here
            # Corrupt/undecodable bytes are handled upstream (validator); never raise.
            return None

    async def _moderate(self, request: ImageModerationInput) -> ProviderResult:
        h = self._hash(request.data)
        if h is None:
            return ProviderResult(provider=self.name, model=self.model, violations=[])

        ctx = request.context or {}
        seller_id = ctx.get("seller_id")
        listing_id = ctx.get("listing_id") or request.reference or ""
        surface = ctx.get("surface") or "product"
        violations: list[Violation] = []

        if await self._guard(self._known_bad.matches(h, "phash", self._threshold), False):
            violations.append(
                Violation(
                    reason_code=ReasonCode.IMAGE_PROHIBITED,
                    severity=Severity.HIGH,
                    confidence=0.95,
                    source=Source.RULE,  # rule-backed → hides regardless of model gate
                    description="Image matches a known-bad (previously removed) image.",
                    evidence=[
                        Evidence(
                            type=EvidenceType.IMAGE,
                            source=Source.RULE,
                            description="Perceptual-hash match against the known-bad store.",
                            reference=request.reference,
                            confidence=0.95,
                            metadata={"phash": h},
                        )
                    ],
                )
            )

        other_seller = await self._guard(
            self._fingerprints.find_cross_seller_duplicate(h, surface, seller_id, self._threshold),
            None,
        )
        if other_seller is not None:
            violations.append(
                Violation(
                    reason_code=ReasonCode.LISTING_DUPLICATE_MANIPULATION,
                    severity=Severity.MEDIUM,
                    confidence=0.8,
                    source=Source.RULE,
                    description="Image is a near-duplicate of another seller's listing image.",
                    evidence=[
                        Evidence(
                            type=EvidenceType.IMAGE,
                            source=Source.RULE,
                            description="Perceptual-hash match against a different seller's image.",
                            reference=request.reference,
                            confidence=0.8,
                            metadata={"phash": h, "other_seller": other_seller},
                        )
                    ],
                )
            )

        # Record this image so later listings (incl. after a restart) compare against it.
        sha = hashlib.sha256(request.data).hexdigest()
        await self._guard(
            self._fingerprints.add(
                phash=h,
                surface=surface,
                listing_id=listing_id,
                seller_id=seller_id,
                sha256=sha,
                reference=request.reference,
            ),
            None,
        )
        return ProviderResult(provider=self.name, model=self.model, violations=violations)

    async def _guard(self, awaitable, default):
        """Await a store call; on any error log and return `default` (never fail moderation)."""

        try:
            return await awaitable
        except Exception as exc:  # noqa: BLE001 - a store hiccup must not break moderation
            logger.warning(
                "phash_store_error",
                extra={"event": "phash_store_error", "error_type": type(exc).__name__},
            )
            return default
