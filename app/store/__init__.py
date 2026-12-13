"""Durable store (MongoDB via motor, dedicated `mod_*` collections) with an in-memory
fallback.

When `Settings.mongo_url` is set, the Mongo-backed stores are used; when it is empty the
in-memory stores are used (a loud startup warning is logged — data does not survive a
restart). Media/image bytes are NEVER stored — only fingerprints, decisions, reason
codes, evidence metadata, and feedback.
"""

from app.store.stores import (
    FeedbackStore,
    FingerprintStore,
    KnownBadStore,
    ResultStore,
    Stores,
    build_stores,
    phash_distance,
)

__all__ = [
    "FeedbackStore",
    "FingerprintStore",
    "KnownBadStore",
    "ResultStore",
    "Stores",
    "build_stores",
    "phash_distance",
]
