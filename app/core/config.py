"""Typed application configuration backed by environment variables.

Uses pydantic-settings so configuration is validated at load time. Values are read
from environment variables (case-insensitive) and, for local development, from a
`.env` file. Secrets must only ever arrive via the environment — never hard-coded.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the moderation service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "content-moderation-service"
    app_version: str = "0.1.0"
    environment: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    debug: bool = False

    # --- Reserved for future phases (NOT used yet) ---
    # Present so deployment config can be wired ahead of the integration phase,
    # but no code reads these yet.
    marketplace_api_url: str | None = None
    internal_api_key: str | None = None

    # --- Provider selection ---
    # Which implementation to use for each provider slot. Supported values:
    #   "none" / "disabled"  -> slot is unused
    #   "mock"               -> offline deterministic mock (no credentials)
    #   "heuristic"          -> regex/structural, no model
    #   "llm"                -> (text) regex RULE pre-filter + LLM (Ollama by default)
    #   "tesseract"          -> (ocr) local tesseract binary
    # The "llm" text default self-hosts on Ollama; it degrades safely (routes to
    # REVIEW) if the LLM is unreachable, and the regex pre-filter always runs, so the
    # service still functions without any LLM. Set text_provider="heuristic" to run
    # fully offline with no LLM at all.
    # image: "heuristic" (structural) | "phash" (perceptual dup/known-bad) |
    #   "structural_hash" (both — default) | "falconsai" | "nudenet" | "ml" (both NSFW
    #   models; require the 'ml' extra) | "mock" | "none".
    # ocr: "tesseract" (default; requires the tesseract-ocr binary, shipped in the Docker
    #   image) | "mock" | "none".
    text_provider: str = "llm"
    image_provider: str = "structural_hash"
    ocr_provider: str = "tesseract"
    vision_provider: str = "none"
    consistency_checker: str = "heuristic"

    # Perceptual-hash near-duplicate / known-bad Hamming-distance threshold.
    image_phash_hamming_threshold: int = 8

    # Generic provider call timeout (seconds).
    provider_timeout_seconds: float = 10.0

    # --- Listing-screening job queue (Redis/arq) ---
    # When REDIS_URL is set, product (listing) screening runs on a durable arq queue
    # with retries + a terminal failed state + idempotency by content hash. When empty,
    # the service falls back to the in-process runner (NOT durable — jobs are lost on
    # restart; cross-restart reliability then relies on Marketplace's reconciliation).
    redis_url: str = ""
    worker_max_tries: int = 3
    worker_job_timeout_seconds: int = 300

    # --- LLM text provider ---
    # Primary backend: "ollama" (self-hosted, default) or "openai" (any OpenAI-compatible
    # endpoint, e.g. DeepSeek — optional escalation backend). If the primary fails, the
    # provider automatically falls back to Ollama.
    llm_text_backend: str = "ollama"
    llm_ollama_url: str = "http://localhost:11434"
    llm_ollama_model: str = "qwen2.5:1.5b-instruct"
    # OpenAI-compatible backend (optional; blank disables it). The key is a SECRET and
    # must only ever be supplied via the environment.
    llm_openai_base_url: str = ""
    llm_openai_model: str = "deepseek-chat"
    llm_openai_api_key: str = ""
    # Per-backend HTTP timeout (seconds). LLM text runs on the async product path and,
    # post-delivery, the message path — never inside the synchronous 1.5s message budget.
    llm_text_timeout_seconds: float = 30.0
    # Confidence ceiling for model findings (keeps an overconfident model out of the
    # high-confidence tier; findings are Source.AI so they can never solo-escalate an
    # irreversible action anyway). This is the FALLBACK cap; per-model caps below take
    # precedence so a stronger model can be trusted more than a small one.
    llm_text_max_confidence: float = 0.8
    # Per-model confidence caps (model name -> ceiling). JSON in the environment, e.g.
    # LLM_TEXT_MAX_CONFIDENCE_BY_MODEL='{"qwen2.5:7b-instruct":0.85}'. A model not listed
    # falls back to llm_text_max_confidence.
    llm_text_max_confidence_by_model: dict[str, float] = {
        "qwen2.5:1.5b-instruct": 0.75,
        "qwen2.5:7b-instruct": 0.85,
    }

    def resolve_llm_max_confidence(self, model: str) -> float:
        """The confidence cap to apply for a given LLM model name."""

        return self.llm_text_max_confidence_by_model.get(model, self.llm_text_max_confidence)
    # On LLM failure/timeout/parse-error: "review" (emit a low-confidence finding →
    # policy routes to REVIEW, fail-closed) or "skip" (rely on the rule layer alone).
    llm_text_fail_mode: str = "review"

    # --- Decision mapping: model-hide gate (per surface) ---
    # A MODEL-ONLY finding (no rule/human/system backing) may hide a listing
    # (REVIEW/HOLD/RESTRICT/REMOVE/SUSPEND) only if its confidence >= the threshold for
    # that surface; otherwise it is capped at WARN (visible + logged). This stops a small
    # over-flagging model from hiding legitimate listings. Rule-backed findings are exempt.
    # Keys are content types: "PRODUCT" | "MESSAGE". JSON in the environment.
    model_hide_threshold_by_surface: dict[str, float] = {"PRODUCT": 0.85, "MESSAGE": 0.85}
    model_hide_threshold_default: float = 0.85

    # Severe categories (e.g. sexual content) hide pending review at a LOWER confidence
    # bar than the general gate, because a false-negative there is costlier than a
    # false-positive. Child-safety codes ALWAYS escalate (hide + human review) regardless
    # of source or confidence. JSON lists / float in the environment.
    severe_hide_reason_codes: list[str] = ["IMAGE_SEXUAL", "IMAGE_SENSITIVE"]
    severe_model_hide_threshold: float = 0.5
    always_escalate_reason_codes: list[str] = ["CHILD_SAFETY"]

    # --- Shadow mode (per surface) ---
    # A surface in shadow mode still computes and persists the FULL verdict, but at the
    # integration boundary the callback/response carries `shadow: true` with the engine's
    # `recommendedDecision`, and the EFFECTIVE decision is forced to ALLOW so Marketplace never
    # hides, blocks, or retracts. This lets a surface run in observe-only mode before it
    # enforces. Switch a surface to ENFORCE by removing it from this list (e.g.
    # SHADOW_SURFACES='["product"]' shadows products only; '[]' enforces both). Values:
    # "product", "message". Default: BOTH surfaces shadowed (safe initial rollout).
    shadow_surfaces: list[str] = ["product", "message"]

    def is_shadow(self, surface: str) -> bool:
        """True when `surface` is configured to run in shadow (observe-only) mode."""

        target = surface.strip().lower()
        return target in {s.strip().lower() for s in self.shadow_surfaces}

    # --- Persistence (durable store) ---
    # MongoDB connection for the moderation service's dedicated `mod_*` collections inside
    # Marketplace's Mongo, e.g. "mongodb://mod_user:pass@host:27017/marketplace". When EMPTY the
    # service falls back to in-memory stores (results, image fingerprints, known-bad,
    # feedback) — a loud startup warning is logged and that data does NOT survive a
    # restart. Set MONGO_URL in any real deployment.
    mongo_url: str = ""
    mongo_db: str = "marketplace"

    # --- Marketplace integration (Phase 1) ---
    # HMAC secret shared with Marketplace for the moderation integration. DEDICATED secret
    # (not INTERNAL_API_KEY). Verified on inbound integration requests and used to sign
    # outbound callbacks. Empty by default so the service still boots for local/unit use;
    # the integration router requires it to be set.
    moderation_hmac_secret: str = ""
    # ±window for inbound HMAC timestamp validation.
    moderation_hmac_tolerance_seconds: int = 30
    # Base URL of the Marketplace service that owns the moderation-result callback
    # (admin-service). Empty disables outbound callbacks (jobs still run + log).
    marketplace_callback_url: str = ""
    marketplace_callback_path: str = "/internal/moderation/v1/results"
    # Bounded callback retry.
    callback_max_attempts: int = 5
    callback_backoff_base_seconds: float = 1.0
    callback_backoff_max_seconds: float = 30.0
    callback_timeout_seconds: float = 10.0

    # --- Image download / validation limits (Phase 3) ---
    image_download_timeout_seconds: float = 10.0
    image_max_bytes: int = 5_000_000  # 5 MB
    image_max_dimension: int = 12_000  # px, per side
    # Allowed content-types and formats for downloaded images.
    image_allowed_mime_types: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
    )
    # Cap on how many images from one product are actually processed (defensive;
    # Marketplace's own upload validation already caps at 10) and how many run concurrently.
    image_max_count: int = 10
    image_max_concurrency: int = 4
    # SSRF allowlist: hostname suffixes the fetcher may contact, e.g. ("res.cloudinary.com",).
    # Empty = no extra allowlist restriction beyond the private/reserved-IP checks.
    image_allowed_hosts: tuple[str, ...] = ()

    @property
    def is_production(self) -> bool:
        return self.environment.lower() in {"production", "prod"}


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Cached so the environment is parsed once per process. Tests can clear the cache
    via `get_settings.cache_clear()` after mutating the environment.
    """

    return Settings()
