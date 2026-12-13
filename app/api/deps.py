"""Dependency wiring for the API layer.

Builds the moderation stack from configuration once and hands it to route handlers via
FastAPI dependencies. Providers are selected by name (see `Settings`); by default only
the offline mock text provider is enabled, so the service runs with NO external AI
credentials. Route functions stay thin and the wiring is easy to override in tests.
"""

from __future__ import annotations

from functools import lru_cache

from app.consistency.base import ConsistencyChecker
from app.consistency.heuristic import HeuristicConsistencyChecker
from app.consistency.mock import MockConsistencyChecker
from app.core.config import Settings, get_settings
from app.imaging.fetcher import HttpxImageFetcher
from app.imaging.processor import ImageProcessor
from app.imaging.validator import ImageValidator
from app.integration.callback import MarketplaceCallbackClient
from app.integration.service import IntegrationModerationService
from app.jobs.mongo_queue import MongoListingQueue
from app.jobs.queue import ArqListingQueue, InProcessListingQueue, ListingScreeningQueue
from app.jobs.runner import InProcessJobRunner, JobRunner
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import PolicyEngine
from app.providers.registry import build_registry
from app.resolver.mock import MockContentResolver
from app.rules.base import RuleEngine
from app.rules.contact_rules import default_contact_rules
from app.rules.message_rules import default_message_rules
from app.rules.product_rules import default_product_rules
from app.services.message import MessageModerationService
from app.services.product import ProductModerationService
from app.store.stores import Stores, build_stores


def _build_consistency_checker(settings: Settings) -> ConsistencyChecker | None:
    name = (settings.consistency_checker or "none").strip().lower()
    if name in {"none", "disabled", ""}:
        return None
    if name == "mock":
        return MockConsistencyChecker()
    if name == "heuristic":
        return HeuristicConsistencyChecker()
    raise ValueError(f"Unknown consistency checker '{settings.consistency_checker}'.")


def _build_image_processor(settings: Settings, registry) -> ImageProcessor | None:
    if not registry.has_image_stack:
        return None
    fetcher = HttpxImageFetcher(
        max_bytes=settings.image_max_bytes,
        timeout_s=settings.image_download_timeout_seconds,
        allowed_mime_types=settings.image_allowed_mime_types,
        allowed_host_suffixes=settings.image_allowed_hosts,
    )
    validator = ImageValidator(max_dimension=settings.image_max_dimension)
    return ImageProcessor(
        fetcher,
        validator,
        image_provider=registry.image_provider,
        ocr_provider=registry.ocr_provider,
        vision_provider=registry.vision_provider,
    )


@lru_cache
def _build_pipeline() -> ModerationPipeline:
    settings = get_settings()
    # Share the app-wide stores so the perceptual-hash provider uses the same durable
    # fingerprint/known-bad backend (Mongo when MONGO_URL set, else in-memory).
    registry = build_registry(settings, stores=get_stores())
    rule_engine = RuleEngine(
        default_product_rules() + default_message_rules() + default_contact_rules()
    )
    return ModerationPipeline(
        rule_engine=rule_engine,
        aggregator=EvidenceAggregator(),
        policy_engine=PolicyEngine(
            model_hide_thresholds=settings.model_hide_threshold_by_surface,
            model_hide_threshold_default=settings.model_hide_threshold_default,
            severe_hide_reason_codes=settings.severe_hide_reason_codes,
            severe_model_hide_threshold=settings.severe_model_hide_threshold,
            always_escalate_reason_codes=settings.always_escalate_reason_codes,
        ),
        text_provider=registry.text_provider,
        image_processor=_build_image_processor(settings, registry),
        consistency_checker=_build_consistency_checker(settings),
        image_max_count=settings.image_max_count,
        image_max_concurrency=settings.image_max_concurrency,
    )


@lru_cache
def _build_resolver() -> MockContentResolver:
    return MockContentResolver()


@lru_cache
def get_product_service() -> ProductModerationService:
    return ProductModerationService(_build_resolver(), _build_pipeline())


@lru_cache
def get_message_service() -> MessageModerationService:
    return MessageModerationService(_build_pipeline())


# --- Marketplace integration (Phase 1) ---


@lru_cache
def _build_callback_client() -> MarketplaceCallbackClient:
    settings = get_settings()
    return MarketplaceCallbackClient(
        base_url=settings.marketplace_callback_url,
        path=settings.marketplace_callback_path,
        secret=settings.moderation_hmac_secret,
        max_attempts=settings.callback_max_attempts,
        backoff_base_seconds=settings.callback_backoff_base_seconds,
        backoff_max_seconds=settings.callback_backoff_max_seconds,
        timeout_seconds=settings.callback_timeout_seconds,
    )


@lru_cache
def get_integration_service() -> IntegrationModerationService:
    return IntegrationModerationService(
        _build_pipeline(),
        _build_callback_client(),
        shadow_surfaces=get_settings().shadow_surfaces,
    )


@lru_cache
def get_job_runner() -> JobRunner:
    # In-process, NOT durable (see app.jobs.runner). Used as the fallback backend of the
    # listing-screening queue when REDIS_URL is unset.
    return InProcessJobRunner()


@lru_cache
def get_stores() -> Stores:
    # Mongo-backed when MONGO_URL is set, else in-memory (with a loud warning).
    return build_stores(get_settings())


@lru_cache
def get_listing_queue() -> ListingScreeningQueue:
    """Durable listing-screening queue, selected by configuration (Redis optional):

    1. REDIS_URL set            -> ArqListingQueue (arq/Redis worker)
    2. else MONGO_URL set       -> MongoListingQueue (durable on mod_jobs; run the
                                   `python -m app.jobs.mongo_worker` worker)
    3. else                     -> InProcessListingQueue (non-durable background tasks)
    """

    settings = get_settings()
    stores = get_stores()
    if (settings.redis_url or "").strip():
        return ArqListingQueue(redis_url=settings.redis_url, result_store=stores.results)
    if (settings.mongo_url or "").strip() and stores.db is not None:
        return MongoListingQueue(stores.db, stores.results)
    return InProcessListingQueue(get_job_runner(), get_integration_service(), stores.results)
