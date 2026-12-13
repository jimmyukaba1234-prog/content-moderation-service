"""Safe image fetching.

Downloads an image over HTTP with strict safeguards: timeout, maximum response size
(streamed, so an oversized body is aborted early), allowed content-types, and safe
temporary-file spooling with explicit cleanup. Never executes downloaded content — it
only reads bytes. The remote asset is never modified; only the local temp copy is
created and later deleted.

SSRF protection: every URL — the initial one AND every redirect hop — is validated by
`app.imaging.ssrf.validate_url` before it is requested (scheme, host allowlist,
resolved-IP checks). Redirects are followed manually (never via httpx's built-in
`follow_redirects`) precisely so each hop gets validated; blindly trusting httpx to
follow redirects would let a public URL 302 to an internal address.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urljoin

import httpx

from app.core.errors import ImageFetchError
from app.core.logging import get_logger
from app.imaging.ssrf import Resolver, default_resolver, validate_url

logger = get_logger("app.imaging.fetcher")


@dataclass
class FetchedImage:
    """A downloaded image plus its temporary local copy (if spooled)."""

    data: bytes
    declared_mime: str | None = None
    path: str | None = None

    def cleanup(self) -> None:
        """Delete the local temporary copy. Safe to call multiple times."""

        if self.path:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass
            except OSError as exc:  # pragma: no cover - best-effort cleanup
                logger.warning(
                    "temp_cleanup_failed",
                    extra={"event": "temp_cleanup_failed", "error_type": type(exc).__name__},
                )
            finally:
                self.path = None


class ImageFetcher(Protocol):
    async def fetch(self, url: str) -> FetchedImage:
        ...


class HttpxImageFetcher:
    """`ImageFetcher` backed by httpx with streaming size enforcement + SSRF checks."""

    def __init__(
        self,
        *,
        max_bytes: int,
        timeout_s: float,
        allowed_mime_types: tuple[str, ...],
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
        spool_to_disk: bool = True,
        max_redirects: int = 3,
        allowed_host_suffixes: tuple[str, ...] = (),
        resolver: Resolver = default_resolver,
    ) -> None:
        self._max_bytes = max_bytes
        self._timeout_s = timeout_s
        self._allowed = {m.lower() for m in allowed_mime_types}
        self._client_factory = client_factory
        self._spool_to_disk = spool_to_disk
        self._max_redirects = max_redirects
        self._allowed_host_suffixes = allowed_host_suffixes
        self._resolver = resolver

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=self._timeout_s, follow_redirects=False)

    async def fetch(self, url: str) -> FetchedImage:
        try:
            async with self._new_client() as client:
                current_url = url
                for _hop in range(self._max_redirects + 1):
                    try:
                        # Bounded independently of the HTTP timeout: DNS resolution
                        # happens off-loop (a thread) and must never be allowed to
                        # stall image processing indefinitely in a network-restricted
                        # environment.
                        await asyncio.wait_for(
                            validate_url(
                                current_url,
                                allowed_host_suffixes=self._allowed_host_suffixes,
                                resolver=self._resolver,
                            ),
                            timeout=min(self._timeout_s, 5.0),
                        )
                    except TimeoutError as exc:
                        raise ImageFetchError(
                            "Image host validation timed out.", details={"reason": "dns_timeout"}
                        ) from exc
                    async with client.stream("GET", current_url) as resp:
                        if 300 <= resp.status_code < 400:
                            location = resp.headers.get("location")
                            if not location:
                                raise ImageFetchError(
                                    "Redirect response missing Location header.",
                                    details={"status_code": resp.status_code},
                                )
                            current_url = urljoin(current_url, location)
                            continue
                        if resp.status_code >= 400:
                            raise ImageFetchError(
                                "Image request returned an error status.",
                                details={"status_code": resp.status_code},
                            )
                        declared = (
                            resp.headers.get("content-type", "").split(";")[0].strip().lower()
                            or None
                        )
                        if declared is not None and declared not in self._allowed:
                            raise ImageFetchError(
                                "Unsupported image content-type.",
                                details={"content_type": declared},
                            )
                        total = 0
                        chunks: list[bytes] = []
                        async for chunk in resp.aiter_bytes():
                            total += len(chunk)
                            if total > self._max_bytes:
                                raise ImageFetchError(
                                    "Image exceeds maximum allowed size.",
                                    details={"max_bytes": self._max_bytes},
                                )
                            chunks.append(chunk)
                        data = b"".join(chunks)
                        break
                else:
                    raise ImageFetchError(
                        "Too many redirects.", details={"max_redirects": self._max_redirects}
                    )
        except ImageFetchError:
            raise
        except httpx.TimeoutException as exc:
            raise ImageFetchError("Image download timed out.", details={"reason": "timeout"}) from exc
        except httpx.HTTPError as exc:
            raise ImageFetchError(
                "Image download failed.", details={"reason": "http_error"}
            ) from exc

        path: str | None = None
        if self._spool_to_disk:
            fd, path = tempfile.mkstemp(prefix="modimg_", suffix=".img")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
            except OSError as exc:
                try:
                    os.unlink(path)
                finally:
                    raise ImageFetchError("Failed to store temporary image.") from exc
        return FetchedImage(data=data, declared_mime=declared, path=path)
