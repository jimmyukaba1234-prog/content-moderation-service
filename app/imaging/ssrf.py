"""SSRF (server-side request forgery) protection for outbound image fetches.

The moderation service fetches images from URLs supplied in Marketplace product
snapshots. Those URLs are expected to be Cloudinary asset URLs, but nothing
stops a malicious/compromised snapshot from pointing at an internal address
(a metadata endpoint, an internal admin panel, localhost, etc). This module
validates a URL's scheme, host, and *resolved* IP addresses before the
fetcher is allowed to contact it, and exposes the same check so every hop of
a redirect chain can be validated individually (validating only the initial
URL is not sufficient, since a redirect can point anywhere).

No secrets, hostnames, or resolved IPs are logged here — only pass/fail plus a
generic reason code (via `ImageFetchError`), consistent with the rest of the
imaging pipeline's error handling.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

from app.core.errors import ImageFetchError

Resolver = Callable[[str], Awaitable[list[str]]]


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _host_allowed(host: str, allowed_host_suffixes: tuple[str, ...]) -> bool:
    if not allowed_host_suffixes:
        return True
    host_lower = host.lower()
    return any(
        host_lower == suffix.lower() or host_lower.endswith("." + suffix.lower())
        for suffix in allowed_host_suffixes
    )


async def default_resolver(host: str) -> list[str]:
    """Resolve a hostname to its IP addresses off the event loop."""

    import asyncio

    def _resolve() -> list[str]:
        infos = socket.getaddrinfo(host, None)
        return sorted({info[4][0] for info in infos})

    return await asyncio.to_thread(_resolve)


async def validate_url(
    url: str,
    *,
    allowed_host_suffixes: tuple[str, ...] = (),
    resolver: Resolver = default_resolver,
) -> None:
    """Raise `ImageFetchError` if `url` is not safe to fetch.

    Validates: scheme is https, no embedded userinfo, host is present, host
    (or every IP it resolves to, if it's a hostname) is not a private/
    loopback/link-local/multicast/reserved/unspecified address, and — if an
    allowlist is configured — the host matches it.
    """

    parts = urlsplit(url)

    if parts.scheme.lower() != "https":
        raise ImageFetchError(
            "Image URL scheme is not allowed.", details={"reason": "scheme_not_allowed"}
        )
    if parts.username or parts.password:
        raise ImageFetchError(
            "Image URL must not contain credentials.", details={"reason": "userinfo_not_allowed"}
        )
    host = parts.hostname
    if not host:
        raise ImageFetchError("Image URL has no host.", details={"reason": "missing_host"})

    if not _host_allowed(host, allowed_host_suffixes):
        raise ImageFetchError(
            "Image host is not on the allowed list.", details={"reason": "host_not_allowed"}
        )

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        if _is_disallowed_ip(literal):
            raise ImageFetchError(
                "Image host resolves to a disallowed address.",
                details={"reason": "disallowed_ip"},
            )
        return

    try:
        addresses = await resolver(host)
    except OSError as exc:
        raise ImageFetchError(
            "Image host could not be resolved.", details={"reason": "dns_error"}
        ) from exc

    if not addresses:
        raise ImageFetchError(
            "Image host resolved to no addresses.", details={"reason": "dns_empty"}
        )

    for addr in addresses:
        try:
            parsed = ipaddress.ip_address(addr)
        except ValueError:
            raise ImageFetchError(
                "Image host resolved to an unparseable address.",
                details={"reason": "dns_invalid"},
            ) from None
        if _is_disallowed_ip(parsed):
            raise ImageFetchError(
                "Image host resolves to a disallowed address.",
                details={"reason": "disallowed_ip"},
            )
