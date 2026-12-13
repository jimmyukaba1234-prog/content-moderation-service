"""SSRF protection: URL validation + per-redirect-hop enforcement."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.core.errors import ImageFetchError
from app.imaging.fetcher import HttpxImageFetcher
from app.imaging.ssrf import validate_url
from tests.imagefixtures import png_bytes


def _run(coro):
    return asyncio.run(coro)


async def _public_resolver(host: str) -> list[str]:
    return ["93.184.216.34"]


async def _private_resolver(host: str) -> list[str]:
    return ["10.0.0.5"]


# --- validate_url ---


def test_rejects_http_scheme():
    with pytest.raises(ImageFetchError):
        _run(validate_url("http://res.cloudinary.com/img.png", resolver=_public_resolver))


def test_rejects_userinfo():
    with pytest.raises(ImageFetchError):
        _run(
            validate_url(
                "https://user:pass@res.cloudinary.com/img.png", resolver=_public_resolver
            )
        )


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",  # loopback
        "10.1.2.3",  # private
        "169.254.169.254",  # link-local / cloud metadata
        "192.168.1.1",  # private
        "::1",  # loopback v6
    ],
)
def test_rejects_raw_disallowed_ip_literal(ip):
    with pytest.raises(ImageFetchError):
        _run(validate_url(f"https://{ip}/img.png", resolver=_public_resolver))


def test_rejects_hostname_resolving_to_private_ip():
    with pytest.raises(ImageFetchError):
        _run(validate_url("https://evil.example/img.png", resolver=_private_resolver))


def test_accepts_hostname_resolving_to_public_ip():
    _run(validate_url("https://res.cloudinary.com/img.png", resolver=_public_resolver))


def test_allowed_host_suffix_enforced():
    with pytest.raises(ImageFetchError):
        _run(
            validate_url(
                "https://evil.example/img.png",
                allowed_host_suffixes=("res.cloudinary.com",),
                resolver=_public_resolver,
            )
        )
    # Matching suffix passes.
    _run(
        validate_url(
            "https://res.cloudinary.com/img.png",
            allowed_host_suffixes=("res.cloudinary.com",),
            resolver=_public_resolver,
        )
    )
    # Subdomain of the allowed suffix also passes.
    _run(
        validate_url(
            "https://sub.res.cloudinary.com/img.png",
            allowed_host_suffixes=("res.cloudinary.com",),
            resolver=_public_resolver,
        )
    )


# --- redirect-hop enforcement via the real fetcher ---


def test_redirect_to_private_ip_is_rejected():
    data = png_bytes(2, 2)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                302, headers={"location": "https://internal.example/secret.png"}
            )
        return httpx.Response(200, content=data, headers={"content-type": "image/png"})

    async def resolver(host: str) -> list[str]:
        if host == "internal.example":
            return ["10.0.0.9"]
        return ["93.184.216.34"]

    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    fetcher = HttpxImageFetcher(
        max_bytes=1_000_000,
        timeout_s=5.0,
        allowed_mime_types=("image/png",),
        client_factory=factory,
        resolver=resolver,
    )
    with pytest.raises(ImageFetchError):
        _run(fetcher.fetch("https://public.example/redirect.png"))
    assert calls["n"] == 1  # never followed the redirect to the disallowed host


def test_redirect_to_public_host_is_followed():
    data = png_bytes(2, 2)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(302, headers={"location": "https://cdn.example/final.png"})
        return httpx.Response(200, content=data, headers={"content-type": "image/png"})

    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    fetcher = HttpxImageFetcher(
        max_bytes=1_000_000,
        timeout_s=5.0,
        allowed_mime_types=("image/png",),
        client_factory=factory,
        resolver=_public_resolver,
    )
    fetched = _run(fetcher.fetch("https://public.example/redirect.png"))
    assert fetched.data == data
    assert calls["n"] == 2
