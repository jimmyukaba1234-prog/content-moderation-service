"""Helpers for imaging tests: minimal valid image byte payloads and a fake fetcher.

Not a test module (no `test_` prefix), so pytest does not collect it.
"""

from __future__ import annotations

import os
import struct
import tempfile

from app.imaging.fetcher import FetchedImage


def png_bytes(width: int = 1, height: int = 1) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_len = struct.pack(">I", 13)
    ihdr = b"IHDR" + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    return sig + ihdr_len + ihdr + b"\x00" * 8


def gif_bytes(width: int = 1, height: int = 1) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00" * 10


def jpeg_bytes(width: int = 1, height: int = 1) -> bytes:
    return (
        b"\xff\xd8\xff\xc0\x00\x11\x08"
        + struct.pack(">HH", height, width)
        + b"\x00" * 20
    )


def corrupt_bytes() -> bytes:
    # PNG signature but a truncated/broken header.
    return b"\x89PNG\r\n\x1a\nBROKEN"


# --- Real (Pillow-encoded) images for perceptual-hash / OCR tests ------------------


def real_photo_png(seed: int = 0, size: int = 128) -> bytes:
    """A deterministic, high-frequency structured PNG so pHash is meaningful: distinct
    seeds are perceptually far apart, the same seed reproduces the same image."""
    import io

    from PIL import Image

    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            px[x, y] = (
                (x * 7 + y * 3 + seed * 53) % 256,
                ((x ^ y) * 5 + seed * 17) % 256,
                ((x * y) // 4 + seed * 29) % 256,
            )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def near_duplicate_png(seed: int = 0, size: int = 128) -> bytes:
    """real_photo_png(seed) with a small corner patch changed — perceptually a
    near-duplicate (small Hamming distance), not byte-identical."""
    import io

    from PIL import Image

    img = Image.open(io.BytesIO(real_photo_png(seed, size))).convert("RGB")
    px = img.load()
    for yy in range(4):
        for xx in range(4):
            px[xx, yy] = (255, 255, 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def text_image_png(text: str, width: int = 260, height: int = 60) -> bytes:
    """A white PNG with black text drawn on it (for OCR tests)."""
    import io

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(img).text((6, 20), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeFetcher:
    """An ImageFetcher that returns preset bytes (optionally via a real temp file)."""

    def __init__(self, data: bytes, *, make_temp: bool = True, raise_error: Exception | None = None):
        self._data = data
        self._make_temp = make_temp
        self._raise_error = raise_error
        self.last_path: str | None = None

    async def fetch(self, url: str) -> FetchedImage:
        if self._raise_error is not None:
            raise self._raise_error
        path = None
        if self._make_temp:
            fd, path = tempfile.mkstemp(prefix="modimgtest_", suffix=".img")
            with os.fdopen(fd, "wb") as fh:
                fh.write(self._data)
            self.last_path = path
        return FetchedImage(data=self._data, declared_mime="image/png", path=path)
