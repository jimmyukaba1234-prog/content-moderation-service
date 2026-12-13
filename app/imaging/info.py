"""Dependency-free image format + dimension sniffing.

Reads only header bytes to determine format and pixel dimensions for PNG, GIF, JPEG,
and WEBP. This avoids pulling in Pillow (and native build deps) for a foundation
phase; a richer validator can swap in later. If the bytes are not a recognizable,
well-formed image header, `sniff_image` raises `ImageValidationError` (our
corrupt/unsupported-image signal).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from app.core.errors import ImageValidationError

_FORMAT_MIME = {
    "PNG": "image/png",
    "GIF": "image/gif",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
}


@dataclass(frozen=True)
class ImageInfo:
    format: str
    mime_type: str
    width: int
    height: int


def _sniff_png(data: bytes) -> tuple[int, int] | None:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    # IHDR must follow; width/height are big-endian uint32 at offset 16.
    if len(data) < 24 or data[12:16] != b"IHDR":
        raise ImageValidationError("Corrupt PNG header.")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _sniff_gif(data: bytes) -> tuple[int, int] | None:
    if data[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    if len(data) < 10:
        raise ImageValidationError("Corrupt GIF header.")
    width, height = struct.unpack("<HH", data[6:10])
    return width, height


def _sniff_webp(data: bytes) -> tuple[int, int] | None:
    if len(data) < 16 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    try:
        if chunk == b"VP8 ":
            # Lossy: dimensions in the frame header (14-bit each), little-endian.
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return w, h
        if chunk == b"VP8L":
            b0, b1, b2, b3 = data[21], data[22], data[23], data[24]
            w = ((b1 & 0x3F) << 8 | b0) + 1
            h = ((b3 & 0x0F) << 10 | b2 << 2 | (b1 & 0xC0) >> 6) + 1
            return w, h
        if chunk == b"VP8X":
            w = (data[24] | data[25] << 8 | data[26] << 16) + 1
            h = (data[27] | data[28] << 8 | data[29] << 16) + 1
            return w, h
    except (IndexError, struct.error) as exc:
        raise ImageValidationError("Corrupt WEBP header.") from exc
    raise ImageValidationError("Unsupported WEBP variant.")


def _sniff_jpeg(data: bytes) -> tuple[int, int] | None:
    if data[:2] != b"\xff\xd8":
        return None
    # Walk the marker segments to find a Start-Of-Frame (SOFn) with dimensions.
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        # SOF0..SOF15 excluding DHT(0xC4), DAC(0xCC), and RSTn.
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if i + 9 > n:
                break
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return width, height
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        # Skip this segment using its length field.
        if i + 4 > n:
            break
        seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
        i += 2 + seg_len
    raise ImageValidationError("Corrupt or truncated JPEG (no frame header).")


_SNIFFERS = (
    ("PNG", _sniff_png),
    ("GIF", _sniff_gif),
    ("WEBP", _sniff_webp),
    ("JPEG", _sniff_jpeg),
)


def sniff_image(data: bytes) -> ImageInfo:
    """Return ImageInfo for recognized image bytes, else raise ImageValidationError."""

    if not data:
        raise ImageValidationError("Empty image data.")
    for fmt, sniffer in _SNIFFERS:
        dims = sniffer(data)
        if dims is not None:
            width, height = dims
            if width <= 0 or height <= 0:
                raise ImageValidationError(f"Invalid {fmt} dimensions.")
            return ImageInfo(format=fmt, mime_type=_FORMAT_MIME[fmt], width=width, height=height)
    raise ImageValidationError("Unrecognized or unsupported image format.")
