"""Image validation.

Validates downloaded bytes by sniffing the real format (magic bytes) rather than
trusting the declared content-type, then enforces format and dimension limits. Raises
`ImageValidationError` on anything unrecognized, corrupt, or out of bounds.
"""

from __future__ import annotations

from app.core.errors import ImageValidationError
from app.imaging.fetcher import FetchedImage
from app.imaging.info import ImageInfo, sniff_image

_DEFAULT_FORMATS = ("PNG", "JPEG", "GIF", "WEBP")


class ImageValidator:
    def __init__(
        self,
        *,
        max_dimension: int,
        allowed_formats: tuple[str, ...] = _DEFAULT_FORMATS,
        min_dimension: int = 1,
    ) -> None:
        self._max_dimension = max_dimension
        self._min_dimension = min_dimension
        self._allowed_formats = {f.upper() for f in allowed_formats}

    def validate(self, fetched: FetchedImage) -> ImageInfo:
        info = sniff_image(fetched.data)  # raises ImageValidationError if corrupt/unknown
        if info.format not in self._allowed_formats:
            raise ImageValidationError(
                "Unsupported image format.", details={"format": info.format}
            )
        if info.width > self._max_dimension or info.height > self._max_dimension:
            raise ImageValidationError(
                "Image dimensions exceed the allowed maximum.",
                details={"width": info.width, "height": info.height},
            )
        if info.width < self._min_dimension or info.height < self._min_dimension:
            raise ImageValidationError("Image dimensions below the allowed minimum.")
        return info
