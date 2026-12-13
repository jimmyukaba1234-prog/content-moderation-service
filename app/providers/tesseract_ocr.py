"""Real local OCR via the system `tesseract` binary.

Opt-in only (`OCR_PROVIDER=tesseract`): requires the `tesseract-ocr` system package
to be installed on the deployment host. Not auto-detected at runtime — the registry
fails fast at boot (`ValueError`) if configured without the binary present, rather
than silently degrading per-call. No vendor credentials involved; this runs entirely
locally, which is why it's a genuine "real" OCR path even in an environment with no
paid AI credentials.

Never logs the extracted text itself (only success/failure and length) — OCR output
can contain phone numbers, payment details, or other sensitive text.
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from app.core.logging import get_logger
from app.domain.models import OCRResult
from app.domain.providers import OCRInput
from app.providers.base import BaseOCRProvider

logger = get_logger("app.providers.tesseract_ocr")


class TesseractOCRProvider(BaseOCRProvider):
    name = "tesseract-ocr"
    model = "tesseract"

    async def _extract_text(self, request: OCRInput) -> OCRResult:
        fd, path = tempfile.mkstemp(prefix="modocr_", suffix=".img")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(request.data)

            proc = await asyncio.create_subprocess_exec(
                "tesseract", path, "stdout", "--psm", "6",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, _stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=self.timeout_s
                )
            except BaseException:
                # Covers both a direct timeout here AND cancellation delivered from
                # the outer `guarded_call` timeout — either way, never leak the
                # subprocess.
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                raise

            if proc.returncode != 0:
                raise RuntimeError("tesseract exited with a non-zero status")

            text = stdout.decode("utf-8", errors="replace").strip()
            logger.info(
                "tesseract_ocr_complete",
                extra={"event": "tesseract_ocr_complete", "text_length": len(text)},
            )
            return OCRResult(
                provider=self.name,
                reference=request.reference,
                text=text,
                confidence=0.7 if text else None,
            )
        finally:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
