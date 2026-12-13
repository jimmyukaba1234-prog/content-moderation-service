"""Real NSFW-model smoke test — runs INSIDE the `[ml]` Docker image (torch installed).

Cannot run on the dev host (torch is not installed there — slow to fetch on x86_64 macOS),
so CI builds the worker image with `--build-arg INSTALL_ML=true` and runs this. It proves,
with the REAL model (no fakes):

  1. FalconsaiNsfwProvider loads the HF `Falconsai/nsfw_image_detection` classifier,
  2. it runs on a synthetic image and returns a well-formed ProviderResult,
  3. a plain/benign synthetic image is NOT flagged as sexual.

Exits non-zero on any failure. Usage: `python -m scripts.nsfw_smoke`
"""

from __future__ import annotations

import asyncio
import io
import time

from PIL import Image

from app.domain.enums import ReasonCode
from app.domain.providers import ImageModerationInput
from app.providers.nsfw_falconsai import FalconsaiNsfwProvider


def _benign_png() -> bytes:
    # A plain mid-grey image with a few coloured blocks — benign, non-degenerate content.
    img = Image.new("RGB", (224, 224), (128, 128, 128))
    for x in range(0, 224, 32):
        for y in range(0, 224, 32):
            if (x // 32 + y // 32) % 2 == 0:
                for i in range(x, min(x + 32, 224)):
                    for j in range(y, min(y + 32, 224)):
                        img.putpixel((i, j), (90, 140, 200))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


async def main() -> int:
    failures: list[str] = []
    provider = FalconsaiNsfwProvider()  # no seam → loads the real HF pipeline (needs [ml])

    t0 = time.perf_counter()
    try:
        result = await provider.moderate(
            ImageModerationInput(reference="smoke://benign", data=_benign_png(), context={})
        )
    except Exception as exc:  # noqa: BLE001 - smoke must surface any load/run failure
        print(f"  FAIL: NSFW provider raised: {exc!r}")
        return 1
    dt = (time.perf_counter() - t0) * 1000
    print(f"  [timing] model load + classify: {dt:.0f} ms")

    if not hasattr(result, "violations"):
        failures.append("provider did not return a ProviderResult")
    codes = {v.reason_code for v in result.violations}
    print(f"  provider={result.provider} model={result.model} violations={sorted(c.value for c in codes)}")
    if ReasonCode.IMAGE_SEXUAL in codes:
        failures.append("benign synthetic image was flagged IMAGE_SEXUAL")

    print("\n=== result ===")
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        return 1
    print("  PASS: Falconsai NSFW model loaded, classified a benign image, no false IMAGE_SEXUAL")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
