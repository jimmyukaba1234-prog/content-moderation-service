"""Multimodal consistency checking — interface + input/result contracts.

A consistency checker compares a listing's signals (title, description, category,
image findings, OCR text) against each other to surface mismatches such as
IMAGE_MISMATCH / IMAGE_MISLEADING / PRODUCT_MISREPRESENTED. Phase 3 ships only the
interface and a mock; it is never mandatory and does no hardcoded CV heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from app.domain.content import ModerationProduct
from app.domain.models import Evidence, Violation


@dataclass
class ConsistencyInput:
    product: ModerationProduct
    ocr_text: str = ""
    image_reasons: list[str] = field(default_factory=list)


@dataclass
class ConsistencyResult:
    violations: list[Violation] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)


@runtime_checkable
class ConsistencyChecker(Protocol):
    async def check(self, request: ConsistencyInput) -> ConsistencyResult:
        ...
