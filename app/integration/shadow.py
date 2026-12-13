"""Per-surface shadow (observe-only) mode for the integration boundary.

When a surface runs in shadow mode the pipeline still produces — and the caller still
persists — the full, real verdict. Only the EFFECTIVE decision handed back to Marketplace is
forced to ALLOW, with the real verdict carried alongside as `recommendedDecision` and a
`shadow: true` marker. Marketplace therefore records what the engine *would* have done without
hiding, blocking, or retracting anything. This keeps shadowing a boundary concern: the
domain pipeline and policy engine are entirely unaware of it.
"""

from __future__ import annotations

from collections.abc import Iterable

from app.domain.enums import Decision


def resolve_effective_decision(
    surface: str, decision: Decision, shadow_surfaces: Iterable[str]
) -> tuple[Decision, bool, Decision | None]:
    """Map a real verdict to its effective form for a surface.

    Returns ``(effective_decision, shadow, recommended_decision)``:
    - shadowed surface  -> ``(Decision.ALLOW, True, decision)``  (never enforce)
    - enforcing surface -> ``(decision, False, None)``           (passthrough)
    """

    shadowed = {s.strip().lower() for s in shadow_surfaces}
    if surface.strip().lower() in shadowed:
        return Decision.ALLOW, True, decision
    return decision, False, None
