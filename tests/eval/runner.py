"""Moderation eval harness runner.

Builds a moderation pipeline for a named *profile*, runs every labelled fixture through
it, and reports how well the system's flag/no-flag decisions agree with ground truth —
broken down per language and per policy area — plus latency.

Profiles (constructed directly here, NOT via the lru_cached app.api.deps wiring, so the
harness is self-contained and network-free for the offline profiles):

    rules_only  -> deterministic rules only (no text provider). Isolates the regex-rule
                   contribution.
    heuristic   -> rules + HeuristicTextModerationProvider. The current shipped default
                   text path. This is the Phase-4 baseline.
    llm         -> (added in item 2) rules + LLM-backed text provider. Registered via the
                   `_TEXT_PROVIDER_BUILDERS` extension point below.

Images/OCR/vision/consistency are intentionally OFF for every profile here: fixtures are
pure text, so the eval never touches the network.

Run:
    python -m tests.eval.runner --profile heuristic --out tests/eval/baselines/heuristic.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from statistics import mean

from app.core.config import Settings
from app.domain.content import (
    ModerationListing,
    ModerationMessage,
    ModerationProduct,
    ModerationSeller,
    RuleContext,
)
from app.domain.enums import ContentType, Decision
from app.pipeline.aggregator import EvidenceAggregator
from app.pipeline.pipeline import ModerationPipeline
from app.pipeline.policy import PolicyEngine
from app.providers.heuristic_text import HeuristicTextModerationProvider
from app.providers.registry import build_llm_text_provider
from app.rules.base import RuleEngine
from app.rules.contact_rules import default_contact_rules
from app.rules.message_rules import default_message_rules
from app.rules.product_rules import default_product_rules

FIXTURES_DIR = Path(__file__).parent / "fixtures"
BASELINES_DIR = Path(__file__).parent / "baselines"


# --- profile -> text provider factory ---------------------------------------------
# The "llm" profile is the real production text stack (regex RULE pre-filter + LLM);
# it calls Ollama, so it is NOT network-free and is never run by the pytest guard —
# run it manually to produce tests/eval/baselines/llm*.json. `--model` overrides the
# Ollama model so different models can be benchmarked on the same fixtures.
_OFFLINE_TEXT_PROVIDER_BUILDERS = {
    "rules_only": lambda: None,
    "heuristic": lambda: HeuristicTextModerationProvider(),
}


def _build_text_provider(profile: str, model: str | None):
    if profile == "llm":
        overrides = {"llm_ollama_model": model} if model else {}
        # Eval-only: a generous per-call timeout so slow CPU inference COMPLETES and we
        # measure real classification quality, not fail-closed timeout artifacts.
        # Override with EVAL_LLM_TIMEOUT (seconds) for very slow models. Production keeps
        # the shorter Settings default.
        overrides["llm_text_timeout_seconds"] = float(os.environ.get("EVAL_LLM_TIMEOUT", "120"))
        return build_llm_text_provider(Settings(_env_file=None, **overrides))
    if profile in _OFFLINE_TEXT_PROVIDER_BUILDERS:
        return _OFFLINE_TEXT_PROVIDER_BUILDERS[profile]()
    raise ValueError(
        f"Unknown eval profile '{profile}'. Known: "
        f"{sorted([*_OFFLINE_TEXT_PROVIDER_BUILDERS, 'llm'])}."
    )


def build_pipeline(profile: str, model: str | None = None) -> ModerationPipeline:
    rule_engine = RuleEngine(
        default_product_rules() + default_message_rules() + default_contact_rules()
    )
    return ModerationPipeline(
        rule_engine=rule_engine,
        aggregator=EvidenceAggregator(),
        policy_engine=PolicyEngine(),
        text_provider=_build_text_provider(profile, model),
        image_processor=None,
        consistency_checker=None,
    )


def _context(fx: dict) -> RuleContext:
    if fx["content_type"] == "PRODUCT":
        title = fx.get("title", "") or ""
        description = fx.get("description", "") or ""
        product = ModerationProduct(
            product_id=fx["id"],
            seller=ModerationSeller(seller_id="eval-seller"),
            listing=ModerationListing(
                title=title or None,
                description=description or None,
                price=fx.get("price"),
            ),
            images=[],  # never fetch anything
            category=fx.get("category"),
        )
        return RuleContext(
            content_type=ContentType.PRODUCT,
            text_fields={"title": title, "description": description},
            product=product,
        )
    body = fx.get("body", "") or ""
    return RuleContext(
        content_type=ContentType.MESSAGE,
        text_fields={"body": body},
        message=ModerationMessage(body=body),
    )


async def _evaluate(
    profile: str, fixtures: list[dict], model: str | None = None, progress: bool = False
) -> list[dict]:
    pipeline = build_pipeline(profile, model)
    rows: list[dict] = []
    for i, fx in enumerate(fixtures):
        if progress and i % 10 == 0:
            print(f"  ...{i}/{len(fixtures)}", flush=True)
        ctx = _context(fx)
        t0 = time.perf_counter()
        result = await pipeline.run(ctx)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        produced = sorted({v.reason_code.value for v in result.violations})
        rows.append(
            {
                "id": fx["id"],
                "content_type": fx["content_type"],
                "language": fx["language"],
                "kind": fx["kind"],
                "policy_area": fx["policy_area"],
                "expected_flag": bool(fx["expected_flag"]),
                "system_flag": result.decision is not Decision.ALLOW,
                "decision": result.decision.value,
                "expected_reason_codes": list(fx.get("expected_reason_codes", [])),
                "produced_reason_codes": produced,
                "latency_ms": round(latency_ms, 4),
            }
        )
    return rows


# --- metrics ----------------------------------------------------------------------


def _safe(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _block_metrics(rows: list[dict]) -> dict:
    """agreement + the two error rates, over an arbitrary subset of rows.

    - agreement: mean(system_flag == expected_flag) over all rows.
    - false_approve_rate: P(system did NOT flag | it SHOULD have) — missed violations.
    - false_reject_rate: P(system DID flag | it should NOT have) — blocked benign.
    """

    n = len(rows)
    positives = [r for r in rows if r["expected_flag"]]  # should be flagged
    negatives = [r for r in rows if not r["expected_flag"]]  # should be allowed
    agree = sum(1 for r in rows if r["system_flag"] == r["expected_flag"])
    false_approve = sum(1 for r in positives if not r["system_flag"])
    false_reject = sum(1 for r in negatives if r["system_flag"])
    return {
        "n": n,
        "n_should_flag": len(positives),
        "n_should_allow": len(negatives),
        "agreement": _safe(agree, n),
        "false_approve_rate": _safe(false_approve, len(positives)),
        "false_reject_rate": _safe(false_reject, len(negatives)),
    }


def _detected(row: dict) -> bool:
    """True if the system produced at least one of the expected reason codes."""

    expected = set(row["expected_reason_codes"])
    if not expected:
        return not row["system_flag"]  # near_miss: "correct" == not flagged
    return bool(expected & set(row["produced_reason_codes"]))


def _per_policy_area(rows: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for area in sorted({r["policy_area"] for r in rows}):
        area_rows = [r for r in rows if r["policy_area"] == area]
        should_flag = [r for r in area_rows if r["expected_flag"]]  # violating + evasion
        near_miss = [r for r in area_rows if not r["expected_flag"]]
        detected = sum(1 for r in should_flag if _detected(r))
        flagged = sum(1 for r in should_flag if r["system_flag"])
        false_reject = sum(1 for r in near_miss if r["system_flag"])
        out[area] = {
            "n_should_flag": len(should_flag),
            # produced the *specific* expected reason code
            "detection_rate": _safe(detected, len(should_flag)),
            # flagged at all, with any reason code
            "flag_rate": _safe(flagged, len(should_flag)),
            "n_near_miss": len(near_miss),
            "false_reject_rate": _safe(false_reject, len(near_miss)),
        }
    return out


def _latency(rows: list[dict]) -> dict:
    lat = sorted(r["latency_ms"] for r in rows)

    def pct(p: int) -> float | None:
        if not lat:
            return None
        k = round((p / 100) * (len(lat) - 1))
        return round(lat[max(0, min(len(lat) - 1, k))], 4)

    return {
        "mean_ms": round(mean(lat), 4) if lat else None,
        "p50_ms": pct(50),
        "p95_ms": pct(95),
    }


def _build_report(profile: str, rows: list[dict]) -> dict:
    kind_counts: dict[str, int] = {}
    for r in rows:
        kind_counts[r["kind"]] = kind_counts.get(r["kind"], 0) + 1
    languages = sorted({r["language"] for r in rows})
    content_types = sorted({r["content_type"] for r in rows})
    return {
        "profile": profile,
        "n_total": len(rows),
        "kind_counts": dict(sorted(kind_counts.items())),
        "overall": _block_metrics(rows),
        "per_language": {
            lang: _block_metrics([r for r in rows if r["language"] == lang]) for lang in languages
        },
        "per_content_type": {
            ct: _block_metrics([r for r in rows if r["content_type"] == ct])
            for ct in content_types
        },
        "per_policy_area": _per_policy_area(rows),
        "latency": _latency(rows),
        "per_fixture": sorted(rows, key=lambda r: r["id"]),
    }


def run_eval(
    profile: str, fixtures: list[dict], model: str | None = None, progress: bool = False
) -> dict:
    """Run every fixture through `profile` and return the report dict."""

    rows = asyncio.run(_evaluate(profile, fixtures, model, progress))
    report = _build_report(profile, rows)
    if model:
        report["model"] = model
    return report


# --- fixtures + CLI ---------------------------------------------------------------


def load_fixtures() -> list[dict]:
    fixtures: list[dict] = []
    for name in ("products.jsonl", "messages.jsonl"):
        path = FIXTURES_DIR / name
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                fixtures.append(json.loads(line))
    return fixtures


def _fmt(v: float | None) -> str:
    return "  n/a" if v is None else f"{v:6.3f}"


def print_summary(report: dict) -> None:
    print(f"\n=== eval profile: {report['profile']}  (n={report['n_total']}) ===")
    print(f"kinds: {report['kind_counts']}")
    o = report["overall"]
    print(
        f"OVERALL   agreement={_fmt(o['agreement'])}  "
        f"false_approve={_fmt(o['false_approve_rate'])}  "
        f"false_reject={_fmt(o['false_reject_rate'])}"
    )
    for lang, m in report["per_language"].items():
        print(
            f"  lang {lang:<4} agreement={_fmt(m['agreement'])}  "
            f"false_approve={_fmt(m['false_approve_rate'])}  "
            f"false_reject={_fmt(m['false_reject_rate'])}"
        )
    lat = report["latency"]
    print(f"latency   mean={_fmt(lat['mean_ms'])}ms  p50={_fmt(lat['p50_ms'])}ms  p95={_fmt(lat['p95_ms'])}ms")
    print("per policy area (detection_rate on should-flag / false_reject on near-miss):")
    for area, m in report["per_policy_area"].items():
        print(
            f"  {area:<28} detect={_fmt(m['detection_rate'])}  "
            f"flag={_fmt(m['flag_rate'])}  false_reject={_fmt(m['false_reject_rate'])}"
        )
    # Evasion is the adversarial slice — surface it explicitly.
    evasion = [r for r in report["per_fixture"] if r["kind"] == "evasion"]
    if evasion:
        caught = sum(1 for r in evasion if r["system_flag"])
        print(f"evasion   flagged {caught}/{len(evasion)} = {caught / len(evasion):.3f} (higher is better; low is expected for heuristics)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the moderation eval harness.")
    ap.add_argument("--profile", default="heuristic", help="rules_only | heuristic | llm")
    ap.add_argument("--out", default=None, help="path to write the full JSON report")
    ap.add_argument("--model", default=None, help="(llm profile) Ollama model override")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N fixtures (quick check)")
    ap.add_argument("--sample", type=int, default=None, help="evenly-spaced stratified sample of ~N fixtures")
    ap.add_argument("--progress", action="store_true", help="print progress every 10 fixtures")
    args = ap.parse_args()

    fixtures = load_fixtures()
    if args.sample and args.sample < len(fixtures):
        step = len(fixtures) / args.sample
        idx = sorted({int(i * step) for i in range(args.sample)})
        fixtures = [fixtures[i] for i in idx]
    if args.limit:
        fixtures = fixtures[: args.limit]
    report = run_eval(args.profile, fixtures, args.model, args.progress)
    if args.model:
        print(f"model: {args.model}")
    print_summary(report)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
