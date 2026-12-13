"""Fast guard for the eval harness: fixture schema validity + runner sanity.

This is NOT the eval itself (that's `python -m tests.eval.runner`). It just ensures the
labelled fixtures stay well-formed and the runner produces a well-shaped report, so the
baseline stays trustworthy. Runs offline in well under a second.
"""

from __future__ import annotations

from tests.eval.runner import load_fixtures, run_eval

_REQUIRED_KEYS = {
    "id",
    "content_type",
    "language",
    "kind",
    "policy_area",
    "expected_flag",
    "expected_reason_codes",
}


def test_fixtures_conform_to_schema():
    fixtures = load_fixtures()
    assert fixtures, "no fixtures loaded"
    seen_ids: set[str] = set()
    for fx in fixtures:
        missing = _REQUIRED_KEYS - fx.keys()
        assert not missing, f"{fx.get('id')} missing keys: {missing}"
        assert fx["id"] not in seen_ids, f"duplicate id {fx['id']}"
        seen_ids.add(fx["id"])
        assert fx["content_type"] in {"PRODUCT", "MESSAGE"}
        assert fx["language"] in {"en", "pcm"}
        assert fx["kind"] in {"violating", "near_miss", "evasion"}
        assert isinstance(fx["expected_reason_codes"], list)
        if fx["content_type"] == "PRODUCT":
            assert "title" in fx and "description" in fx
        else:
            assert "body" in fx
        # Ground-truth invariants.
        if fx["kind"] == "near_miss":
            assert fx["expected_flag"] is False
            assert fx["expected_reason_codes"] == []
        else:  # violating | evasion
            assert fx["expected_flag"] is True
            assert fx["expected_reason_codes"], f"{fx['id']} should name expected codes"


def test_both_languages_and_content_types_present():
    fixtures = load_fixtures()
    langs = {fx["language"] for fx in fixtures}
    cts = {fx["content_type"] for fx in fixtures}
    assert langs == {"en", "pcm"}, langs
    assert cts == {"PRODUCT", "MESSAGE"}, cts


def test_has_at_least_twenty_evasion_cases():
    fixtures = load_fixtures()
    evasion = [fx for fx in fixtures if fx["kind"] == "evasion"]
    assert len(evasion) >= 20, f"only {len(evasion)} evasion fixtures"


def test_runner_report_shape_and_ranges():
    fixtures = load_fixtures()
    report = run_eval("heuristic", fixtures)
    for key in (
        "profile",
        "n_total",
        "kind_counts",
        "overall",
        "per_language",
        "per_content_type",
        "per_policy_area",
        "latency",
        "per_fixture",
    ):
        assert key in report, f"report missing {key}"
    assert report["n_total"] == len(fixtures)
    assert len(report["per_fixture"]) == len(fixtures)

    def _in_unit(v):
        assert v is None or (0.0 <= v <= 1.0), f"metric out of range: {v}"

    for block in (report["overall"], *report["per_language"].values()):
        _in_unit(block["agreement"])
        _in_unit(block["false_approve_rate"])
        _in_unit(block["false_reject_rate"])
    for area in report["per_policy_area"].values():
        _in_unit(area["detection_rate"])
        _in_unit(area["flag_rate"])
        _in_unit(area["false_reject_rate"])
    assert report["latency"]["mean_ms"] is not None


def test_rules_only_profile_runs():
    fixtures = load_fixtures()
    report = run_eval("rules_only", fixtures)
    assert report["profile"] == "rules_only"
    assert report["n_total"] == len(fixtures)
