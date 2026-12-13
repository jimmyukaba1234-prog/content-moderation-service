"""Health and readiness endpoint tests."""

from __future__ import annotations

from app.health.checks import (
    CheckResult,
    clear_readiness_checks,
    register_readiness_check,
)


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"]
    assert body["version"]
    assert body["environment"]


def test_ready_ok_with_no_checks(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"] == []


def test_request_id_header_echoed(client):
    resp = client.get("/health", headers={"X-Request-ID": "test-correlation-id"})
    assert resp.headers["X-Request-ID"] == "test-correlation-id"


def test_request_id_generated_when_absent(client):
    resp = client.get("/health")
    assert resp.headers.get("X-Request-ID")


def test_ready_reports_not_ready_when_a_check_fails(client):
    clear_readiness_checks()

    async def failing_check() -> CheckResult:
        return CheckResult(name="dummy", ok=False, detail="simulated")

    register_readiness_check(failing_check)
    try:
        resp = client.get("/ready")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "not_ready"
        assert body["checks"][0]["name"] == "dummy"
        assert body["checks"][0]["ok"] is False
    finally:
        clear_readiness_checks()
