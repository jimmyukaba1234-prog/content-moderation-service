"""API tests for the moderation endpoints."""

from __future__ import annotations


def test_moderate_product_clean_allows(client):
    resp = client.post("/api/v1/moderate/product", json={"product_id": "prod_clean"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "ALLOW"
    assert body["policy_version"]
    assert body["moderation_id"]


def test_moderate_product_prohibited_removes(client):
    resp = client.post("/api/v1/moderate/product", json={"product_id": "prod_prohibited"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "REMOVE"
    assert any(v["reason_code"] == "PRODUCT_PROHIBITED" for v in body["violations"])


def test_moderate_product_missing_content_warns(client):
    resp = client.post(
        "/api/v1/moderate/product", json={"product_id": "prod_missing_title"}
    )
    assert resp.status_code == 200
    assert resp.json()["decision"] == "WARN"


def test_moderate_product_not_found_returns_404(client):
    resp = client.post("/api/v1/moderate/product", json={"product_id": "nope"})
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "content_not_found"


def test_moderate_product_resolver_failure_returns_502(client):
    resp = client.post("/api/v1/moderate/product", json={"product_id": "prod_error"})
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "resolver_error"


def test_moderate_product_invalid_request_returns_422(client):
    resp = client.post("/api/v1/moderate/product", json={})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "validation_error"


def test_moderate_message_clean_delivers(client):
    resp = client.post(
        "/api/v1/moderate/message", json={"text": "hello, is this still available?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["deliver"] is True
    assert body["result"]["decision"] == "ALLOW"


def test_moderate_message_credential_blocked(client):
    resp = client.post(
        "/api/v1/moderate/message",
        json={"text": "please send me your password and the otp"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["deliver"] is False


def test_moderate_message_empty_text_returns_422(client):
    resp = client.post("/api/v1/moderate/message", json={"text": ""})
    assert resp.status_code == 422
