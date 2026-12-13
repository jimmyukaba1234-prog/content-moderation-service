"""Application-level tests: the app builds and routes are registered correctly."""

from __future__ import annotations

from app.main import create_app


def _registered_paths(app) -> set[str]:
    """Collect concrete route paths, recursing into included-router wrappers.

    Newer Starlette wraps `include_router` results in objects that expose their
    sub-routes via `original_router` rather than a flat `.path`.
    """
    paths: set[str] = set()

    def visit(routes):
        for route in routes:
            path = getattr(route, "path", None)
            if path is not None:
                paths.add(path)
            wrapped = getattr(route, "original_router", None)
            if wrapped is not None:
                visit(wrapped.routes)

    visit(app.routes)
    return paths


def test_app_starts_and_metadata_present():
    app = create_app()
    assert app.title == "content-moderation-service"
    assert app.version


def test_expected_routes_registered():
    app = create_app()
    paths = _registered_paths(app)
    assert "/health" in paths
    assert "/ready" in paths
    # OpenAPI docs available during development.
    assert "/openapi.json" in paths
    assert "/docs" in paths


def test_moderation_endpoints_registered(client):
    # Phase 2A wires in the product and message moderation endpoints.
    # Use the OpenAPI schema as the source of truth for full (prefixed) paths, since
    # this Starlette applies router prefixes at mount time (not on child .path).
    paths = set(client.get("/openapi.json").json()["paths"].keys())
    assert "/api/v1/moderate/product" in paths
    assert "/api/v1/moderate/message" in paths
    # Report / lookup endpoints remain deferred to later phases.
    assert not any(p.startswith("/api/v1/moderations") for p in paths)


def test_openapi_schema_builds(client):
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    assert resp.json()["info"]["title"] == "content-moderation-service"
