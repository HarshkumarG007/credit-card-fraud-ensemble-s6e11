"""
nexus/tests/security/test_api_security.py — N3-1 / N3-5
======================================================
Security, fail-closed integrity, crawl & rate-limit enforcement tests for nexus/api:
  - Missing or tampered bundle refuses strict startup & returns structured 503 at runtime
  - Crawls ALL 19 GET endpoints asserting zero forbidden keys and n >= K_MIN on cell data
  - Rate limit (429), oversized request (413), security headers, strict CORS
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.api.app.bundle_loader import BundleIntegrityError, BundleStore
from nexus.api.app.main import create_app
from nexus.api.app.settings import Settings, resolve_client_ip
from nexus.research.export_gate import FORBIDDEN_KEYS, K_MIN

MOCK_BUNDLE = ROOT / "nexus" / "mock" / "bundle"


def _walk_json_keys(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk_json_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_json_keys(item)


class TestFailClosedIntegrity:
    def test_strict_startup_refuses_tampered_bundle(self, tmp_path: Path):
        tampered = tmp_path / "bundle"
        shutil.copytree(MOCK_BUNDLE, tampered)
        # Tamper one metric without updating manifest hash
        unc = tampered / "uncertainty.json"
        unc.write_text(unc.read_text(encoding="utf-8").replace("0.949422", "0.999999"), encoding="utf-8")

        app = create_app(Settings(bundle_dir=tampered, strict_startup=True))
        with pytest.raises(BundleIntegrityError), TestClient(app):
            pass

    def test_runtime_returns_structured_503_on_missing_or_tampered_bundle(self, tmp_path: Path):
        missing = tmp_path / "nonexistent_bundle"
        app = create_app(Settings(bundle_dir=missing, strict_startup=False))
        with TestClient(app) as client:
            for endpoint in ["/api/v1/health", "/api/v1/overview", "/api/v1/models"]:
                res = client.get(endpoint)
                assert res.status_code == 503
                body = res.json()
                assert body["error"]["code"] == "BUNDLE_UNAVAILABLE"

        tampered = tmp_path / "tampered"
        shutil.copytree(MOCK_BUNDLE, tampered)
        (tampered / "models.json").write_text('{"rows":[]}', encoding="utf-8")
        app2 = create_app(Settings(bundle_dir=tampered, strict_startup=False))
        with TestClient(app2) as client2:
            res2 = client2.get("/api/v1/health")
            assert res2.status_code == 503
            assert res2.json()["error"]["code"] == "BUNDLE_UNAVAILABLE"


class TestAPICrawlSecurity:
    def test_all_get_endpoints_forbid_row_ids_and_small_cells(self):
        with TestClient(create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=1000))) as client:
            get_routes = [
                "/api/v1/health",
                "/api/v1/overview",
                "/api/v1/uncertainty",
                "/api/v1/discoveries",
                "/api/v1/discoveries/D001",
                "/api/v1/features",
                "/api/v1/features/graph",
                "/api/v1/features/amount_usd",
                "/api/v1/models",
                "/api/v1/models/graph",
                "/api/v1/models/correlations",
                "/api/v1/models/M01",
                "/api/v1/ensemble",
                "/api/v1/archetypes",
                "/api/v1/archetypes/terrain",
                "/api/v1/errors/segments",
                "/api/v1/calibration",
                "/api/v1/operating/histograms",
                "/api/v1/operating/tiers",
                "/api/v1/validity",
            ]
            for route in get_routes:
                resp = client.get(route)
                assert resp.status_code == 200, f"{route} failed: {resp.status_code}"
                assert resp.headers.get("x-content-type-options") == "nosniff"
                assert resp.headers.get("x-frame-options") == "DENY"
                assert resp.headers.get("referrer-policy") == "no-referrer"
                data = resp.json()
                is_discovery = route.startswith("/api/v1/discoveries")
                for key, val in _walk_json_keys(data):
                    if key in FORBIDDEN_KEYS:
                        # Only projected discovery API items carry public domain ID D###
                        assert is_discovery and key == "id" and isinstance(val, str) and val.startswith("D"), (
                            f"Forbidden key {key!r} leaked in {route}: {val!r}"
                        )
                    if key == "n":
                        assert isinstance(val, int) and not isinstance(val, bool) and val >= K_MIN, (
                            f"Small cell n={val!r} < {K_MIN} in {route}"
                        )


class TestRateLimitAndPayloadLimits:
    def test_rate_limit_429_and_payload_cap_413(self):
        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=3))
        with TestClient(app) as client:
            for _ in range(3):
                assert client.get("/api/v1/health").status_code == 200
            r4 = client.get("/api/v1/health")
            assert r4.status_code == 429
            assert r4.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"

        app_big = create_app(Settings(bundle_dir=MOCK_BUNDLE, max_request_bytes=64))
        with TestClient(app_big) as c2:
            res = c2.post(
                "/api/v1/simulate",
                json={"features": {"amount_usd": 0.5, "velocity_1h": 0.2, "distance_km": 0.4, "ip_risk_score": 0.3}},
            )
            assert res.status_code == 413
            assert res.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


class TestRedBlackHardeningRegressions:
    def test_cursor_unicode_and_int128_overflow_return_422_not_500(self):
        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=1000))
        with TestClient(app) as client:
            for bad_cursor in ["²", "١", "9223372036854775808", "999999999999999999999999", "-1"]:
                resp = client.get(f"/api/v1/discoveries?cursor={bad_cursor}")
                assert resp.status_code == 422, f"Cursor {bad_cursor!r} returned {resp.status_code}"
                assert resp.json()["error"]["code"] == "INVALID_CURSOR"

    def test_streaming_size_cap_negative_cl_and_cors_security_headers_on_errors(self):
        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, max_request_bytes=64, rate_limit_per_min=5))

        # 1. Negative / signed Content-Length rejected cleanly as 400
        with TestClient(app) as client:
            for bad_cl in ["-1", "+10", "1_000", "abc"]:
                r_bad = client.post(
                    "/api/v1/simulate",
                    content=b'{"features":{"amount_usd":0.5}}',
                    headers={"Content-Type": "application/json", "Content-Length": bad_cl, "Origin": "http://127.0.0.1:4174"},
                )
                assert r_bad.status_code == 400
                assert r_bad.json()["error"]["code"] == "INVALID_CONTENT_LENGTH"
                assert r_bad.headers.get("access-control-allow-origin") == "http://127.0.0.1:4174"
                assert r_bad.headers.get("x-content-type-options") == "nosniff"
                assert "etag" not in r_bad.headers

        # 2. Raw ASGI chunked request (omitted Content-Length) > 64 bytes triggers streaming 413
        import asyncio
        big_payload = b'{"features":{"amount_usd":0.5,"velocity_1h":0.2,"distance_km":0.3,"ip_risk_score":0.4}}'

        async def _send_chunked():
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "path": "/api/v1/simulate",
                "raw_path": b"/api/v1/simulate",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"origin", b"http://127.0.0.1:4174"),
                ],
                "client": ("127.0.0.1", 12345),
                "app": app,
            }
            chunks = [big_payload[:30], big_payload[30:]]
            sent_messages = []

            async def receive():
                if chunks:
                    c = chunks.pop(0)
                    return {"type": "http.request", "body": c, "more_body": bool(chunks)}
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(msg):
                sent_messages.append(msg)

            await app(scope, receive, send)
            return sent_messages

        msgs = asyncio.run(_send_chunked())
        start = next(m for m in msgs if m["type"] == "http.response.start")
        hdrs = {k.decode().lower(): v.decode() for k, v in start["headers"]}
        assert start["status"] == 413
        assert hdrs.get("access-control-allow-origin") == "http://127.0.0.1:4174"
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert "default-src 'none'" in hdrs.get("content-security-policy", "")

    def test_304_never_masks_404_or_422_and_options_preflight_exempt_from_rate_limit(self):
        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=2))
        with TestClient(app) as client:
            # OPTIONS preflights never drain rate limit quota
            for _ in range(5):
                pre = client.options(
                    "/api/v1/simulate",
                    headers={"Origin": "http://127.0.0.1:4174", "Access-Control-Request-Method": "POST"},
                )
                assert pre.status_code == 200
                assert pre.headers.get("access-control-allow-origin") == "http://127.0.0.1:4174"

            h = client.get("/api/v1/health")
            assert h.status_code == 200
            etag = h.headers["etag"]

            # Valid matching ETag still yields 404 on unknown D999, NEVER 304
            missing = client.get("/api/v1/discoveries/D999", headers={"If-None-Match": etag})
            assert missing.status_code == 404
            assert "etag" not in missing.headers

            # Next non-preflight hits limit (2 used: /health + /D999) -> 429 includes CORS & CSP
            r429 = client.get("/api/v1/overview", headers={"Origin": "http://127.0.0.1:4174"})
            assert r429.status_code == 429
            assert r429.headers.get("access-control-allow-origin") == "http://127.0.0.1:4174"
            assert r429.headers.get("cache-control") == "no-store"

    def test_docs_disabled_error_envelope_uniform_and_503_sanitized(self, tmp_path: Path):
        missing = tmp_path / "secret_missing_dir"
        app_missing = create_app(Settings(bundle_dir=missing, strict_startup=False))
        with TestClient(app_missing) as c_missing:
            r503 = c_missing.get("/api/v1/health")
            assert r503.status_code == 503
            assert "secret_missing_dir" not in r503.text
            assert r503.json()["error"]["code"] == "BUNDLE_UNAVAILABLE"

        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=1000))
        with TestClient(app) as client:
            for route in ["/docs", "/redoc", "/openapi.json", "/api/v1/nonexistent"]:
                r404 = client.get(route)
                assert r404.status_code == 404
                assert "error" in r404.json() and r404.json()["error"]["code"] == "HTTP_404"
            r405 = client.put("/api/v1/health")
            assert r405.status_code == 405
            assert r405.json()["error"]["code"] == "HTTP_405"

    def test_simulate_rejects_booleans_export_rejects_dups_newlines_and_like_escaped(self):
        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=1000))
        with TestClient(app) as client:
            assert client.post("/api/v1/simulate", json={"features": {"amount_usd": True}}).status_code == 422
            assert client.post("/api/v1/simulate", json={"features": {"amount_usd": "0.5"}}).status_code == 422
            assert client.post("/api/v1/report/export", json={"discovery_ids": ["D001", "D001"]}).status_code == 422
            assert client.post("/api/v1/report/export", json={"discovery_ids": ["D001\n"]}).status_code == 422
            assert client.get("/api/v1/discoveries/D001%0A").status_code in (404, 422)

            pct = client.get("/api/v1/discoveries", params={"q": "%"})
            assert pct.status_code == 200 and len(pct.json()["items"]) == 0
            by_id = client.get("/api/v1/discoveries", params={"q": "D001"})
            assert by_id.status_code == 200 and len(by_id.json()["items"]) == 1

    def test_settings_reject_wildcard_cors_proxy_spoof_and_store_guards(self):
        with pytest.raises(ValueError):
            Settings(bundle_dir=MOCK_BUNDLE, cors_origins=("*",))
        assert resolve_client_ip("198.51.100.9", "10.0.0.1", ("127.0.0.1",)) == "198.51.100.9"
        assert resolve_client_ip("127.0.0.1", "malformed-ip", ("127.0.0.1",)) == "127.0.0.1"
        assert resolve_client_ip("127.0.0.1", "1.2.3.4, 203.0.113.5", ("127.0.0.1",)) == "203.0.113.5"

        store = BundleStore(MOCK_BUNDLE)
        try:
            # Verify empty discoveries relation registration does not raise DuckDB InvalidInputException
            store.tables["discoveries"]["records"] = []
            store._register_duckdb_relations()
            assert store.query_dicts("SELECT COUNT(*)::INT AS c FROM discoveries_index_tbl")[0]["c"] == 0
        finally:
            store.close()
        with pytest.raises(BundleIntegrityError):
            store.query_dicts("SELECT 1")
