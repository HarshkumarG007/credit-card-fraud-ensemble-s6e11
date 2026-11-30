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
from nexus.api.app.settings import (
    REAL_BUNDLE_DIR,
    Settings,
    get_settings,
    resolve_client_ip,
)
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

    def test_required_tables_invalid_utf8_calibration_ci_and_concurrency(self, tmp_path: Path):
        import concurrent.futures
        import json

        from nexus.api.app.security import BoundedSlidingWindowRateLimiter

        # 1. Missing REQUIRED_TABLES rejected even if custom table schema checks pass cleanly
        bad_dir = tmp_path / "missing_tbl"
        shutil.copytree(MOCK_BUNDLE, bad_dir)
        mpath = bad_dir / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"] = [t for t in mdata["tables"] if t["name"] != "operating"]
        (bad_dir / "operating.json").unlink()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        with pytest.raises(BundleIntegrityError, match="missing required table"):
            BundleStore(bad_dir)

        # 2. Invalid UTF-8 bytes & case-insensitive calibration filters
        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=1000))
        with TestClient(app) as client:
            r_utf8 = client.post(
                "/api/v1/simulate",
                content=b"\xff\xfe\xfd",
                headers={"Content-Type": "application/json"},
            )
            assert r_utf8.status_code == 400
            assert r_utf8.json()["error"]["code"] == "HTTP_400"

            cal = client.get("/api/v1/calibration", params={"model": "slot1", "subgroup": "OVERALL"})
            assert cal.status_code == 200
            assert len(cal.json()["curves"]) >= 1

        # 3. Multi-thread stress test on rate limiter + BundleStore reads
        limiter = BoundedSlidingWindowRateLimiter(limit_per_min=500, max_clients=6)
        thread_errors: list[str] = []

        def _hit(wid: int) -> None:
            try:
                for idx in range(150):
                    limiter.allow(f"10.0.0.{(wid + idx) % 14}")
            except (RuntimeError, KeyError, IndexError, ValueError) as exc:
                thread_errors.append(repr(exc))

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            list(ex.map(_hit, range(10)))
        assert thread_errors == []

        store = BundleStore(MOCK_BUNDLE)
        try:
            def _query(_: int) -> int:
                return len(store.query_dicts("SELECT model_id FROM models_tbl"))

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                counts = list(ex.map(_query, range(24)))
            assert all(c == 45 for c in counts)
        finally:
            store.close()

    def test_500_carries_security_cors_headers_huge_int_422_dup_json_422_multi_xff_and_table_closed(self, monkeypatch):
        import asyncio

        app = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=20, allowed_proxies=("127.0.0.1",)))
        with TestClient(app) as client:
            # 1. Oversized 400-digit integer -> 422 VALIDATION_ERROR (never 500 OverflowError)
            huge_int = "9" * 400
            r_huge = client.post(
                "/api/v1/simulate",
                content=f'{{"features":{{"amount_usd":{huge_int}}}}}',
                headers={"Content-Type": "application/json"},
            )
            assert r_huge.status_code == 422
            assert r_huge.json()["error"]["code"] == "VALIDATION_ERROR"

            # 2. Duplicate JSON keys rejected cleanly (never last-key-wins 200)
            r_dup_sim = client.post(
                "/api/v1/simulate",
                content='{"features":{"amount_usd":999.0,"amount_usd":0.5}}',
                headers={"Content-Type": "application/json"},
            )
            assert r_dup_sim.status_code == 422
            assert r_dup_sim.json()["error"]["code"] == "INVALID_JSON"

            r_dup_exp = client.post(
                "/api/v1/report/export",
                content='{"discovery_ids":["D999"],"discovery_ids":["D001"]}',
                headers={"Content-Type": "application/json"},
            )
            assert r_dup_exp.status_code == 422
            assert r_dup_exp.json()["error"]["code"] == "INVALID_JSON"

            # 3. Unhandled 500 inside app still carries ALL security, cache, and CORS headers
            store = client.app.state.bundle_store
            monkeypatch.setattr(store, "get_table", lambda _name: (_ for _ in ()).throw(RuntimeError("boom")))
            r500 = client.get("/api/v1/ensemble", headers={"Origin": "http://127.0.0.1:4174"})
            assert r500.status_code == 500
            assert r500.json()["error"]["code"] == "INTERNAL_ERROR"
            assert r500.headers.get("access-control-allow-origin") == "http://127.0.0.1:4174"
            assert r500.headers.get("x-content-type-options") == "nosniff"
            assert r500.headers.get("x-frame-options") == "DENY"
            assert r500.headers.get("cache-control") == "no-store"
            assert "default-src 'none'" in r500.headers.get("content-security-policy", "")

        # 4. Multiple XFF headers comma-joined (cannot bypass limit by trailing trusted IP) + vertical-tab CL -> 400
        app2 = create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=2, allowed_proxies=("127.0.0.1",)))

        async def _send_raw(headers: list[tuple[bytes, bytes]]) -> int:
            scope = {
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "GET", "path": "/api/v1/health", "raw_path": b"/api/v1/health",
                "query_string": b"", "headers": headers, "client": ("127.0.0.1", 12345), "app": app2,
            }
            sent = []
            async def recv(): return {"type": "http.request", "body": b"", "more_body": False}
            async def snd(m): sent.append(m)
            await app2(scope, recv, snd)
            return next(m["status"] for m in sent if m["type"] == "http.response.start")

        with TestClient(app2):
            multi_xff = [(b"x-forwarded-for", b"203.0.113.77"), (b"x-forwarded-for", b"127.0.0.1")]
            assert asyncio.run(_send_raw(multi_xff)) == 200
            assert asyncio.run(_send_raw(multi_xff)) == 200
            assert asyncio.run(_send_raw(multi_xff)) == 429
            assert asyncio.run(_send_raw([(b"content-length", b"0\x0b")])) == 400

        store2 = BundleStore(MOCK_BUNDLE)
        store2.close()
        with pytest.raises(BundleIntegrityError):
            store2.get_table("ensemble")


class TestPhase1RealDataAndProvenanceHeaders:
    def test_boolean_env_parsing_and_require_real_data_guard(self, monkeypatch):
        monkeypatch.setenv("NEXUS_STRICT_STARTUP", "true")
        monkeypatch.setenv("NEXUS_REQUIRE_REAL_DATA", "true")
        monkeypatch.delenv("NEXUS_BUNDLE_DIR", raising=False)
        parsed = get_settings()
        assert parsed.strict_startup is True
        assert parsed.require_real_data is True
        assert parsed.bundle_dir == REAL_BUNDLE_DIR

        monkeypatch.setenv("NEXUS_STRICT_STARTUP", "maybe")
        with pytest.raises(ValueError, match="Invalid boolean environment flag"):
            get_settings()

        app_strict = create_app(Settings(bundle_dir=MOCK_BUNDLE, strict_startup=True, require_real_data=True))
        with pytest.raises(BundleIntegrityError), TestClient(app_strict):
            pass

        app_soft = create_app(Settings(bundle_dir=MOCK_BUNDLE, strict_startup=False, require_real_data=True))
        with TestClient(app_soft) as client:
            r = client.get("/api/v1/health")
            assert r.status_code == 503
            assert r.json()["error"]["code"] == "BUNDLE_UNAVAILABLE"
            assert r.headers.get("x-data-status") == "UNAVAILABLE"

    def test_authoritative_provenance_headers_mock_vs_real(self):
        with TestClient(create_app(Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=100))) as mock_client:
            r_health = mock_client.get("/api/v1/health")
            assert r_health.status_code == 200
            assert r_health.headers.get("x-bundle-is-mock") == "true"
            assert r_health.headers.get("x-data-status") == "DEMO"

            r_sim = mock_client.post("/api/v1/simulate", json={"features": {"amount_usd": 0.5}})
            assert r_sim.status_code == 200
            assert r_sim.headers.get("x-bundle-is-mock") == "true"
            assert r_sim.headers.get("x-data-status") == "DEMO"

        if (REAL_BUNDLE_DIR / "manifest.json").is_file():
            app_real = create_app(
                Settings(bundle_dir=REAL_BUNDLE_DIR, strict_startup=True, require_real_data=True, rate_limit_per_min=100)
            )
            with TestClient(app_real) as real_client:
                r_real_health = real_client.get("/api/v1/health")
                assert r_real_health.status_code == 200
                assert r_real_health.headers.get("x-bundle-is-mock") == "false"
                assert r_real_health.headers.get("x-data-status") == "DERIVED"

                r_real_ov = real_client.get("/api/v1/overview")
                assert r_real_ov.status_code == 200
                assert r_real_ov.headers.get("x-bundle-is-mock") == "false"
                assert r_real_ov.headers.get("x-data-status") == "DERIVED"

                r_real_sim = real_client.post("/api/v1/simulate", json={"features": {"merchant_risk_score": 30.0}})
                assert r_real_sim.status_code == 200
                assert r_real_sim.headers.get("x-bundle-is-mock") == "false"
                assert r_real_sim.headers.get("x-data-status") == "SIMULATED"
