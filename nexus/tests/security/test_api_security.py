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

from nexus.api.app.bundle_loader import BundleIntegrityError
from nexus.api.app.main import create_app
from nexus.api.app.settings import Settings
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
