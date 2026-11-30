"""
nexus/tests/contract/test_api_contract.py — N3-2 / N3-3 / N3-4 / N3-6
======================================================================
Verifies OpenAPI parity against nexus/contracts/openapi.yaml (22 exact paths),
tests every GET/POST endpoint, headers, ETag 304, simulation & export contracts,
and verifies warm p95 latency stays strictly below 100 ms.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jsonschema
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.api.app.main import create_app
from nexus.api.app.settings import Settings

CONTRACTS = ROOT / "nexus" / "contracts"
MOCK_BUNDLE = ROOT / "nexus" / "mock" / "bundle"


def _make_client(rate_limit: int = 1000) -> TestClient:
    settings = Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=rate_limit)
    return TestClient(create_app(settings))


class TestOpenAPIMatchesContract:
    def test_openapi_matches_contract(self):
        spec_v1 = yaml.safe_load((CONTRACTS / "openapi.yaml").read_text(encoding="utf-8"))
        expected_v1 = {
            f"/api/v1{path}": {m.upper() for m in ops if m.lower() in {"get", "post", "put", "delete", "patch"}}
            for path, ops in spec_v1["paths"].items()
        }
        spec_v2 = yaml.safe_load((CONTRACTS / "openapi_v2.yaml").read_text(encoding="utf-8"))
        expected_v2 = {
            f"/api/v2{path}": {m.upper() for m in ops if m.lower() in {"get", "post", "put", "delete", "patch"}}
            for path, ops in spec_v2["paths"].items()
        }

        with _make_client() as client:
            live_schema = client.app.openapi()
        actual_all = {
            path: {m.upper() for m in ops if m.lower() in {"get", "post", "put", "delete", "patch"}}
            for path, ops in live_schema["paths"].items()
        }
        actual_v1 = {p: ops for p, ops in actual_all.items() if p.startswith("/api/v1/")}
        actual_v2 = {p: ops for p, ops in actual_all.items() if p.startswith("/api/v2/")}

        assert actual_v1 == expected_v1, f"v1 Mismatch:\nmissing={set(expected_v1)-set(actual_v1)}\nextra={set(actual_v1)-set(expected_v1)}"
        assert len(actual_v1) == 22
        assert actual_v2 == expected_v2, f"v2 Mismatch:\nmissing={set(expected_v2)-set(actual_v2)}\nextra={set(actual_v2)-set(expected_v2)}"
        assert len(actual_v2) == 11
        assert len(actual_all) == 33


class TestEndpointsAndContracts:
    def test_headers_etag_and_all_research_routes(self):
        disc_schema = json.loads((CONTRACTS / "discovery.schema.json").read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(disc_schema, format_checker=jsonschema.FormatChecker())

        with _make_client() as client:
            h = client.get("/api/v1/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"
            etag = h.headers["etag"]
            assert "x-bundle-version" in h.headers
            assert len(h.headers["x-bundle-hash"]) == 64

            # Conditional ETag 304 on non-health GET
            ov304 = client.get("/api/v1/overview", headers={"If-None-Match": etag})
            assert ov304.status_code == 304

            # Overview & uncertainty
            ov = client.get("/api/v1/overview").json()
            assert ov["dataset"]["train_rows"] == 699960
            assert len(ov["progression"]) >= 1
            unc = client.get("/api/v1/uncertainty").json()
            assert len(unc["candidates"]) == 3

            # Discoveries feed + filters + single lookup validated against discovery.schema.json
            feed = client.get("/api/v1/discoveries", params={"limit": 2}).json()
            assert len(feed["items"]) == 2
            assert feed["next_cursor"] == "2"
            for item in feed["items"]:
                validator.validate(item)

            d3 = client.get("/api/v1/discoveries/D003")
            assert d3.status_code == 200
            validator.validate(d3.json())
            assert d3.json()["status"] == "Rejected"
            assert client.get("/api/v1/discoveries/D999").status_code == 404

            # Static vs parameterized precedence & features/models + deep schema parity check
            fg = client.get("/api/v1/features/graph")
            assert fg.status_code == 200 and len(fg.json()["edges"]) >= 1
            f1 = client.get("/api/v1/features/amount_usd")
            assert f1.status_code == 200 and len(f1.json()["bins"]) == 10
            feat_spec = yaml.safe_load((CONTRACTS / "openapi.yaml").read_text(encoding="utf-8"))
            feat_schema = feat_spec["paths"]["/features/{name}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
            assert set(feat_schema["required"]) <= set(f1.json().keys())
            assert set(f1.json().keys()) <= set(feat_schema["properties"].keys())
            assert client.get("/api/v1/features/no_such_feature").status_code == 404

            unc_schema = feat_spec["paths"]["/uncertainty"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["candidates"]["items"]
            for cand in unc["candidates"]:
                assert set(unc_schema["required"]) <= set(cand.keys())
                assert cand["n"] >= 50

            mg = client.get("/api/v1/models/graph")
            assert mg.status_code == 200 and len(mg.json()["nodes"]) == 45
            mc = client.get("/api/v1/models/correlations")
            assert mc.status_code == 200 and len(mc.json()["matrix"]) == 45
            m1 = client.get("/api/v1/models/M01")
            assert m1.status_code == 200 and m1.json()["model_id"] == "M01"
            assert client.get("/api/v1/models/M99").status_code == 404

            # Remaining analytical routes
            for path in [
                "/api/v1/features",
                "/api/v1/models",
                "/api/v1/ensemble",
                "/api/v1/archetypes",
                "/api/v1/archetypes/terrain",
                "/api/v1/errors/segments",
                "/api/v1/calibration?model=Slot1&subgroup=overall",
                "/api/v1/operating/histograms",
                "/api/v1/operating/tiers",
                "/api/v1/validity",
            ]:
                resp = client.get(path)
                assert resp.status_code == 200, f"{path} returned {resp.status_code}"

    def test_simulate_enforces_label_and_bounds(self):
        with _make_client() as client:
            ok = client.post("/api/v1/simulate", json={"features": {"amount_usd": 0.45, "velocity_1h": 0.15}})
            assert ok.status_code == 200
            body = ok.json()
            assert body["label"] == "SIMULATION"
            assert body["model"] == "transparent additive surrogate (not the 45-model stack)"
            assert body["surrogate_oof_auc"] == 0.945336
            assert 0.0 <= body["score"] <= 1.0
            assert len(body["contributions"]) == 2

            # Reject unknown feature & out-of-range value & unknown body key
            assert client.post("/api/v1/simulate", json={"features": {"bad_feat": 0.1}}).status_code == 422
            assert client.post("/api/v1/simulate", json={"features": {"amount_usd": 99.0}}).status_code == 422
            assert client.post("/api/v1/simulate", json={"features": {"amount_usd": 0.2}, "extra": 1}).status_code == 422

    def test_report_export_markdown(self):
        with _make_client() as client:
            ok = client.post("/api/v1/report/export", json={"discovery_ids": ["D001", "D003"]})
            assert ok.status_code == 200
            assert "text/markdown" in ok.headers["content-type"]
            assert "## D001 (T01)" in ok.text
            assert "association, not causation" in ok.text
            assert client.post("/api/v1/report/export", json={"discovery_ids": ["D999"]}).status_code == 404


class TestPerformanceN36:
    def test_startup_under_3s_and_p95_under_100ms(self):
        t0 = time.perf_counter()
        with _make_client(rate_limit=5000) as client:
            startup_s = time.perf_counter() - t0
            assert startup_s < 3.0, f"Startup took {startup_s:.2f}s (> 3.0s)"

            routes = [
                "/api/v1/health",
                "/api/v1/overview",
                "/api/v1/uncertainty",
                "/api/v1/discoveries",
                "/api/v1/features",
                "/api/v1/models",
                "/api/v1/ensemble",
                "/api/v1/calibration?model=Slot1",
                "/api/v1/operating/tiers",
                "/api/v1/validity",
            ]
            # Warmup
            for r in routes:
                assert client.get(r).status_code == 200

            latencies_ms: list[float] = []
            for _ in range(15):
                for r in routes:
                    s = time.perf_counter()
                    resp = client.get(r)
                    latencies_ms.append((time.perf_counter() - s) * 1000.0)
                    assert resp.status_code == 200

            latencies_ms.sort()
            p95 = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
            assert p95 < 100.0, f"N3-6 violation: warm p95={p95:.2f}ms (>= 100ms)"
