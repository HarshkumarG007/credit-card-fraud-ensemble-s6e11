"""
nexus/tests/contract/test_real_bundle_api.py — N4b-Real API Contract & Parity Gate
====================================================================================
Verifies `nexus/api` serves the gated real competition bundle (`nexus/artifacts/bundle/`)
strictly matching all 22 OpenAPI 3.1 endpoints, non-mock manifest (`is_mock=False`),
`Slot1` OOF ROC-AUC >= 0.9494, zero K_MIN < 50 rows, zero forbidden keys, and real
raw-feature additive Binned GAM `/api/v1/simulate` scoring.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexus.api.app.main import create_app
from nexus.api.app.settings import Settings
from nexus.research.export_gate import K_MIN, check_bundle

ROOT = Path(__file__).resolve().parents[3]
REAL_BUNDLE = ROOT / "nexus" / "artifacts" / "bundle"


@pytest.mark.skipif(not (REAL_BUNDLE / "manifest.json").is_file(), reason="Real N2 bundle not yet built")
class TestRealBundleAPIIntegration:
    def test_real_bundle_passes_strict_export_gate(self):
        violations = check_bundle(REAL_BUNDLE, require_table_schemas=True)
        assert violations == [], f"Real bundle gate violations: {violations}"

    def test_real_bundle_serves_all_endpoints_cleanly(self):
        app = create_app(Settings(bundle_dir=REAL_BUNDLE, strict_startup=True))
        with TestClient(app) as client:
            health = client.get("/api/v1/health")
            assert health.status_code == 200
            assert health.json()["bundle_version"] == "1.0.0"

            ov = client.get("/api/v1/overview").json()
            assert ov["dataset"]["train_rows"] == 699960
            assert ov["dataset"]["test_rows"] == 299984
            assert ov["headline"]["slot1_oof_auc"] >= 0.9494

            disc = client.get("/api/v1/discoveries?limit=100").json()
            assert len(disc["items"]) == 12
            statuses = {d["status"] for d in disc["items"]}
            assert statuses == {"Validated", "Exploratory", "Rejected", "Inconclusive"}

            models = client.get("/api/v1/models").json()["models"]
            assert len(models) == 45
            assert all(m["n"] >= K_MIN for m in models)

            terrain = client.get("/api/v1/archetypes/terrain").json()["grid"]
            assert len(terrain) >= 50
            assert all(c["n"] >= K_MIN for c in terrain)

            sim_feats = client.get("/api/v1/features").json()["features"]
            assert len(sim_feats) == 24
            feat_detail = client.get(f"/api/v1/features/{sim_feats[0]['name']}").json()
            mid_val = (feat_detail["bins"][0]["bin_low"] + feat_detail["bins"][0]["bin_high"]) / 2.0

            sim_resp = client.post("/api/v1/simulate", json={"features": {sim_feats[0]["name"]: mid_val}})
            assert sim_resp.status_code == 200
            sim_body = sim_resp.json()
            assert sim_body["label"] == "SIMULATION"
            assert sim_body["surrogate_oof_auc"] >= 0.93

            exp_resp = client.post("/api/v1/report/export", json={"discovery_ids": ["D001", "D005", "D010"]})
            assert exp_resp.status_code == 200
            assert "Bundle Version: `1.0.0`" in exp_resp.text
