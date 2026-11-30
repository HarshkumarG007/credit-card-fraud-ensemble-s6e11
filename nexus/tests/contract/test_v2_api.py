"""
nexus/tests/contract/test_v2_api.py — Phase 2A–2E Verification for Clean-Room /api/v2/*
======================================================================================
Verifies artifact provenance, SHA-256 verification, STALE/CORRUPTED/MISSING detection,
model governance cards, live data quality calculations, ephemeral 250-item audit buffer,
GZip compression, LRU caching, and strict FULL_ENSEMBLE unavailability.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.api.app.main import create_app
from nexus.api.app.settings import DEFAULT_REGISTRY_DIR, REAL_BUNDLE_DIR, Settings

MOCK_BUNDLE = ROOT / "nexus" / "mock" / "bundle"


class TestPhase2V2ProvenanceAndContracts:
    def test_v2_real_bundle_provenance_health_manifest_overview_models(self):
        cfg = Settings(
            bundle_dir=REAL_BUNDLE_DIR,
            strict_startup=True,
            require_real_data=True,
            registry_dir=DEFAULT_REGISTRY_DIR,
            rate_limit_per_min=1000,
        )
        with TestClient(create_app(cfg)) as client:
            h = client.get("/api/v2/health")
            assert h.status_code == 200
            hj = h.json()
            assert hj["status"] == "ok"
            assert hj["api_version"] == "2.2.0"
            assert hj["artifact_integrity"] == "VERIFIED"
            assert hj["full_ensemble_ready"] is False
            assert hj["full_ensemble_status"] == "UNAVAILABLE"
            assert hj["provenance"]["data_status"] == "REAL"
            assert hj["provenance"]["is_mock"] is False
            assert hj["memory_rss_mb"] is None or hj["memory_rss_mb"] < 512.0

            m = client.get("/api/v2/manifest")
            assert m.status_code == 200
            mj = m.json()
            assert mj["bundle_version"] == "1.0.0"
            assert mj["is_mock"] is False
            assert mj["gate_passed"] is True
            assert len(mj["tables"]) == 20
            assert mj["provenance"]["data_status"] == "REAL"

            p = client.get("/api/v2/provenance")
            assert p.status_code == 200
            pj = p.json()
            assert pj["artifact_integrity"] == "VERIFIED"
            assert pj["verified_count"] == 22  # manifest + 20 tables + registry.json
            assert pj["corrupted_count"] == 0
            assert pj["missing_count"] == 0
            assert any(c["mode"] == "FULL_ENSEMBLE" and c["available"] is False and c["data_status"] == "UNAVAILABLE" for c in pj["capabilities"])

            ov = client.get("/api/v2/overview")
            assert ov.status_code == 200
            assert ov.json()["dataset"]["train_rows"] == 699960
            assert ov.json()["provenance"]["data_status"] == "DERIVED"

            m1 = client.get("/api/v2/models", params={"limit": 10, "offset": 0})
            m2 = client.get("/api/v2/models", params={"limit": 10, "offset": 10})
            assert m1.status_code == 200 and m2.status_code == 200
            assert m1.json()["total"] == 45
            assert len(m1.json()["items"]) == 10
            assert m1.json()["next_offset"] == 10
            assert m1.json()["items"][0]["model_id"] != m2.json()["items"][0]["model_id"]
            assert m1.json()["ensemble_inference_status"]["data_status"] == "UNAVAILABLE"

    def test_v2_corrupted_missing_and_stale_artifact_detection(self, tmp_path: Path):
        # 1. Runtime corruption & missing file detection
        bundle_copy = tmp_path / "real_copy"
        shutil.copytree(REAL_BUNDLE_DIR, bundle_copy)
        cfg = Settings(
            bundle_dir=bundle_copy,
            strict_startup=True,
            require_real_data=True,
            registry_dir=DEFAULT_REGISTRY_DIR,
            rate_limit_per_min=1000,
        )
        with TestClient(create_app(cfg)) as client:
            # Tamper one table file on disk after startup
            unc_file = bundle_copy / "uncertainty.json"
            unc_file.write_text(unc_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
            # Remove another table file on disk after startup
            (bundle_copy / "shift.json").unlink()

            p = client.get("/api/v2/provenance")
            assert p.status_code == 200
            pj = p.json()
            assert pj["artifact_integrity"] == "CORRUPTED"
            assert pj["corrupted_count"] >= 1
            assert pj["missing_count"] >= 1
            assert pj["provenance"]["data_status"] == "UNAVAILABLE"

            h = client.get("/api/v2/health")
            assert h.json()["status"] == "degraded"
            assert h.json()["artifact_integrity"] == "CORRUPTED"

        # 2. STALE condition when stale_after_hours threshold is exceeded
        stale_cfg = Settings(
            bundle_dir=REAL_BUNDLE_DIR,
            strict_startup=True,
            require_real_data=True,
            registry_dir=DEFAULT_REGISTRY_DIR,
            stale_after_hours=0.00001,
            rate_limit_per_min=1000,
        )
        with TestClient(create_app(stale_cfg)) as stale_client:
            hs = stale_client.get("/api/v2/health").json()
            assert hs["status"] == "degraded"
            assert hs["artifact_integrity"] == "STALE"
            assert hs["provenance"]["is_stale"] is True
            assert hs["provenance"]["data_status"] == "STALE"

            ovs = stale_client.get("/api/v2/overview").json()
            assert ovs["provenance"]["is_stale"] is True
            assert ovs["provenance"]["data_status"] == "STALE"

    def test_v2_mock_bundle_stamps_demo_provenance(self):
        cfg = Settings(bundle_dir=MOCK_BUNDLE, rate_limit_per_min=1000)
        with TestClient(create_app(cfg)) as client:
            ov = client.get("/api/v2/overview")
            assert ov.status_code == 200
            assert ov.json()["provenance"]["data_status"] == "DEMO"
            assert ov.json()["provenance"]["is_mock"] is True
            assert ov.headers.get("x-bundle-is-mock") == "true"
            assert ov.headers.get("x-data-status") == "DEMO"

    def test_v2_governance_model_cards_and_data_quality(self):
        cfg = Settings(
            bundle_dir=REAL_BUNDLE_DIR,
            strict_startup=True,
            require_real_data=True,
            registry_dir=DEFAULT_REGISTRY_DIR,
            rate_limit_per_min=1000,
        )
        with TestClient(create_app(cfg)) as client:
            mc = client.get("/api/v2/governance/model-cards")
            assert mc.status_code == 200
            mcj = mc.json()
            assert mcj["total_cards"] == 10
            assert mcj["live_executable_modes"] == ["ADDITIVE_BINNED_GAM"]
            assert mcj["historical_only_models"] >= 8
            slot1 = next(c for c in mcj["cards"] if c["model_id"] == "Slot1_F1_Pruned_RankLogit")
            assert slot1["oof_roc_auc"] == 0.949422
            assert slot1["checkpoint_availability"] == "UNAVAILABLE"
            assert "HISTORICAL_OOF_VERIFIED" in slot1["reproducibility_status"]

            dq = client.get("/api/v2/governance/data-quality")
            assert dq.status_code == 200
            dqj = dq.json()
            assert len(dqj["live_checks"]) >= 5
            assert all(c["is_live_computation"] is True for c in dqj["live_checks"])
            assert dqj["historical_benchmarks"]["classification"] == "HISTORICAL_BENCHMARK_SUMMARY"
            assert dqj["historical_benchmarks"]["is_live_scan"] is False

            # Live batch validation calculates missingness, duplicates, bounds & PSI dynamically
            batch_res = client.post(
                "/api/v2/data-quality/validate",
                json={
                    "records": [
                        {"merchant_risk_score": 25.0, "amount_usd": 100.0},
                        {"merchant_risk_score": 25.0, "amount_usd": 100.0},
                        {"merchant_risk_score": None, "amount_usd": 999999.0},
                        {"merchant_risk_score": "invalid", "amount_usd": 45.0, "unknown_col": 1},
                    ]
                },
            )
            assert batch_res.status_code == 200
            bj = batch_res.json()
            assert bj["record_count"] == 4
            assert bj["exact_duplicate_rows"] == 1
            assert bj["unknown_features"] == ["unknown_col"]
            assert bj["sample_size_warning"] is not None
            mrs = next(f for f in bj["features"] if f["feature"] == "merchant_risk_score")
            assert mrs["missing_count"] == 1
            assert mrs["type_mismatch_count"] == 1
            amt = next(f for f in bj["features"] if f["feature"] == "amount_usd")
            assert amt["out_of_range_count"] == 1

    def test_v2_score_modes_ephemeral_audit_buffer_gzip_and_cache(self):
        cfg = Settings(
            bundle_dir=REAL_BUNDLE_DIR,
            strict_startup=True,
            require_real_data=True,
            registry_dir=DEFAULT_REGISTRY_DIR,
            rate_limit_per_min=2000,
        )
        with TestClient(create_app(cfg)) as client:
            # 1. FULL_ENSEMBLE fails closed with 503 + X-Data-Status: UNAVAILABLE
            r_ens = client.post(
                "/api/v2/score",
                json={"mode": "FULL_ENSEMBLE", "features": {"merchant_risk_score": 40.0}},
            )
            assert r_ens.status_code == 503
            assert r_ens.json()["error"]["code"] == "MODEL_MODE_UNAVAILABLE"
            assert r_ens.headers.get("x-data-status") == "UNAVAILABLE"

            # 2. ADDITIVE_BINNED_GAM succeeds with strict SIMULATED provenance + prediction_id
            r_gam = client.post(
                "/api/v2/score",
                json={"mode": "ADDITIVE_BINNED_GAM", "features": {"merchant_risk_score": 85.0}},
            )
            assert r_gam.status_code == 200
            gj = r_gam.json()
            assert gj["mode"] == "ADDITIVE_BINNED_GAM"
            assert gj["data_status"] == "SIMULATED"
            assert gj["explanation_available"] is True
            assert gj["provenance"]["data_status"] == "SIMULATED"
            assert len(gj["contributions"]) == 1
            assert gj["contributions"][0]["feature"] == "merchant_risk_score"

            # 3. Ring buffer bounds strictly to 250 entries cleanly without raw input leakage
            for _ in range(255):
                client.post(
                    "/api/v2/score",
                    json={"mode": "ADDITIVE_BINNED_GAM", "features": {"merchant_risk_score": 30.0}},
                )
            aud = client.get("/api/v2/audit/predictions", params={"limit": 250})
            assert aud.status_code == 200
            aj = aud.json()
            assert aj["storage_scope"] == "in_memory_ephemeral_session_only"
            assert aj["max_entries"] == 250
            assert aj["total_recorded_lifetime"] == 257
            assert len(aj["entries"]) == 250
            serialized = aud.text
            assert "merchant_risk_score" not in serialized  # zero raw inputs logged

            # 4. GZip + Query LRU cache warm hit verification
            r_gz = client.get("/api/v2/provenance", headers={"Accept-Encoding": "gzip"})
            assert r_gz.status_code == 200
            assert r_gz.headers.get("content-encoding") == "gzip"

            t0 = time.perf_counter()
            for _ in range(25):
                assert client.get("/api/v2/models", params={"limit": 15, "offset": 0}).status_code == 200
            warm_ms = (time.perf_counter() - t0) * 1000.0 / 25.0
            assert warm_ms < 25.0, f"Warm cached /api/v2/models mean latency too slow: {warm_ms:.2f}ms"
            assert client.get("/api/v2/health").json()["query_cache_entries"] >= 2

            # 5. Phase 4 verification endpoint reports audited metrics + Option A1 readiness cleanly
            ver_res = client.get("/api/v2/governance/verification")
            assert ver_res.status_code == 200
            vj = ver_res.json()
            assert vj["verification_version"] == "4.0"
            assert vj["option"] == "A1_NO_RETRAINING"
            assert vj["data_status"] == "DERIVED"
            assert vj["reproducibility"]["dataset_rows_verified"] == 699960
            assert vj["reproducibility"]["discrepancy_count"] == 1
            assert vj["mode_a_readiness"]["mode_a_status"] == "DISABLED_OPTION_A1"
            assert vj["mode_a_readiness"]["checkpoints_present"] is False
            assert len(vj["release_gates"]) >= 9

    def test_v2_governance_verification_fails_closed_when_audit_absent(self, tmp_path: Path):
        empty_reg = tmp_path / "reg"
        empty_reg.mkdir()
        (empty_reg / "registry.json").write_text(
            (DEFAULT_REGISTRY_DIR / "registry.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        cfg = Settings(
            bundle_dir=REAL_BUNDLE_DIR,
            strict_startup=True,
            require_real_data=True,
            registry_dir=empty_reg,
            rate_limit_per_min=1000,
        )
        with TestClient(create_app(cfg)) as client:
            res = client.get("/api/v2/governance/verification")
            assert res.status_code == 200
            body = res.json()
            assert body["data_status"] == "UNAVAILABLE"
            assert body["reproducibility"] is None
            assert body["benchmarks"] is None
            assert body["provenance"]["data_status"] == "UNAVAILABLE"
            assert res.headers.get("x-data-status") == "UNAVAILABLE"
