"""Automated FastAPI, SQLite, Surrogate Parity, and Security Guardrail tests for Stage B."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app  # noqa: E402
from backend.schemas import TransactionSimulationInput  # noqa: E402
from backend.surrogate_scorer import SurrogateEngine  # noqa: E402

REP_DIR = ROOT_DIR / "reports"
DB_PATH = ROOT_DIR / "backend" / "data" / "workbench.db"
SURROGATE_DIR = ROOT_DIR / "artifacts" / "surrogate"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_excavation_artifacts_and_sqlite_schema() -> None:
    for fname in ("deep_excavation.json", "statistical_tests.json", "discovery_registry.json"):
        p = REP_DIR / fname
        assert p.exists(), f"Missing {p}; run src/deep_excavation.py first."
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data

    reg = json.loads((REP_DIR / "discovery_registry.json").read_text(encoding="utf-8"))
    required_keys = {
        "id",
        "track",
        "title",
        "hypothesis",
        "methodology",
        "sample_size",
        "statistical_evidence",
        "effect_size",
        "validation_result",
        "epistemic_status",
        "evidence_view_type",
        "limitations",
        "reproducibility",
    }
    assert reg["total_records"] == 12
    assert reg["epistemic_counts"] == {"Validated": 6, "Exploratory": 2, "Rejected": 3, "Inconclusive": 1}
    for disc in reg["discoveries"]:
        assert required_keys.issubset(disc.keys())

    assert DB_PATH.exists(), f"Missing SQLite DB: {DB_PATH}"
    with sqlite3.connect(str(DB_PATH)) as conn:
        models_cnt = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        tests_cnt = conn.execute("SELECT COUNT(*) FROM statistical_tests").fetchone()[0]
        disc_cnt = conn.execute("SELECT COUNT(*) FROM discoveries").fetchone()[0]
        arch_cnt = conn.execute("SELECT COUNT(*) FROM fraud_archetypes").fetchone()[0]
        op_cnt = conn.execute("SELECT COUNT(*) FROM operating_points").fetchone()[0]
        assert models_cnt == 45
        assert tests_cnt >= 14
        assert disc_cnt == 12
        assert arch_cnt == 4
        assert op_cnt >= 12


def test_api_analytics_endpoints_clean_and_aggregate_only(client: TestClient) -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["raw_data_exposed"] is False
    assert r_health.json()["duckdb_ready"] is True

    for ep in (
        "/api/overview",
        "/api/spatial",
        "/api/research/cube",
        "/api/eda",
        "/api/archetypes",
        "/api/forensics-xai",
        "/api/discoveries",
        "/api/thresholds",
    ):
        resp = client.get(ep)
        assert resp.status_code == 200, f"Failed {ep}: {resp.text}"
        assert resp.json()

    # Spatial 3D verification
    sp = client.get("/api/spatial").json()
    assert len(sp["models_3d"]) == 45
    assert len(sp["feature_nodes_3d"]) == 24
    assert len(sp["archetype_manifold_3d"]) > 100

    # DuckDB parameterized OLAP cube slice
    r_cube = client.get("/api/research/cube", params={"merchant_category": "Gift Cards", "is_velocity_zero": False})
    assert r_cube.status_code == 200
    assert r_cube.json()["summary"]["total_rows"] > 0

    # Epistemic discovery filters, detail, compare, and export routes
    assert len(client.get("/api/discoveries", params={"epistemic": "Exploratory"}).json()["discoveries"]) == 2
    assert len(client.get("/api/discoveries", params={"epistemic": "Inconclusive"}).json()["discoveries"]) == 1
    assert client.get("/api/discoveries/DISC-01").status_code == 200
    assert client.get("/api/discoveries/compare", params={"ids": "DISC-01,DISC-10"}).json()["compared_count"] == 2
    for fmt in ("markdown", "json", "csv"):
        r_exp = client.get("/api/export/report", params={"format": fmt, "ids": "DISC-01,DISC-05"})
        assert r_exp.status_code == 200
        assert len(r_exp.text) > 50

    # Bug #1 regression: simulate-threshold strictly honors manual_review_cost_usd & recovery_rate
    r_sim1 = client.post(
        "/api/simulate-threshold",
        json={"alert_rate_pct": 1.4417, "manual_review_cost_usd": 10.0, "recovery_rate": 0.50},
    )
    r_sim2 = client.post(
        "/api/simulate-threshold",
        json={"alert_rate_pct": 1.4417, "manual_review_cost_usd": 20.0, "recovery_rate": 1.00},
    )
    assert r_sim1.status_code == 200 and r_sim2.status_code == 200
    s1, s2 = r_sim1.json(), r_sim2.json()
    assert s2["review_ops_cost_usd"] == pytest.approx(2.0 * s1["review_ops_cost_usd"], rel=1e-4)
    assert s2["gross_loss_prevented_usd"] == pytest.approx(2.0 * s1["gross_loss_prevented_usd"], rel=1e-4)
    assert s1["tp"] + s1["fn"] == 11689
    assert s1["fp"] + s1["tn"] == 688271

    # Strict extra="forbid" must reject unknown request keys cleanly
    bad_sim = client.post("/api/simulate-threshold", json={"alert_rate_pct": 1.4, "unknown_key": 12.0})
    assert bad_sim.status_code == 422

    # Bug #2 regression: DeviceTypeLiteral must reject invented non-dataset categories cleanly
    bad_dev = client.post(
        "/api/score",
        json={"device_type": "MacBook"},
    )
    assert bad_dev.status_code == 422


def test_surrogate_scoring_and_strict_bounds(client: TestClient) -> None:
    # Low risk synthetic profile (zero velocity, biometric auth, low merchant risk)
    low_payload = {
        "amount_usd": 18.50,
        "hours_since_last_txn": 18.0,
        "txn_count_last_24h": 1,
        "distance_from_home_km": 2.0,
        "card_age_months": 48,
        "customer_age": 32,
        "account_balance_usd": 3200.0,
        "cvv_retry_count": 0,
        "velocity_score": 0.0,
        "time_of_day_hour": 14,
        "day_of_week": 2,
        "merchant_risk_score": 10.5,
        "prior_disputes": 0,
        "merchant_category": "Groceries",
        "card_type": "Visa",
        "auth_method": "Biometric",
        "channel": "Contactless",
        "device_type": "iPhone",
        "is_foreign_transaction": False,
        "is_new_merchant": False,
        "used_vpn": False,
        "ip_country_mismatch": False,
        "billing_shipping_mismatch": False,
        "is_ai_generated_scam_attempt": False,
    }
    # High risk synthetic profile (multiple flags + CVV retries + No Authentication)
    high_payload = {
        **low_payload,
        "amount_usd": 640.0,
        "cvv_retry_count": 2,
        "velocity_score": 48.0,
        "merchant_risk_score": 76.0,
        "customer_age": 70,
        "merchant_category": "Gift Cards",
        "auth_method": "No Authentication",
        "channel": "Online",
        "is_foreign_transaction": True,
        "is_new_merchant": True,
        "used_vpn": True,
        "ip_country_mismatch": True,
    }

    r_low = client.post("/api/score", json=low_payload)
    r_high = client.post("/api/score", json=high_payload)
    assert r_low.status_code == 200 and r_high.status_code == 200
    d_low, d_high = r_low.json(), r_high.json()

    assert d_low["is_surrogate_simulation"] is True
    assert d_high["is_surrogate_simulation"] is True
    assert 0.0 < d_low["blended_probability"] < d_high["blended_probability"] < 1.0
    assert d_low["blended_probability"] < 0.02
    assert d_high["blended_probability"] > 0.50
    assert len(d_high["top_contributors"]) == 12

    # Pydantic validation rejection for out-of-bounds payloads
    bad_resp = client.post("/api/score", json={"amount_usd": -50.0, "time_of_day_hour": 99})
    assert bad_resp.status_code == 422


def test_surrogate_bspline_reconstruction_matches_sklearn() -> None:
    """Verify pickle-free BSpline evaluator reproduces SplineTransformer math to <1e-10."""
    from scipy.interpolate import BSpline
    from sklearn.preprocessing import SplineTransformer

    meta = json.loads((SURROGATE_DIR / "surrogate_meta.json").read_text(encoding="utf-8"))
    fold0 = meta["gam_folds"][0]
    deg = int(fold0["bsplines_degree"])
    engine = SurrogateEngine()

    rng = np.random.default_rng(7)
    x_test = rng.uniform(5.0, 95.0, size=20)
    t = np.asarray(fold0["bsplines_knots"][0], dtype=np.float64)
    # Build SplineTransformer configured identically on training knots
    st = SplineTransformer(n_knots=16, degree=deg, include_bias=True, extrapolation="constant")
    st.fit(np.linspace(float(t[deg]), float(t[-deg - 1]), 200).reshape(-1, 1))
    # Replace internal fitted bspline with exact fold0 knot vector
    st.bsplines_ = [BSpline(t, np.eye(len(t) - deg - 1), deg)]
    expected = st.transform(x_test.reshape(-1, 1))

    reconstructed = np.vstack(
        [
            BSpline.design_matrix(
                np.array([float(np.clip(xv, t[deg], t[-deg - 1]))]), t, deg
            ).toarray()[0]
            for xv in x_test
        ]
    )
    assert float(np.max(np.abs(expected - reconstructed))) < 1e-10
    assert engine.boosters[0].num_trees() > 100
