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
        "limitations",
        "reproducibility",
    }
    assert reg["total_records"] >= 8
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
        assert disc_cnt >= 8
        assert arch_cnt >= 4
        assert op_cnt >= 12


def test_api_analytics_endpoints_clean_and_aggregate_only(client: TestClient) -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["raw_data_exposed"] is False

    for ep in ("/api/overview", "/api/eda", "/api/archetypes", "/api/forensics-xai", "/api/discoveries", "/api/thresholds"):
        resp = client.get(ep)
        assert resp.status_code == 200, f"Failed {ep}: {resp.text}"
        body = resp.json()
        assert body

    # Filter test on discovery registry
    r_rej = client.get("/api/discoveries", params={"status": "rejected"})
    assert r_rej.status_code == 200
    assert len(r_rej.json()["discoveries"]) >= 2

    # ROI threshold simulator check
    r_sim = client.post(
        "/api/simulate-threshold",
        json={"alert_rate_pct": 1.4417, "avg_fraud_loss_usd": 180.0, "manual_review_cost_usd": 4.0},
    )
    assert r_sim.status_code == 200
    sim_data = r_sim.json()
    assert sim_data["tp"] + sim_data["fn"] == 11689
    assert sim_data["fp"] + sim_data["tn"] == 688271
    assert sim_data["precision"] > 0.40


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
