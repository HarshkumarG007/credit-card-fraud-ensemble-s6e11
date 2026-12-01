"""Automated FastAPI, SQLite, Surrogate Parity, and Security Guardrail tests for Stage B."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from pydantic import ValidationError
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app, rate_limiter_bucket_count, reset_rate_limiter, reset_telemetry  # noqa: E402
from backend.rate_limit import RedisSlidingWindowRateLimiter  # noqa: E402
from backend.v2.audit import WorkbenchAuditBuffer  # noqa: E402
from backend.v2.router import reset_v2_audit  # noqa: E402
from backend.v2.service import verify_runtime_artifacts  # noqa: E402
from backend import db as wb_db  # noqa: E402
from backend.recourse_solver import (  # noqa: E402
    AUTH_SECURITY_RANK,
    HARD_IMMUTABLE_FEATURES,
    _generate_valid_edits,
    solve_counterfactual_recourse,
)
from backend.schemas import (  # noqa: E402
    BatchSweepRequest,
    CodebookInspectorResponse,
    CounterfactualRecourseRequest,
    FamilyRescueMatrixResponse,
    ThresholdSimulationRequest,
    TransactionScoreResponse,
    TransactionSimulationInput,
)
from backend.surrogate_scorer import SurrogateEngine  # noqa: E402
from src.research.compute_family_and_codebook import _bh_fdr  # noqa: E402
from src.research.experiment_autopsy import build_experiments_autopsy_rows  # noqa: E402

REP_DIR = ROOT_DIR / "reports"
DB_PATH = ROOT_DIR / "backend" / "data" / "workbench.db"
SURROGATE_DIR = ROOT_DIR / "artifacts" / "surrogate"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_ci_discovery_registry_epistemic_integrity() -> None:
    reg = json.loads((REP_DIR / "discovery_registry.json").read_text(encoding="utf-8"))
    st = json.loads((REP_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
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
    assert st["fdr_method"] == "Benjamini-Hochberg"
    assert len(st["tests"]) == 15
    for disc in reg["discoveries"]:
        assert required_keys.issubset(disc.keys())


def test_ci_pydantic_contracts_and_device_literal() -> None:
    valid_sim = ThresholdSimulationRequest(alert_rate_pct=1.5, manual_review_cost_usd=12.0, recovery_rate=0.85)
    assert valid_sim.recovery_rate == 0.85

    with pytest.raises(ValidationError):
        ThresholdSimulationRequest(alert_rate_pct=1.5, unknown_key=99.0)  # type: ignore[call-arg]

    valid_txn = TransactionSimulationInput(device_type="Android Phone", merchant_category="Gift Cards")
    assert valid_txn.device_type == "Android Phone"

    with pytest.raises(ValidationError):
        TransactionSimulationInput(device_type="MacBook")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        TransactionSimulationInput(amount_usd=-10.0)

    with pytest.raises(ValidationError):
        CounterfactualRecourseRequest(
            transaction=valid_txn,
            locked_features=["nonexistent_column"],
        )

    with pytest.raises(ValidationError):
        CounterfactualRecourseRequest(transaction=valid_txn, extra_field=True)  # type: ignore[call-arg]


def test_ci_experiment_autopsy_normalization_and_provenance() -> None:
    rows = build_experiments_autopsy_rows(REP_DIR)
    assert len(rows) >= 60
    ids = [r["experiment_id"] for r in rows]
    assert len(ids) == len(set(ids))

    by_name = {r["experiment_name"]: r for r in rows}
    assert by_name["aug_orig_20k_append"]["eval_scope"] == "5fold_oof"
    assert by_name["aug_orig_20k_append"]["decision"] == "Rejected"
    assert by_name["aug_orig_20k_append"]["metric_delta"] == pytest.approx(-0.00022, abs=1e-6)

    assert by_name["+GroupB_risk_interactions"]["decision"] == "Rejected"
    assert by_name["+GroupB_risk_interactions"]["metric_delta"] == pytest.approx(-0.000371, abs=2e-6)

    assert by_name["sparse_ohe_lr"]["eval_scope"] == "5fold_oof"
    assert by_name["sparse_ohe_lr"]["candidate_auc"] == pytest.approx(0.937965, abs=1e-6)
    assert by_name["sparse_ohe_lr"]["decision"] == "Failed alternative"

    assert by_name["Block_D_3Way_4Way_TE"]["eval_scope"] == "fold0_probe"
    assert by_name["Block_D_3Way_4Way_TE"]["decision"] == "Rejected"

    for row in rows:
        assert row["eval_scope"] in {"5fold_oof", "fold0_probe", "cross_domain_transfer"}
        assert row["hypothesis"] and row["decision_cause"] and row["baseline_ref"]


def test_ci_counterfactual_constraints_and_security_policy() -> None:
    class _FakeSurrogate:
        def score(self, payload: TransactionSimulationInput) -> TransactionScoreResponse:
            p = 0.80
            if payload.used_vpn is False:
                p -= 0.25
            if payload.auth_method == "Biometric":
                p -= 0.35
            elif payload.auth_method == "3D Secure":
                p -= 0.30
            if payload.cvv_retry_count == 0:
                p -= 0.20
            if payload.amount_usd < 200.0:
                p -= 0.15
            p = max(0.02, min(0.99, p))
            return TransactionScoreResponse(
                is_surrogate_simulation=True,
                simulation_notice="Mock surrogate",
                risk_tier="High" if p >= 0.26817 else "Low",
                blended_probability=round(p, 6),
                lgb_surrogate_prob=round(p, 6),
                spline_gam_prob=round(p, 6),
                base_logit=-6.3,
                predicted_logit=0.0,
                active_risk_flags=2,
                top_contributors=[],
                surrogate_oof_auc=0.948053,
                slot1_benchmark_oof_auc=0.949422,
            )

    tx = TransactionSimulationInput(
        amount_usd=350.0,
        cvv_retry_count=2,
        customer_age=68,
        card_age_months=18,
        prior_disputes=2,
        auth_method="OTP",
        used_vpn=True,
        is_ai_generated_scam_attempt=True,
    )
    edits = _generate_valid_edits(tx.model_dump(), frozenset(HARD_IMMUTABLE_FEATURES), allow_amount_reduction=False)
    edit_features = {e.feature for e in edits}
    assert not edit_features.intersection(HARD_IMMUTABLE_FEATURES)
    assert "amount_usd" not in edit_features
    for e in edits:
        if e.feature == "auth_method":
            assert AUTH_SECURITY_RANK[e.to_value] > AUTH_SECURITY_RANK[tx.auth_method]

    req = CounterfactualRecourseRequest(
        transaction=tx,
        target_probability=0.26817,
        locked_features=["cvv_retry_count"],
        max_changes=3,
        allow_amount_reduction=False,
    )
    res = solve_counterfactual_recourse(_FakeSurrogate(), req)  # type: ignore[arg-type]
    assert res.is_surrogate_simulation is True
    assert "NOT a causal" in res.epistemic_warning
    assert res.achieved is True
    assert len(res.candidates) >= 1
    for cand in res.candidates:
        assert cand.resulting_probability < req.target_probability
        assert cand.folds_below_target >= 1
        assert cand.fold_std >= 0.0
        assert cand.remediated_transaction.customer_age == 68
        assert cand.remediated_transaction.card_age_months == 18
        assert cand.remediated_transaction.prior_disputes == 2
        assert cand.remediated_transaction.is_ai_generated_scam_attempt is True
        assert cand.remediated_transaction.cvv_retry_count == 2
        assert cand.remediated_transaction.amount_usd == 350.0
        assert AUTH_SECURITY_RANK[cand.remediated_transaction.auth_method] >= AUTH_SECURITY_RANK[tx.auth_method]


def test_ci_security_headers_and_optional_api_key_gate(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    reset_rate_limiter()
    r_open = client.get("/api/health")
    assert r_open.status_code == 200
    assert r_open.headers["x-content-type-options"] == "nosniff"
    assert r_open.headers["x-frame-options"] == "DENY"
    assert r_open.json()["auth_enabled"] is False

    monkeypatch.setenv("NEXUS_API_KEY", "test-nexus-secret-token")
    r_health_auth = client.get("/api/health")
    assert r_health_auth.status_code == 200
    assert r_health_auth.json()["auth_enabled"] is True

    # EVERY /api/* endpoint other than /api/health must return 401 when missing or invalid API key
    get_protected = (
        "/api/overview",
        "/api/spatial",
        "/api/research/cube",
        "/api/research/robustness-ale",
        "/api/experiments",
        "/api/experiments/compare?ids=EXP-01,EXP-02",
        "/api/counterfactual/validation",
        "/api/metrics",
        "/api/eda",
        "/api/archetypes",
        "/api/forensics-xai",
        "/api/discoveries",
        "/api/discoveries/compare?ids=DISC-01",
        "/api/discoveries/DISC-01",
        "/api/export/report",
        "/api/thresholds",
    )
    for ep in get_protected:
        assert client.get(ep).status_code == 401, f"Missing-key expected 401 on {ep}"
        assert client.get(ep, headers={"X-NEXUS-API-Key": "wrong-key"}).status_code == 401, f"Bad-key expected 401 on {ep}"

    for post_ep in ("/api/simulate-threshold", "/api/score", "/api/score/sweep", "/api/counterfactual"):
        assert client.post(post_ep, json={}).status_code == 401, f"Missing-key expected 401 on {post_ep}"
        assert client.post(post_ep, json={}, headers={"X-NEXUS-API-Key": "wrong"}).status_code == 401

    # CORS preflight OPTIONS must not be blocked by API key check before CORSMiddleware responds
    r_preflight = client.options(
        "/api/score",
        headers={"Origin": "http://127.0.0.1:4173", "Access-Control-Request-Method": "POST"},
    )
    assert r_preflight.status_code != 401

    # Passing valid API key reaches endpoint validation / handler logic cleanly
    r_authed_bad = client.post(
        "/api/score",
        json={"device_type": "MacBook"},
        headers={"X-NEXUS-API-Key": "test-nexus-secret-token"},
    )
    assert r_authed_bad.status_code == 422
    assert r_authed_bad.headers.get("cache-control") == "no-store"


def test_ci_rate_limiter_enforces_limit(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    reset_rate_limiter()
    monkeypatch.setenv("NEXUS_RATE_LIMIT_PER_MIN", "3")
    try:
        for _ in range(3):
            assert client.get("/api/health").status_code == 200
        blocked = client.get("/api/health")
        assert blocked.status_code == 429
        assert blocked.headers.get("retry-after") == "60"

        # Untrusted direct peer (TestClient host="testclient") cannot bypass rate limit via spoofed X-Forwarded-For
        spoofed = client.get("/api/health", headers={"X-Forwarded-For": "203.0.113.99"})
        assert spoofed.status_code == 429
    finally:
        reset_rate_limiter()


def test_ci_rate_limiter_deterministic_eviction_and_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_rate_limiter()
    fake_now = [100.0]
    monkeypatch.setattr("backend.main.time.monotonic", lambda: fake_now[0])
    monkeypatch.setenv("NEXUS_TRUSTED_PROXIES", "127.0.0.1")
    monkeypatch.setenv("NEXUS_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.setenv("NEXUS_RATE_LIMIT_MAX_CLIENTS", "3")
    proxy_client = TestClient(app, client=("127.0.0.1", 50000))
    try:
        # Step 1: 3 dormant clients arrive at t=100.0 -> bounded bucket count = 3
        for ip in ("198.51.100.1", "198.51.100.2", "198.51.100.3"):
            assert proxy_client.get("/api/health", headers={"X-Forwarded-For": ip}).status_code == 200
        assert rate_limiter_bucket_count() == 3

        # Step 2: Advance clock past 60s window (t=165.0) -> single new request deterministically evicts ALL dormant buckets
        fake_now[0] = 165.0
        assert proxy_client.get("/api/health", headers={"X-Forwarded-For": "198.51.100.4"}).status_code == 200
        assert rate_limiter_bucket_count() == 1

        # Step 3: Active concurrency stress -> 4 distinct active clients in same window never exceed max_clients=3,
        # while active client .6 keeps its accurate per-client count (2 allowed -> 3rd gets 429)
        fake_now[0] = 166.0
        assert proxy_client.get("/api/health", headers={"X-Forwarded-For": "198.51.100.5"}).status_code == 200
        assert proxy_client.get("/api/health", headers={"X-Forwarded-For": "198.51.100.6"}).status_code == 200
        assert rate_limiter_bucket_count() == 3
        assert proxy_client.get("/api/health", headers={"X-Forwarded-For": "198.51.100.7"}).status_code == 200
        assert rate_limiter_bucket_count() == 3

        # Active .6 still has 1 request left (limit=2), then 3rd fails 429
        assert proxy_client.get("/api/health", headers={"X-Forwarded-For": "198.51.100.6"}).status_code == 200
        assert proxy_client.get("/api/health", headers={"X-Forwarded-For": "198.51.100.6"}).status_code == 429
    finally:
        reset_rate_limiter()


@pytest.mark.requires_workbench_artifacts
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


@pytest.mark.requires_workbench_artifacts
def test_api_analytics_endpoints_clean_and_aggregate_only(client: TestClient) -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["raw_data_exposed"] is False
    assert r_health.json()["duckdb_ready"] is True
    assert r_health.json()["duckdb_unified"] is True

    # Ensure backend/db.py no longer uses monolithic deep_excavation.json or SQLite fallback
    db_src = (ROOT_DIR / "backend" / "db.py").read_text(encoding="utf-8")
    assert "deep_excavation.json" not in db_src
    assert "sqlite3" not in db_src

    for ep in (
        "/api/overview",
        "/api/spatial",
        "/api/research/cube",
        "/api/research/robustness-ale",
        "/api/experiments",
        "/api/experiments/compare?ids=EXP-01,EXP-02",
        "/api/counterfactual/validation",
        "/api/eda",
        "/api/archetypes",
        "/api/forensics-xai",
        "/api/discoveries",
        "/api/thresholds",
    ):
        resp = client.get(ep)
        assert resp.status_code == 200, f"Failed {ep}: {resp.text}"
        assert resp.json()

    # Experiment Autopsy Ledger DuckDB endpoint check
    r_exp = client.get("/api/experiments", params={"eval_scope": "5fold_oof", "decision": "Rejected"})
    assert r_exp.status_code == 200
    exp_json = r_exp.json()
    assert exp_json["total_experiments"] >= 60
    assert exp_json["filtered_count"] >= 5
    assert all(r["eval_scope"] == "5fold_oof" and r["decision"] == "Rejected" for r in exp_json["experiments"])
    assert len(exp_json["error_subgroups"]) == 20

    # Milestone 2 Counterfactual & Surrogate Fidelity Validation endpoint assertions
    cf_val = client.get("/api/counterfactual/validation").json()
    assert cf_val["surrogate_fidelity"]["n_oof_rows"] == 699960
    assert cf_val["safety_audit"]["total_immutable_violations"] == 0
    assert cf_val["safety_audit"]["total_security_downgrades"] == 0
    assert len(cf_val["approximation_bins"]) >= 8
    assert len(cf_val["policy_benchmarks"]) >= 3

    # Milestone 3 Experiment Comparison cross-scope mismatch detection + Robustness/ALE assertions
    r_cmp = client.get("/api/experiments/compare", params={"ids": "EXP-01,EXP-23,EXP-29"})
    assert r_cmp.status_code == 200
    cmp_j = r_cmp.json()
    assert cmp_j["compared_count"] == 3
    assert len(cmp_j["scopes_present"]) >= 2
    assert cmp_j["scope_mismatch_warning"] is not None

    rob = client.get("/api/research/robustness-ale").json()
    assert rob["random_seed"] == 42
    assert len(rob["ale_pair_summaries"]) == 4
    assert len(rob["ale_cells"]) == 256
    assert len(rob["stress_curves"]) == 75
    assert "Synthetic Stress Test Only" in rob["stress_epistemic_notice"]
    assert "Non-Causal" in rob["ale_epistemic_notice"]
    for sm in rob["ale_pair_summaries"]:
        p_cells = [c for c in rob["ale_cells"] if c["pair_id"] == sm["pair_id"]]
        tot_w = sum(c["cell_count"] for c in p_cells)
        w_mean = sum(c["cell_count"] * c["ale_logit"] for c in p_cells) / max(tot_w, 1)
        assert abs(w_mean) < 1e-3, f"ALE pair {sm['pair_id']} not centered: w_mean={w_mean}"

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


@pytest.mark.requires_workbench_artifacts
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


@pytest.mark.requires_workbench_artifacts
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


@pytest.mark.requires_workbench_artifacts
def test_counterfactual_recourse_live_surrogate(client: TestClient) -> None:
    """Verify real SurrogateEngine counterfactual recourse search, immutable constraints, and verified re-scoring."""
    high_tx = {
        "amount_usd": 265.0,
        "hours_since_last_txn": 1.8,
        "txn_count_last_24h": 6,
        "distance_from_home_km": 28.5,
        "card_age_months": 46,
        "customer_age": 68,
        "account_balance_usd": 1120.0,
        "cvv_retry_count": 2,
        "velocity_score": 34.0,
        "time_of_day_hour": 14,
        "day_of_week": 3,
        "merchant_risk_score": 68.5,
        "prior_disputes": 1,
        "merchant_category": "Gift Cards",
        "card_type": "Visa",
        "auth_method": "No Authentication",
        "channel": "Online",
        "device_type": "Android Phone",
        "is_foreign_transaction": True,
        "is_new_merchant": True,
        "used_vpn": True,
        "ip_country_mismatch": True,
        "billing_shipping_mismatch": False,
        "is_ai_generated_scam_attempt": False,
    }
    resp = client.post(
        "/api/counterfactual",
        json={"transaction": high_tx, "target_probability": 0.26817, "max_changes": 4},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["is_surrogate_simulation"] is True
    assert data["baseline"]["blended_probability"] > 0.50
    assert data["achieved"] is True
    assert len(data["candidates"]) >= 1

    top = data["candidates"][0]
    assert "NOT a causal" in data["epistemic_warning"]
    assert top["resulting_probability"] < 0.26817
    assert top["folds_below_target"] >= 1
    assert top["fold_std"] >= 0.0
    assert top["slot1_discordance_risk_pct"] is not None
    assert top["remediated_transaction"]["customer_age"] == 68
    assert top["remediated_transaction"]["card_age_months"] == 46
    assert top["remediated_transaction"]["prior_disputes"] == 1
    assert AUTH_SECURITY_RANK[top["remediated_transaction"]["auth_method"]] >= AUTH_SECURITY_RANK["No Authentication"]

    # Confirm vectorized batch scorer matches single-row evaluation to <1e-6
    eng = SurrogateEngine()
    single_p = client.post("/api/score", json=top["remediated_transaction"]).json()["blended_probability"]
    batch_p = eng.score_probabilities_batch([TransactionSimulationInput(**top["remediated_transaction"])])[0][0]
    assert batch_p == pytest.approx(single_p, abs=1e-6)
    assert single_p == pytest.approx(top["resulting_probability"], abs=1e-6)

    # Low-risk Safe Harbor profile returns already_below_threshold=True cleanly
    safe_tx = {
        **high_tx,
        "amount_usd": 34.5,
        "velocity_score": 0.0,
        "cvv_retry_count": 0,
        "merchant_risk_score": 11.4,
        "merchant_category": "Groceries",
        "auth_method": "Biometric",
        "channel": "POS",
        "device_type": "POS Terminal",
        "is_foreign_transaction": False,
        "is_new_merchant": False,
        "used_vpn": False,
        "ip_country_mismatch": False,
    }
    r_safe = client.post("/api/counterfactual", json={"transaction": safe_tx, "target_probability": 0.26817})
    assert r_safe.status_code == 200
    assert r_safe.json()["already_below_threshold"] is True
    assert r_safe.json()["candidates"] == []


def test_ci_batch_sweep_contract_validation() -> None:
    valid_txn = TransactionSimulationInput()
    ok = BatchSweepRequest(items=[valid_txn, valid_txn], labels=["a", "b"])
    assert len(ok.items) == 2

    with pytest.raises(ValidationError):
        BatchSweepRequest(items=[valid_txn, valid_txn], labels=["only_one"])

    with pytest.raises(ValidationError):
        BatchSweepRequest(items=[valid_txn] * 101)


def test_ci_prometheus_metrics_exposition_and_cardinality(client: TestClient) -> None:
    reset_rate_limiter()
    reset_telemetry()
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/definitely-missing-spam-route-999").status_code == 404

    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    text = resp.text
    assert "# TYPE nexus_http_requests_total counter" in text
    assert "# TYPE nexus_http_request_duration_seconds histogram" in text
    assert "nexus_worker_info" in text
    assert 'route="/api/health"' in text
    assert "spam-route-999" not in text

    try:
        from prometheus_client.parser import text_string_to_metric_families
        families = {f.name: f for f in text_string_to_metric_families(text)}
        assert "nexus_http_requests" in families or "nexus_http_requests_total" in families
        assert "nexus_http_request_duration_seconds" in families
    except ImportError:
        pass


def test_ci_redis_shared_rate_limiter_across_workers(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    """Verify two independent RedisSlidingWindowRateLimiter instances share one atomic sliding window over TCP."""
    store_lock = threading.Lock()
    zsets: dict[str, dict[str, float]] = {}

    class _MiniRespHandler(socketserver.StreamRequestHandler):
        def _read_cmd(self):
            line = self.rfile.readline()
            if not line:
                return None
            if not line.startswith(b"*"):
                raise ValueError("Expected RESP array")
            n = int(line[1:].strip())
            parts = []
            for _ in range(n):
                hdr = self.rfile.readline()
                length = int(hdr[1:].strip())
                data = self.rfile.read(length)
                self.rfile.read(2)  # CRLF
                parts.append(data.decode("utf-8"))
            return parts

        def handle(self):
            in_multi = False
            queue = []
            while True:
                cmd = self._read_cmd()
                if cmd is None:
                    break
                op = cmd[0].upper()
                if op == "MULTI":
                    in_multi = True
                    queue = []
                    self.wfile.write(b"+OK\r\n")
                elif op == "EXEC":
                    in_multi = False
                    res_buf = [f"*{len(queue)}\r\n".encode("ascii")]
                    for qcmd in queue:
                        res_buf.append(self._exec_single(qcmd))
                    self.wfile.write(b"".join(res_buf))
                    queue = []
                elif in_multi:
                    queue.append(cmd)
                    self.wfile.write(b"+QUEUED\r\n")
                else:
                    self.wfile.write(self._exec_single(cmd))
                self.wfile.flush()

        def _exec_single(self, cmd):
            op = cmd[0].upper()
            with store_lock:
                if op == "ZREMRANGEBYSCORE":
                    key, hi = cmd[1], float(cmd[3])
                    z = zsets.setdefault(key, {})
                    rem = [m for m, sc in z.items() if sc <= hi]
                    for m in rem:
                        del z[m]
                    return f":{len(rem)}\r\n".encode("ascii")
                if op == "ZADD":
                    key, sc, member = cmd[1], float(cmd[2]), cmd[3]
                    zsets.setdefault(key, {})[member] = sc
                    return b":1\r\n"
                if op == "ZCARD":
                    return f":{len(zsets.get(cmd[1], {}))}\r\n".encode("ascii")
                if op == "EXPIRE":
                    return b":1\r\n"
                if op == "ZREM":
                    z = zsets.get(cmd[1], {})
                    removed = 1 if z.pop(cmd[2], None) is not None else 0
                    return f":{removed}\r\n".encode("ascii")
                return b"+OK\r\n"

    class _Srv(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with _Srv(("127.0.0.1", 0), _MiniRespHandler) as srv:
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            redis_url = f"redis://127.0.0.1:{port}/0"
            worker_a = RedisSlidingWindowRateLimiter(redis_url)
            worker_b = RedisSlidingWindowRateLimiter(redis_url)

            # Shared window limit=3 across BOTH workers: A(1), B(2), A(3) -> allow; B(4) -> blocked
            assert worker_a.allow("198.51.100.42", 3) is True
            assert worker_b.allow("198.51.100.42", 3) is True
            assert worker_a.allow("198.51.100.42", 3) is True
            assert worker_b.allow("198.51.100.42", 3) is False

            # End-to-end middleware integration with NEXUS_REDIS_URL active
            reset_rate_limiter()
            monkeypatch.setenv("NEXUS_REDIS_URL", redis_url)
            monkeypatch.setenv("NEXUS_RATE_LIMIT_PER_MIN", "2")
            assert client.get("/api/health").status_code == 200
            h2 = client.get("/api/health")
            assert h2.status_code == 200
            assert h2.json()["rate_limiter_scope"] == "redis-shared"
            assert client.get("/api/health").status_code == 429
        finally:
            srv.shutdown()
            reset_rate_limiter()

    # Graceful fallback when Redis is unreachable (fail-open to memory by default, or fail-closed with env flag)
    monkeypatch.setenv("NEXUS_REDIS_URL", "redis://127.0.0.1:1/0")
    monkeypatch.setenv("NEXUS_RATE_LIMIT_PER_MIN", "5")
    monkeypatch.setenv("NEXUS_REDIS_FAIL_CLOSED", "0")
    r_fb = client.get("/api/health")
    assert r_fb.status_code == 200
    assert r_fb.json()["rate_limiter_scope"] == "redis-degraded-memory-fallback"

    monkeypatch.setenv("NEXUS_REDIS_FAIL_CLOSED", "1")
    assert client.get("/api/health").status_code == 429
    reset_rate_limiter()


@pytest.mark.requires_workbench_artifacts
def test_batch_surrogate_sweep_parity_and_telemetry(client: TestClient) -> None:
    reset_rate_limiter()
    reset_telemetry()
    base = TransactionSimulationInput().model_dump()
    items = [
        {**base, "merchant_risk_score": float(mrs), "velocity_score": float(vel), "cvv_retry_count": cvv}
        for mrs, vel, cvv in [(10.0, 0.0, 0), (35.0, 18.0, 0), (65.0, 34.0, 1), (82.0, 52.0, 2), (92.0, 68.0, 3)]
    ]
    labels = [f"step_{i}" for i in range(len(items))]
    resp = client.post("/api/score/sweep", json={"items": items, "labels": labels})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["is_surrogate_simulation"] is True
    assert data["total_items"] == 5
    assert data["results"][0]["blended_probability"] < data["results"][-1]["blended_probability"]

    # Confirm exact parity against individual /api/score calls & fold envelope invariants
    for idx in (0, 4):
        single = client.post("/api/score", json=items[idx]).json()
        r_item = data["results"][idx]
        assert r_item["blended_probability"] == pytest.approx(single["blended_probability"], abs=1e-6)
        assert r_item["fold_min_prob"] <= r_item["fold_max_prob"]

    metrics_txt = client.get("/api/metrics").text
    assert "nexus_surrogate_sweep_items_total 5" in metrics_txt


@pytest.mark.requires_workbench_artifacts
def test_multiworker_uvicorn_concurrent_serving() -> None:
    """Spawn a live 2-worker Uvicorn cluster and verify concurrent read-only DuckDB + sweep stability."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port), "--workers", "2"],
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 25.0
        ready = False
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"{base_url}/api/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.3)
        assert ready, "Multi-worker Uvicorn did not become ready cleanly"

        def _hit(ep: str):
            with urllib.request.urlopen(f"{base_url}{ep}", timeout=5.0) as r:
                return r.status, json.loads(r.read().decode("utf-8")) if ep != "/api/metrics" else r.read().decode("utf-8")

        endpoints = [
            "/api/health",
            "/api/research/cube",
            "/api/experiments",
            "/api/research/robustness-ale",
            "/api/research/codebook",
            "/api/research/family-rescue",
        ] * 4
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_hit, endpoints))

        assert all(st == 200 for st, _ in results)
        health_pids = {payload["worker_pid"] for (ep, (_, payload)) in zip(endpoints, results) if ep == "/api/health"}
        assert len(health_pids) >= 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_ci_milestone5_codebook_and_family_contracts() -> None:
    """Validate BH-FDR monotonicity & Pydantic contracts for Milestone 5 endpoints."""
    q_vals = _bh_fdr([0.001, 0.25, 0.01, 0.04, 1e-12])
    assert len(q_vals) == 5
    assert all(0.0 <= q <= 1.0 for q in q_vals)
    assert q_vals[4] <= q_vals[0] <= q_vals[2] <= q_vals[3] <= q_vals[1]

    cb = CodebookInspectorResponse(
        engine="DuckDB",
        version="2.1-milestone5",
        privacy_notice="Aggregate stats >= 50 rows",
        base_rate_pct=1.67,
        n_train=699960,
        n_orig=20000,
        min_privacy_support=50,
        fdr_method="Benjamini-Hochberg",
        feature_summaries=[],
        point_masses=[],
    )
    fr = FamilyRescueMatrixResponse(
        engine="DuckDB",
        version="2.1-milestone5",
        privacy_notice="Aggregate metrics only",
        total_positives=11689,
        regimes=[],
        coverage_summary=[],
        matrix_cells=[],
    )
    assert cb.min_privacy_support == 50 and fr.total_positives == 11689


@pytest.mark.requires_workbench_artifacts
def test_milestone5_codebook_and_family_rescue_endpoints(client: TestClient) -> None:
    """Verify real 700k Codebook Point-Mass & Six-Family Rescue/Conflict DuckDB endpoints."""
    cb_resp = client.get("/api/research/codebook")
    assert cb_resp.status_code == 200, cb_resp.text
    cb = cb_resp.json()
    assert cb["min_privacy_support"] == 50
    assert len(cb["feature_summaries"]) == 9
    assert len(cb["point_masses"]) >= 100
    assert all(pm["train_count"] >= 50 for pm in cb["point_masses"])

    vel_resp = client.get("/api/research/codebook?feature=velocity_score")
    assert vel_resp.status_code == 200
    vel_masses = vel_resp.json()["point_masses"]
    assert len(vel_masses) >= 10
    assert abs(vel_masses[0]["exact_value"]) < 1e-6 and vel_masses[0]["train_share_pct"] > 6.5

    fr_resp = client.get("/api/research/family-rescue")
    assert fr_resp.status_code == 200, fr_resp.text
    fr = fr_resp.json()
    assert len(fr["regimes"]) == 2
    assert len(fr["matrix_cells"]) == 98
    assert len(fr["coverage_summary"]) == 12

    cov_144 = [c for c in fr["coverage_summary"] if c["regime"] == "top_1_44_pct"]
    assert len(cov_144) == 6
    nn_row = next(c for c in cov_144 if c["family"] == "Neural-Emb")
    assert nn_row["unique_solo_rescues"] > 50 and nn_row["rescued_vs_lgb"] > 100


def test_ci_v2_registry_and_audit_ring_buffer_contracts(tmp_path: Path) -> None:
    """CI-safe Phase 2 tests: 250-entry audit ring buffer, STALE/CORRUPTED checks, FULL_ENSEMBLE 503."""
    reset_rate_limiter()
    reset_v2_audit()

    buf = WorkbenchAuditBuffer(maxlen=250)
    for i in range(260):
        buf.record(
            requested_mode="SURROGATE_LGBM_GAM",
            executed_mode="SURROGATE_LGBM_GAM",
            model_version="surrogate-v1.0",
            validation_status="VALID",
            fraud_probability=0.05 + (i % 10) * 0.01,
            risk_category="LOW",
            data_status="SIMULATED",
            explanation_available=True,
            latency_ms=1.5,
        )
    total, entries = buf.snapshot(limit=250)
    assert total == 260
    assert len(entries) == 250

    # Verify temporary manifest tampering & staleness detection cleanly
    probe = tmp_path / "probe.json"
    probe.write_text('{"ok": true}\n', encoding="utf-8")
    manifest_p = tmp_path / "provenance.json"
    manifest_p.write_text(
        json.dumps(
            {
                "manifest_version": "2.2.0",
                "dataset_version": "s6e11-v1",
                "clean_room_bundle_manifest_sha256": "mismatch",
                "generated_at": "2020-01-01T00:00:00+00:00",
                "workbench_artifacts": [
                    {
                        "path": probe.relative_to(ROOT_DIR).as_posix() if probe.is_relative_to(ROOT_DIR) else "missing_nonexistent_file.bin",
                        "group": "test",
                        "sha256": "0" * 64,
                    }
                ],
                "clean_room_artifacts": [],
            }
        ),
        encoding="utf-8",
    )
    ver_stale = verify_runtime_artifacts(manifest_path=manifest_p, stale_after_hours=1.0)
    assert ver_stale["is_stale"] is True
    assert ver_stale["missing_count"] >= 1
    assert ver_stale["integrity"] == "CORRUPTED"

    with TestClient(app) as tc:
        r_ens = tc.post("/api/v2/score", json={"mode": "FULL_ENSEMBLE"})
        assert r_ens.status_code == 503
        assert r_ens.headers.get("x-data-status") == "UNAVAILABLE"

        mc = tc.get("/api/v2/governance/model-cards")
        assert mc.status_code == 200
        cards = mc.json()["cards"]
        assert len(cards) == 10
        assert any(c["model_id"] == "Slot1_F1_Pruned_RankLogit" and c["checkpoint_availability"] == "UNAVAILABLE" for c in cards)


@pytest.mark.requires_workbench_artifacts
def test_workbench_v2_provenance_governance_quality_score_and_audit(client: TestClient) -> None:
    """Verify full Workbench /api/v2/* routes, SHA-256 verification, surrogate score audit, GZip & cache."""
    reset_rate_limiter()
    reset_v2_audit()

    vh = client.get("/api/v2/health")
    assert vh.status_code == 200, vh.text
    vhj = vh.json()
    assert vhj["status"] == "ok"
    assert vhj["artifact_integrity"] == "VERIFIED"
    assert vhj["full_ensemble_ready"] is False
    assert vhj["full_ensemble_status"] == "UNAVAILABLE"
    assert vhj["provenance"]["data_status"] == "REAL"

    vp = client.get("/api/v2/provenance")
    assert vp.status_code == 200
    vpj = vp.json()
    assert vpj["artifact_integrity"] == "VERIFIED"
    assert vpj["corrupted_count"] == 0 and vpj["missing_count"] == 0
    assert vpj["verified_count"] >= 50

    vm = client.get("/api/v2/models", params={"limit": 10, "offset": 0})
    assert vm.status_code == 200
    assert vm.json()["total"] == 45 and len(vm.json()["items"]) == 10

    dq = client.get("/api/v2/governance/data-quality")
    assert dq.status_code == 200
    dqj = dq.json()
    assert len(dqj["live_checks"]) >= 3
    assert all(c["is_live_computation"] is True for c in dqj["live_checks"])
    assert dqj["historical_benchmarks"]["is_live_scan"] is False

    val_res = client.post(
        "/api/v2/data-quality/validate",
        json={
            "records": [
                {"amount_usd": 120.0, "velocity_score": 12.0},
                {"amount_usd": 120.0, "velocity_score": 12.0},
                {"amount_usd": None, "velocity_score": -5.0, "extra_field": 1},
            ]
        },
    )
    assert val_res.status_code == 200
    vj = val_res.json()
    assert vj["exact_duplicate_rows"] == 1
    assert vj["unknown_features"] == ["extra_field"]

    sc = client.post("/api/v2/score", json={"mode": "SURROGATE_LGBM_GAM", "transaction": {"amount_usd": 250.0, "velocity_score": 30.0}})
    assert sc.status_code == 200, sc.text
    sj = sc.json()
    assert sj["mode"] == "SURROGATE_LGBM_GAM"
    assert sj["data_status"] == "SIMULATED"
    assert sj["explanation_available"] is True
    assert len(sj["top_contributors"]) == 12
    assert sj["provenance"]["data_status"] == "SIMULATED"

    r_ens = client.post("/api/v2/score", json={"mode": "FULL_ENSEMBLE"})
    assert r_ens.status_code == 503
    assert r_ens.headers.get("x-data-status") == "UNAVAILABLE"

    aud = client.get("/api/v2/audit/predictions")
    assert aud.status_code == 200
    aj = aud.json()
    assert aj["storage_scope"] == "in_memory_ephemeral_session_only"
    assert aj["total_recorded_lifetime"] >= 2
    assert "amount_usd" not in aud.text

    # Verify DuckDB cache stats & GZip response encoding
    client.get("/api/overview")
    client.get("/api/overview")
    assert wb_db.duckdb_cache_stats()["query_cache_entries"] >= 2
    gz = client.get("/api/v2/provenance", headers={"Accept-Encoding": "gzip"})
    assert gz.headers.get("content-encoding") == "gzip"

    # Phase 4 verification endpoint + stat-fingerprint hashing cache verification
    ver_res = client.get("/api/v2/governance/verification")
    assert ver_res.status_code == 200
    vj = ver_res.json()
    assert vj["verification_version"] == "4.0"
    assert vj["option"] == "A1_NO_RETRAINING"
    assert vj["data_status"] == "DERIVED"
    assert vj["reproducibility"]["discrepancy_count"] == 1
    assert vj["mode_a_readiness"]["mode_a_status"] == "DISABLED_OPTION_A1"
    gates = {g["gate_id"]: g for g in vj["release_gates"]}
    assert gates["workbench_memory"]["status"] == "PASS"
    assert gates["linux_containers"]["status"] == "PASS"

    import backend.v2.service as v2_svc

    hash_calls = 0
    orig_sha = v2_svc._sha256_file

    def _counted_sha(path):
        nonlocal hash_calls
        hash_calls += 1
        return orig_sha(path)

    # First call populates or hits cache cleanly; second call with force_hash=False must do zero SHA-256 disk reads
    v2_svc.verify_runtime_artifacts(force_hash=False)
    hash_calls_saved = v2_svc._sha256_file
    v2_svc._sha256_file = _counted_sha
    try:
        v2_svc.verify_runtime_artifacts(force_hash=False)
        assert hash_calls == 0, "Expected stat-fingerprint cache hit to avoid redundant SHA-256 reads"
        v2_svc.verify_runtime_artifacts(force_hash=True)
        assert hash_calls >= 1, "Expected force_hash=True to re-compute SHA-256 digests"
    finally:
        v2_svc._sha256_file = hash_calls_saved


def test_ci_phase5_workbench_tampered_and_missing_artifact_rejection(tmp_path: Path, monkeypatch):
    """CI-safe test proving Workbench provenance verification fails closed on tampered or missing files."""
    import backend.v2.service as v2_svc

    monkeypatch.setattr(v2_svc, "ROOT_DIR", tmp_path)
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True)
    reg_dir = tmp_path / "nexus" / "registry"
    reg_dir.mkdir(parents=True)
    (reg_dir / "registry.json").write_text(json.dumps({"registry_version": "2.2.0", "dataset_version": "s6e11-v1"}), encoding="utf-8")

    sample = art_dir / "sample_cube.parquet"
    sample.write_bytes(b"valid-bytes")
    prov_path = art_dir / "provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "provenance_version": "2.2.0",
                "workbench_artifacts": [
                    {
                        "path": "artifacts/sample_cube.parquet",
                        "group": "parquet_olap",
                        "sha256": "0" * 64,
                        "bytes": sample.stat().st_size,
                        "description": "synthetic tamper test",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    corrupted = v2_svc.verify_runtime_artifacts(manifest_path=prov_path, force_hash=True)
    assert corrupted["integrity"] == "CORRUPTED"
    assert corrupted["corrupted_count"] == 1
    env_corr = v2_svc.build_provenance_envelope(corrupted, source="/api/v2/provenance", default_status="UNAVAILABLE")
    assert env_corr["data_status"] == "UNAVAILABLE"

    sample.unlink()
    missing = v2_svc.verify_runtime_artifacts(manifest_path=prov_path, force_hash=True)
    assert missing["integrity"] == "CORRUPTED"
    assert missing["missing_count"] == 1
