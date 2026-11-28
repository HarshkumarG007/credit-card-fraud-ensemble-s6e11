"""FastAPI application serving aggregate research analytics, ROI simulation, and surrogate risk scoring."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.db import (
    load_deep_excavation_json,
    load_discovery_registry_json,
    load_statistical_tests_json,
    query_archetypes,
    query_discoveries,
    query_ensembles,
    query_models,
    query_operating_points,
    query_overview_kpis,
    query_statistical_tests,
)
from backend.schemas import (
    ThresholdSimulationRequest,
    ThresholdSimulationResponse,
    TransactionScoreResponse,
    TransactionSimulationInput,
)
from backend.surrogate_scorer import get_surrogate_engine

app = FastAPI(
    title="S6E11 Fraud Intelligence & Research Workbench API",
    version="1.0.0",
    description=(
        "Aggregate-only applied ML research API and isolated surrogate transaction simulator "
        "for Kaggle Playground Series S6E11. Never exposes raw competition CSV records."
    ),
)

# Restrict to localhost origins during local-first competition boundary
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Return service health, aggregate DB availability, and privacy policy."""
    return {
        "status": "ok",
        "privacy_mode": "aggregate_and_synthetic_simulation_only",
        "raw_data_exposed": False,
        "surrogate_ready": True,
    }


@app.get("/api/overview")
def overview() -> Dict[str, Any]:
    """Executive KPIs, 45-model library, ensemble strategies, and discovery summary."""
    exc = load_deep_excavation_json()
    kpis = query_overview_kpis()
    models = query_models()
    ensembles = query_ensembles()
    reg = load_discovery_registry_json()
    return {
        "kpis": kpis,
        "models": models,
        "ensembles": ensembles,
        "discovery_counts": {
            "total": reg["total_records"],
            "confirmed": reg["confirmed_count"],
            "rejected_or_nuanced": reg["rejected_or_nuanced_count"],
        },
        "total_runtime_sec": exc.get("total_runtime_sec"),
    }


@app.get("/api/eda")
def eda_and_distributions() -> Dict[str, Any]:
    """Tracks 1–4: Forensics, Distributions, Orig-vs-Synth Drift, and Dependence Graph."""
    exc = load_deep_excavation_json()
    return {
        "track1_dataset_forensics": exc["track1_dataset_forensics"],
        "track2_distribution_science": exc["track2_distribution_science"],
        "track3_orig_vs_synth": exc["track3_orig_vs_synth"],
        "track4_feature_relationships": exc["track4_feature_relationships"],
        "track6_feature_interactions": exc["track6_feature_interactions"],
    }


@app.get("/api/archetypes")
def archetypes() -> Dict[str, Any]:
    """Track 5: Unsupervised archetypes, HDBSCAN/GMM/IsoForest stats, binned t-SNE grid & FN clusters."""
    exc = load_deep_excavation_json()
    return {
        "archetypes_table": query_archetypes(),
        "track5_fraud_archetypes": exc["track5_fraud_archetypes"],
    }


@app.get("/api/forensics-xai")
def forensics_and_xai() -> Dict[str, Any]:
    """Tracks 7, 8, 9, 11: Error forensics, collision ceiling, TreeSHAP/ALE, disagreement, calibration."""
    exc = load_deep_excavation_json()
    return {
        "track7_error_forensics": exc["track7_error_forensics"],
        "track8_xai": exc["track8_xai"],
        "track9_model_disagreement": exc["track9_model_disagreement"],
        "track11_calibration_science": exc["track11_calibration_science"],
    }


@app.get("/api/discoveries")
def discoveries(
    track: Optional[str] = Query(default=None, max_length=64),
    status: Optional[str] = Query(default=None, max_length=64),
) -> Dict[str, Any]:
    """Track 10: Query formal discoveries and FDR-corrected statistical test results."""
    return {
        "discoveries": query_discoveries(track_filter=track, status_filter=status),
        "statistical_tests": query_statistical_tests(),
        "fdr_meta": load_statistical_tests_json(),
    }


@app.get("/api/thresholds")
def thresholds() -> Dict[str, Any]:
    """Track 12: Operational precision-recall and dollar-capture curve across alert capacities."""
    exc = load_deep_excavation_json()
    return {
        "operating_points": query_operating_points(),
        "summary": {
            "total_fraud_dollars": exc["track12_operational_intelligence"]["total_fraud_dollars"],
            "mean_fraud_ticket": exc["track12_operational_intelligence"]["mean_fraud_ticket"],
            "mean_legit_ticket": exc["track12_operational_intelligence"]["mean_legit_ticket"],
        },
    }


@app.post("/api/simulate-threshold", response_model=ThresholdSimulationResponse)
def simulate_threshold(req: ThresholdSimulationRequest) -> ThresholdSimulationResponse:
    """Interpolate operational outcomes & net dollar savings for arbitrary alert capacity & cost assumptions."""
    pts = query_operating_points()
    if not pts:
        raise HTTPException(status_code=503, detail="Operating points unavailable.")

    rates = np.array([p["alert_rate_pct"] for p in pts], dtype=np.float64)
    target = float(req.alert_rate_pct)

    def _interp(key: str) -> float:
        return float(np.interp(target, rates, [p[key] for p in pts]))

    alerts = int(round(_interp("alerts")))
    tp = int(round(_interp("tp")))
    fp = max(0, alerts - tp)
    fn = max(0, 11689 - tp)
    tn = max(0, 688271 - fp)
    prec = tp / max(tp + fp, 1)
    rec = tp / 11689.0
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    lift = prec / (11689.0 / 699960.0)
    captured_dollars = _interp("fraud_dollars_captured")
    missed_dollars = _interp("fraud_dollars_missed")
    dollar_pct = _interp("dollar_capture_rate_pct")
    gross_prevented = tp * float(req.avg_fraud_loss_usd)
    review_cost = alerts * float(req.manual_review_cost_usd)
    net_benefit = gross_prevented - review_cost
    roi = gross_prevented / max(review_cost, 1.0)

    return ThresholdSimulationResponse(
        alert_rate_pct=round(target, 4),
        interpolated_threshold=round(_interp("threshold"), 6),
        estimated_alerts=alerts,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(prec, 5),
        recall=round(rec, 5),
        f1=round(f1, 5),
        lift_vs_prior=round(lift, 2),
        dollar_capture_rate_pct=round(dollar_pct, 3),
        fraud_dollars_captured=round(captured_dollars, 2),
        fraud_dollars_missed=round(missed_dollars, 2),
        gross_loss_prevented_usd=round(gross_prevented, 2),
        review_ops_cost_usd=round(review_cost, 2),
        net_financial_benefit_usd=round(net_benefit, 2),
        roi_multiple=round(roi, 2),
    )


@app.post("/api/score", response_model=TransactionScoreResponse)
def score_transaction(payload: TransactionSimulationInput) -> TransactionScoreResponse:
    """Score a single synthetic transaction via isolated LightGBM + Spline-GAM surrogate & return TreeSHAP."""
    engine = get_surrogate_engine()
    return engine.score(payload)
