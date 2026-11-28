"""FastAPI application for NEXUS // Fraud Intelligence Research Command Center (v2.1)."""

from __future__ import annotations

from collections import OrderedDict, deque
import hmac
import ipaddress
import os
import threading
import time
from typing import Any, Deque, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.db import (
    DUCKDB_PATH,
    build_discovery_export,
    lookup_surrogate_discordance,
    query_archetypes,
    query_counterfactual_validation,
    query_discoveries,
    query_discovery_by_id,
    query_discovery_counts,
    query_ensembles,
    query_experiments_autopsy,
    query_experiments_compare,
    query_fdr_meta,
    query_models,
    query_olap_cube,
    query_operating_points,
    query_overview_kpis,
    query_robustness_and_ale,
    query_spatial_ecosystem,
    query_statistical_tests,
    query_total_runtime_sec,
    query_track12_summary,
    query_track_group,
)
from backend.recourse_solver import solve_counterfactual_recourse
from backend.schemas import (
    CounterfactualRecourseRequest,
    CounterfactualRecourseResponse,
    CounterfactualValidationResponse,
    ExperimentCompareResponse,
    ExperimentsAutopsyResponse,
    RobustnessAleResponse,
    ThresholdSimulationRequest,
    ThresholdSimulationResponse,
    TransactionScoreResponse,
    TransactionSimulationInput,
)
from backend.surrogate_scorer import get_surrogate_engine


class SlidingWindowRateLimiter:
    """Bounded, thread-safe in-memory per-IP 60-second sliding-window request limiter with deterministic LRU eviction."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, Deque[float]] = OrderedDict()

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def bucket_count(self) -> int:
        with self._lock:
            return len(self._buckets)

    def allow(self, client_key: str, limit_per_min: int, max_clients: int = 10000) -> bool:
        if limit_per_min <= 0:
            return True
        max_clients = max(1, max_clients)
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            while self._buckets:
                _, oldest_q = next(iter(self._buckets.items()))
                if not oldest_q or oldest_q[-1] < cutoff:
                    self._buckets.popitem(last=False)
                else:
                    break

            q = self._buckets.get(client_key)
            if q is not None:
                while q and q[0] < cutoff:
                    q.popleft()
                if not q:
                    self._buckets.pop(client_key, None)
                    q = None

            if q is None:
                while len(self._buckets) >= max_clients:
                    self._buckets.popitem(last=False)
                q = deque()
                self._buckets[client_key] = q
            else:
                self._buckets.move_to_end(client_key)

            if len(q) >= limit_per_min:
                return False
            q.append(now)
            return True


_RATE_LIMITER = SlidingWindowRateLimiter()


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit counters cleanly between isolated tests."""
    _RATE_LIMITER.reset()


def rate_limiter_bucket_count() -> int:
    """Return active tracked client IP count inside the single-process rate limiter."""
    return _RATE_LIMITER.bucket_count()


def _is_auth_protected_request(request: Request) -> bool:
    """Protect all /api/* routes except /api/health (and CORS preflight OPTIONS) when auth is enabled."""
    if request.method == "OPTIONS":
        return False
    path = request.url.path.rstrip("/") or "/"
    return path.startswith("/api/") and path != "/api/health"


def _parse_cors_origins() -> List[str]:
    raw = os.environ.get(
        "NEXUS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    )
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return origins or ["http://127.0.0.1:4173"]


def _extract_client_ip(request: Request) -> str:
    """Resolve client IP honoring X-Forwarded-For strictly when direct peer is an explicitly trusted proxy."""
    peer_host = request.client.host if request.client else "unknown"
    trusted_raw = os.environ.get("NEXUS_TRUSTED_PROXIES", "").strip()
    if not trusted_raw:
        return peer_host

    try:
        peer_ip = ipaddress.ip_address(peer_host)
    except ValueError:
        return peer_host

    trusted_nets = []
    for entry in trusted_raw.split(","):
        item = entry.strip()
        if not item:
            continue
        try:
            trusted_nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue

    if not any(peer_ip in net for net in trusted_nets):
        return peer_host

    xff = request.headers.get("x-forwarded-for", "")
    if not xff:
        return peer_host
    parts = [p.strip() for p in xff.split(",") if p.strip()]
    for hop in reversed(parts):
        try:
            hop_ip = ipaddress.ip_address(hop)
        except ValueError:
            continue
        if not any(hop_ip in net for net in trusted_nets):
            return str(hop_ip)
    return parts[-1] if parts else peer_host


app = FastAPI(
    title="NEXUS // Fraud Intelligence Research Platform API",
    version="2.1.0",
    description=(
        "Unified read-only DuckDB/Parquet OLAP analytical API, Experiment Autopsy Lab, "
        "Export API, and pickle-free Surrogate & Constrained Counterfactual Recourse Engine."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-NEXUS-API-Key"],
)


@app.middleware("http")
async def nexus_security_middleware(request: Request, call_next: Any) -> Response:
    """Enforce bounded sliding-window rate limiting, global /api/* NEXUS_API_KEY auth, and defensive headers."""
    client_host = _extract_client_ip(request)
    limit_per_min = int(os.environ.get("NEXUS_RATE_LIMIT_PER_MIN", "300"))
    max_clients = int(os.environ.get("NEXUS_RATE_LIMIT_MAX_CLIENTS", "10000"))
    if not _RATE_LIMITER.allow(client_host, limit_per_min, max_clients=max_clients):
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Retry after 60 seconds."},
            headers={
                "Retry-After": "60",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
            },
        )

    expected_key = os.environ.get("NEXUS_API_KEY", "").strip()
    if expected_key and _is_auth_protected_request(request):
        supplied_key = request.headers.get("X-NEXUS-API-Key", "")
        if not hmac.compare_digest(supplied_key, expected_key):
            return JSONResponse(
                status_code=401,
                content={"detail": "Valid X-NEXUS-API-Key header required for protected endpoints."},
                headers={
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                },
            )

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if (
        expected_key and request.url.path.startswith("/api/") and request.url.path.rstrip("/") != "/api/health"
    ) or request.url.path.startswith("/api/score") or request.url.path.startswith("/api/counterfactual") or request.url.path.startswith("/api/simulate-threshold"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Return service health, unified DuckDB/Parquet OLAP readiness, auth status, and privacy guardrails."""
    auth_enabled = bool(os.environ.get("NEXUS_API_KEY", "").strip())
    rate_limit = int(os.environ.get("NEXUS_RATE_LIMIT_PER_MIN", "300"))
    max_clients = int(os.environ.get("NEXUS_RATE_LIMIT_MAX_CLIENTS", "10000"))
    return {
        "status": "ok",
        "version": "2.1.0",
        "platform": "NEXUS // FRAUD INTELLIGENCE",
        "privacy_mode": "aggregate_and_synthetic_simulation_only",
        "raw_data_exposed": False,
        "duckdb_ready": DUCKDB_PATH.exists(),
        "duckdb_unified": DUCKDB_PATH.exists(),
        "surrogate_ready": True,
        "auth_enabled": auth_enabled,
        "rate_limit_per_min": rate_limit,
        "rate_limit_max_clients": max_clients,
        "rate_limiter_scope": "single-process-in-memory-bounded",
    }


@app.get("/api/overview")
def overview() -> Dict[str, Any]:
    """Executive KPIs, 45-model library with 3D MDS coords, ensemble strategies, and epistemic counts."""
    return {
        "kpis": query_overview_kpis(),
        "models": query_models(),
        "ensembles": query_ensembles(),
        "discovery_counts": query_discovery_counts(),
        "total_runtime_sec": query_total_runtime_sec(),
    }


@app.get("/api/spatial")
def spatial_ecosystem() -> Dict[str, Any]:
    """Return pre-computed 3D coordinates for Model Diversity MDS, Feature Copula Network & Archetype Terrain."""
    return query_spatial_ecosystem()


@app.get("/api/research/cube")
def research_olap_cube(
    merchant_category: Optional[str] = Query(default=None, max_length=64),
    auth_method: Optional[str] = Query(default=None, max_length=64),
    active_flags_bucket: Optional[str] = Query(default=None, pattern="^(0|1|2|3\\+)$"),
    is_velocity_zero: Optional[bool] = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
) -> Dict[str, Any]:
    """Dynamic parameterized DuckDB OLAP query over pre-aggregated Parquet risk cubes."""
    return query_olap_cube(
        merchant_category=merchant_category,
        auth_method=auth_method,
        active_flags_bucket=active_flags_bucket,
        is_velocity_zero=is_velocity_zero,
        limit=limit,
    )


@app.get("/api/experiments", response_model=ExperimentsAutopsyResponse)
def experiments_autopsy(
    eval_scope: Optional[Literal["5fold_oof", "fold0_probe", "cross_domain_transfer"]] = Query(default=None),
    decision: Optional[Literal["Adopted", "Rejected", "Failed alternative", "Superseded", "Baseline"]] = Query(default=None),
    track_stage: Optional[str] = Query(default=None, max_length=80),
    search: Optional[str] = Query(default=None, max_length=80),
    limit: int = Query(default=100, ge=1, le=200),
) -> Dict[str, Any]:
    """Query unified DuckDB/Parquet Experiment Autopsy Ledger (Hypothesis -> Delta -> Evidence -> Decision)."""
    return query_experiments_autopsy(
        eval_scope=eval_scope,
        decision=decision,
        track_stage=track_stage,
        search=search,
        limit=limit,
    )


@app.get("/api/experiments/compare", response_model=ExperimentCompareResponse)
def compare_experiments(ids: str = Query(..., min_length=4, max_length=120)) -> Dict[str, Any]:
    """Side-by-side experiment comparison with explicit cross-scope mismatch warnings."""
    id_list = [i.strip() for i in ids.split(",") if i.strip()][:6]
    res = query_experiments_compare(id_list)
    if res["compared_count"] == 0:
        raise HTTPException(status_code=404, detail="No matching experiment IDs found.")
    return res


@app.get("/api/research/robustness-ale", response_model=RobustnessAleResponse)
def research_robustness_and_ale(
    pair_id: Optional[str] = Query(default=None, max_length=40),
    scenario_id: Optional[str] = Query(default=None, max_length=40),
) -> Dict[str, Any]:
    """Query 2D Bivariate ALE interaction surfaces and synthetic distribution-shift stress degradation curves."""
    return query_robustness_and_ale(pair_id=pair_id, scenario_id=scenario_id)


@app.get("/api/eda")
def eda_and_distributions() -> Dict[str, Any]:
    """Tracks 1–4 & 6 queried via DuckDB over unified Parquet track slices."""
    return query_track_group("eda")


@app.get("/api/archetypes")
def archetypes() -> Dict[str, Any]:
    """Track 5: Unsupervised archetypes, HDBSCAN/GMM/IsoForest stats, binned t-SNE grid & 3D centers."""
    tracks = query_track_group("archetypes")
    return {
        "archetypes_table": query_archetypes(),
        "track5_fraud_archetypes": tracks["track5_fraud_archetypes"],
    }


@app.get("/api/forensics-xai")
def forensics_and_xai() -> Dict[str, Any]:
    """Tracks 7, 8, 9, 11 queried via DuckDB over unified Parquet track slices."""
    return query_track_group("forensics_xai")


@app.get("/api/discoveries")
def discoveries(
    track: Optional[str] = Query(default=None, max_length=64),
    status: Optional[str] = Query(default=None, max_length=64),
    epistemic: Optional[str] = Query(default=None, max_length=32),
) -> Dict[str, Any]:
    """Track 10: Query formal discoveries with epistemic status and BH FDR-corrected statistics."""
    return {
        "discoveries": query_discoveries(track_filter=track, status_filter=status, epistemic_filter=epistemic),
        "statistical_tests": query_statistical_tests(),
        "fdr_meta": query_fdr_meta(),
    }


@app.get("/api/discoveries/compare")
def compare_discoveries(ids: str = Query(..., min_length=4, max_length=120)) -> Dict[str, Any]:
    """Side-by-side comparison payload for 2-4 bookmarked discovery IDs (comma-separated)."""
    id_list = [i.strip() for i in ids.split(",") if i.strip()][:6]
    records = [r for did in id_list if (r := query_discovery_by_id(did)) is not None]
    if not records:
        raise HTTPException(status_code=404, detail="No matching discovery IDs found.")
    return {"compared_count": len(records), "discoveries": records}


@app.get("/api/discoveries/{discovery_id}")
def get_discovery_detail(discovery_id: str) -> Dict[str, Any]:
    """Dedicated investigation payload for a single Discovery ID plus related statistical tests."""
    rec = query_discovery_by_id(discovery_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Discovery '{discovery_id}' not found.")
    tests = query_statistical_tests()
    return {"discovery": rec, "all_statistical_tests": tests}


@app.get("/api/export/report")
def export_research_report(
    format: Literal["markdown", "json", "csv"] = Query(default="markdown"),
    ids: Optional[str] = Query(default=None, max_length=160),
) -> Response:
    """Export selected or all NEXUS Discovery investigations as downloadable Markdown, JSON, or CSV."""
    id_list = [i.strip() for i in ids.split(",") if i.strip()] if ids else None
    body, media_type = build_discovery_export(id_list, format)
    ext = "md" if format == "markdown" else format
    return Response(
        content=body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="nexus_discovery_report.{ext}"'},
    )


@app.get("/api/thresholds")
def thresholds() -> Dict[str, Any]:
    """Track 12: Operational precision-recall and dollar-capture curve across alert capacities."""
    return {
        "operating_points": query_operating_points(),
        "summary": query_track12_summary(),
    }


@app.post("/api/simulate-threshold", response_model=ThresholdSimulationResponse)
def simulate_threshold(req: ThresholdSimulationRequest) -> ThresholdSimulationResponse:
    """Interpolate operational outcomes & net dollar savings honoring recovery_rate & manual_review_cost_usd."""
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

    base_prevented = captured_dollars if req.avg_fraud_loss_usd is None else tp * float(req.avg_fraud_loss_usd)
    gross_prevented = base_prevented * float(req.recovery_rate)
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


@app.post("/api/counterfactual", response_model=CounterfactualRecourseResponse)
def counterfactual_recourse(req: CounterfactualRecourseRequest) -> CounterfactualRecourseResponse:
    """Compute minimal policy-constrained counterfactual recourse paths re-scored via SurrogateEngine."""
    engine = get_surrogate_engine()
    return solve_counterfactual_recourse(engine, req, discordance_lookup=lookup_surrogate_discordance)


@app.get("/api/counterfactual/validation", response_model=CounterfactualValidationResponse)
def counterfactual_validation() -> Dict[str, Any]:
    """Return Milestone 2 counterfactual feasibility, stability & surrogate-vs-Slot-1 concordance telemetry."""
    return query_counterfactual_validation()
