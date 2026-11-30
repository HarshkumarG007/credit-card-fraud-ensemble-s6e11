"""FastAPI application for NEXUS // Fraud Intelligence Research Command Center (v2.1)."""

from __future__ import annotations

import hmac
import ipaddress
import os
import time
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from backend.db import (
    DUCKDB_PATH,
    build_discovery_export,
    lookup_surrogate_discordance,
    query_archetypes,
    query_codebook_inspector,
    query_counterfactual_validation,
    query_discoveries,
    query_discovery_by_id,
    query_discovery_counts,
    query_ensembles,
    query_experiments_autopsy,
    query_experiments_compare,
    query_family_rescue_matrix,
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
from backend.rate_limit import InMemorySlidingWindowRateLimiter, RedisSlidingWindowRateLimiter
from backend.recourse_solver import solve_counterfactual_recourse
from backend.schemas import (
    BatchSweepItemResult,
    BatchSweepRequest,
    BatchSweepResponse,
    CodebookInspectorResponse,
    CounterfactualRecourseRequest,
    CounterfactualRecourseResponse,
    CounterfactualValidationResponse,
    ExperimentCompareResponse,
    ExperimentsAutopsyResponse,
    FamilyRescueMatrixResponse,
    RobustnessAleResponse,
    ThresholdSimulationRequest,
    ThresholdSimulationResponse,
    TransactionScoreResponse,
    TransactionSimulationInput,
)
from backend.surrogate_scorer import SurrogateEngine, get_surrogate_engine
from backend.telemetry import NexusMetricsRegistry
from backend.v2.router import router as v2_router


_RATE_LIMITER = InMemorySlidingWindowRateLimiter()
_METRICS = NexusMetricsRegistry()
_REDIS_URL_CACHED: str = ""
_REDIS_LIMITER: Optional[RedisSlidingWindowRateLimiter] = None
_RATE_LIMIT_SCOPE: str = "single-process-in-memory-bounded"


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit counters cleanly between isolated tests."""
    global _REDIS_URL_CACHED, _REDIS_LIMITER, _RATE_LIMIT_SCOPE
    _RATE_LIMITER.reset()
    _REDIS_URL_CACHED = ""
    _REDIS_LIMITER = None
    _RATE_LIMIT_SCOPE = "single-process-in-memory-bounded"


def reset_telemetry() -> None:
    """Clear Prometheus counters cleanly between isolated tests."""
    _METRICS.reset()


def rate_limiter_bucket_count() -> int:
    """Return active tracked client IP count inside the in-process rate limiter."""
    return _RATE_LIMITER.bucket_count()


def _check_rate_limit(client_host: str, limit_per_min: int, max_clients: int) -> tuple[bool, str]:
    """Enforce optional Redis shared sliding window when NEXUS_REDIS_URL is configured, or bounded local LRU."""
    global _REDIS_URL_CACHED, _REDIS_LIMITER, _RATE_LIMIT_SCOPE
    redis_url = os.environ.get("NEXUS_REDIS_URL", "").strip()
    if redis_url:
        if redis_url != _REDIS_URL_CACHED or _REDIS_LIMITER is None:
            try:
                _REDIS_LIMITER = RedisSlidingWindowRateLimiter(redis_url)
                _REDIS_URL_CACHED = redis_url
            except ValueError:
                _REDIS_LIMITER = None
                _RATE_LIMIT_SCOPE = "single-process-in-memory-bounded"
        if _REDIS_LIMITER is not None:
            try:
                allowed = _REDIS_LIMITER.allow(client_host, limit_per_min)
                _RATE_LIMIT_SCOPE = "redis-shared"
                return allowed, "redis"
            except Exception:
                fail_closed = os.environ.get("NEXUS_REDIS_FAIL_CLOSED", "0").strip() == "1"
                if fail_closed:
                    _RATE_LIMIT_SCOPE = "redis-fail-closed"
                    return False, "redis-error"
                _RATE_LIMIT_SCOPE = "redis-degraded-memory-fallback"
                return _RATE_LIMITER.allow(client_host, limit_per_min, max_clients=max_clients), "memory-fallback"

    _RATE_LIMIT_SCOPE = "single-process-in-memory-bounded"
    return _RATE_LIMITER.allow(client_host, limit_per_min, max_clients=max_clients), "memory"


def _is_auth_protected_request(request: Request) -> bool:
    """Protect all /api/* routes except /api/health and /api/v2/health when auth is enabled."""
    if request.method == "OPTIONS":
        return False
    path = request.url.path.rstrip("/") or "/"
    return path.startswith("/api/") and path not in {"/api/health", "/api/v2/health"}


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

app.add_middleware(GZipMiddleware, minimum_size=512)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-NEXUS-API-Key"],
    expose_headers=["X-Data-Status"],
)


@app.middleware("http")
async def nexus_security_middleware(request: Request, call_next: Any) -> Response:
    """Enforce bounded/Redis rate limiting, global /api/* auth, Prometheus telemetry, and security headers."""
    t0 = time.perf_counter()
    client_host = _extract_client_ip(request)
    limit_per_min = int(os.environ.get("NEXUS_RATE_LIMIT_PER_MIN", "300"))
    max_clients = int(os.environ.get("NEXUS_RATE_LIMIT_MAX_CLIENTS", "10000"))

    def _route_label(req: Request, fallback: str = "unmatched") -> str:
        route_obj = req.scope.get("route")
        if route_obj is not None and hasattr(route_obj, "path"):
            return str(route_obj.path)
        return fallback

    allowed, limiter_backend = _check_rate_limit(client_host, limit_per_min, max_clients)
    _METRICS.inc_rate_limit(limiter_backend, "allowed" if allowed else "blocked")
    if not allowed:
        _METRICS.observe_http(request.method, _route_label(request, "rate_limited"), 429, time.perf_counter() - t0)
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
            _METRICS.inc_auth_rejection()
            _METRICS.observe_http(request.method, _route_label(request, "auth_rejected"), 401, time.perf_counter() - t0)
            return JSONResponse(
                status_code=401,
                content={"detail": "Valid X-NEXUS-API-Key header required for protected endpoints."},
                headers={
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                },
            )

    response = await call_next(request)
    _METRICS.observe_http(request.method, _route_label(request), response.status_code, time.perf_counter() - t0)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if "x-data-status" not in response.headers:
        if response.status_code == 503:
            response.headers["X-Data-Status"] = "UNAVAILABLE"
        elif request.url.path in {"/api/score", "/api/score/sweep", "/api/counterfactual", "/api/simulate-threshold", "/api/v2/score"} and response.status_code == 200:
            response.headers["X-Data-Status"] = "SIMULATED"
        elif request.url.path.startswith("/api/"):
            response.headers["X-Data-Status"] = "DERIVED"
    if (
        expected_key and request.url.path.startswith("/api/") and request.url.path.rstrip("/") not in {"/api/health", "/api/v2/health"}
    ) or request.url.path.startswith("/api/score") or request.url.path.startswith("/api/counterfactual") or request.url.path.startswith("/api/simulate-threshold") or request.url.path.startswith("/api/v2/score") or request.url.path.startswith("/api/v2/audit"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.include_router(v2_router)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Return service health, unified DuckDB/Parquet readiness, worker telemetry, and rate-limiter scope."""
    auth_enabled = bool(os.environ.get("NEXUS_API_KEY", "").strip())
    rate_limit = int(os.environ.get("NEXUS_RATE_LIMIT_PER_MIN", "300"))
    max_clients = int(os.environ.get("NEXUS_RATE_LIMIT_MAX_CLIENTS", "10000"))
    redis_configured = bool(os.environ.get("NEXUS_REDIS_URL", "").strip())
    scope = (
        _RATE_LIMIT_SCOPE
        if (redis_configured and _RATE_LIMIT_SCOPE != "single-process-in-memory-bounded")
        else ("redis-configured-pending-traffic" if redis_configured else "single-process-in-memory-bounded")
    )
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
        "rate_limiter_scope": scope,
        "redis_configured": redis_configured,
        "prometheus_enabled": True,
        "worker_pid": os.getpid(),
        "batch_sweep_max_items": 100,
    }


@app.get("/api/metrics")
def prometheus_metrics() -> Response:
    """Expose Prometheus 0.0.4 text telemetry (protected when NEXUS_API_KEY is enabled)."""
    body = _METRICS.render_prometheus(
        duckdb_ready=DUCKDB_PATH.exists(),
        active_buckets=_RATE_LIMITER.bucket_count(),
        limiter_scope=_RATE_LIMIT_SCOPE,
    )
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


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


@app.get("/api/research/codebook", response_model=CodebookInspectorResponse)
def research_codebook_inspector(
    feature: Optional[str] = Query(default=None, max_length=64),
) -> Dict[str, Any]:
    """Query Milestone 5 finite synthetic codebook collisions and exact point-mass spike risks."""
    return query_codebook_inspector(feature=feature)


@app.get("/api/research/family-rescue", response_model=FamilyRescueMatrixResponse)
def research_family_rescue_matrix(
    regime: Optional[Literal["top_1_44_pct", "top_1_00_pct"]] = Query(default=None),
) -> Dict[str, Any]:
    """Query Milestone 5 six-family directional FN rescue, FP clearing & solo complementarity cubes."""
    return query_family_rescue_matrix(regime=regime)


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
    _METRICS.inc_surrogate_score("score")
    engine = get_surrogate_engine()
    return engine.score(payload)


@app.post("/api/score/sweep", response_model=BatchSweepResponse)
def score_transaction_sweep(req: BatchSweepRequest) -> BatchSweepResponse:
    """Vectorized batch surrogate sensitivity sweep (up to 100 synthetic scenarios per request)."""
    t0 = time.perf_counter()
    engine = get_surrogate_engine()
    p_blend, p_lgb, p_gam, fold_blends = engine._predict_probs_batch(req.items)
    _METRICS.inc_surrogate_score("sweep", items=len(req.items))

    labels = req.labels or [f"scenario_{i}" for i in range(len(req.items))]
    results: List[BatchSweepItemResult] = []
    for i, (lbl, pb, pl, pg, fb_row) in enumerate(zip(labels, p_blend, p_lgb, p_gam, fold_blends)):
        fb_arr = np.asarray(fb_row, dtype=np.float64)
        results.append(
            BatchSweepItemResult(
                index=i,
                label=str(lbl),
                blended_probability=round(float(pb), 6),
                lgb_surrogate_prob=round(float(pl), 6),
                spline_gam_prob=round(float(pg), 6),
                fold_min_prob=round(float(np.min(fb_arr)), 6),
                fold_max_prob=round(float(np.max(fb_arr)), 6),
                fold_std=round(float(np.std(fb_arr)), 6),
                risk_tier=SurrogateEngine._tier_of(float(pb)),
            )
        )

    probs_f = np.asarray(p_blend, dtype=np.float64)
    return BatchSweepResponse(
        is_surrogate_simulation=True,
        simulation_notice=str(engine.meta["simulation_disclaimer"]),
        total_items=len(results),
        mean_probability=round(float(np.mean(probs_f)), 6),
        min_probability=round(float(np.min(probs_f)), 6),
        max_probability=round(float(np.max(probs_f)), 6),
        above_top_1_pct_count=int(np.sum(probs_f >= 0.37622)),
        above_f1_optimal_count=int(np.sum(probs_f >= 0.26817)),
        above_safe_buffer_count=int(np.sum(probs_f >= 0.1656)),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        results=results,
    )


@app.post("/api/counterfactual", response_model=CounterfactualRecourseResponse)
def counterfactual_recourse(req: CounterfactualRecourseRequest) -> CounterfactualRecourseResponse:
    """Compute minimal policy-constrained counterfactual recourse paths re-scored via SurrogateEngine."""
    _METRICS.inc_surrogate_score("counterfactual")
    engine = get_surrogate_engine()
    return solve_counterfactual_recourse(engine, req, discordance_lookup=lookup_surrogate_discordance)


@app.get("/api/counterfactual/validation", response_model=CounterfactualValidationResponse)
def counterfactual_validation() -> Dict[str, Any]:
    """Return Milestone 2 counterfactual feasibility, stability & surrogate-vs-Slot-1 concordance telemetry."""
    return query_counterfactual_validation()
