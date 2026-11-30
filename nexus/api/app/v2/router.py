"""
nexus/api/app/v2/router.py — Unified Provenance-First /api/v2/* Endpoints
============================================================================
Implements Phase 2B–2D endpoints:
  - GET  /api/v2/health
  - GET  /api/v2/manifest
  - GET  /api/v2/provenance
  - GET  /api/v2/overview
  - GET  /api/v2/models
  - GET  /api/v2/governance/model-cards
  - GET  /api/v2/governance/data-quality
  - POST /api/v2/data-quality/validate
  - POST /api/v2/score
  - GET  /api/v2/audit/predictions
"""
from __future__ import annotations

import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from ....research.phase4_summary import load_phase4_verification
from ..routers.actions import StrictJsonDep, compute_binned_gam_score
from ..routers.research import BundleDep, build_overview_payload
from .audit import PredictionAuditBuffer
from .provenance import RegistryContext, process_rss_mb
from .quality import compute_live_quality_checks, validate_batch_records
from .schemas import (
    V2AuditPredictionsResponse,
    V2DataQualityResponse,
    V2DataQualityValidateRequest,
    V2DataQualityValidateResponse,
    V2HealthResponse,
    V2ManifestResponse,
    V2ModelCard,
    V2ModelCardsResponse,
    V2ModelsResponse,
    V2OverviewResponse,
    V2ProvenanceResponse,
    V2ScoreRequest,
    V2ScoreResponse,
    V2VerificationResponse,
)

router = APIRouter(tags=["NEXUS v2"])


def require_registry(request: Request) -> RegistryContext:
    ctx = getattr(request.app.state, "registry_ctx", None)
    if ctx is None:
        raise HTTPException(
            status_code=503,
            detail={"code": "REGISTRY_UNAVAILABLE", "message": "Governance registry context is not initialized."},
        )
    return ctx


def require_audit(request: Request) -> PredictionAuditBuffer:
    buf = getattr(request.app.state, "audit_buffer", None)
    if buf is None:
        raise HTTPException(
            status_code=503,
            detail={"code": "AUDIT_UNAVAILABLE", "message": "Prediction audit buffer is not initialized."},
        )
    return buf


RegistryDep = Annotated[RegistryContext, Depends(require_registry)]
AuditDep = Annotated[PredictionAuditBuffer, Depends(require_audit)]


def _risk_category(prob: float) -> str:
    if prob >= 0.37622:
        return "CRITICAL"
    if prob >= 0.26817:
        return "HIGH"
    if prob >= 0.06137:
        return "MODERATE"
    return "LOW"


@router.get("/health", response_model=V2HealthResponse)
def v2_health(store: BundleDep, reg: RegistryDep) -> V2HealthResponse:
    verification = reg.verify_bundle_artifacts(store)
    integrity = verification["integrity"]
    env_status = "UNAVAILABLE" if integrity == "CORRUPTED" else ("STALE" if integrity == "STALE" else "REAL")
    return V2HealthResponse(
        status="ok" if integrity == "VERIFIED" else "degraded",
        api_version="2.2.0",
        bundle_version=store.bundle_version,
        bundle_hash=store.manifest_hash,
        registry_version=str(reg.registry.get("registry_version", "unloaded")),
        registry_hash=reg.registry_hash,
        gate_version=store.gate_version,
        artifact_integrity=integrity,
        surrogate_ready=True,
        full_ensemble_ready=False,
        full_ensemble_status="UNAVAILABLE",
        uptime_s=round(time.monotonic() - store.loaded_at, 3),
        memory_rss_mb=process_rss_mb(),
        query_cache_entries=store.query_cache_size,
        provenance=reg.build_envelope(
            store,
            source="/api/v2/health",
            default_status=env_status,  # type: ignore[arg-type]
            limitations=[
                "Clean-room service executes ADDITIVE_BINNED_GAM simulation only; FULL_ENSEMBLE checkpoints unavailable."
            ],
        ),
    )


@router.get("/manifest", response_model=V2ManifestResponse)
def v2_manifest(store: BundleDep, reg: RegistryDep) -> V2ManifestResponse:
    gate = store.manifest.get("gate", {})
    return V2ManifestResponse(
        manifest_version=str(reg.registry.get("registry_version", "2.2.0")),
        bundle_version=store.bundle_version,
        dataset_version=str(reg.registry.get("dataset_version", "s6e11-v1")),
        is_mock=store.is_mock,
        generated_at=str(store.manifest.get("generated_at", "")),
        git_commit=str(store.manifest.get("git_commit", "")),
        gate_passed=bool(gate.get("passed", False)),
        gate_version=store.gate_version,
        gate_checks=list(gate.get("checks", [])),
        input_hashes={str(k): str(v) for k, v in store.manifest.get("input_hashes", {}).items()},
        tables=list(store.manifest.get("tables", [])),
        registry_artifacts_count=len(reg.registry.get("clean_room_artifacts", [])),
        provenance=reg.build_envelope(
            store,
            source=f"{store.bundle_dir.name}/manifest.json",
            default_status="REAL",
            limitations=["SHA-256 digests cover the clean-room aggregate artifact bundle cleanly."],
        ),
    )


@router.get("/provenance", response_model=V2ProvenanceResponse)
def v2_provenance(store: BundleDep, reg: RegistryDep) -> V2ProvenanceResponse:
    verification = reg.verify_bundle_artifacts(store)
    integrity = verification["integrity"]
    default_status = "UNAVAILABLE" if integrity == "CORRUPTED" else ("STALE" if integrity == "STALE" else "REAL")
    return V2ProvenanceResponse(
        registry_version=str(reg.registry.get("registry_version", "2.2.0")),
        dataset_version=str(reg.registry.get("dataset_version", "s6e11-v1")),
        model_version="nexus-cleanroom-v2.2",
        artifact_integrity=integrity,
        verified_count=verification["verified_count"],
        corrupted_count=verification["corrupted_count"],
        missing_count=verification["missing_count"],
        is_stale=verification["is_stale"],
        stale_reason=verification["stale_reason"],
        capabilities=reg.capabilities(store),
        artifacts=verification["checks"],
        provenance=reg.build_envelope(
            store,
            source="nexus/registry/registry.json + manifest.json",
            default_status=default_status,  # type: ignore[arg-type]
            limitations=[
                "Verifies SHA-256 checksums of deployed clean-room bundle & governance files against manifest records.",
                "FULL_ENSEMBLE weights are absent on disk and marked UNAVAILABLE.",
            ],
        ),
    )


@router.get("/overview", response_model=V2OverviewResponse)
def v2_overview(store: BundleDep, reg: RegistryDep) -> V2OverviewResponse:
    base = build_overview_payload(store)
    return V2OverviewResponse(
        dataset=base["dataset"],
        headline=base["headline"],
        progression=base["progression"],
        discovery_counts=base["discovery_counts"],
        available_modes=reg.capabilities(store),
        provenance=reg.build_envelope(
            store,
            source="uncertainty_tbl + ensemble.json + discoveries_index_tbl",
            default_status="DERIVED",
            model_version="s6e11-slot1-v1.0",
            limitations=["Headline OOF metrics reflect verified historical 5-fold OOF arrays, not live streaming feeds."],
        ),
    )


@router.get("/models", response_model=V2ModelsResponse)
def v2_models(
    store: BundleDep,
    reg: RegistryDep,
    family: str | None = Query(default=None, max_length=64),
    view: str | None = Query(default=None, max_length=32),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=10_000),
) -> V2ModelsResponse:
    clauses: list[str] = []
    params: list[Any] = []
    if family:
        clauses.append("LOWER(family) = LOWER(?)")
        params.append(family)
    if view:
        clauses.append("LOWER(view) = LOWER(?)")
        params.append(view)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    total = int(store.query_dicts(f"SELECT COUNT(*)::INT AS cnt FROM models_tbl {where_sql}", params)[0]["cnt"])
    items = store.query_dicts(
        f"SELECT model_id, name, family, view, oof_auc, n FROM models_tbl {where_sql} ORDER BY oof_auc DESC LIMIT ? OFFSET ?",
        [*params, limit, offset],
    )
    next_offset = offset + limit if offset + limit < total else None
    ens_status = next(c for c in reg.capabilities(store) if c.mode == "FULL_ENSEMBLE")
    return V2ModelsResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        next_offset=next_offset,
        ensemble_inference_status=ens_status,
        provenance=reg.build_envelope(
            store,
            source="models_tbl",
            default_status="DERIVED",
            limitations=[
                "Registry lists the 45 Level-1 historical OOF models; live checkpoints are not serialized in runtime bundle."
            ],
        ),
    )


@router.get("/governance/model-cards", response_model=V2ModelCardsResponse)
def v2_governance_model_cards(
    store: BundleDep,
    reg: RegistryDep,
    family: str | None = Query(default=None, max_length=64),
    live_only: bool = Query(default=False),
) -> V2ModelCardsResponse:
    raw_cards = list(reg.registry.get("model_cards", []))
    cards: list[V2ModelCard] = []
    for item in raw_cards:
        if family and family.lower() not in str(item.get("family", "")).lower():
            continue
        if live_only and not item.get("live_inference_mode"):
            continue
        card_payload = dict(item)
        if store.is_mock:
            card_payload["data_status"] = "DEMO"
        cards.append(V2ModelCard(**card_payload))

    executable = [
        c.live_inference_mode
        for c in cards
        if c.live_inference_mode and c.checkpoint_availability == "AVAILABLE_IN_CLEAN_ROOM_BUNDLE"
    ]
    historical_only = sum(1 for c in cards if c.checkpoint_availability == "UNAVAILABLE")
    return V2ModelCardsResponse(
        cards=cards,
        total_cards=len(cards),
        live_executable_modes=executable,
        historical_only_models=historical_only,
        provenance=reg.build_envelope(
            store,
            source="nexus/registry/registry.json#model_cards",
            default_status="REAL",
            limitations=[
                "Distinguishes HISTORICAL_OOF_VERIFIED_CHECKPOINT_UNAVAILABLE models from self-contained executable surrogate tables.",
            ],
        ),
    )


@router.get("/governance/data-quality", response_model=V2DataQualityResponse)
def v2_governance_data_quality(store: BundleDep, reg: RegistryDep) -> V2DataQualityResponse:
    live_checks, feature_coverage = compute_live_quality_checks(store, reg)
    historical = dict(reg.registry.get("historical_data_quality", {}))
    has_fail = any(c.status == "FAIL" for c in live_checks)
    default_status = "UNAVAILABLE" if has_fail else "DERIVED"
    return V2DataQualityResponse(
        live_checks=live_checks,
        historical_benchmarks=historical,
        feature_coverage=feature_coverage,
        provenance=reg.build_envelope(
            store,
            source="live DuckDB validation + nexus/registry/registry.json#historical_data_quality",
            default_status=default_status,  # type: ignore[arg-type]
            limitations=[
                "Live checks inspect loaded bundle tables & SHA-256 signatures; historical_benchmarks carry frozen build-time competition metrics cleanly flagged is_live_scan=false."
            ],
        ),
    )


@router.post("/data-quality/validate", response_model=V2DataQualityValidateResponse, dependencies=[StrictJsonDep])
def v2_validate_data_quality(
    req: V2DataQualityValidateRequest,
    store: BundleDep,
    reg: RegistryDep,
) -> V2DataQualityValidateResponse:
    res = validate_batch_records(req.records, store)
    return V2DataQualityValidateResponse(
        record_count=res["record_count"],
        exact_duplicate_rows=res["exact_duplicate_rows"],
        known_features_matched=res["known_features_matched"],
        unknown_features=res["unknown_features"],
        sample_size_warning=res["sample_size_warning"],
        features=res["features"],
        provenance=reg.build_envelope(
            store,
            source="POST /api/v2/data-quality/validate (computed live over request records vs simulator_tbl)",
            default_status="DERIVED",
            sample_count=res["record_count"],
            limitations=[
                "PSI is computed live over caller-supplied batch values against aggregate 10-bin simulator reference densities.",
                "Input payloads are processed ephemerally in memory and never persisted.",
            ],
        ),
    )


@router.post("/score", response_model=V2ScoreResponse, dependencies=[StrictJsonDep])
def v2_score(
    req: V2ScoreRequest,
    store: BundleDep,
    reg: RegistryDep,
    audit: AuditDep,
) -> V2ScoreResponse:
    t0 = time.perf_counter()
    if req.mode != "ADDITIVE_BINNED_GAM":
        latency_ms = (time.perf_counter() - t0) * 1000.0
        reason = (
            "FULL_ENSEMBLE checkpoints (.cbm/.ubj/.pt) do not exist in runtime artifacts; refusing silent surrogate fallback."
            if req.mode == "FULL_ENSEMBLE"
            else "SURROGATE_LGBM_GAM LightGBM weights require the workbench surrogate runtime and are unavailable in clean-room nexus/api."
        )
        pred_id = audit.record(
            requested_mode=req.mode,
            executed_mode=None,
            model_version="unavailable",
            validation_status="REJECTED_MODE_UNAVAILABLE",
            fraud_probability=None,
            risk_category="UNAVAILABLE",
            data_status="UNAVAILABLE",
            explanation_available=False,
            latency_ms=latency_ms,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_MODE_UNAVAILABLE",
                "message": reason,
                "detail": f"prediction_id={pred_id}",
            },
        )

    try:
        score, percentile, surr_auc, contributions = compute_binned_gam_score(req.features, store)
    except HTTPException as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        audit.record(
            requested_mode=req.mode,
            executed_mode=None,
            model_version="nexus-cleanroom-gam-v1.0",
            validation_status=f"REJECTED_{exc.status_code}",
            fraud_probability=None,
            risk_category="UNAVAILABLE",
            data_status="UNAVAILABLE",
            explanation_available=False,
            latency_ms=latency_ms,
        )
        raise
    latency_ms = (time.perf_counter() - t0) * 1000.0
    is_stale, _ = reg.evaluate_staleness(store)
    status = "DEMO" if store.is_mock else ("STALE" if is_stale else "SIMULATED")
    risk_cat = _risk_category(score)
    model_ver = "nexus-cleanroom-gam-v1.0"
    pred_id = audit.record(
        requested_mode=req.mode,
        executed_mode="ADDITIVE_BINNED_GAM",
        model_version=model_ver,
        validation_status="VALID",
        fraud_probability=score,
        risk_category=risk_cat,
        data_status=status,  # type: ignore[arg-type]
        explanation_available=True,
        latency_ms=latency_ms,
    )
    unc_top = store.query_dicts("SELECT MAX(oof_auc) AS slot1_auc FROM uncertainty_tbl")[0]
    slot1_ref = float(unc_top["slot1_auc"] or 0.949421)
    lims = [
        "Input is caller-supplied hypothetical scenario, never verified banking feed data.",
        f"Uses aggregate 10-bin additive log-odds table (OOF AUC {surr_auc:.6f}), distinct from Slot 1 ({slot1_ref:.6f}).",
    ]
    return V2ScoreResponse(
        prediction_id=pred_id,
        mode=req.mode,
        model_version=model_ver,
        fraud_probability=score,
        calibrated=True,
        risk_category=risk_cat,  # type: ignore[arg-type]
        percentile=percentile,
        data_status=status,  # type: ignore[arg-type]
        explanation_available=True,
        contributions=contributions,
        approximation_oof_auc=surr_auc,
        slot1_reference_oof_auc=slot1_ref,
        limitations=lims,
        provenance=reg.build_envelope(
            store,
            source="simulator_tbl (ADDITIVE_BINNED_GAM)",
            default_status="SIMULATED",
            model_version=model_ver,
            sample_count=1,
            limitations=lims,
        ),
    )


@router.get("/audit/predictions", response_model=V2AuditPredictionsResponse)
def v2_audit_predictions(
    store: BundleDep,
    reg: RegistryDep,
    audit: AuditDep,
    limit: int = Query(default=50, ge=1, le=250),
    offset: int = Query(default=0, ge=0, le=250),
) -> V2AuditPredictionsResponse:
    total, entries = audit.snapshot(limit=limit, offset=offset)
    return V2AuditPredictionsResponse(
        storage_scope="in_memory_ephemeral_session_only",
        max_entries=250,
        total_recorded_lifetime=total,
        entries=entries,
        persistence_warning=(
            "Ephemeral session ring buffer holds at most 250 predictions in process memory and clears automatically "
            "on restart; zero raw financial inputs or caller identifiers are persisted."
        ),
        provenance=reg.build_envelope(
            store,
            source="in-memory ephemeral audit ring buffer",
            default_status="DERIVED",
            model_version="nexus-cleanroom-v2.2",
            sample_count=len(entries),
            limitations=["Ephemeral in-memory buffer clears across restarts/workers."],
        ),
    )


@router.get("/governance/verification", response_model=V2VerificationResponse)
def v2_governance_verification(store: BundleDep, reg: RegistryDep, response: Response) -> V2VerificationResponse:
    summary = load_phase4_verification(reg.registry_dir)
    if store.is_mock:
        summary["data_status"] = "DEMO"
    response.headers["X-Data-Status"] = str(summary["data_status"])
    repro = summary.get("reproducibility")
    sample_count = int(repro["dataset_rows_verified"]) if isinstance(repro, dict) else None
    return V2VerificationResponse(
        **summary,
        provenance=reg.build_envelope(
            store,
            source="nexus/registry/reproducibility_audit.json + benchmark_phase4.json",
            default_status=summary["data_status"],  # type: ignore[arg-type]
            sample_count=sample_count,
            limitations=[
                "Phase 4B independently re-audits OOF predictions under Option A1 without checkpoint retraining.",
                "FULL_ENSEMBLE stays DISABLED_OPTION_A1 until serialized fold estimators pass parity checks.",
            ],
        ),
    )
