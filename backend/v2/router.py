"""
backend/v2/router.py — Unified /api/v2/* Endpoints for Workbench Backend
========================================================================
Provides provenance, SHA-256 verification, model governance, live data quality
validation, surrogate inference with FULL_ENSEMBLE fail-closed refusal, and
bounded 250-entry ephemeral prediction audit logs.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend import db as wb_db
from backend.schemas import TransactionSimulationInput
from backend.surrogate_scorer import SURROGATE_DIR, get_surrogate_engine
from backend.v2.audit import WorkbenchAuditBuffer
from backend.v2.service import (
    build_provenance_envelope,
    capabilities_summary,
    compute_live_quality_checks,
    process_rss_mb,
    validate_workbench_batch,
    verify_runtime_artifacts,
)
from nexus.research.phase4_summary import load_phase4_verification

REGISTRY_DIR = Path(__file__).resolve().parents[2] / "nexus" / "registry"

router = APIRouter(prefix="/api/v2", tags=["NEXUS v2"])
_AUDIT_BUFFER = WorkbenchAuditBuffer(maxlen=250)
_BOOT_TIME = time.monotonic()


def reset_v2_audit() -> None:
    _AUDIT_BUFFER.reset()


class WorkbenchV2ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["SURROGATE_LGBM_GAM", "FULL_ENSEMBLE"] = "SURROGATE_LGBM_GAM"
    transaction: TransactionSimulationInput = Field(default_factory=TransactionSimulationInput)


class WorkbenchV2BatchValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: List[Dict[str, Any]] = Field(min_length=1, max_length=500)

    @field_validator("records")
    @classmethod
    def _validate_records(cls, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for idx, rec in enumerate(rows):
            if not isinstance(rec, dict) or len(rec) > 48:
                raise ValueError(f"Record at index {idx} exceeds key cap or is not an object.")
            for k, v in rec.items():
                if not isinstance(k, str) or len(k) > 64:
                    raise ValueError(f"Invalid key {k!r}")
                if isinstance(v, float) and not math.isfinite(v):
                    raise ValueError(f"Non-finite float at {k!r}")
        return rows


def _risk_category(prob: float) -> str:
    if prob >= 0.37622:
        return "CRITICAL"
    if prob >= 0.26817:
        return "HIGH"
    if prob >= 0.06137:
        return "MODERATE"
    return "LOW"


@router.get("/health")
def v2_health() -> Dict[str, Any]:
    ver = verify_runtime_artifacts()
    duckdb_ready = Path(wb_db.DUCKDB_PATH).is_file()
    surrogate_ready = (SURROGATE_DIR / "surrogate_meta.json").is_file()
    integrity = ver["integrity"]
    env_status = "UNAVAILABLE" if (not duckdb_ready or integrity == "CORRUPTED") else ("STALE" if integrity == "STALE" else "REAL")
    cstats = wb_db.duckdb_cache_stats()
    return {
        "status": "ok" if (duckdb_ready and integrity == "VERIFIED") else "degraded",
        "api_version": "2.2.0",
        "dataset_version": str(ver["registry"].get("dataset_version", "s6e11-v1")),
        "artifact_integrity": integrity,
        "duckdb_ready": duckdb_ready,
        "surrogate_ready": surrogate_ready,
        "full_ensemble_ready": False,
        "full_ensemble_status": "UNAVAILABLE",
        "uptime_s": round(time.monotonic() - _BOOT_TIME, 3),
        "memory_rss_mb": process_rss_mb(),
        "query_cache_entries": cstats["query_cache_entries"],
        "provenance": build_provenance_envelope(
            ver,
            source="/api/v2/health",
            default_status=env_status,
            sample_count=699960,
            limitations=["FULL_ENSEMBLE weights not serialized; live scoring runs SURROGATE_LGBM_GAM only."],
        ),
    }


@router.get("/manifest")
def v2_manifest() -> Dict[str, Any]:
    ver = verify_runtime_artifacts()
    m = ver["manifest"]
    return {
        "manifest_version": str(m.get("manifest_version", "2.2.0")),
        "dataset_version": str(m.get("dataset_version", ver["registry"].get("dataset_version", "s6e11-v1"))),
        "model_version": str(m.get("model_version", "nexus-surrogate-v1.0")),
        "generated_at": m.get("generated_at") or ver["registry"].get("clean_room_bundle_generated_at"),
        "artifact_count": len(ver["checks"]),
        "workbench_artifacts": m.get("workbench_artifacts", []),
        "clean_room_artifacts": m.get("clean_room_artifacts", []),
        "provenance": build_provenance_envelope(
            ver,
            source="artifacts/provenance.json" if m else "nexus/registry/registry.json",
            default_status="REAL" if m else "UNAVAILABLE",
            sample_count=len(ver["checks"]),
            limitations=["Manifest tracks SHA-256 digests of deployed OLAP cubes and surrogate files."],
        ),
    }


@router.get("/provenance")
def v2_provenance(response: Response) -> Dict[str, Any]:
    ver = verify_runtime_artifacts()
    surrogate_ready = (SURROGATE_DIR / "surrogate_meta.json").is_file()
    integrity = ver["integrity"]
    default_status = "UNAVAILABLE" if integrity == "CORRUPTED" else ("STALE" if integrity == "STALE" else "REAL")
    response.headers["X-Data-Status"] = default_status
    return {
        "registry_version": str(ver["registry"].get("registry_version", "2.2.0")),
        "dataset_version": str(ver["registry"].get("dataset_version", "s6e11-v1")),
        "model_version": "nexus-v2.2-workbench",
        "artifact_integrity": integrity,
        "verified_count": ver["verified_count"],
        "corrupted_count": ver["corrupted_count"],
        "missing_count": ver["missing_count"],
        "is_stale": ver["is_stale"],
        "stale_reason": ver["stale_reason"],
        "capabilities": capabilities_summary(surrogate_ready, ver["is_stale"], ver["stale_reason"]),
        "artifacts": ver["checks"],
        "provenance": build_provenance_envelope(
            ver,
            source="artifacts/provenance.json + nexus/registry/registry.json",
            default_status=default_status,
            sample_count=len(ver["checks"]),
            limitations=[
                "Verifies SHA-256 hashes of Parquet cubes, surrogate files, DuckDB database, and clean-room bundle.",
                "FULL_ENSEMBLE weights are absent on disk and marked UNAVAILABLE.",
            ],
        ),
    }


@router.get("/overview")
def v2_overview() -> Dict[str, Any]:
    ver = verify_runtime_artifacts(force_hash=False)
    surrogate_ready = (SURROGATE_DIR / "surrogate_meta.json").is_file()
    kpis = wb_db.query_overview_kpis()
    return {
        "kpis": kpis,
        "discovery_counts": wb_db.query_discovery_counts(),
        "total_runtime_sec": wb_db.query_total_runtime_sec(),
        "available_modes": capabilities_summary(surrogate_ready, ver["is_stale"], ver["stale_reason"]),
        "provenance": build_provenance_envelope(
            ver,
            source="workbench.duckdb#analytical_scalars",
            default_status="DERIVED",
            model_version="s6e11-slot1-v1.0",
            limitations=["Overview KPIs summarize frozen 5-fold OOF research measurements and surrogate concordance."],
        ),
    }


@router.get("/models")
def v2_models(
    family: Optional[str] = Query(default=None, max_length=64),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=10_000),
) -> Dict[str, Any]:
    ver = verify_runtime_artifacts(force_hash=False)
    all_models = wb_db.query_models()
    filtered = (
        [m for m in all_models if family.lower() in str(m.get("family", "")).lower()]
        if family
        else all_models
    )
    total = len(filtered)
    page = filtered[offset : offset + limit]
    next_offset = offset + limit if offset + limit < total else None
    surrogate_ready = (SURROGATE_DIR / "surrogate_meta.json").is_file()
    ens_status = next(c for c in capabilities_summary(surrogate_ready, ver["is_stale"], ver["stale_reason"]) if c["mode"] == "FULL_ENSEMBLE")
    return {
        "items": page,
        "total": total,
        "limit": limit,
        "offset": offset,
        "next_offset": next_offset,
        "ensemble_inference_status": ens_status,
        "provenance": build_provenance_envelope(
            ver,
            source="workbench.duckdb#models_registry",
            default_status="DERIVED",
            sample_count=699960,
            limitations=["45 Level-1 historical OOF models registered; checkpoints unavailable for live inference."],
        ),
    }


@router.get("/governance/model-cards")
def v2_governance_model_cards(
    family: Optional[str] = Query(default=None, max_length=64),
    live_only: bool = Query(default=False),
) -> Dict[str, Any]:
    ver = verify_runtime_artifacts(force_hash=False)
    surrogate_ready = (SURROGATE_DIR / "surrogate_meta.json").is_file()
    cards = []
    for raw in ver["registry"].get("model_cards", []):
        card = dict(raw)
        if card["model_id"] == "SURROGATE_LGBM_GAM":
            card["checkpoint_availability"] = "AVAILABLE_IN_WORKBENCH" if surrogate_ready else "UNAVAILABLE"
            if not surrogate_ready:
                card["data_status"] = "UNAVAILABLE"
        if family and family.lower() not in str(card.get("family", "")).lower():
            continue
        if live_only and not card.get("live_inference_mode"):
            continue
        cards.append(card)

    executable = [
        c["live_inference_mode"]
        for c in cards
        if c.get("live_inference_mode") == "SURROGATE_LGBM_GAM" and surrogate_ready
    ]
    return {
        "cards": cards,
        "total_cards": len(cards),
        "live_executable_modes": executable,
        "historical_only_models": sum(1 for c in cards if c.get("checkpoint_availability") == "UNAVAILABLE"),
        "provenance": build_provenance_envelope(
            ver,
            source="nexus/registry/registry.json#model_cards",
            default_status="REAL",
            limitations=["Explicitly separates live pickle-free surrogate weights from unserialized Level-1 OOF models."],
        ),
    }


@router.get("/governance/data-quality")
def v2_governance_data_quality() -> Dict[str, Any]:
    ver = verify_runtime_artifacts()
    qa = compute_live_quality_checks(ver)
    has_fail = any(c["status"] == "FAIL" for c in qa["live_checks"])
    return {
        **qa,
        "provenance": build_provenance_envelope(
            ver,
            source="live DuckDB + surrogate_oof.npy checks + nexus/registry/registry.json",
            default_status="UNAVAILABLE" if has_fail else "DERIVED",
            limitations=[
                "Live checks execute directly over workbench.duckdb, deployed SHA-256 files, and surrogate_oof.npy.",
                "historical_benchmarks record frozen build-time competition QA audits cleanly marked is_live_scan=false.",
            ],
        ),
    }


@router.post("/data-quality/validate")
def v2_validate_data_quality(req: WorkbenchV2BatchValidateRequest) -> Dict[str, Any]:
    ver = verify_runtime_artifacts(force_hash=False)
    res = validate_workbench_batch(req.records)
    return {
        **res,
        "provenance": build_provenance_envelope(
            ver,
            source="POST /api/v2/data-quality/validate",
            default_status="DERIVED",
            sample_count=res["record_count"],
            limitations=["Input batch evaluated ephemerally in memory; never persisted to disk."],
        ),
    }


@router.post("/score")
def v2_score(req: WorkbenchV2ScoreRequest, response: Response) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ver = verify_runtime_artifacts(force_hash=False)

    if req.mode == "FULL_ENSEMBLE":
        pred_id = _AUDIT_BUFFER.record(
            requested_mode=req.mode,
            executed_mode=None,
            model_version="unavailable",
            validation_status="REJECTED_MODE_UNAVAILABLE",
            fraud_probability=None,
            risk_category="UNAVAILABLE",
            data_status="UNAVAILABLE",
            explanation_available=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_MODE_UNAVAILABLE",
                "message": "FULL_ENSEMBLE checkpoints (.cbm/.ubj/.pt) are not serialized on disk; refusing silent surrogate substitution.",
                "prediction_id": pred_id,
            },
            headers={"X-Data-Status": "UNAVAILABLE"},
        )

    if not (SURROGATE_DIR / "surrogate_meta.json").is_file():
        pred_id = _AUDIT_BUFFER.record(
            requested_mode=req.mode,
            executed_mode=None,
            model_version="unavailable",
            validation_status="REJECTED_ARTIFACTS_MISSING",
            fraud_probability=None,
            risk_category="UNAVAILABLE",
            data_status="UNAVAILABLE",
            explanation_available=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "SURROGATE_UNAVAILABLE",
                "message": "Surrogate runtime bundle (artifacts/surrogate/) is unavailable on disk.",
                "prediction_id": pred_id,
            },
            headers={"X-Data-Status": "UNAVAILABLE"},
        )

    engine = get_surrogate_engine()
    scored = engine.score(req.transaction)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    model_version = "surrogate-v1.0 (0.80 LGBM + 0.20 Spline-GAM)"
    risk_cat = _risk_category(scored.blended_probability)
    pred_id = _AUDIT_BUFFER.record(
        requested_mode=req.mode,
        executed_mode="SURROGATE_LGBM_GAM",
        model_version=model_version,
        validation_status="VALID",
        fraud_probability=scored.blended_probability,
        risk_category=risk_cat,
        data_status="SIMULATED",
        explanation_available=True,
        latency_ms=latency_ms,
    )
    response.headers["X-Data-Status"] = "SIMULATED"
    lims = [
        "Input is caller-supplied hypothetical scenario, never verified banking feed data.",
        f"Surrogate approximates Slot 1 (OOF AUC {scored.surrogate_oof_auc:.6f} vs Slot 1 {scored.slot1_benchmark_oof_auc:.6f}, Spearman rho=0.982247, MAE=0.002988).",
    ]
    return {
        "prediction_id": pred_id,
        "mode": "SURROGATE_LGBM_GAM",
        "model_version": model_version,
        "fraud_probability": round(scored.blended_probability, 6),
        "calibrated": True,
        "risk_category": risk_cat,
        "data_status": "SIMULATED",
        "explanation_available": True,
        "lgb_surrogate_prob": round(scored.lgb_surrogate_prob, 6),
        "spline_gam_prob": round(scored.spline_gam_prob, 6),
        "base_logit": scored.base_logit,
        "predicted_logit": scored.predicted_logit,
        "top_contributors": [c.model_dump() for c in scored.top_contributors],
        "approximation_oof_auc": scored.surrogate_oof_auc,
        "slot1_reference_oof_auc": scored.slot1_benchmark_oof_auc,
        "limitations": lims,
        "provenance": build_provenance_envelope(
            ver,
            source="artifacts/surrogate (5-fold LightGBM + B-Spline GAM + TreeSHAP)",
            default_status="SIMULATED",
            model_version=model_version,
            sample_count=1,
            limitations=lims,
        ),
    }


@router.get("/audit/predictions")
def v2_audit_predictions(
    limit: int = Query(default=50, ge=1, le=250),
    offset: int = Query(default=0, ge=0, le=250),
) -> Dict[str, Any]:
    ver = verify_runtime_artifacts(force_hash=False)
    total, entries = _AUDIT_BUFFER.snapshot(limit=limit, offset=offset)
    return {
        "storage_scope": "in_memory_ephemeral_session_only",
        "max_entries": 250,
        "total_recorded_lifetime": total,
        "entries": [e.model_dump() for e in entries],
        "persistence_warning": (
            "Ephemeral session ring buffer holds at most 250 predictions in process memory and clears automatically "
            "on restart; zero raw financial inputs or caller identifiers are persisted."
        ),
        "provenance": build_provenance_envelope(
            ver,
            source="in-memory ephemeral session ring buffer",
            default_status="DERIVED",
            sample_count=len(entries),
            limitations=["Ephemeral in-memory buffer clears across restarts/workers."],
        ),
    }


@router.get("/governance/verification")
def v2_governance_verification(response: Response) -> Dict[str, Any]:
    ver = verify_runtime_artifacts(force_hash=False)
    summary = load_phase4_verification(REGISTRY_DIR)
    response.headers["X-Data-Status"] = str(summary["data_status"])
    repro = summary.get("reproducibility")
    sample_count = int(repro["dataset_rows_verified"]) if isinstance(repro, dict) else None
    return {
        **summary,
        "provenance": build_provenance_envelope(
            ver,
            source="nexus/registry/reproducibility_audit.json + benchmark_phase4.json",
            default_status=summary["data_status"],
            model_version="workbench-v2.2",
            sample_count=sample_count,
            limitations=[
                "Phase 4B independently re-audits OOF predictions under Option A1 without checkpoint retraining.",
                "FULL_ENSEMBLE stays DISABLED_OPTION_A1 until serialized fold estimators pass parity checks.",
            ],
        ),
    }
