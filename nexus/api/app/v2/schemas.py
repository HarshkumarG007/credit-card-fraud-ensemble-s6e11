"""
nexus/api/app/v2/schemas.py — Strict Pydantic v2 Schemas for /api/v2/*
=========================================================================
Defines canonical provenance envelopes, artifact verification metadata,
model governance cards, live data quality validation, v2 scoring modes,
and ephemeral prediction audit trails with extra="forbid".
"""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, field_validator

from ..schemas import SimulationContribution, StrictFiniteFloat, StrictModel

DataStatusLiteral = Literal["REAL", "DERIVED", "SIMULATED", "DEMO", "STALE", "UNAVAILABLE"]
InferenceModeLiteral = Literal["ADDITIVE_BINNED_GAM", "SURROGATE_LGBM_GAM", "FULL_ENSEMBLE"]


class ProvenanceEnvelope(StrictModel):
    data_status: DataStatusLiteral
    is_mock: bool
    is_stale: bool = False
    stale_reason: str | None = None
    dataset_version: str
    model_version: str
    artifact_hash: str
    manifest_version: str
    source: str
    sample_count: int | None = None
    generated_at: str | None = None
    limitations: list[str] = Field(default_factory=list)


class V2ArtifactCheckItem(StrictModel):
    path: str
    group: str
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    bytes: int | None = None
    rows: int | None = None
    status: Literal["VERIFIED", "CORRUPTED", "MISSING", "UNVERIFIED", "STALE"]
    modified_at: str | None = None
    description: str = ""


class V2CapabilityStatus(StrictModel):
    mode: str
    available: bool
    data_status: DataStatusLiteral
    oof_roc_auc: float | None = None
    reason: str


class V2HealthResponse(StrictModel):
    status: Literal["ok", "degraded"]
    api_version: str = "2.2.0"
    bundle_version: str
    bundle_hash: str
    registry_version: str
    registry_hash: str | None = None
    gate_version: str
    artifact_integrity: Literal["VERIFIED", "STALE", "CORRUPTED"]
    surrogate_ready: bool
    full_ensemble_ready: bool
    full_ensemble_status: str
    uptime_s: float
    memory_rss_mb: float | None = None
    query_cache_entries: int
    provenance: ProvenanceEnvelope


class V2ManifestResponse(StrictModel):
    manifest_version: str
    bundle_version: str
    dataset_version: str
    is_mock: bool
    generated_at: str
    git_commit: str
    gate_passed: bool
    gate_version: str
    gate_checks: list[str]
    input_hashes: dict[str, str]
    tables: list[dict[str, Any]]
    registry_artifacts_count: int
    provenance: ProvenanceEnvelope


class V2ProvenanceResponse(StrictModel):
    registry_version: str
    dataset_version: str
    model_version: str
    artifact_integrity: Literal["VERIFIED", "STALE", "CORRUPTED"]
    verified_count: int
    corrupted_count: int
    missing_count: int
    is_stale: bool
    stale_reason: str | None = None
    capabilities: list[V2CapabilityStatus]
    artifacts: list[V2ArtifactCheckItem]
    provenance: ProvenanceEnvelope


class V2OverviewResponse(StrictModel):
    dataset: dict[str, Any]
    headline: dict[str, Any]
    progression: list[dict[str, Any]]
    discovery_counts: dict[str, int]
    available_modes: list[V2CapabilityStatus]
    provenance: ProvenanceEnvelope


class V2ModelsResponse(StrictModel):
    items: list[dict[str, Any]]
    total: int
    limit: int
    offset: int
    next_offset: int | None = None
    ensemble_inference_status: V2CapabilityStatus
    provenance: ProvenanceEnvelope


class V2ModelCard(StrictModel):
    model_id: str
    display_name: str
    model_version: str
    family: str
    training_methodology: str
    dataset_version: str
    metrics_source: str
    oof_roc_auc: float | None = None
    oof_pr_auc: float | None = None
    oof_logloss: float | None = None
    brier_score: float | None = None
    calibration: dict[str, Any] | None = None
    fold_roc_aucs: list[float] | None = None
    checkpoint_availability: str
    live_inference_mode: str | None = None
    approval_status: str
    reproducibility_status: str
    data_status: DataStatusLiteral
    limitations: list[str]


class V2ModelCardsResponse(StrictModel):
    cards: list[V2ModelCard]
    total_cards: int
    live_executable_modes: list[str]
    historical_only_models: int
    provenance: ProvenanceEnvelope


class V2QualityCheckItem(StrictModel):
    check_id: str
    scope: str
    status: Literal["PASS", "WARN", "FAIL"]
    metric_value: float | int | bool | str
    threshold: str
    sample_count: int | None = None
    detail: str
    is_live_computation: bool


class V2DataQualityResponse(StrictModel):
    live_checks: list[V2QualityCheckItem]
    historical_benchmarks: dict[str, Any]
    feature_coverage: dict[str, Any]
    provenance: ProvenanceEnvelope


class V2DataQualityValidateRequest(StrictModel):
    records: list[dict[str, Any]] = Field(min_length=1, max_length=500)

    @field_validator("records")
    @classmethod
    def _validate_records(cls, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for idx, rec in enumerate(rows):
            if not isinstance(rec, dict) or len(rec) > 48:
                raise ValueError(f"Record at index {idx} must be a compact object (<= 48 keys).")
            for k, v in rec.items():
                if not isinstance(k, str) or len(k) > 64:
                    raise ValueError(f"Invalid key at record {idx}: {k!r}")
                if isinstance(v, float) and not math.isfinite(v):
                    raise ValueError(f"Non-finite float for key {k!r} at record {idx}.")
        return rows


class V2FeatureQualitySummary(StrictModel):
    feature: str
    present_count: int
    missing_count: int
    missing_rate: float
    type_mismatch_count: int
    out_of_range_count: int
    observed_min: float | None = None
    observed_max: float | None = None
    expected_min: float | None = None
    expected_max: float | None = None
    psi_vs_reference_bins: float | None = None
    drift_status: str


class V2DataQualityValidateResponse(StrictModel):
    record_count: int
    exact_duplicate_rows: int
    known_features_matched: int
    unknown_features: list[str]
    sample_size_warning: str | None = None
    features: list[V2FeatureQualitySummary]
    provenance: ProvenanceEnvelope


class V2ScoreRequest(StrictModel):
    mode: InferenceModeLiteral = "ADDITIVE_BINNED_GAM"
    features: dict[str, StrictFiniteFloat] = Field(min_length=1, max_length=24)

    @field_validator("features")
    @classmethod
    def _validate_features(cls, value: dict[str, float]) -> dict[str, float]:
        for k, v in value.items():
            if not k or len(k) > 64 or not math.isfinite(float(v)):
                raise ValueError(f"Invalid finite feature entry {k!r}.")
        return value


class V2ScoreResponse(StrictModel):
    prediction_id: str
    mode: InferenceModeLiteral
    model_version: str
    fraud_probability: float = Field(ge=0.0, le=1.0)
    calibrated: bool
    risk_category: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
    percentile: float = Field(ge=0.0, le=100.0)
    data_status: DataStatusLiteral
    explanation_available: bool
    contributions: list[SimulationContribution]
    approximation_oof_auc: float
    slot1_reference_oof_auc: float
    limitations: list[str]
    provenance: ProvenanceEnvelope


class V2AuditPredictionRecord(StrictModel):
    prediction_id: str
    timestamp: str
    requested_mode: str
    executed_mode: str | None = None
    model_version: str
    validation_status: str
    fraud_probability: float | None = None
    risk_category: str
    data_status: DataStatusLiteral
    explanation_available: bool
    latency_ms: float


class V2AuditPredictionsResponse(StrictModel):
    storage_scope: Literal["in_memory_ephemeral_session_only"] = "in_memory_ephemeral_session_only"
    max_entries: int = 250
    total_recorded_lifetime: int
    entries: list[V2AuditPredictionRecord]
    persistence_warning: str
    provenance: ProvenanceEnvelope


class V2VerificationArtifactsPresent(StrictModel):
    reproducibility_audit: bool
    benchmark_phase4: bool


class V2ReleaseGateItem(StrictModel):
    gate_id: str
    area: str
    status: Literal["PASS", "CONDITIONAL", "FAIL", "UNAVAILABLE", "PENDING_PHASE6"]
    summary: str
    blocking_detail: str = ""


class V2ReproducibilitySummary(StrictModel):
    audit_version: str
    generated_at: str
    dataset_rows_verified: int
    dataset_positives_verified: int
    cv_scheme: str
    runtime_sec: float
    total_checks: int
    exact_match_count: int
    rounding_delta_count: int
    discrepancy_count: int
    surrogate_concordance: dict[str, float]
    audited_models: list[dict[str, Any]]
    discrepancies: list[dict[str, Any]]
    limitations: list[str] = Field(default_factory=list)


class V2BenchmarksSummary(StrictModel):
    benchmark_version: str
    generated_at: str
    environment: dict[str, Any]
    clean_room_api: dict[str, Any]
    workbench_api: dict[str, Any] | None = None


class V2ModeAReadiness(StrictModel):
    mode_a_status: str
    checkpoints_present: bool
    checkpoint_files_found: list[str]
    silent_fallback_permitted: bool
    slot1_kept_models_count: int
    outer_folds: int
    fold_estimators_required_for_mode_a: int
    architecture_requirements: list[str] = Field(default_factory=list)
    blocking_gates: list[str] = Field(default_factory=list)


class V2VerificationResponse(StrictModel):
    verification_version: str = "4.0"
    option: str = "A1_NO_RETRAINING"
    data_status: DataStatusLiteral
    artifacts_present: V2VerificationArtifactsPresent
    reproducibility: V2ReproducibilitySummary | None = None
    benchmarks: V2BenchmarksSummary | None = None
    mode_a_readiness: V2ModeAReadiness | None = None
    release_gates: list[V2ReleaseGateItem]
    provenance: ProvenanceEnvelope
