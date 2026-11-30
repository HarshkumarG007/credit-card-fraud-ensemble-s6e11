export type V2DataStatus =
  | "REAL"
  | "DERIVED"
  | "SIMULATED"
  | "DEMO"
  | "STALE"
  | "UNAVAILABLE";

export type V2InferenceMode =
  | "ADDITIVE_BINNED_GAM"
  | "SURROGATE_LGBM_GAM"
  | "FULL_ENSEMBLE";

export interface ProvenanceEnvelope {
  data_status: V2DataStatus;
  is_mock: boolean;
  is_stale: boolean;
  stale_reason: string | null;
  dataset_version: string;
  model_version: string;
  artifact_hash: string;
  manifest_version: string;
  source: string;
  sample_count: number | null;
  generated_at: string | null;
  limitations: string[];
}

export interface V2CapabilityStatus {
  mode: string;
  available: boolean;
  data_status: V2DataStatus;
  oof_roc_auc: number | null;
  reason: string;
}

export interface V2ArtifactCheckItem {
  path: string;
  group: string;
  expected_sha256: string | null;
  actual_sha256: string | null;
  bytes: number | null;
  rows: number | null;
  status: "VERIFIED" | "CORRUPTED" | "MISSING" | "UNVERIFIED" | "STALE";
  modified_at: string | null;
  description: string;
}

export interface V2HealthResponse {
  status: string;
  api_version: string;
  dataset_version?: string;
  bundle_version?: string;
  bundle_hash?: string;
  registry_version?: string;
  registry_hash?: string | null;
  gate_version?: string;
  artifact_integrity: "VERIFIED" | "STALE" | "CORRUPTED";
  duckdb_ready?: boolean;
  surrogate_ready: boolean;
  full_ensemble_ready: boolean;
  full_ensemble_status: string;
  uptime_s: number;
  memory_rss_mb: number | null;
  query_cache_entries: number;
  provenance: ProvenanceEnvelope;
}

export interface V2ProvenanceResponse {
  registry_version: string;
  dataset_version: string;
  model_version: string;
  artifact_integrity: "VERIFIED" | "STALE" | "CORRUPTED";
  verified_count: number;
  corrupted_count: number;
  missing_count: number;
  is_stale: boolean;
  stale_reason: string | null;
  capabilities: V2CapabilityStatus[];
  artifacts: V2ArtifactCheckItem[];
  provenance: ProvenanceEnvelope;
}

export interface V2ModelsResponse {
  items: Record<string, unknown>[];
  total: number;
  limit: number;
  offset: number;
  next_offset: number | null;
  ensemble_inference_status: V2CapabilityStatus;
  provenance: ProvenanceEnvelope;
}

export interface V2ModelCard {
  model_id: string;
  display_name: string;
  model_version: string;
  family: string;
  training_methodology: string;
  dataset_version: string;
  metrics_source: string;
  oof_roc_auc: number | null;
  oof_pr_auc: number | null;
  oof_logloss: number | null;
  brier_score: number | null;
  calibration: Record<string, unknown> | null;
  fold_roc_aucs: number[] | null;
  checkpoint_availability: string;
  live_inference_mode: string | null;
  approval_status: string;
  reproducibility_status: string;
  data_status: V2DataStatus;
  limitations: string[];
}

export interface V2ModelCardsResponse {
  cards: V2ModelCard[];
  total_cards: number;
  live_executable_modes: string[];
  historical_only_models: number;
  provenance: ProvenanceEnvelope;
}

export interface V2QualityCheckItem {
  check_id: string;
  scope: string;
  status: "PASS" | "WARN" | "FAIL";
  metric_value: number | string | boolean;
  threshold: string;
  sample_count: number | null;
  detail: string;
  is_live_computation: boolean;
}

export interface V2HistoricalQualityBenchmarks {
  classification?: string;
  is_live_scan?: boolean;
  disclosure?: string;
  measured_at?: string;
  dataset_version?: string;
  datasets?: Record<
    string,
    {
      rows?: number;
      positives?: number;
      fraud_rate?: number;
      sha256?: string;
      exact_24col_duplicates?: number;
      exact_24col_overlap_with_train?: number;
    }
  >;
  exact_schema_24_col_match?: boolean;
  shift_controls?: Array<{
    comparison: string;
    adversarial_auc: number;
    label: string;
    n: number;
  }>;
  leakage_audits?: Array<{
    check: string;
    value: number | string;
    status: string;
    note: string;
    n: number;
  }>;
}

export interface V2DataQualityResponse {
  live_checks: V2QualityCheckItem[];
  historical_benchmarks: V2HistoricalQualityBenchmarks;
  feature_coverage: Record<string, unknown>;
  provenance: ProvenanceEnvelope;
}

export interface V2FeatureQualitySummary {
  feature: string;
  present_count: number;
  missing_count: number;
  missing_rate: number;
  type_mismatch_count: number;
  out_of_range_count: number;
  observed_min: number | null;
  observed_max: number | null;
  expected_min?: number | null;
  expected_max?: number | null;
  psi_vs_reference_bins: number | null;
  drift_status: string;
}

export interface V2DataQualityValidateResponse {
  record_count: number;
  exact_duplicate_rows: number;
  known_features_matched: number;
  unknown_features: string[];
  sample_size_warning: string | null;
  features: V2FeatureQualitySummary[];
  provenance: ProvenanceEnvelope;
}

export interface V2ScoreResponse {
  prediction_id: string;
  mode: string;
  model_version: string;
  fraud_probability: number;
  calibrated: boolean;
  risk_category: "LOW" | "MODERATE" | "HIGH" | "CRITICAL";
  percentile?: number;
  data_status: V2DataStatus;
  explanation_available: boolean;
  contributions?: Array<{ feature: string; bin: string; logit: number }>;
  top_contributors?: Array<{ feature: string; value: string; shap_logit: number }>;
  lgb_surrogate_prob?: number;
  spline_gam_prob?: number;
  base_logit?: number;
  predicted_logit?: number;
  approximation_oof_auc: number;
  slot1_reference_oof_auc: number;
  limitations: string[];
  provenance: ProvenanceEnvelope;
}

export interface V2AuditPredictionRecord {
  prediction_id: string;
  timestamp: string;
  requested_mode: string;
  executed_mode: string | null;
  model_version: string;
  validation_status: string;
  fraud_probability: number | null;
  risk_category: string;
  data_status: V2DataStatus;
  explanation_available: boolean;
  latency_ms: number;
}

export interface V2AuditPredictionsResponse {
  storage_scope: "in_memory_ephemeral_session_only";
  max_entries: number;
  total_recorded_lifetime: number;
  entries: V2AuditPredictionRecord[];
  persistence_warning: string;
  provenance: ProvenanceEnvelope;
}

export interface V2TimedResult<T> {
  data: T;
  latencyMs: number;
  dataStatusHeader: V2DataStatus | null;
  isMockHeader: boolean | null;
}

export type V2ReleaseGateStatus =
  | "PASS"
  | "CONDITIONAL"
  | "FAIL"
  | "UNAVAILABLE"
  | "PENDING_PHASE6";

export interface V2ReleaseGateItem {
  gate_id: string;
  area: string;
  status: V2ReleaseGateStatus;
  summary: string;
  blocking_detail: string;
}

export interface V2VerificationFoldMetric {
  fold: number;
  n_samples: number;
  n_positives: number;
  pos_rate: number;
  pred_mean: number;
  roc_auc: number;
  pr_auc: number;
  logloss: number;
  brier_score: number;
  ece_quantile15: number;
  mce_quantile15: number;
  ece_fixed15: number;
  mce_fixed15: number;
  cal_slope: number;
  cal_intercept: number;
}

export interface V2AuditedModelSummary {
  model_id: string;
  pooled: Record<string, number>;
  uncertainty: {
    hanley_mcneil_auc_se?: number;
    hanley_mcneil_auc_ci95?: number[];
    fold_roc_auc_mean?: number;
    fold_roc_auc_std?: number;
    bootstrap_n?: number;
    bootstrap_seed?: number;
    roc_auc_bootstrap_ci95?: number[];
    roc_auc_bootstrap_se?: number;
    roc_auc_point?: number;
    pr_auc_bootstrap_ci95?: number[];
    pr_auc_bootstrap_se?: number;
    pr_auc_point?: number;
  };
  folds: V2VerificationFoldMetric[];
}

export interface V2VerificationDiscrepancy {
  model_id: string;
  metric: string;
  source_report: string;
  computed: number;
  reported: number | null;
  abs_delta: number;
  status: string;
  note: string;
}

export interface V2ReproducibilitySummary {
  audit_version: string;
  generated_at: string;
  dataset_rows_verified: number;
  dataset_positives_verified: number;
  cv_scheme: string;
  runtime_sec: number;
  total_checks: number;
  exact_match_count: number;
  rounding_delta_count: number;
  discrepancy_count: number;
  surrogate_concordance: Record<string, number>;
  audited_models: V2AuditedModelSummary[];
  discrepancies: V2VerificationDiscrepancy[];
  limitations: string[];
}

export interface V2ServiceBenchmarkMetrics {
  service_id: string;
  uvicorn_app: string;
  workers: number;
  startup_ready_ms: number;
  startup_idle_rss_mb: number;
  cold_first_score_ms: number;
  cold_first_score_rss_mb: number;
  full_ensemble_503_probe_ms: number;
  peak_concurrent_rss_mb: number;
  settled_post_burst_rss_mb: number;
  rss_retention_after_cold_mb: number;
  render_free_ceiling_mb: number;
  headroom_under_512_mb: number;
  free_tier_verdict: string;
  free_tier_note: string;
  warm_sequential_score_latency: {
    count: number;
    min_ms: number;
    p50_ms: number;
    p95_ms: number;
    p99_ms: number;
    max_ms: number;
    mean_ms: number;
  };
  concurrent_burst: {
    concurrency: number;
    total_requests: number;
    duration_sec: number;
    throughput_rps: number;
    status_counts: Record<string, number>;
    unexpected_errors_count: number;
    unexpected_errors_sample: string[];
    all_endpoints_latency: Record<string, number>;
    score_valid_latency: Record<string, number>;
  };
}

export interface V2BenchmarksSummary {
  benchmark_version: string;
  generated_at: string;
  environment: Record<string, string | number>;
  clean_room_api: V2ServiceBenchmarkMetrics;
  workbench_api: V2ServiceBenchmarkMetrics | null;
}

export interface V2ModeAReadiness {
  mode_a_status: string;
  checkpoints_present: boolean;
  checkpoint_files_found: string[];
  silent_fallback_permitted: boolean;
  slot1_kept_models_count: number;
  outer_folds: number;
  fold_estimators_required_for_mode_a: number;
  architecture_requirements: string[];
  blocking_gates: string[];
}

export interface V2VerificationResponse {
  verification_version: string;
  option: string;
  data_status: V2DataStatus;
  artifacts_present: {
    reproducibility_audit: boolean;
    benchmark_phase4: boolean;
  };
  reproducibility: V2ReproducibilitySummary | null;
  benchmarks: V2BenchmarksSummary | null;
  mode_a_readiness: V2ModeAReadiness | null;
  release_gates: V2ReleaseGateItem[];
  provenance: ProvenanceEnvelope;
}

