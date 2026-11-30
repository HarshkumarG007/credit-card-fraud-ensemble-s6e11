export type NexusEnvironment =
  | "entry"
  | "command"
  | "discoveries"
  | "autopsy"
  | "dataset"
  | "archetypes"
  | "ensemble"
  | "sandbox"
  | "trust";

export type ThemeMode = "dark" | "light";
export type MotionMode = "full" | "reduced" | "safe-2d";
export type EpistemicStatus = "Validated" | "Exploratory" | "Rejected" | "Inconclusive";

export interface HealthResponse {
  status: string;
  version?: string;
  platform?: string;
  privacy_mode: string;
  raw_data_exposed: boolean;
  duckdb_ready?: boolean;
  duckdb_unified?: boolean;
  surrogate_ready: boolean;
  rate_limiter_scope?: string;
  prometheus_enabled?: boolean;
  worker_pid?: number;
}

export interface ThresholdSummaryPoint {
  threshold: number;
  alert_count: number;
  alert_rate_pct: number;
  precision: number;
  recall: number;
  f1: number;
  lift_vs_prior: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface OverviewModelKPI {
  model: string;
  n_samples: number;
  n_positives: number;
  base_rate: number;
  roc_auc: number;
  pr_auc: number;
  pr_auc_lift_vs_random: number;
  brier_score: number;
  logloss: number;
  pred_mean: number;
  thresholds: Record<string, ThresholdSummaryPoint>;
}

export interface ModelRegistryEntry {
  model: string;
  family: string;
  oof_auc: number;
  oof_logloss: number;
  slot1_weight?: number;
  in_slot1?: boolean;
  coord_x?: number;
  coord_y?: number;
  coord_z?: number;
}

export interface OverviewResponse {
  kpis: {
    slot1: OverviewModelKPI;
    best_single: OverviewModelKPI;
    surrogate: {
      is_surrogate_simulation: boolean;
      simulation_disclaimer: string;
      features: string[];
      cat_levels: Record<string, string[]>;
      blend_weights: Record<string, number>;
      validation: {
        lgb_oof_auc: number;
        gam_oof_auc: number;
        surrogate_oof_auc: number;
        surrogate_pr_auc: number;
        surrogate_logloss: number;
        surrogate_brier: number;
        surrogate_ece: number;
        spearman_vs_slot1: number;
      };
      runtime_sec: number;
    };
  };
  models: ModelRegistryEntry[];
  ensembles: Array<{
    strategy: string;
    nested_oof_auc: number;
    nested_logloss: number | null;
    delta_vs_best_single: number | null;
    weights: Record<string, number>;
  }>;
  discovery_counts: {
    total: number;
    confirmed: number;
    rejected_or_nuanced: number;
    epistemic?: Record<EpistemicStatus, number>;
  };
  total_runtime_sec: number;
}

export interface DiscoveryRecord {
  id: string;
  track: string;
  title: string;
  hypothesis: string;
  methodology: string;
  sample_size: string;
  statistical_evidence: string;
  effect_size: string;
  validation_result: string;
  epistemic_status: EpistemicStatus;
  evidence_view_type: string;
  limitations: string;
  reproducibility: string;
}

export interface StatisticalTestRecord {
  id: string;
  hypothesis_id: string;
  title: string;
  test_name: string;
  sample_size: string;
  statistic: number;
  p_value: number;
  fdr_q_value: number;
  effect_size: string;
  ci_95: string;
  outcome: string;
}

export interface DiscoveriesResponse {
  discoveries: DiscoveryRecord[];
  statistical_tests: StatisticalTestRecord[];
  fdr_meta: {
    n_hypotheses_tested: number;
    fdr_method: string;
  };
}

export interface FeatureNode3D {
  feature: string;
  domain: string;
  mi_bits: number;
  mean_abs_shap: number;
  perm_auc_drop: number;
  orig_synth_nwd: number;
  codebook_collision_pct: number;
  univariate_roc_auc: number;
  coord_x: number;
  coord_y: number;
  coord_z: number;
}

export interface FeatureEdge3D {
  source: string;
  target: string;
  strength: number;
  signed_r: number;
  metric: string;
  pairwise_mi_bits: number;
  orig_synth_delta_r: number;
}

export interface ArchetypeManifoldPoint3D {
  x: number;
  y: number;
  z: number;
  fraud_count: number;
  legit_count: number;
  total_count: number;
  fraud_share: number;
  nearest_archetype: string;
  archetype_label: string;
}

export interface SpatialResponse {
  models_3d: ModelRegistryEntry[];
  feature_nodes_3d: FeatureNode3D[];
  feature_edges_3d: FeatureEdge3D[];
  archetype_manifold_3d: ArchetypeManifoldPoint3D[];
}

export interface OlapCubeResponse {
  engine: string;
  filters: Record<string, string | boolean | null>;
  summary: {
    total_rows: number;
    total_frauds: number;
    empirical_fraud_pct: number;
    total_volume_usd: number;
    fraud_exposure_usd: number;
    slot1_mean_pred_pct: number;
  };
  segments: Array<{
    merchant_category: string;
    auth_method: string;
    active_flags_bucket: string;
    is_velocity_zero: boolean;
    row_count: number;
    fraud_count: number;
    fraud_rate_pct: number;
    wilson_ci_low_pct: number;
    wilson_ci_high_pct: number;
    fraud_dollars: number;
    mean_slot1_pred_pct: number;
    pred_vs_emp_ratio: number;
  }>;
}

export interface EdaResponse {
  track1_dataset_forensics: {
    n_train: number;
    n_test: number;
    n_orig: number;
    missing_cells_train: number;
    missing_cells_test: number;
    exact_24col_dups_train: number;
    exact_24col_dups_test: number;
    exact_24col_test_in_train: number;
    precision_anomalies: Array<{
      column: string;
      round_00_count: number;
      round_00_share_pct: number;
      round_00_fraud_rate_pct: number;
      round_00_ci_pct: [number, number];
      round_00_chi2_p: number;
      ending_99_count: number;
      ending_99_fraud_rate_pct: number;
      base_rate_pct: number;
    }>;
    structural_invariants: Array<{
      name: string;
      condition: string;
      count: number;
      share_pct: number;
      fraud_count: number;
      fraud_rate_pct: number;
      fraud_ci_pct: [number, number];
      complement_fraud_rate_pct: number;
      odds_ratio: number;
      p_value: number;
    }>;
  };
  track2_distribution_science: {
    numeric_distributions: Array<{
      feature: string;
      train_unique: number;
      combined_unique: number;
      codebook_collision_pct: number;
      entropy_bits: number;
      mean: number;
      std: number;
      skewness: number;
      p50: number;
      p99: number;
      univariate_roc_auc: number;
      auc_sign: string;
    }>;
    quantile_curves_15: Record<
      string,
      Array<{
        bin: number;
        label: string;
        n: number;
        positives: number;
        fraud_rate_pct: number;
        ci_low_pct: number;
        ci_high_pct: number;
        mean_val: number;
      }>
    >;
    categorical_and_flag_profiles: Record<
      string,
      {
        cramers_v: number;
        chi2_p: number;
        levels: Array<{
          level: string;
          count: number;
          share_pct: number;
          positives: number;
          fraud_rate_pct: number;
          ci_low_pct: number;
          ci_high_pct: number;
          lift_vs_base: number;
        }>;
      }
    >;
  };
  track3_orig_vs_synth: {
    orig_fraud_rate_pct: number;
    synth_fraud_rate_pct: number;
    copula_spearman_frobenius_num_flag: number;
    max_abs_spearman_shift: number;
    per_feature_divergence: Array<{
      feature: string;
      type: "numeric" | "categorical";
      wasserstein?: number;
      norm_wasserstein_std?: number;
      jsd_bits: number;
      ks_stat?: number;
      ks_pvalue?: number;
      psi_orig_vs_synth?: number;
      psi_test_vs_train?: number;
      ks_test_vs_train_stat?: number;
      ks_test_vs_train_p?: number;
      synth_in_orig_exact_pct?: number;
      orig_mean?: number;
      synth_mean?: number;
      tvd_orig_vs_synth?: number;
      tvd_test_vs_train?: number;
    }>;
    top_distorted_pairs: Array<{
      feature_a: string;
      feature_b: string;
      r_orig: number;
      r_synth: number;
      abs_delta_r: number;
    }>;
    conditional_target_shifts: Array<{
      subgroup: string;
      orig_n: number;
      orig_fraud_pct: number;
      synth_n: number;
      synth_fraud_pct: number;
      abs_pp_diff: number;
      ratio_synth_over_orig: number;
    }>;
  };
  track4_feature_relationships: {
    mi_sample_size: number;
    target_mutual_information: Array<{
      feature: string;
      mi_nats: number;
      mi_bits: number;
    }>;
    strong_feature_edges: FeatureEdge3D[];
  };
  track6_feature_interactions: {
    risk_flag_stacking: Array<{
      active_flags: number;
      count: number;
      positives: number;
      fraud_rate_pct: number;
      ci_low_pct: number;
      ci_high_pct: number;
    }>;
    pairwise_glm_interactions: Array<{
      pair: string;
      n_11: number;
      rate_00_pct: number;
      rate_10_pct: number;
      rate_01_pct: number;
      observed_11_pct: number;
      ci_11_pct: [number, number];
      additive_logodds_expected_11_pct: number;
      beta_interaction: number;
      wald_z: number;
      p_value: number;
      regime: string;
    }>;
  };
}

export interface ArchetypesResponse {
  archetypes_table: Array<{
    cluster_id: number;
    descriptor: string;
    count: number;
    share_pct: number;
    means: Record<string, number>;
    synthetic_centroid: TransactionSimulationInput;
  }>;
  track5_fraud_archetypes: {
    n_frauds_clustered: number;
    kmeans_sweep: Array<{ k: number; silhouette: number; calinski_harabasz: number }>;
    selected_archetype_k: number;
    selected_silhouette: number;
    split_half_ari: number;
    hdbscan_n_clusters: number;
    hdbscan_noise_pct: number;
    isolation_forest_auc: number;
    isolation_forest_deciles: Array<{
      decile: number;
      n: number;
      fraud_rate_pct: number;
      ci_low_pct: number;
      ci_high_pct: number;
    }>;
    manifold_tsne_grid_24x24: Array<{
      x_center: number;
      y_center: number;
      fraud_sample_count: number;
      legit_sample_count: number;
      sample_fraud_share: number;
    }>;
    manifold_archetype_centers: Array<{
      cluster_id: number;
      label: string;
      x_mean: number;
      y_mean: number;
      count: number;
    }>;
  };
}

export interface ForensicsXaiResponse {
  track7_error_forensics: {
    f1_optimal_threshold: number;
    counts: { tp: number; fn: number; fp: number; tn: number };
    feature_shifts_fn_tp_fp_tn: Array<{
      feature: string;
      tp_mean: number;
      fn_mean: number;
      fp_mean: number;
      tn_mean: number;
      fn_vs_tp_rank_biserial: number;
      fn_vs_tp_p: number;
    }>;
    fn_clustering_k4_silhouette: number;
    fn_failure_modes: Array<{
      cluster_id: number;
      label: string;
      count: number;
      share_pct: number;
      means: Record<string, number>;
      auto_descriptor: string;
    }>;
    label_conflict_resolutions: Array<{
      resolution: string;
      n_cols: number;
      unique_buckets: number;
      multi_row_coverage_pct: number;
      conflict_buckets: number;
      conflict_rows: number;
      conflict_row_pct: number;
      positives_in_conflict_pct: number;
      conditional_entropy_bits: number;
      resolution_empirical_max_auc: number;
    }>;
  };
  track8_xai: {
    explainer_scope: string;
    base_value_logit: number;
    global_mean_abs_shap: Array<{
      feature: string;
      mean_abs_shap: number;
      pos_class_mean_abs_shap: number;
      direction_corr: number;
    }>;
    permutation_auc_importance: Array<{
      feature: string;
      mean_auc_drop: number;
      std_auc_drop: number;
    }>;
    shap_dependence_curves: Record<
      string,
      Array<{
        x_val: number;
        label: string;
        n: number;
        mean_shap: number;
        p25_shap: number;
        p75_shap: number;
      }>
    >;
    top_shap_interactions: Array<{
      feature_a: string;
      feature_b: string;
      mean_abs_interaction_shap: number;
    }>;
    subgroup_shap_tp_vs_fn: Array<{
      feature: string;
      tp_mean_shap: number;
      fn_mean_shap: number;
      diff_tp_minus_fn: number;
    }>;
    pdp_and_ale: Record<
      string,
      {
        pdp: Array<{ x: number; pdp_prob: number }>;
        ale: Array<{ x: number; n: number; ale_centered_logit: number }>;
      }
    >;
  };
  track9_model_disagreement: {
    spearman_matrix: Array<Record<string, number | string>>;
    residual_error_corr_matrix: Array<Record<string, number | string>>;
    regime_auc_comparison: Array<{
      regime: string;
      n: number;
      positives: number;
      Slot1_Ensemble: number;
      lgb_vd_3seed: number;
      xgb_vd_3seed: number;
      cat_vd_3seed: number;
      spline_gam_vd: number;
      tabm_ple: number;
      nn_emb_ve: number;
      best_single_family: string;
      slot1_gain_vs_best_single: number;
    }>;
    complementarity_counts: {
      lgb_fn_rescued_by_spline_gam: number;
      lgb_fn_rescued_by_nn_emb: number;
      lgb_fp_cleared_by_spline_gam: number;
    };
  };
  track11_calibration_science: {
    model_calibration_profiles: Array<{
      model: string;
      roc_auc: number;
      brier: number;
      brier_skill_score: number;
      logloss: number;
      ece_quantile15: number;
      mce_quantile15: number;
      cal_slope: number;
      cal_intercept: number;
      reliability_bins: Array<{
        bin: number;
        n: number;
        positives: number;
        mean_pred: number;
        empirical_rate: number;
      }>;
    }>;
    slot1_subgroup_calibration: {
      merchant_category: Array<{
        subgroup: string;
        n: number;
        empirical_fraud_pct: number;
        slot1_mean_pred_pct: number;
        ratio_pred_over_emp: number;
      }>;
      active_flags: Array<{
        subgroup: string;
        n: number;
        empirical_fraud_pct: number;
        slot1_mean_pred_pct: number;
        ratio_pred_over_emp: number;
      }>;
    };
  };
}

export interface OperatingPoint {
  alert_rate_pct: number;
  threshold: number;
  alerts: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number;
  recall: number;
  f1: number;
  lift_vs_prior: number;
  fraud_dollars_captured: number;
  fraud_dollars_missed: number;
  dollar_capture_rate_pct: number;
}

export interface ThresholdsResponse {
  operating_points: OperatingPoint[];
  summary: {
    total_fraud_dollars: number;
    mean_fraud_ticket: number;
    mean_legit_ticket: number;
  };
}

export interface ThresholdSimulationResponse {
  alert_rate_pct: number;
  interpolated_threshold: number;
  estimated_alerts: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number;
  recall: number;
  f1: number;
  lift_vs_prior: number;
  dollar_capture_rate_pct: number;
  fraud_dollars_captured: number;
  fraud_dollars_missed: number;
  gross_loss_prevented_usd: number;
  review_ops_cost_usd: number;
  net_financial_benefit_usd: number;
  roi_multiple: number;
}

export interface TransactionSimulationInput {
  amount_usd: number;
  hours_since_last_txn: number;
  txn_count_last_24h: number;
  distance_from_home_km: number;
  card_age_months: number;
  customer_age: number;
  account_balance_usd: number;
  cvv_retry_count: number;
  velocity_score: number;
  time_of_day_hour: number;
  day_of_week: number;
  merchant_risk_score: number;
  prior_disputes: number;
  merchant_category: string;
  card_type: string;
  auth_method: string;
  channel: string;
  device_type: string;
  is_foreign_transaction: boolean;
  is_new_merchant: boolean;
  used_vpn: boolean;
  ip_country_mismatch: boolean;
  billing_shipping_mismatch: boolean;
  is_ai_generated_scam_attempt: boolean;
}

export interface TransactionScoreResponse {
  is_surrogate_simulation: boolean;
  simulation_notice: string;
  risk_tier: string;
  blended_probability: number;
  lgb_surrogate_prob: number;
  spline_gam_prob: number;
  base_logit: number;
  predicted_logit: number;
  active_risk_flags: number;
  top_contributors: Array<{
    feature: string;
    value: string;
    shap_logit: number;
  }>;
  surrogate_oof_auc: number;
  slot1_benchmark_oof_auc: number;
}

export interface ExperimentAutopsyRecord {
  experiment_id: string;
  source_file: string;
  track_stage: string;
  experiment_name: string;
  hypothesis: string;
  change_summary: string;
  eval_scope: string;
  baseline_ref: string;
  baseline_auc: number;
  candidate_auc: number;
  metric_delta: number;
  candidate_logloss: number | null;
  n_cols: number | null;
  runtime_sec: number | null;
  linked_test_id: string;
  linked_discovery_id: string;
  decision: string;
  decision_cause: string;
  top_signals: Record<string, unknown> | unknown[];
}

export interface ErrorSubgroupAuditRecord {
  rank: number;
  feature: string;
  bucket: string;
  n: number;
  fraud_rate: number;
  mean_pred: number;
  mean_ll: number;
  loss_sum: number;
  loss_ratio_vs_global: number;
  loss_share_pct: number;
}

export interface ExperimentsAutopsyResponse {
  engine: string;
  total_experiments: number;
  filtered_count: number;
  scope_counts: Record<string, number>;
  decision_counts: Record<string, number>;
  track_stages: string[];
  source_files: string[];
  residual_summary: Record<string, number>;
  experiments: ExperimentAutopsyRecord[];
  error_subgroups: ErrorSubgroupAuditRecord[];
}

export interface CounterfactualRecourseRequest {
  transaction: TransactionSimulationInput;
  target_probability: number;
  locked_features?: string[];
  max_changes?: number;
  allow_amount_reduction?: boolean;
}

export interface CounterfactualChange {
  feature: string;
  from_value: string;
  to_value: string;
  step_blended_probability: number;
  policy_category: string;
  action_rationale: string;
}

export interface CounterfactualCandidate {
  rank: number;
  n_changes: number;
  normalized_cost: number;
  resulting_probability: number;
  probability_drop: number;
  resulting_tier: string;
  crosses_target: boolean;
  fold_std: number;
  fold_min_prob: number;
  fold_max_prob: number;
  folds_below_target: number;
  slot1_discordance_risk_pct: number | null;
  conservative_margin_safe: boolean;
  changes: CounterfactualChange[];
  remediated_transaction: TransactionSimulationInput;
}

export interface CounterfactualRecourseResponse {
  is_surrogate_simulation: boolean;
  simulation_notice: string;
  epistemic_warning: string;
  security_policy_enforced: string;
  immutable_features: string[];
  target_probability: number;
  already_below_threshold: boolean;
  achieved: boolean;
  baseline: TransactionScoreResponse;
  candidates: CounterfactualCandidate[];
}

export interface SurrogateApproximationBin {
  bin_idx: number;
  bin_label: string;
  prob_low: number;
  prob_high: number;
  n: number;
  mean_surrogate: number;
  mean_slot1: number;
  mae: number;
  p90_abs_err: number;
  slot1_exceeds_f1_pct: number;
  slot1_exceeds_f1_ci_low_pct: number;
  slot1_exceeds_f1_ci_high_pct: number;
  slot1_exceeds_top1_pct: number;
}

export interface PolicyValidationRecord {
  policy_name: string;
  target_probability: number;
  max_changes: number;
  allow_amount_reduction: boolean;
  n_cohort: number;
  n_feasible: number;
  feasibility_pct: number;
  feasibility_ci_low_pct: number;
  feasibility_ci_high_pct: number;
  mean_edits: number | null;
  median_edits: number | null;
  mean_cost: number | null;
  mean_prob_drop: number | null;
  mean_interfold_std: number | null;
  unanimous_5of5_folds_pct: number;
  conservative_margin_safe_pct: number;
  immutable_violations: number;
  security_downgrades: number;
  action_frequencies: Array<{ feature: string; count: number; share_pct: number }>;
  stability: Record<string, unknown>;
}

export interface CounterfactualValidationResponse {
  engine: string;
  validation_version: string;
  privacy_notice: string;
  runtime_sec: number;
  surrogate_fidelity: {
    n_oof_rows: number;
    spearman_rho: number;
    pearson_r: number;
    mae: number;
    rmse: number;
    mean_signed_bias: number;
    p95_abs_diff: number;
    p99_abs_diff: number;
    threshold_discordance: Array<{
      threshold_name: string;
      threshold: number;
      overall_agreement_pct: number;
      surr_below_slot1_above_count: number;
      false_clear_risk_pct: number;
      surr_above_slot1_below_count: number;
      both_flagged_count: number;
    }>;
    calibrated_safety_buffers: {
      f1_nominal_target: number;
      local_boundary_10pct_discordance_target: number;
      local_boundary_5pct_discordance_target: number;
    };
  };
  approximation_bins: SurrogateApproximationBin[];
  policy_benchmarks: PolicyValidationRecord[];
  archetype_centroid_recourse: Array<{
    cluster_id: number;
    descriptor: string;
    baseline_prob: number;
    achieved: boolean;
    best_edits: number;
    best_resulting_prob: number;
    folds_below_target: number;
    fold_std: number;
    recommended_features: string[];
  }>;
  safety_audit: {
    total_immutable_violations: number;
    total_security_downgrades: number;
  };
}

export interface BivariateAleSummary {
  pair_id: string;
  title: string;
  feature_x: string;
  feature_y: string;
  kx: number;
  ky: number;
  interaction_std_logit: number;
  max_abs_ale_logit: number;
  total_cells: number;
  sparse_cells_lt10: number;
}

export interface BivariateAleCell {
  pair_id: string;
  title: string;
  feature_x: string;
  feature_y: string;
  cell_i: number;
  cell_j: number;
  x_center: number;
  y_center: number;
  x_label: string;
  y_label: string;
  cell_count: number;
  ale_logit: number;
  has_support: boolean;
  interaction_std_logit: number;
}

export interface DistributionShiftStressPoint {
  scenario_id: string;
  scenario_title: string;
  severity_idx: number;
  severity_label: string;
  psi_shift: number;
  base_rate: number;
  model_family: string;
  roc_auc: number;
  pr_auc: number;
  logloss: number;
  brier_score: number;
  ece_quantile15: number;
  mean_pred: number;
  roc_auc_delta_vs_base: number;
  pr_auc_delta_vs_base: number;
  ece_delta_vs_base: number;
}

export interface RobustnessAleResponse {
  engine: string;
  version: string;
  random_seed: number;
  privacy_notice: string;
  stress_epistemic_notice: string;
  ale_epistemic_notice: string;
  evaluation_sample_n: number;
  ale_sample_n: number;
  runtime_sec: number;
  ale_pair_summaries: BivariateAleSummary[];
  ale_cells: BivariateAleCell[];
  stress_curves: DistributionShiftStressPoint[];
}

export interface ExperimentCompareResponse {
  compared_count: number;
  scopes_present: string[];
  scope_mismatch_warning: string | null;
  experiments: ExperimentAutopsyRecord[];
}

export interface BatchSweepItemResult {
  index: number;
  label: string;
  blended_probability: number;
  lgb_surrogate_prob: number;
  spline_gam_prob: number;
  fold_min_prob: number;
  fold_max_prob: number;
  fold_std: number;
  risk_tier: string;
}

export interface BatchSweepResponse {
  is_surrogate_simulation: boolean;
  simulation_notice: string;
  total_items: number;
  mean_probability: number;
  min_probability: number;
  max_probability: number;
  above_top_1_pct_count: number;
  above_f1_optimal_count: number;
  above_safe_buffer_count: number;
  latency_ms: number;
  results: BatchSweepItemResult[];
}

export interface CodebookFeatureSummary {
  feature: string;
  train_unique: number;
  orig_unique: number;
  codebook_collision_pct: number;
  hhi_concentration: number;
  top1_value: number;
  top1_share_pct: number;
  top10_cumulative_share_pct: number;
  top20_cumulative_share_pct: number;
  exact_integer_share_pct: number;
  round_00_cents_share_pct: number;
  ending_99_cents_share_pct: number;
  zero_value_share_pct: number;
  synth_in_orig_exact_pct: number | null;
}

export interface CodebookPointMassRecord {
  feature: string;
  rank_idx: number;
  exact_value: number;
  value_label: string;
  train_count: number;
  train_share_pct: number;
  fraud_count: number;
  fraud_rate_pct: number;
  wilson_ci_low_pct: number;
  wilson_ci_high_pct: number;
  lift_vs_base: number;
  chi2_p_value: number;
  fdr_q_value: number;
  orig_count: number;
  orig_share_pct: number;
  orig_fraud_rate_pct: number;
  synth_to_orig_share_ratio: number | null;
  point_mass_tag: string;
}

export interface CodebookInspectorResponse {
  engine: string;
  version: string;
  privacy_notice: string;
  base_rate_pct: number;
  n_train: number;
  n_orig: number;
  min_privacy_support: number;
  fdr_method: string;
  feature_summaries: CodebookFeatureSummary[];
  point_masses: CodebookPointMassRecord[];
}

export interface FamilyRescueRegimeMeta {
  regime: string;
  title: string;
  rate: number;
  queue_alerts: number;
}

export interface FamilyCoverageSummaryRecord {
  regime: string;
  regime_title: string;
  queue_alerts: number;
  family: string;
  oof_roc_auc: number;
  oof_pr_auc: number;
  tp_count: number;
  fp_count: number;
  recall_pct: number;
  precision_pct: number;
  unique_solo_rescues: number;
  rescued_vs_lgb: number;
  cleared_fp_vs_lgb: number;
  caught_by_all_six: number;
  caught_by_any_six: number;
  missed_by_all_six: number;
}

export interface FamilyRescueCellRecord {
  regime: string;
  regime_title: string;
  queue_alerts: number;
  anchor_family: string;
  challenger_family: string;
  anchor_tp: number;
  challenger_tp: number;
  both_tp: number;
  anchor_fn_rescued: number;
  challenger_fn_rescued: number;
  anchor_fp_cleared: number;
  rescue_rate_of_anchor_fn_pct: number;
  union_recall_pct: number;
  jaccard_alert_overlap_pct: number;
  spearman_r: number;
  residual_error_corr: number;
  rank_blend_50_50_auc_delta_bps: number;
}

export interface FamilyRescueMatrixResponse {
  engine: string;
  version: string;
  privacy_notice: string;
  total_positives: number;
  regimes: FamilyRescueRegimeMeta[];
  coverage_summary: FamilyCoverageSummaryRecord[];
  matrix_cells: FamilyRescueCellRecord[];
}
