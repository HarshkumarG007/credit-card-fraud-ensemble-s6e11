import { render, screen, waitFor, fireEvent, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { api, V2ApiError, v2Api } from "./api";
import { fetchWithWakeRetry, subscribeWakeStatus } from "./api/wakeRetry";

vi.mock("recharts", async () => {
  const actual = await vi.importActual<typeof import("recharts")>("recharts");
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: React.ReactNode }) => (
      <div style={{ width: 640, height: 300 }}>{children}</div>
    ),
  };
});

describe("NEXUS Fraud Intelligence Command Center UI", () => {
  beforeEach(() => {
    vi.spyOn(api, "health").mockResolvedValue({
      status: "ok",
      platform: "NEXUS // FRAUD INTELLIGENCE",
      privacy_mode: "aggregate_only",
      raw_data_exposed: false,
      duckdb_ready: true,
      duckdb_unified: true,
      rate_limiter_scope: "single-process-in-memory-bounded",
      prometheus_enabled: true,
      worker_pid: 1001,
      surrogate_ready: true,
    });
    vi.spyOn(v2Api, "health").mockResolvedValue({
      data: {
        status: "ok",
        api_version: "2.2.0",
        dataset_version: "s6e11-v1",
        artifact_integrity: "VERIFIED",
        duckdb_ready: true,
        surrogate_ready: true,
        full_ensemble_ready: false,
        full_ensemble_status: "UNAVAILABLE",
        uptime_s: 1.5,
        memory_rss_mb: 342.1,
        query_cache_entries: 4,
        provenance: {
          data_status: "REAL",
          is_mock: false,
          is_stale: false,
          stale_reason: null,
          dataset_version: "s6e11-v1",
          model_version: "nexus-v2.2-workbench",
          artifact_hash: "c".repeat(64),
          manifest_version: "2.2.0",
          source: "/api/v2/health",
          sample_count: 699960,
          generated_at: "2026-11-30T12:00:00Z",
          limitations: [],
        },
      },
      latencyMs: 11.4,
      dataStatusHeader: "REAL",
      isMockHeader: false,
    });
    vi.spyOn(api, "overview").mockResolvedValue({
      kpis: {
        slot1: {
          model: "F1_Pruned_r0999_RankLogit_C0.10",
          n_samples: 699960,
          n_positives: 11689,
          base_rate: 0.0167,
          roc_auc: 0.949422,
          pr_auc: 0.526712,
          pr_auc_lift_vs_random: 31.54,
          brier_score: 0.010799,
          logloss: 0.044623,
          pred_mean: 0.0167,
          thresholds: {},
        },
        best_single: {
          model: "lgb_vd_3seed",
          n_samples: 699960,
          n_positives: 11689,
          base_rate: 0.0167,
          roc_auc: 0.948878,
          pr_auc: 0.524819,
          pr_auc_lift_vs_random: 31.42,
          brier_score: 0.01081,
          logloss: 0.044712,
          pred_mean: 0.01666,
          thresholds: {},
        },
        surrogate: {
          is_surrogate_simulation: true,
          simulation_disclaimer: "Experimental surrogate only.",
          features: ["amount_usd"],
          cat_levels: {
            merchant_category: ["Gift Cards", "Groceries"],
            card_type: ["Visa", "Mastercard"],
            auth_method: ["No Authentication", "Biometric"],
            channel: ["Online", "POS"],
            device_type: ["Android Phone", "POS Terminal"],
          },
          blend_weights: { lgb: 0.8, spline_gam: 0.2 },
          validation: {
            lgb_oof_auc: 0.948047,
            gam_oof_auc: 0.945336,
            surrogate_oof_auc: 0.948053,
            surrogate_pr_auc: 0.517559,
            surrogate_logloss: 0.04513,
            surrogate_brier: 0.010911,
            surrogate_ece: 0.000393,
            spearman_vs_slot1: 0.982247,
          },
          runtime_sec: 256.23,
        },
      },
      models: [{ model: "lgb_vd_3seed", family: "LightGBM", oof_auc: 0.948878, oof_logloss: 0.044712, coord_x: 0, coord_y: 0, coord_z: 0, slot1_weight: 0.5, in_slot1: true }],
      ensembles: [
        {
          strategy: "F1_Pruned_r0999_RankLogit_C0.10",
          nested_oof_auc: 0.949422,
          nested_logloss: 0.044623,
          delta_vs_best_single: 0.000544,
          weights: { lgb_vd_3seed: 0.5 },
        },
      ],
      discovery_counts: {
        total: 12,
        confirmed: 6,
        rejected_or_nuanced: 6,
        epistemic: { Validated: 6, Exploratory: 2, Rejected: 3, Inconclusive: 1 },
      },
      total_runtime_sec: 536.73,
    });
    vi.spyOn(api, "spatial").mockResolvedValue({
      models_3d: [{ model: "lgb_vd_3seed", family: "LightGBM", oof_auc: 0.948878, oof_logloss: 0.044712, slot1_weight: 0.5, in_slot1: true, coord_x: 0, coord_y: 0, coord_z: 0 }],
      feature_nodes_3d: [
        { feature: "velocity_score", domain: "Velocity", mi_bits: 0.0075, mean_abs_shap: 0.826, perm_auc_drop: 0.058, orig_synth_nwd: 0.11, codebook_collision_pct: 99.93, univariate_roc_auc: 0.71, coord_x: 1, coord_y: 1, coord_z: 1 },
      ],
      feature_edges_3d: [],
      archetype_manifold_3d: [],
    });
    vi.spyOn(api, "researchCube").mockResolvedValue({
      engine: "DuckDB",
      filters: {},
      summary: { total_rows: 1000, total_frauds: 50, empirical_fraud_pct: 5.0, total_volume_usd: 50000, fraud_exposure_usd: 5000, slot1_mean_pred_pct: 4.9 },
      segments: [],
    });
    vi.spyOn(api, "discoveries").mockResolvedValue({
      discoveries: [
        {
          id: "DISC-01",
          track: "Track 2",
          title: "Finite Discrete Value Pools",
          hypothesis: "Test",
          methodology: "Test",
          sample_size: "999,944",
          statistical_evidence: "98.5% collision",
          effect_size: "+4.77 bps",
          validation_result: "Confirmed",
          epistemic_status: "Validated",
          evidence_view_type: "codebooks",
          limitations: "Synthetic finite pools",
          reproducibility: "python src/deep_excavation.py",
        },
        {
          id: "DISC-10",
          track: "Track 9",
          title: "Neural Advantage in Zero Velocity",
          hypothesis: "Test",
          methodology: "Test",
          sample_size: "48,499",
          statistical_evidence: "+156 bps",
          effect_size: "+156 bps",
          validation_result: "Exploratory",
          epistemic_status: "Exploratory",
          evidence_view_type: "vel0_neural_lift",
          limitations: "k=19 positives",
          reproducibility: "python src/deep_excavation.py",
        },
      ],
      statistical_tests: [],
      fdr_meta: { n_hypotheses_tested: 15, fdr_method: "Benjamini-Hochberg" },
    });
    vi.spyOn(api, "eda").mockResolvedValue({
      track1_dataset_forensics: {
        n_train: 699960,
        n_test: 299984,
        n_orig: 20000,
        missing_cells_train: 0,
        missing_cells_test: 0,
        exact_24col_dups_train: 0,
        exact_24col_dups_test: 0,
        exact_24col_test_in_train: 0,
        precision_anomalies: [],
        structural_invariants: [],
      },
      track2_distribution_science: {
        numeric_distributions: [],
        quantile_curves_15: { merchant_risk_score: [] },
        categorical_and_flag_profiles: {},
      },
      track3_orig_vs_synth: {
        orig_fraud_rate_pct: 1.695,
        synth_fraud_rate_pct: 1.67,
        copula_spearman_frobenius_num_flag: 0.2205,
        max_abs_spearman_shift: 0.0926,
        per_feature_divergence: [],
        top_distorted_pairs: [],
        conditional_target_shifts: [],
      },
      track4_feature_relationships: { mi_sample_size: 100000, target_mutual_information: [], strong_feature_edges: [] },
      track6_feature_interactions: { risk_flag_stacking: [], pairwise_glm_interactions: [] },
    });
    vi.spyOn(api, "archetypes").mockResolvedValue({
      archetypes_table: [],
      track5_fraud_archetypes: {
        n_frauds_clustered: 11689,
        kmeans_sweep: [],
        selected_archetype_k: 4,
        selected_silhouette: 0.115,
        split_half_ari: 0.46,
        hdbscan_n_clusters: 4,
        hdbscan_noise_pct: 27.46,
        isolation_forest_auc: 0.8666,
        isolation_forest_deciles: [],
        manifold_tsne_grid_24x24: [],
        manifold_archetype_centers: [],
      },
    });
    vi.spyOn(api, "forensicsXai").mockResolvedValue({
      track7_error_forensics: {
        f1_optimal_threshold: 0.26817,
        counts: { tp: 5610, fn: 6079, fp: 4481, tn: 683790 },
        feature_shifts_fn_tp_fp_tn: [],
        fn_clustering_k4_silhouette: 0.0916,
        fn_failure_modes: [],
        label_conflict_resolutions: [],
      },
      track8_xai: {
        explainer_scope: "Fold-0 LightGBM Surrogate",
        base_value_logit: -6.3557,
        global_mean_abs_shap: [],
        permutation_auc_importance: [],
        shap_dependence_curves: {},
        top_shap_interactions: [],
        subgroup_shap_tp_vs_fn: [],
        pdp_and_ale: { merchant_risk_score: { pdp: [], ale: [] } },
      },
      track9_model_disagreement: {
        spearman_matrix: [],
        residual_error_corr_matrix: [],
        regime_auc_comparison: [],
        complementarity_counts: { lgb_fn_rescued_by_spline_gam: 230, lgb_fn_rescued_by_nn_emb: 40, lgb_fp_cleared_by_spline_gam: 591 },
      },
      track11_calibration_science: {
        model_calibration_profiles: [],
        slot1_subgroup_calibration: { merchant_category: [], active_flags: [] },
      },
    });
    vi.spyOn(api, "thresholds").mockResolvedValue({
      operating_points: [],
      summary: { total_fraud_dollars: 1291687.48, mean_fraud_ticket: 110.5, mean_legit_ticket: 79.37 },
    });
    vi.spyOn(api, "simulateThreshold").mockResolvedValue({
      alert_rate_pct: 1.44,
      interpolated_threshold: 0.2685,
      estimated_alerts: 10079,
      tp: 5607,
      fp: 4472,
      fn: 6082,
      tn: 683799,
      precision: 0.5563,
      recall: 0.4797,
      f1: 0.5152,
      lift_vs_prior: 33.31,
      dollar_capture_rate_pct: 49.99,
      fraud_dollars_captured: 645673.31,
      fraud_dollars_missed: 646014.17,
      gross_loss_prevented_usd: 548822.31,
      review_ops_cost_usd: 120948.0,
      net_financial_benefit_usd: 427874.31,
      roi_multiple: 4.54,
    });
    vi.spyOn(api, "scoreTransaction").mockResolvedValue({
      is_surrogate_simulation: true,
      simulation_notice: "Simulation notice",
      risk_tier: "Critical (Top 1% Alert Tier)",
      blended_probability: 0.9996,
      lgb_surrogate_prob: 0.9995,
      spline_gam_prob: 0.9998,
      base_logit: -6.3557,
      predicted_logit: 7.97,
      active_risk_flags: 4,
      top_contributors: [{ feature: "cvv_retry_count", value: "2", shap_logit: 3.96 }],
      surrogate_oof_auc: 0.948053,
      slot1_benchmark_oof_auc: 0.949422,
    });
    vi.spyOn(v2Api, "score").mockResolvedValue({
      data: {
        prediction_id: "pred-wb-001",
        mode: "SURROGATE_LGBM_GAM",
        model_version: "nexus-surrogate-v1.0",
        fraud_probability: 0.9996,
        calibrated: true,
        risk_category: "CRITICAL",
        data_status: "SIMULATED",
        explanation_available: true,
        top_contributors: [{ feature: "cvv_retry_count", value: "2", shap_logit: 3.96 }],
        lgb_surrogate_prob: 0.9995,
        spline_gam_prob: 0.9998,
        base_logit: -6.3557,
        predicted_logit: 7.97,
        approximation_oof_auc: 0.948053,
        slot1_reference_oof_auc: 0.949422,
        limitations: ["Surrogate simulation only."],
        provenance: {
          data_status: "SIMULATED",
          is_mock: false,
          is_stale: false,
          stale_reason: null,
          dataset_version: "s6e11-v1",
          model_version: "nexus-surrogate-v1.0",
          artifact_hash: "c".repeat(64),
          manifest_version: "2.2.0",
          source: "/api/v2/score",
          sample_count: 1,
          generated_at: "2026-11-30T12:00:00Z",
          limitations: [],
        },
      },
      latencyMs: 9.2,
      dataStatusHeader: "SIMULATED",
      isMockHeader: false,
    });
    vi.spyOn(api, "scoreSweep").mockResolvedValue({
      is_surrogate_simulation: true,
      simulation_notice: "Sweep simulation",
      total_items: 11,
      mean_probability: 0.42,
      min_probability: 0.05,
      max_probability: 0.95,
      above_top_1_pct_count: 5,
      above_f1_optimal_count: 7,
      above_safe_buffer_count: 8,
      latency_ms: 8.5,
      results: [
        {
          index: 0,
          label: "merchant_risk_score=5",
          blended_probability: 0.05,
          lgb_surrogate_prob: 0.04,
          spline_gam_prob: 0.08,
          fold_min_prob: 0.03,
          fold_max_prob: 0.07,
          fold_std: 0.01,
          risk_tier: "Low Risk",
        },
      ],
    });
    vi.spyOn(api, "experiments").mockResolvedValue({
      engine: "DuckDB Read-Only OLAP over Parquet (experiments_autopsy)",
      total_experiments: 64,
      filtered_count: 1,
      scope_counts: { "5fold_oof": 28, fold0_probe: 31, cross_domain_transfer: 5 },
      decision_counts: { Adopted: 6, Rejected: 35, "Failed alternative": 2, Superseded: 16, Baseline: 5 },
      track_stages: ["Original-vs-Synthetic DGP Audit", "FE Group Ablation"],
      source_files: ["orig_oracle_ablation.json", "fe_ablation_results.json"],
      residual_summary: { overall_mean_ll: 0.0449, pos_mean_ll: 1.9533, neg_mean_ll: 0.0125, pos_loss_share_pct: 72.58 },
      experiments: [
        {
          experiment_id: "EXP-23",
          source_file: "orig_oracle_ablation.json",
          track_stage: "Original-vs-Synthetic DGP Audit",
          experiment_name: "aug_orig_20k_append",
          hypothesis: "Appending 20k external original rows helps CV.",
          change_summary: "+20,000 original rows inside folds",
          eval_scope: "5fold_oof",
          baseline_ref: "raw_L4_b1024_cs045",
          baseline_auc: 0.948062,
          candidate_auc: 0.947842,
          metric_delta: -0.00022,
          candidate_logloss: 0.04516,
          n_cols: 24,
          runtime_sec: 407.3,
          linked_test_id: "ST-08",
          linked_discovery_id: "DISC-03",
          decision: "Rejected",
          decision_cause: "Copula Frobenius divergence degraded 5-fold OOF.",
          top_signals: {},
        },
      ],
      error_subgroups: [
        {
          rank: 1,
          feature: "cvv_retry_count",
          bucket: "2",
          n: 1905,
          fraud_rate: 0.4173,
          mean_pred: 0.4109,
          mean_ll: 0.3121,
          loss_sum: 594.58,
          loss_ratio_vs_global: 6.94,
          loss_share_pct: 1.89,
        },
      ],
    });
    vi.spyOn(api, "counterfactual").mockResolvedValue({
      is_surrogate_simulation: true,
      simulation_notice: "[Synthetic Simulation] Policy-constrained counterfactual recourse.",
      epistemic_warning: "Model sensitivity diagnostic only; not a real-world causal guarantee.",
      security_policy_enforced: "Monotonic step-up auth only.",
      immutable_features: ["card_age_months", "customer_age", "is_ai_generated_scam_attempt", "prior_disputes"],
      target_probability: 0.26817,
      already_below_threshold: false,
      achieved: true,
      baseline: {
        is_surrogate_simulation: true,
        simulation_notice: "Simulation notice",
        risk_tier: "Critical (Top 1% Alert Tier)",
        blended_probability: 0.9996,
        lgb_surrogate_prob: 0.9995,
        spline_gam_prob: 0.9998,
        base_logit: -6.3557,
        predicted_logit: 7.97,
        active_risk_flags: 4,
        top_contributors: [],
        surrogate_oof_auc: 0.948053,
        slot1_benchmark_oof_auc: 0.949422,
      },
      candidates: [
        {
          rank: 1,
          n_changes: 2,
          normalized_cost: 0.46,
          resulting_probability: 0.142,
          probability_drop: 0.8576,
          resulting_tier: "Elevated (Top 5% Watch Tier)",
          crosses_target: true,
          fold_std: 0.012,
          fold_min_prob: 0.12,
          fold_max_prob: 0.16,
          folds_below_target: 5,
          slot1_discordance_risk_pct: 2.76,
          conservative_margin_safe: true,
          changes: [
            {
              feature: "auth_method",
              from_value: "No Authentication",
              to_value: "Biometric",
              step_blended_probability: 0.41,
              policy_category: "Verification Step-Up",
              action_rationale: "Require strong device biometric verification",
            },
            {
              feature: "used_vpn",
              from_value: "True",
              to_value: "False",
              step_blended_probability: 0.142,
              policy_category: "Network Verification",
              action_rationale: "Require non-anonymized network session",
            },
          ],
          remediated_transaction: {
            amount_usd: 265,
            hours_since_last_txn: 1.8,
            txn_count_last_24h: 6,
            distance_from_home_km: 28.5,
            card_age_months: 46,
            customer_age: 68,
            account_balance_usd: 1120,
            cvv_retry_count: 2,
            velocity_score: 34,
            time_of_day_hour: 14,
            day_of_week: 3,
            merchant_risk_score: 68.5,
            prior_disputes: 1,
            merchant_category: "Gift Cards",
            card_type: "Visa",
            auth_method: "Biometric",
            channel: "Online",
            device_type: "Android Phone",
            is_foreign_transaction: true,
            is_new_merchant: true,
            used_vpn: false,
            ip_country_mismatch: true,
            billing_shipping_mismatch: false,
            is_ai_generated_scam_attempt: false,
          },
        },
      ],
    });
    vi.spyOn(api, "counterfactualValidation").mockResolvedValue({
      engine: "DuckDB Read-Only OLAP over Parquet",
      validation_version: "2.1-milestone2",
      privacy_notice: "Aggregate validation metrics only",
      runtime_sec: 89.56,
      surrogate_fidelity: {
        n_oof_rows: 699960,
        spearman_rho: 0.982247,
        pearson_r: 0.987695,
        mae: 0.002988,
        rmse: 0.01155,
        mean_signed_bias: -0.000135,
        p95_abs_diff: 0.01255,
        p99_abs_diff: 0.056711,
        threshold_discordance: [],
        calibrated_safety_buffers: {
          f1_nominal_target: 0.26817,
          local_boundary_10pct_discordance_target: 0.1815,
          local_boundary_5pct_discordance_target: 0.1656,
        },
      },
      approximation_bins: [
        {
          bin_idx: 3,
          bin_label: "[0.120, 0.180)",
          prob_low: 0.12,
          prob_high: 0.18,
          n: 5463,
          mean_surrogate: 0.1467,
          mean_slot1: 0.1625,
          mae: 0.0361,
          p90_abs_err: 0.0772,
          slot1_exceeds_f1_pct: 2.764,
          slot1_exceeds_f1_ci_low_pct: 2.36,
          slot1_exceeds_f1_ci_high_pct: 3.23,
          slot1_exceeds_top1_pct: 0.0549,
        },
      ],
      policy_benchmarks: [
        {
          policy_name: "Default Operational (F1-Opt <=3 edits)",
          target_probability: 0.26817,
          max_changes: 3,
          allow_amount_reduction: true,
          n_cohort: 120,
          n_feasible: 120,
          feasibility_pct: 100.0,
          feasibility_ci_low_pct: 96.9,
          feasibility_ci_high_pct: 100.0,
          mean_edits: 1.033,
          median_edits: 1.0,
          mean_cost: 0.2648,
          mean_prob_drop: 0.5031,
          mean_interfold_std: 0.01362,
          unanimous_5of5_folds_pct: 91.67,
          conservative_margin_safe_pct: 86.67,
          immutable_violations: 0,
          security_downgrades: 0,
          action_frequencies: [{ feature: "auth_method", count: 54, share_pct: 45.0 }],
          stability: { rel_sigma_5pct: { threshold_preservation_pct: 91.67 } },
        },
      ],
      archetype_centroid_recourse: [],
      safety_audit: { total_immutable_violations: 0, total_security_downgrades: 0 },
    });
    vi.spyOn(api, "compareExperiments").mockResolvedValue({
      compared_count: 2,
      scopes_present: ["5fold_oof", "fold0_probe"],
      scope_mismatch_warning: "Mixed evaluation scopes selected (5fold_oof, fold0_probe).",
      experiments: [
        {
          experiment_id: "EXP-23",
          source_file: "orig_oracle_ablation.json",
          track_stage: "Original-vs-Synthetic DGP Audit",
          experiment_name: "aug_orig_20k_append",
          hypothesis: "Appending 20k external original rows helps CV.",
          change_summary: "+20,000 original rows inside folds",
          eval_scope: "5fold_oof",
          baseline_ref: "raw_L4_b1024_cs045",
          baseline_auc: 0.948062,
          candidate_auc: 0.947842,
          metric_delta: -0.00022,
          candidate_logloss: 0.04516,
          n_cols: 24,
          runtime_sec: 407.3,
          linked_test_id: "ST-08",
          linked_discovery_id: "DISC-03",
          decision: "Rejected",
          decision_cause: "Copula Frobenius divergence degraded 5-fold OOF.",
          top_signals: {},
        },
      ],
    });
    vi.spyOn(api, "robustnessAle").mockResolvedValue({
      engine: "DuckDB Read-Only OLAP over Parquet",
      version: "2.1-milestone3",
      random_seed: 42,
      privacy_notice: "Aggregate only",
      stress_epistemic_notice: "Synthetic Stress Test Only on Fold-0.",
      ale_epistemic_notice: "Non-Causal Interaction Decomposition; sparse cells n<10 flagged.",
      evaluation_sample_n: 50000,
      ale_sample_n: 20000,
      runtime_sec: 137.83,
      ale_pair_summaries: [
        {
          pair_id: "mrs_x_vel",
          title: "Merchant Risk Score x Behavioral Velocity",
          feature_x: "merchant_risk_score",
          feature_y: "velocity_score",
          kx: 2,
          ky: 2,
          interaction_std_logit: 0.04039,
          max_abs_ale_logit: 0.10782,
          total_cells: 4,
          sparse_cells_lt10: 0,
        },
      ],
      ale_cells: [
        {
          pair_id: "mrs_x_vel",
          title: "Merchant Risk Score x Behavioral Velocity",
          feature_x: "merchant_risk_score",
          feature_y: "velocity_score",
          cell_i: 0,
          cell_j: 0,
          x_center: 10,
          y_center: 5,
          x_label: "[0,20]",
          y_label: "[0,10]",
          cell_count: 325,
          ale_logit: 0.10782,
          has_support: true,
          interaction_std_logit: 0.04039,
        },
      ],
      stress_curves: [
        {
          scenario_id: "mrs_inflation",
          scenario_title: "Covariate Shift: Merchant Risk Score Inflation",
          severity_idx: 0,
          severity_label: "+0 MRS pts",
          psi_shift: 0,
          base_rate: 0.0167,
          model_family: "Surrogate_Blend",
          roc_auc: 0.951196,
          pr_auc: 0.525542,
          logloss: 0.0442,
          brier_score: 0.0107,
          ece_quantile15: 0.000931,
          mean_pred: 0.0167,
          roc_auc_delta_vs_base: 0,
          pr_auc_delta_vs_base: 0,
          ece_delta_vs_base: 0,
        },
      ],
    });
    vi.spyOn(api, "codebookInspector").mockResolvedValue({
      engine: "DuckDB",
      version: "2.1-milestone5",
      privacy_notice: "Aggregate stats >= 50 rows",
      base_rate_pct: 1.6699,
      n_train: 699960,
      n_orig: 20000,
      min_privacy_support: 50,
      fdr_method: "Benjamini-Hochberg",
      feature_summaries: [
        {
          feature: "velocity_score",
          train_unique: 666,
          orig_unique: 634,
          codebook_collision_pct: 99.9049,
          hhi_concentration: 0.007368,
          top1_value: 0,
          top1_share_pct: 6.9288,
          top10_cumulative_share_pct: 11.0813,
          top20_cumulative_share_pct: 15.3816,
          exact_integer_share_pct: 15.9568,
          round_00_cents_share_pct: 15.9568,
          ending_99_cents_share_pct: 0,
          zero_value_share_pct: 6.9288,
          synth_in_orig_exact_pct: 99.9746,
        },
      ],
      point_masses: [
        {
          feature: "velocity_score",
          rank_idx: 1,
          exact_value: 0,
          value_label: "0",
          train_count: 48499,
          train_share_pct: 6.9288,
          fraud_count: 19,
          fraud_rate_pct: 0.0392,
          wilson_ci_low_pct: 0.025,
          wilson_ci_high_pct: 0.0613,
          lift_vs_base: 0.023,
          chi2_p_value: 1e-12,
          fdr_q_value: 1e-12,
          orig_count: 1412,
          orig_share_pct: 7.06,
          orig_fraud_rate_pct: 0.0,
          synth_to_orig_share_ratio: 0.981,
          point_mass_tag: "Exact Zero Safe-Harbor",
        },
      ],
    });
    vi.spyOn(api, "familyRescueMatrix").mockResolvedValue({
      engine: "DuckDB",
      version: "2.1-milestone5",
      privacy_notice: "Aggregate metrics only",
      total_positives: 11689,
      regimes: [
        { regime: "top_1_44_pct", title: "F1-Optimal Queue (Top 1.4417% / 10,092 alerts)", rate: 0.014417, queue_alerts: 10091 },
      ],
      coverage_summary: [
        {
          regime: "top_1_44_pct",
          regime_title: "F1-Optimal Queue",
          queue_alerts: 10091,
          family: "Neural-Emb",
          oof_roc_auc: 0.946834,
          oof_pr_auc: 0.510884,
          tp_count: 5448,
          fp_count: 4643,
          recall_pct: 46.608,
          precision_pct: 53.989,
          unique_solo_rescues: 113,
          rescued_vs_lgb: 287,
          cleared_fp_vs_lgb: 921,
          caught_by_all_six: 4818,
          caught_by_any_six: 6181,
          missed_by_all_six: 5508,
        },
      ],
      matrix_cells: [
        {
          regime: "top_1_44_pct",
          regime_title: "F1-Optimal Queue",
          queue_alerts: 10091,
          anchor_family: "LightGBM",
          challenger_family: "Neural-Emb",
          anchor_tp: 5586,
          challenger_tp: 5448,
          both_tp: 5299,
          anchor_fn_rescued: 287,
          challenger_fn_rescued: 425,
          anchor_fp_cleared: 921,
          rescue_rate_of_anchor_fn_pct: 4.703,
          union_recall_pct: 50.244,
          jaccard_alert_overlap_pct: 79.4,
          spearman_r: 0.966265,
          residual_error_corr: 0.912,
          rank_blend_50_50_auc_delta_bps: 3.1,
        },
      ],
    });
  });

  it("renders NEXUS Cinematic Entry, toggles light/motion, opens Discovery investigation & switches environments", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Beyond the visible signal\./i)).toBeTruthy();
    });

    // Toggle theme and accessibility motion mode cleanly
    fireEvent.click(screen.getByRole("button", { name: /Toggle Light\/Dark Research Theme/i }));
    expect(document.documentElement.classList.contains("theme-light")).toBe(true);

    // Enter Command Center
    fireEvent.click(screen.getByRole("button", { name: /ENTER INTELLIGENCE CENTER/i }));
    await waitFor(() => {
      expect(screen.getAllByText(/0.949422/).length).toBeGreaterThan(0);
    });

    const nav = within(screen.getByRole("navigation", { name: "NEXUS Environments" }));

    // Jump into Discovery Engine & inspect dedicated investigation
    fireEvent.click(nav.getByRole("button", { name: /02.*Discovery Engine/i }));
    await waitFor(() => {
      expect(screen.getByText(/Finite Discrete Value Pools/)).toBeTruthy();
    });
    fireEvent.click(screen.getAllByRole("button", { name: /Open Investigation/i })[0]);
    await waitFor(() => {
      expect(screen.getByText(/Back to Discovery Engine/i)).toBeTruthy();
    });

    // Navigate Experiment Autopsy Lab (Env 07)
    fireEvent.click(nav.getByRole("button", { name: /07.*Autopsy Lab/i }));
    await waitFor(() => {
      expect(screen.getAllByText(/aug_orig_20k_append/i).length).toBeGreaterThan(0);
    });

    // Navigate remaining environments
    fireEvent.click(nav.getByRole("button", { name: /03.*Data & DuckDB Lab/i }));
    await waitFor(
      () => {
        expect(screen.getByText(/DuckDB \+ Parquet Multi-Dimensional Segment OLAP Explorer/i)).toBeTruthy();
        expect(screen.getByText(/Distribution-Shift Stress Simulator/i)).toBeTruthy();
        expect(screen.getByText(/Codebook Point-Mass Inspector/i)).toBeTruthy();
      },
      { timeout: 4000 },
    );

    fireEvent.click(nav.getByRole("button", { name: /04.*Archetype & Failures/i }));
    await waitFor(() => {
      expect(screen.getByText(/Second-Order Bivariate ALE Interaction Surfaces/i)).toBeTruthy();
    });

    fireEvent.click(nav.getByRole("button", { name: /05.*Ensemble & ROI/i }));
    await waitFor(() => {
      expect(screen.getByText(/Interactive Decision Policy & Financial ROI Controls/i)).toBeTruthy();
      expect(screen.getByText(/Six-Family Directional Rescue, Conflict & Solo Complementarity Matrix/i)).toBeTruthy();
    });

    fireEvent.click(nav.getByRole("button", { name: /06.*Live Simulation/i }));
    await waitFor(() => {
      expect(screen.getAllByText(/\[Synthetic Simulation\]/).length).toBeGreaterThan(0);
      expect(screen.getByText(/Constrained Counterfactual Recourse Solver/i)).toBeTruthy();
      expect(screen.getByText(/Milestone 2 · Counterfactual Stability & Surrogate Error Lab/i)).toBeTruthy();
    });

    // Solve constrained counterfactual recourse in Sandbox
    fireEvent.click(screen.getByRole("button", { name: /Solve Minimal Recourse/i }));
    await waitFor(() => {
      expect(screen.getByText(/Path #1 \(2 edits\)/i)).toBeTruthy();
      expect(screen.getByText(/Non-Causal Caveat:/i)).toBeTruthy();
      expect(screen.getAllByText(/5\/5 folds < thr/i).length).toBeGreaterThan(0);
    });

    // Execute vectorized batch sensitivity sweep
    fireEvent.click(screen.getByRole("button", { name: /Run Sensitivity Sweep/i }));
    await waitFor(() => {
      expect(screen.getByText(/11 scenarios in 8\.5 ms/i)).toBeTruthy();
    });
  });

  it("renders UNAVAILABLE markers instead of hardcoded fallback scalars when counterfactualValidation is sparse", async () => {
    vi.spyOn(api, "counterfactualValidation").mockResolvedValueOnce({
      engine: "DuckDB",
      validation_version: "2.1-milestone2",
      privacy_notice: "Aggregate validation metrics only",
      runtime_sec: 1.0,
      surrogate_fidelity: {} as never,
      approximation_bins: [],
      policy_benchmarks: [],
      archetype_centroid_recourse: [],
      safety_audit: { total_immutable_violations: 0, total_security_downgrades: 0 },
    });

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /ENTER INTELLIGENCE CENTER/i }));
    const nav = within(await screen.findByRole("navigation", { name: "NEXUS Environments" }));
    fireEvent.click(nav.getByRole("button", { name: /06.*Live Simulation/i }));

    await waitFor(() => {
      expect(screen.getByText(/Spearman ρ UNAVAILABLE/i)).toBeTruthy();
    });
    expect(screen.queryByText(/0\.9822/)).toBeNull();
    expect(screen.queryByText(/91\.67%/)).toBeNull();
    expect(screen.queryByText(/0\.1656/)).toBeNull();
  });

  it("surfaces explicit UNAVAILABLE alert and Retry control when simulateThreshold fails", async () => {
    vi.spyOn(api, "simulateThreshold").mockRejectedValue(new Error("Threshold backend down"));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /ENTER INTELLIGENCE CENTER/i }));
    const nav = within(await screen.findByRole("navigation", { name: "NEXUS Environments" }));
    fireEvent.click(nav.getByRole("button", { name: /05.*Ensemble & ROI/i }));

    await waitFor(() => {
      expect(screen.getByText(/Threshold simulation UNAVAILABLE: Threshold backend down/i)).toBeTruthy();
    });
    expect(screen.getByRole("button", { name: /Retry Simulation/i })).toBeTruthy();
  });

  it("defers heavy environment API requests until route activation (Phase 2E lazy hydration)", async () => {
    const expSpy = vi.spyOn(api, "experiments");
    const cfSpy = vi.spyOn(api, "counterfactualValidation");
    const aleSpy = vi.spyOn(api, "robustnessAle");
    const cbSpy = vi.spyOn(api, "codebookInspector");
    const frSpy = vi.spyOn(api, "familyRescueMatrix");
    const thSpy = vi.spyOn(api, "thresholds");
    const cardsSpy = vi.spyOn(v2Api, "modelCards");
    const dqSpy = vi.spyOn(v2Api, "dataQuality");
    const provSpy = vi.spyOn(v2Api, "provenance");
    const auditSpy = vi.spyOn(v2Api, "auditPredictions");

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Beyond the visible signal\./i)).toBeTruthy();
    });

    // Boot Env 00 executes only 4 core endpoints + lightweight /api/v2/health; heavy env slices remain uncalled
    expect(expSpy).not.toHaveBeenCalled();
    expect(cfSpy).not.toHaveBeenCalled();
    expect(aleSpy).not.toHaveBeenCalled();
    expect(cbSpy).not.toHaveBeenCalled();
    expect(frSpy).not.toHaveBeenCalled();
    expect(thSpy).not.toHaveBeenCalled();
    expect(cardsSpy).not.toHaveBeenCalled();
    expect(dqSpy).not.toHaveBeenCalled();
    expect(provSpy).not.toHaveBeenCalled();
    expect(auditSpy).not.toHaveBeenCalled();

    // Navigating to Experiment Autopsy lazily fetches experiments once
    fireEvent.click(screen.getByRole("button", { name: /ENTER INTELLIGENCE CENTER/i }));
    const nav = within(await screen.findByRole("navigation", { name: "NEXUS Environments" }));
    fireEvent.click(nav.getByRole("button", { name: /07.*Autopsy Lab/i }));
    await waitFor(() => {
      expect(expSpy).toHaveBeenCalledTimes(1);
    });
    expect(cfSpy).not.toHaveBeenCalled();
  });

  it("integrates API v2 Entry telemetry, Env 08 Trust & Governance center, and FULL_ENSEMBLE 503 honesty", async () => {
    const envProv = {
      data_status: "REAL" as const,
      is_mock: false,
      is_stale: false,
      stale_reason: null,
      dataset_version: "s6e11-v1",
      model_version: "nexus-v2.2-workbench",
      artifact_hash: "c".repeat(64),
      manifest_version: "2.2.0",
      source: "/api/v2",
      sample_count: 699960,
      generated_at: "2026-11-30T12:00:00Z",
      limitations: [],
    };
    const cardsSpy = vi.spyOn(v2Api, "modelCards").mockResolvedValue({
      data: {
        cards: [
          {
            model_id: "slot1_meta_ensemble",
            display_name: "Slot 1 Meta-Ensemble (Historical)",
            model_version: "2.2.0",
            family: "Meta-Ensemble",
            training_methodology: "RankLogit 5-fold CV",
            dataset_version: "s6e11-v1",
            metrics_source: "nested_cv",
            oof_roc_auc: 0.949422,
            oof_pr_auc: 0.526712,
            oof_logloss: 0.044623,
            brier_score: 0.0108,
            calibration: null,
            fold_roc_aucs: [0.9491, 0.9494],
            checkpoint_availability: "UNAVAILABLE",
            live_inference_mode: null,
            approval_status: "RESEARCH_BENCHMARK",
            reproducibility_status: "VERIFIED",
            data_status: "DERIVED",
            limitations: ["45 base model weights not stored on disk."],
          },
        ],
        total_cards: 1,
        live_executable_modes: ["SURROGATE_LGBM_GAM"],
        historical_only_models: 1,
        provenance: { ...envProv, data_status: "DERIVED" },
      },
      latencyMs: 14.0,
      dataStatusHeader: "DERIVED",
      isMockHeader: false,
    });
    const dqSpy = vi.spyOn(v2Api, "dataQuality").mockResolvedValue({
      data: {
        live_checks: [
          {
            check_id: "LIVE_DUCKDB_PARQUET_SHA256",
            scope: "workbench_artifacts",
            status: "PASS",
            metric_value: "12/12 verified",
            threshold: "100%",
            sample_count: 12,
            detail: "All artifact hashes match manifest.",
            is_live_computation: true,
          },
        ],
        historical_benchmarks: {
          classification: "HISTORICAL_BENCHMARK_SUMMARY",
          is_live_scan: false,
          measured_at: "2026-10-01",
          disclosure: "Historical train/test shift check only.",
        },
        feature_coverage: {},
        provenance: envProv,
      },
      latencyMs: 12.0,
      dataStatusHeader: "REAL",
      isMockHeader: false,
    });
    vi.spyOn(v2Api, "provenance").mockResolvedValue({
      data: {
        registry_version: "2.2.0",
        dataset_version: "s6e11-v1",
        model_version: "nexus-v2.2-workbench",
        artifact_integrity: "VERIFIED",
        verified_count: 1,
        corrupted_count: 0,
        missing_count: 0,
        is_stale: false,
        stale_reason: null,
        capabilities: [],
        artifacts: [
          {
            path: "artifacts/duckdb/workbench.duckdb",
            group: "workbench",
            expected_sha256: "d".repeat(64),
            actual_sha256: "d".repeat(64),
            bytes: 1048576,
            rows: null,
            status: "VERIFIED",
            modified_at: "2026-11-30",
            description: "Workbench OLAP DB",
          },
        ],
        provenance: envProv,
      },
      latencyMs: 8.0,
      dataStatusHeader: "REAL",
      isMockHeader: false,
    });
    vi.spyOn(v2Api, "validateBatch").mockResolvedValue({
      data: {
        record_count: 2,
        exact_duplicate_rows: 0,
        known_features_matched: 1,
        unknown_features: [],
        sample_size_warning: null,
        features: [
          {
            feature: "amount_usd",
            present_count: 2,
            missing_count: 0,
            missing_rate: 0,
            type_mismatch_count: 0,
            out_of_range_count: 0,
            observed_min: 145.5,
            observed_max: 1920.0,
            expected_min: 0.01,
            expected_max: 25000,
            psi_vs_reference_bins: 0.02,
            drift_status: "OK",
          },
        ],
        provenance: { ...envProv, data_status: "DERIVED" },
      },
      latencyMs: 6.0,
      dataStatusHeader: "DERIVED",
      isMockHeader: false,
    });
    vi.spyOn(v2Api, "auditPredictions").mockResolvedValue({
      data: {
        storage_scope: "in_memory_ephemeral_session_only",
        max_entries: 250,
        total_recorded_lifetime: 1,
        entries: [
          {
            prediction_id: "pred-wb-002",
            timestamp: "2026-11-30T12:02:00Z",
            requested_mode: "FULL_ENSEMBLE",
            executed_mode: null,
            model_version: "unavailable",
            validation_status: "REJECTED_MODE_UNAVAILABLE",
            fraud_probability: null,
            risk_category: "UNAVAILABLE",
            data_status: "UNAVAILABLE",
            explanation_available: false,
            latency_ms: 1.1,
          },
        ],
        persistence_warning: "Ephemeral session ring buffer clears on restart.",
        provenance: envProv,
      },
      latencyMs: 5.0,
      dataStatusHeader: "REAL",
      isMockHeader: false,
    });
    const verSpy = vi.spyOn(v2Api, "verification").mockResolvedValue({
      data: {
        verification_version: "4.0",
        option: "A1_NO_RETRAINING",
        data_status: "DERIVED",
        artifacts_present: { reproducibility_audit: true, benchmark_phase4: true },
        reproducibility: {
          audit_version: "4B-1.0",
          generated_at: "2026-12-01T00:00:00Z",
          dataset_rows_verified: 699960,
          dataset_positives_verified: 11689,
          cv_scheme: "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
          runtime_sec: 167.68,
          total_checks: 36,
          exact_match_count: 30,
          rounding_delta_count: 5,
          discrepancy_count: 1,
          surrogate_concordance: { spearman_rho_vs_slot1: 0.98333, pearson_r_vs_slot1: 0.988046, mae_vs_slot1: 0.002936 },
          audited_models: [
            {
              model_id: "Slot1_F1_Pruned_RankLogit",
              pooled: { roc_auc: 0.949421, pr_auc: 0.526762, logloss: 0.044626, brier_score: 0.010798, ece_quantile15: 0.000426 },
              uncertainty: { roc_auc_bootstrap_ci95: [0.947402, 0.951348], hanley_mcneil_auc_ci95: [0.946646, 0.952195] },
              folds: [
                { fold: 0, n_samples: 139992, n_positives: 2338, pos_rate: 0.0167, pred_mean: 0.0167, roc_auc: 0.9491, pr_auc: 0.525, logloss: 0.0447, brier_score: 0.0108, ece_quantile15: 0.0005, mce_quantile15: 0.002, ece_fixed15: 0.001, mce_fixed15: 0.003, cal_slope: 1.01, cal_intercept: 0.02 },
              ],
            },
          ],
          discrepancies: [
            {
              model_id: "SURROGATE_LGBM_GAM",
              metric: "spearman_rho_vs_slot1",
              source_report: "artifacts/surrogate/surrogate_meta.json",
              computed: 0.98333,
              reported: 0.982247,
              abs_delta: 0.00108,
              status: "DISCREPANCY_RECORDED",
              note: "Fold-isolated manifest vs static kept-model list.",
            },
          ],
          limitations: ["OOF audit only."],
        },
        benchmarks: {
          benchmark_version: "4C-4D-1.0",
          generated_at: "2026-12-01T00:05:00Z",
          environment: { platform: "win32", python_version: "3.13" },
          clean_room_api: {
            service_id: "nexus_cleanroom_api",
            uvicorn_app: "nexus.api.app.main:app",
            workers: 1,
            startup_ready_ms: 820,
            startup_idle_rss_mb: 159.93,
            cold_first_score_ms: 22.82,
            cold_first_score_rss_mb: 162.17,
            full_ensemble_503_probe_ms: 1.42,
            peak_concurrent_rss_mb: 167.26,
            settled_post_burst_rss_mb: 166.31,
            rss_retention_after_cold_mb: 4.14,
            render_free_ceiling_mb: 512,
            headroom_under_512_mb: 344.74,
            free_tier_verdict: "ELIGIBLE_WITH_HEADROOM",
            free_tier_note: "Eligible for 512 MiB Free tier.",
            warm_sequential_score_latency: { count: 40, min_ms: 0.8, p50_ms: 1.09, p95_ms: 1.82, p99_ms: 2.32, max_ms: 3.1, mean_ms: 1.2 },
            concurrent_burst: { concurrency: 8, total_requests: 160, duration_sec: 1.2, throughput_rps: 133.0, status_counts: { "200": 128, "503": 32 }, unexpected_errors_count: 0, unexpected_errors_sample: [], all_endpoints_latency: { p95_ms: 37.39 }, score_valid_latency: { p95_ms: 12.1 } },
          },
          workbench_api: {
            service_id: "workbench_api",
            uvicorn_app: "backend.main:app",
            workers: 1,
            startup_ready_ms: 1920,
            startup_idle_rss_mb: 269.08,
            cold_first_score_ms: 499.96,
            cold_first_score_rss_mb: 304.98,
            full_ensemble_503_probe_ms: 20.15,
            peak_concurrent_rss_mb: 371.93,
            settled_post_burst_rss_mb: 369.92,
            rss_retention_after_cold_mb: 64.94,
            render_free_ceiling_mb: 512,
            headroom_under_512_mb: 140.07,
            free_tier_verdict: "CONDITIONAL",
            free_tier_note: "Pending Linux cgroup verification.",
            warm_sequential_score_latency: { count: 40, min_ms: 42, p50_ms: 51.62, p95_ms: 53.41, p99_ms: 73.4, max_ms: 88, mean_ms: 52.1 },
            concurrent_burst: { concurrency: 8, total_requests: 160, duration_sec: 3.2, throughput_rps: 50.0, status_counts: { "200": 140, "503": 20 }, unexpected_errors_count: 0, unexpected_errors_sample: [], all_endpoints_latency: { p95_ms: 355.86 }, score_valid_latency: { p95_ms: 227.74 } },
          },
        },
        mode_a_readiness: {
          mode_a_status: "DISABLED_OPTION_A1",
          checkpoints_present: false,
          checkpoint_files_found: [],
          silent_fallback_permitted: false,
          slot1_kept_models_count: 38,
          outer_folds: 5,
          fold_estimators_required_for_mode_a: 190,
          architecture_requirements: ["190 estimators"],
          blocking_gates: ["Zero serialized checkpoints exist on disk."],
        },
        release_gates: [
          {
            gate_id: "workbench_memory",
            area: "Workbench Memory <= 512 MiB (4C)",
            status: "CONDITIONAL",
            summary: "Peak concurrent RSS 371.93 MiB.",
            blocking_detail: "Pending Linux Docker cgroup test.",
          },
        ],
        provenance: envProv,
      },
      latencyMs: 5.5,
      dataStatusHeader: "DERIVED",
      isMockHeader: false,
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/API v2 Runtime Telemetry & Provenance/i)).toBeTruthy();
      expect(screen.getByText(/FULL_ENSEMBLE \[UNAVAILABLE — checkpoints absent\]/i)).toBeTruthy();
    });
    expect(cardsSpy).not.toHaveBeenCalled();
    expect(verSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: /08 · Governance, Quality & Audit/i }));
    await waitFor(
      () => {
        expect(cardsSpy).toHaveBeenCalledTimes(1);
        expect(screen.getAllByText(/Slot 1 Meta-Ensemble \(Historical\)/i).length).toBeGreaterThanOrEqual(1);
      },
      { timeout: 4500 },
    );
    expect(verSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: /Phase 4 Audit & Benchmarks/i }));
    await waitFor(() => {
      expect(verSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/Phase 4B Independent OOF Reproducibility Audit/i)).toBeTruthy();
      expect(screen.getAllByText(/DISABLED_OPTION_A1/i).length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText(/0\.98333 vs reported 0\.982247/i)).toBeTruthy();
      expect(screen.getAllByText(/371\.93 MiB/i).length).toBeGreaterThanOrEqual(1);
    });

    fireEvent.click(screen.getByRole("button", { name: /Data Quality & Provenance/i }));
    await waitFor(
      () => {
        expect(dqSpy).toHaveBeenCalledTimes(1);
        expect(screen.getByText(/LIVE_DUCKDB_PARQUET_SHA256/i)).toBeTruthy();
        expect(screen.getByText(/HISTORICAL_BENCHMARK_SUMMARY/i)).toBeTruthy();
      },
      { timeout: 3000 },
    );

    fireEvent.click(screen.getByRole("button", { name: /Run Batch Validation/i }));
    await waitFor(() => {
      expect(screen.getByText(/Exact Duplicates: 0/i)).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: /Prediction Audit/i }));
    await waitFor(() => {
      expect(screen.getByText(/in_memory_ephemeral_session_only/i)).toBeTruthy();
      expect(screen.getByText(/REJECTED_MODE_UNAVAILABLE/i)).toBeTruthy();
    });

    // Test honest 503 unavailability in Env 06 Simulator
    const nav = within(screen.getByRole("navigation", { name: "NEXUS Environments" }));
    fireEvent.click(nav.getByRole("button", { name: /06.*Live Simulation/i }));
    await waitFor(
      () => {
        expect(screen.getByRole("button", { name: /FULL_ENSEMBLE \[UNAVAILABLE\]/i })).toBeTruthy();
        expect(screen.getByText(/99\.96%/i)).toBeTruthy();
      },
      { timeout: 4500 },
    );
    let rejectPendingScore!: (err: unknown) => void;
    vi.spyOn(v2Api, "score").mockImplementationOnce(
      () =>
        new Promise((_, reject) => {
          rejectPendingScore = reject;
        }),
    );
    fireEvent.click(screen.getByRole("button", { name: /FULL_ENSEMBLE \[UNAVAILABLE\]/i }));
    // Stale surrogate probability must clear synchronously even while 503 request is still in-flight
    expect(screen.queryByText(/99\.96%/i)).toBeNull();
    rejectPendingScore(
      new V2ApiError("FULL_ENSEMBLE weights not serialized.", {
        status: 503,
        code: "MODEL_MODE_UNAVAILABLE",
        latencyMs: 2.0,
      }),
    );
    await waitFor(() => {
      expect(screen.getByText(/MODEL_MODE_UNAVAILABLE/i)).toBeTruthy();
      expect(screen.getByRole("button", { name: /Switch Back to SURROGATE_LGBM_GAM/i })).toBeTruthy();
      expect(screen.queryByText(/99\.96%/i)).toBeNull();
    });
  });

  it("retries transient 502 wake responses with waking notice while never retrying POST 503", async () => {
    const events: boolean[] = [];
    const unsub = subscribeWakeStatus((s) => events.push(s.waking));
    let calls = 0;
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      calls += 1;
      if ((init?.method ?? "GET").toUpperCase() === "POST") {
        return new Response(JSON.stringify({ detail: { code: "MODEL_MODE_UNAVAILABLE" } }), { status: 503 });
      }
      if (calls === 1) {
        return new Response("Gateway Timeout", { status: 504 });
      }
      return new Response(JSON.stringify({ status: "ok" }), { status: 200 });
    });

    const okRes = await fetchWithWakeRetry("/api/v2/health", undefined, {
      baseDelayMs: 10,
      maxWakeAttempts: 2,
    });
    expect(okRes.status).toBe(200);
    expect(calls).toBe(2);
    expect(events).toContain(true);
    expect(events[events.length - 1]).toBe(false);

    const postRes = await fetchWithWakeRetry(
      "/api/v2/score",
      { method: "POST", body: "{}" },
      { baseDelayMs: 10, maxWakeAttempts: 2 },
    );
    expect(postRes.status).toBe(503);
    expect(calls).toBe(3);
    fetchSpy.mockRestore();
    unsub();
  });
});
