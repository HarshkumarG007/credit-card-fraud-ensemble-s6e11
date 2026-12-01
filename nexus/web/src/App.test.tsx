import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { App } from "./App";
import { fetchWithWakeRetry, subscribeWakeStatus } from "./api/wakeRetry";
import { MOCK_BUNDLE } from "./mock/bundleLoader";
import { LandingView } from "./views/Views";

describe("NEXUS N1/N4a Web Prototype & Epistemic Quality Gates", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.history.replaceState(null, "", "/");
  });

  it("renders landing, design gallery, command pruning curve, discoveries compare, simulator, and labs", () => {
    render(<App initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/Explore the evidence from 699,960 synthetic/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Design$/i }));
    expect(screen.getByLabelText("Status: Validated")).toBeTruthy();
    expect(screen.getByLabelText("Status: Exploratory")).toBeTruthy();
    expect(screen.getByLabelText("Status: Rejected")).toBeTruthy();
    expect(screen.getByLabelText("Status: Inconclusive")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Command$/i }));
    expect(screen.getByText("0.949422")).toBeTruthy();
    expect(screen.getByRole("img", { name: /2D ensemble clone-pruning curve/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Discoveries$/i }));
    expect(screen.getByText(/Side-by-Side Discovery Comparison/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    expect(screen.getByRole("img", { name: /2D pairwise Spearman correlation matrix heatmap/i })).toBeTruthy();
    expect(screen.getByText(/Strong Collinearity Pairs/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Features$/i }));
    expect(screen.getByRole("img", { name: /2D feature relationship network graph/i })).toBeTruthy();
    expect(screen.getByText(/Out-of-Fold TreeSHAP Attribution Ranking/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Archetypes$/i }));
    expect(screen.getByRole("img", { name: /2D aggregated fraud archetype density heatmap/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Operating$/i }));
    expect(screen.getByText(/Client-Side Cost-Ratio Simulator/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Calibration$/i }));
    expect(screen.getByRole("img", { name: /2D reliability calibration curve/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Simulator$/i }));
    expect(screen.getByLabelText("Simulation disclaimer")).toBeTruthy();
    expect(screen.getAllByText("SIMULATION").length).toBeGreaterThanOrEqual(2);

    fireEvent.click(screen.getByRole("button", { name: /^Report$/i }));
    expect(screen.getByRole("button", { name: /Download Markdown/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Validity$/i }));
    expect(screen.getByText(/adversarial_auc/i)).toBeTruthy();
    expect(screen.getByText(/train_vs_test/i)).toBeTruthy();
  });

  it("supports /lab/discoveries/:id deep linking and Escape-key Evidence close", () => {
    render(<App initialRoute="/lab/discoveries/D003" initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/D003 — Dense collinear ratio/i)).toBeTruthy();

    const evidenceBtns = screen.getAllByRole("button", { name: /^Evidence$/i });
    fireEvent.click(evidenceBtns[0]);
    expect(screen.getByText(/Artifact Provenance/i)).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByText(/Artifact Provenance/i)).toBeNull();
  });

  it("clears report preview when unbookmarked and displays route/discovery notices + range focus rings", () => {
    cleanup();
    render(<App initialRoute="/nonexistent-path" initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/Unknown route/i)).toBeTruthy();
    const resetBtn = screen.getByRole("button", { name: /Reset URL/i });
    expect(resetBtn.className).toContain("min-h-[44px]");

    // Status filtering updates active inspection panel when selected ID is outside filter
    fireEvent.click(screen.getByRole("button", { name: /^Discoveries$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Rejected$/i }));
    expect(screen.getByText(/D003 — Dense collinear ratio/i)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^ALL$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Bookmarked$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Report$/i }));
    expect(screen.getByText(/Select discoveries to preview export\./i)).toBeTruthy();

    // Unknown discovery deep link shows explicit notice
    cleanup();
    render(<App initialRoute="/lab/discoveries/D999" initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/D999/)).toBeTruthy();
    expect(screen.getByText(/was not found in the verified bundle/i)).toBeTruthy();

    // Simulator sliders preserve keyboard nx-focus class
    fireEvent.click(screen.getByRole("button", { name: /^Simulator$/i }));
    const sliders = document.querySelectorAll('input[type="range"]');
    expect(sliders.length).toBeGreaterThanOrEqual(1);
    sliders.forEach((s) => expect(s.className).toContain("nx-focus"));
  });

  it("renders dynamically supplied bundle metrics instead of static mock constants", () => {
    cleanup();
    const customBundle = {
      ...MOCK_BUNDLE,
      overview: {
        ...MOCK_BUNDLE.overview,
        dataset: { ...MOCK_BUNDLE.overview.dataset, train_rows: 888888 },
        headline: { ...MOCK_BUNDLE.overview.headline, slot1_oof_auc: 0.954321 },
      },
    };
    render(<LandingView bundle={customBundle} onNavigate={() => undefined} />);
    expect(screen.getByText(/888,888 synthetic credit card transactions/i)).toBeTruthy();
    expect(screen.getByText(/0\.954321 nested OOF ROC-AUC/i)).toBeTruthy();
  });

  it("toggles 2D WebGL Safe and Motion accessibility attributes with automatic 2D fallbacks", () => {
    cleanup();
    render(<App initialBundle={MOCK_BUNDLE} />);
    const webglBtn = screen.getByRole("button", { name: /2D: WebGL Safe/i });
    const motionBtn = screen.getByRole("button", { name: /Motion:/i });
    expect(webglBtn.className).toContain("min-h-[44px]");
    expect(document.documentElement.getAttribute("data-webgl-safe")).toBe("false");
    expect(document.documentElement.getAttribute("data-motion")).toBe("reduced");

    fireEvent.click(webglBtn);
    expect(document.documentElement.getAttribute("data-webgl-safe")).toBe("true");
    fireEvent.click(motionBtn);
    expect(document.documentElement.getAttribute("data-motion")).toBe("full");

    fireEvent.click(screen.getByRole("button", { name: /^Archetypes$/i }));
    expect(document.querySelector('[data-spatial-mode="2d-safe"]')).toBeTruthy();
  });

  it("renders explicit API UNAVAILABLE state instead of MOCK_BUNDLE when backend is unreachable", async () => {
    cleanup();
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("ECONNREFUSED"));
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Retry API Fetch/i })).toBeTruthy();
    });
    expect(screen.getAllByText(/API UNAVAILABLE/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(/0\.945336/i)).toBeNull();
    expect(screen.queryByText("DEMO FIXTURE")).toBeNull();
    expect(screen.queryByText(/Explore the evidence from 699,960/i)).toBeNull();
  });

  it("blocks ?mode=demo fallback when VITE_ALLOW_DEMO_MODE is not enabled", async () => {
    cleanup();
    window.history.replaceState(null, "", "/?mode=demo");
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("ECONNREFUSED"));
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Retry API Fetch/i })).toBeTruthy();
    });
    expect(screen.getByText(/Demo fixture mode.*disabled in production builds/i)).toBeTruthy();
    expect(screen.queryByText("DEMO FIXTURE")).toBeNull();
    expect(screen.queryByText(/Explore the evidence from 699,960/i)).toBeNull();
  });

  it("defers heavy lab API fetches at boot and hydrates lazily per route (Phase 2E)", async () => {
    cleanup();
    const calledUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      calledUrls.push(url);
      const jsonResp = (payload: unknown) =>
        new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json", "X-Bundle-Is-Mock": "false", "X-Data-Status": "DERIVED" },
        });
      if (url.endsWith("/health")) {
        return jsonResp({ status: "ok", bundle_version: "1.0.0", bundle_hash: "a".repeat(64), gate_version: "1.2.0", uptime_s: 0.1 });
      }
      if (url.endsWith("/overview")) return jsonResp(MOCK_BUNDLE.overview);
      if (url.endsWith("/uncertainty")) return jsonResp({ candidates: MOCK_BUNDLE.uncertainty.rows });
      if (url.includes("/discoveries")) return jsonResp({ items: MOCK_BUNDLE.discoveries, next_cursor: null });
      if (url.endsWith("/ensemble")) return jsonResp(MOCK_BUNDLE.ensemble);
      if (url.endsWith("/models")) return jsonResp({ models: MOCK_BUNDLE.models.rows });
      if (url.endsWith("/models/graph")) return jsonResp(MOCK_BUNDLE.modelGraph);
      if (url.endsWith("/models/correlations")) return jsonResp(MOCK_BUNDLE.corrMatrix);
      return new Response("Not found", { status: 404 });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Explore the evidence from 699,960/i)).toBeTruthy();
    });
    expect(calledUrls.length).toBe(5);
    expect(calledUrls.some((u) => u.endsWith("/api/v2/health"))).toBe(true);
    expect(calledUrls.some((u) => u.endsWith("/api/v2/overview"))).toBe(true);
    expect(
      calledUrls.some(
        (u) =>
          u.includes("/models") ||
          u.includes("/features") ||
          u.includes("/governance") ||
          u.includes("/audit"),
      ),
    ).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Strong Collinearity Pairs/i)).toBeTruthy();
    });
    expect(calledUrls.some((u) => u.endsWith("/models"))).toBe(true);
    expect(calledUrls.some((u) => u.endsWith("/models/correlations"))).toBe(true);
  });

  it("integrates API v2 telemetry, lazy Governance/Quality/Audit views, batch validation, and FULL_ENSEMBLE 503", async () => {
    cleanup();
    const calledUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      calledUrls.push(url);
      const jsonResp = (payload: unknown, status = 200, dataStatus = "DERIVED") =>
        new Response(JSON.stringify(payload), {
          status,
          headers: { "Content-Type": "application/json", "X-Bundle-Is-Mock": "false", "X-Data-Status": dataStatus },
        });
      const env = {
        data_status: "REAL",
        is_mock: false,
        is_stale: false,
        stale_reason: null,
        dataset_version: "s6e11-v1",
        model_version: "nexus-cleanroom-v2.2",
        artifact_hash: "b".repeat(64),
        manifest_version: "2.2.0",
        source: url,
        sample_count: 699960,
        generated_at: "2026-11-30T12:00:00Z",
        limitations: [],
      };
      if (url.endsWith("/api/v2/health")) {
        return jsonResp(
          {
            status: "ok",
            api_version: "2.2.0",
            dataset_version: "s6e11-v1",
            bundle_version: "1.0.0",
            bundle_hash: "b".repeat(64),
            gate_version: "1.2.0",
            artifact_integrity: "VERIFIED",
            surrogate_ready: true,
            full_ensemble_ready: false,
            full_ensemble_status: "UNAVAILABLE",
            uptime_s: 1.5,
            memory_rss_mb: 166.1,
            query_cache_entries: 4,
            provenance: env,
          },
          200,
          "REAL",
        );
      }
      if (url.endsWith("/api/v2/overview")) {
        return jsonResp({ ...MOCK_BUNDLE.overview, available_modes: [], provenance: { ...env, data_status: "DERIVED" } });
      }
      if (url.endsWith("/uncertainty")) return jsonResp({ candidates: MOCK_BUNDLE.uncertainty.rows });
      if (url.includes("/discoveries")) return jsonResp({ items: MOCK_BUNDLE.discoveries, next_cursor: null });
      if (url.endsWith("/ensemble")) return jsonResp(MOCK_BUNDLE.ensemble);
      if (url.endsWith("/features")) {
        return jsonResp({
          features: [{ name: "TransactionAmt", type: "numeric", missing_rate: 0, train_oof_auc: 0.71 }],
        });
      }
      if (url.includes("/features/")) {
        return jsonResp({
          name: "TransactionAmt",
          bins: [0, 1, 2, 3, 4].map((idx) => ({
            feature: "TransactionAmt",
            bin_index: idx,
            bin_low: idx * 100,
            bin_high: (idx + 1) * 100,
            n: 1000,
            positives: 20,
            fraud_rate: 0.02,
            logit: -0.2 + idx * 0.15,
          })),
        });
      }
      if (url.endsWith("/api/v2/governance/model-cards")) {
        return jsonResp({
          cards: [
            {
              model_id: "slot1_ensemble",
              display_name: "Slot 1 Meta-Ensemble",
              model_version: "2.2.0",
              family: "Meta-Stack",
              training_methodology: "RankLogit over 5 folds",
              dataset_version: "s6e11-v1",
              metrics_source: "nested_cv",
              oof_roc_auc: 0.949422,
              oof_pr_auc: 0.526712,
              oof_logloss: 0.044623,
              brier_score: 0.0108,
              calibration: null,
              fold_roc_aucs: [0.9491, 0.9495],
              checkpoint_availability: "UNAVAILABLE",
              live_inference_mode: null,
              approval_status: "HISTORICAL_BENCHMARK",
              reproducibility_status: "VERIFIED",
              data_status: "DERIVED",
              limitations: ["No serialized base checkpoints on disk."],
            },
          ],
          total_cards: 1,
          live_executable_modes: ["ADDITIVE_BINNED_GAM"],
          historical_only_models: 1,
          provenance: { ...env, data_status: "DERIVED" },
        });
      }
      if (url.endsWith("/api/v2/provenance")) {
        return jsonResp(
          {
            registry_version: "2.2.0",
            dataset_version: "s6e11-v1",
            model_version: "nexus-cleanroom-v2.2",
            artifact_integrity: "VERIFIED",
            verified_count: 1,
            corrupted_count: 0,
            missing_count: 0,
            is_stale: false,
            stale_reason: null,
            capabilities: [],
            artifacts: [
              {
                path: "nexus/artifacts/bundle/manifest.json",
                group: "clean_room",
                expected_sha256: "b".repeat(64),
                actual_sha256: "b".repeat(64),
                bytes: 2048,
                rows: null,
                status: "VERIFIED",
                modified_at: "2026-11-30T12:00:00Z",
                description: "Manifest",
              },
            ],
            provenance: env,
          },
          200,
          "REAL",
        );
      }
      if (url.endsWith("/api/v2/governance/data-quality")) {
        return jsonResp(
          {
            live_checks: [
              {
                check_id: "LIVE_SHA256_ARTIFACTS",
                scope: "clean_room_bundle",
                status: "PASS",
                metric_value: "1/1 verified",
                threshold: "100%",
                sample_count: 1,
                detail: "All hashes verified",
                is_live_computation: true,
              },
            ],
            historical_benchmarks: {
              classification: "HISTORICAL_BENCHMARK_SUMMARY",
              is_live_scan: false,
              measured_at: "2026-10-01",
              disclosure: "Frozen competition reference only.",
            },
            feature_coverage: { reference_features: ["TransactionAmt"] },
            provenance: env,
          },
          200,
          "REAL",
        );
      }
      if (url.endsWith("/api/v2/data-quality/validate")) {
        return jsonResp({
          record_count: 2,
          exact_duplicate_rows: 0,
          known_features_matched: 1,
          unknown_features: [],
          sample_size_warning: null,
          features: [
            {
              feature: "TransactionAmt",
              present_count: 2,
              missing_count: 0,
              missing_rate: 0,
              type_mismatch_count: 0,
              out_of_range_count: 0,
              observed_min: 1.5,
              observed_max: 4.0,
              expected_min: 0,
              expected_max: 25000,
              psi_vs_reference_bins: 0.0123,
              drift_status: "OK",
            },
          ],
          provenance: { ...env, data_status: "DERIVED" },
        });
      }
      if (url.endsWith("/api/v2/score")) {
        const body = init?.body ? JSON.parse(String(init.body)) : {};
        if (body.mode === "FULL_ENSEMBLE") {
          return jsonResp(
            { detail: { code: "MODEL_MODE_UNAVAILABLE", message: "FULL_ENSEMBLE checkpoints unavailable." } },
            503,
            "UNAVAILABLE",
          );
        }
        return jsonResp(
          {
            prediction_id: "pred-v2-clean-123",
            mode: "ADDITIVE_BINNED_GAM",
            model_version: "gam-v1",
            fraud_probability: 0.1842,
            calibrated: true,
            risk_category: "MODERATE",
            percentile: 82.5,
            data_status: "SIMULATED",
            explanation_available: true,
            contributions: [{ feature: "TransactionAmt", bin: "B1", logit: 0.25 }],
            approximation_oof_auc: 0.942682,
            slot1_reference_oof_auc: 0.949422,
            limitations: ["Additive GAM only."],
            provenance: { ...env, data_status: "SIMULATED" },
          },
          200,
          "SIMULATED",
        );
      }
      if (url.includes("/api/v2/audit/predictions")) {
        return jsonResp(
          {
            storage_scope: "in_memory_ephemeral_session_only",
            max_entries: 250,
            total_recorded_lifetime: 1,
            entries: [
              {
                prediction_id: "pred-v2-clean-123",
                timestamp: "2026-11-30T12:01:00Z",
                requested_mode: "FULL_ENSEMBLE",
                executed_mode: null,
                model_version: "unavailable",
                validation_status: "REJECTED_MODE_UNAVAILABLE",
                fraud_probability: null,
                risk_category: "UNAVAILABLE",
                data_status: "UNAVAILABLE",
                explanation_available: false,
                latency_ms: 1.2,
              },
            ],
            persistence_warning: "Ephemeral session ring buffer only.",
            provenance: env,
          },
          200,
          "REAL",
        );
      }
      if (url.endsWith("/api/v2/governance/verification")) {
        return jsonResp({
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
            environment: { platform: "linux", python_version: "3.13" },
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
            workbench_api: null,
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
              gate_id: "scientific_integrity",
              area: "Scientific Integrity (4B)",
              status: "PASS",
              summary: "30 exact, 5 rounding, 1 openly documented discrepancy.",
              blocking_detail: "Documented in discrepancies[].",
            },
          ],
          provenance: env,
        });
      }
      return new Response("Not found", { status: 404 });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Runtime Telemetry, Provenance/i)).toBeTruthy();
    });
    expect(screen.getByText(/FULL_ENSEMBLE: UNAVAILABLE/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Governance$/i }));
    await waitFor(() => {
      expect(screen.getAllByText(/Slot 1 Meta-Ensemble/i).length).toBeGreaterThanOrEqual(1);
    });
    expect(calledUrls.some((u) => u.includes("/api/v2/governance/verification"))).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: /Phase 4 Audit & Benchmarks/i }));
    await waitFor(() => {
      expect(screen.getByText(/Phase 4B Independent Scientific Reproducibility Audit/i)).toBeTruthy();
      expect(screen.getByText(/DISABLED_OPTION_A1/i)).toBeTruthy();
      expect(screen.getByText(/0\.98333 vs reported 0\.982247/i)).toBeTruthy();
      expect(screen.getByText(/167\.26 MiB/i)).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Quality$/i }));
    await waitFor(() => {
      expect(screen.getByText(/LIVE_SHA256_ARTIFACTS/i)).toBeTruthy();
      expect(screen.getByText(/HISTORICAL_BENCHMARK_SUMMARY/i)).toBeTruthy();
    });
    fireEvent.click(screen.getByRole("button", { name: /Run Batch Check/i }));
    await waitFor(() => {
      expect(screen.getByText(/Exact duplicates: 0/i)).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Simulator$/i }));
    await waitFor(() => {
      expect(screen.getByText(/0\.184200/)).toBeTruthy();
    });
    fireEvent.click(screen.getByRole("button", { name: /FULL_ENSEMBLE \[UNAVAILABLE\]/i }));
    await waitFor(() => {
      expect(screen.getByText(/MODEL_MODE_UNAVAILABLE/i)).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Audit$/i }));
    await waitFor(() => {
      expect(screen.getByText(/in_memory_ephemeral_session_only/i)).toBeTruthy();
      expect(screen.getByText(/REJECTED_MODE_UNAVAILABLE/i)).toBeTruthy();
    });
  });

  it("retries transient 502 wake responses with waking notice while never retrying 503 MODEL_MODE_UNAVAILABLE", async () => {
    const events: boolean[] = [];
    const unsub = subscribeWakeStatus((s) => events.push(s.waking));
    let calls = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      calls += 1;
      if ((init?.method ?? "GET").toUpperCase() === "POST") {
        return new Response(JSON.stringify({ detail: { code: "MODEL_MODE_UNAVAILABLE" } }), { status: 503 });
      }
      if (calls === 1) {
        return new Response("Bad Gateway", { status: 502 });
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
    unsub();
  });
});
