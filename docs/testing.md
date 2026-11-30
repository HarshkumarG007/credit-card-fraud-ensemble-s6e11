# Testing — Data, Leakage, Model, Reproducibility and Submission Checks

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v3 · 2026-11-29 · documents all `D`, `L`, `M`, `R`, `S` checks, frozen `v2.0.0-nexus` (`18/18` pytest), and full `nexus-v2.1` verification suite (`28/28` pytest [`5` CI-safe ML + `11` CI-safe workbench + `12` local data/artifact], `tsc/vite`, Vitest, Playwright Desktop+Mobile, CI `docker-smoke`)
- **Related:** [rules.md](rules.md) · [methodology.md](methodology.md) · [architecture.md](architecture.md) · [deployment.md](deployment.md) · [task.md](task.md)

---

## 1. Testing Strategy

Automated verification protects against three critical failure modes in Kaggle tabular pipelines:
1. **Leakage (`L-checks`):** Target-encoding contamination across fold/validation ordering or random-label signal retention.
2. **Misalignment & Bound Violations (`S-checks` & `D-checks`):** Wrong ID mapping, duplicate IDs, NaNs/Infs, constant scores, or schema drift.
3. **CI Regressions:** Broken imports or GPU library coupling (`catboost`, `xgboost`, `torch`) on headless CI runners lacking competition CSVs.

## 2. Check Catalog Status (`D`, `L`, `M`, `R`, `S` — All Passed)

| Layer | IDs | Verified Evidence |
|---|---|---|
| **Data** | `D-01..D-06` | `train` `(699960, 26)`, `test` `(299984, 25)`, `sample_sub` `(299984, 2)`; zero NaNs; disjoint unique IDs; zero unseen test categories; SHA-256 hashes recorded in `data_card.md §6`. |
| **Leakage & CV** | `L-01..L-07` | Canonical `StratifiedKFold(5,42)` partitions `train` cleanly; zero duplicates (`L-06`); `Adv AUC = 0.500631` (`L-07`); View B/C/D/D+/E fold transforms achieve **`max \|va1 - va2\| = 0.00e+00`** under validation permutation (`L-04`); permuted-label `_smoothed_woe_te` collapses to noise (`std < 0.35`, null `σ = 0.002693`). |
| **Model & Blend** | `M-01..M05` | All `45` OOF arrays `(699960,)` & `pred` arrays `(299984,)` finite in `[0, 1]`; `Slot 1 ROC-AUC = 0.949422` > `lgb_vd_3seed = 0.948878` > `baseline = 0.945729`; `PR-AUC = 0.526712 > 0.524819 > 10 * prior`; `Brier = 0.010799`. |
| **Reproducibility** | `R-01..R-03` | Deterministic seeds `42/2026/777`; `src/evaluate_imbalanced.py` deterministically reconstructs Slot 1 OOF AUC (`0.949422`) from `39` kept arrays (`22.68s`); `requirements.txt` & `architecture.md` capture full stack. |
| **Submission Gate** | `S-01..S-07` | Implemented in `src/utils.py::validate_submission()`; verified on `submission.csv`, `submission_rank_blend.csv`, `submission_safe_blend.csv`; Slot 1 vs Slot 2 Spearman concordance **`r = 0.999283 > 0.990`**. |

## 3. Automated Test Suite (`tests/test_pipeline.py`)

Configured via `pyproject.toml` (`pythonpath = ["src"]`, custom marker `requires_kaggle_data`):

### CI-Safe Tests (`5` tests — `-m "not requires_kaggle_data"`, run in `.github/workflows/ci.yml`)
1. `test_baseline_uses_shared_validate_submission_and_clean_artifacts` — confirms `src/baseline.py` imports shared `validate_submission()` from `src/utils.py`, confirms zero `catboost_info/` root directory, zero stale `oof/baseline_lgb_metrics.json`, and existence of `reports/baseline_metrics.json`.
2. `test_smoothed_woe_te_label_shuffle_null` — asserts `_smoothed_woe_te` on randomly permuted labels keeps output `std < 0.35`.
3. `test_core_woe_te_permutation_invariance_synthetic` — CI-safe synthetic check proving zero validation-permutation drift (`max |tr1 - tr2| == 0.0`, `max |va1 - va2| == 0.0`) and finite bounds without reading competition CSVs or importing CatBoost.
4. `test_imbalanced_diagnostics_artifact_sanity` — verifies [reports/final_imbalanced_diagnostics.json](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/final_imbalanced_diagnostics.json) (`roc_auc`, `pr_auc > 10 * base_rate`, `brier < 0.015`, exact Confusion Matrix sum `699,960`).
5. `test_kaggle_notebook_structure_and_syntax` — validates `notebooks/s6e11_final_pipeline.ipynb` via `nbformat.validate()`, `ast.parse()` across all 6 code cells, and required Kaggle input/oracle/validation hooks.

### Full Local Data & Submission Tests (`4` tests — `@pytest.mark.requires_kaggle_data`)
6. `test_raw_dataset_schema_and_counts` — verifies `(699960, 26)` train, `(299984, 25)` test, `(299984, 2)` sample_submission, zero missing values, disjoint unique IDs, binary target `{0, 1}`, and zero unseen test categories.
7. `test_submissions_schema_alignment_and_bounds` — validates `submission.csv`, `submission_rank_blend.csv`, and `submission_safe_blend.csv` (exact `id` match, `[0, 1]` finite bounds, `std > 0.05`, `> 10,000` unique values) plus negative assertion catching `1.5` out-of-range corruption via `validate_submission()`.
8. `test_slot1_vs_slot2_concordance` — asserts Spearman rank correlation `r > 0.990` between Slot 1 (`submission.csv`) and Slot 2 (`submission_rank_blend.csv`).
9. `test_view_d_and_view_e_zero_leakage_fixture` — builds a balanced `1,200`-row subsample fixture (`240` pos / `960` neg) preserving codebook/oracle schema, defers `build_view_d`/`build_view_e` imports inside the test body (`3a864bc`), verifies exact widths (`134` View D / `143` View E), zero train/val permutation drift (`max diff == 0.0`), and full finiteness.

## 4. Label-Permutation & Failure Triage Notes

- **Permutation Check (`L-03`):** Permuting labels before inner-OOF encoding confirms AUC collapses near `0.50` within `3 * σ_null` (`σ_null = 0.002693`).
- **CI Root-Cause Resolution (`3a864bc`):** CI Run `#1` failed collection with `ModuleNotFoundError: No module named 'catboost'` because module-level `tests/test_pipeline.py` imported `build_view_d` -> `tune_view_d_fold0` -> `catboost`. Resolved cleanly via lazy import inside `eval_fold0_catboost()`, deferring View imports inside `test_view_d_and_view_e_zero_leakage_fixture()`, and adding `pythonpath = ["src"]`.
- **Verification Cadence:** Run `python -m pytest -v tests/test_pipeline.py tests/test_workbench.py` locally (`28/28` on `nexus-v2.1`; `18/18` on `v2.0.0-nexus`), `python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py` (`5/5` CI-safe ML), `python -m pytest -v -m "not requires_workbench_artifacts" tests/test_workbench.py` (`11/11` CI-safe workbench), `npm --prefix frontend run build && npm --prefix frontend test`, and `python tests/e2e_nexus_playwright.py` before pushing any commit.

## 5. Stage A & Stage B Workbench Verification Summary

1. **Backend & Surrogate Verification (`tests/test_workbench.py` — `19` total tests on `nexus-v2.1`: `11` CI-safe + `8` artifact-backed; `9` total on frozen `v2.0.0-nexus`: `5` CI-safe + `4` artifact-backed):**
   - `test_excavation_artifacts_and_sqlite_schema`: Verifies `reports/deep_excavation.json`, `statistical_tests.json`, `discovery_registry.json`, unified DuckDB tables (`workbench.duckdb`, `22` tables in v2.1), `experiments_autopsy` (`64` rows), `error_subgroups_audit` (`20` rows), and legacy SQLite compatibility metadata (`7` tables).
   - `test_api_analytics_endpoints_clean_and_aggregate_only`: Exercises `/api/health`, `/api/overview`, `/api/spatial`, `/api/eda`, `/api/archetypes`, `/api/forensics-xai`, `/api/discoveries*`, `/api/research/cube`, `/api/experiments*`, `/api/research/robustness-ale`, `/api/counterfactual/validation`, `/api/export/report`, and `/api/simulate-threshold`; asserts `raw_data_exposed=False`.
   - `test_surrogate_scoring_and_strict_bounds`: Validates `POST /api/score` `[Synthetic Simulation]` tagging, finite risk probabilities, TreeSHAP top-contributor output, and Pydantic `422` rejection on invalid categorical/out-of-range inputs.
   - `test_surrogate_bspline_reconstruction_matches_sklearn`: Proves our pure-NumPy pickle-free Cox-de Boor B-Spline evaluator matches scikit-learn `SplineTransformer` within `< 1e-10` numerical tolerance.
2. **Frontend Build & UI Tests (`frontend/`):**
   - `tsc && vite build` compiles all `8` views (`Env 00..07`) and `CameraPresetControls` lazy-split WebGL chunks cleanly (`2,969` Vite modules, zero TypeScript errors).
   - `frontend/src/App.test.tsx` (`Vitest` + `@testing-library/react`, `1/1` passing) verifies initial data hydration, badge rendering, Env 07 Experiment Autopsy rendering, Env 03 Codebook Point-Mass Inspector, Env 05 Six-Family Rescue Matrix, and interactive navigation across environments (jsdom `HTMLCanvasElement.prototype.getContext` stderr warnings are expected Plotly/jsdom noise without affecting test pass status).
3. **Security, Handle Redaction & Same-Command HTTP Probe:**
   - Automated audit confirms `0` occurrences of personal Kaggle handle across `src/`, `backend/`, `frontend/src/`, `docs/`, `reports/`, `tests/`, `notebooks/`, and `README.md`; verifies `92` `oof/*.npy` and `6` `submissions/*.csv` remain untouched.

## 6. NEXUS Workbench, DuckDB OLAP, Counterfactual, Production & Playwright E2E Verification (`nexus-v2.1` M1–M5)

1. **CI-Safe Workbench Security, Contract & Research Suite (`pytest -m "not requires_workbench_artifacts"` — `11/11` passing in `.github/workflows/ci.yml` `workbench-verify`):**
   - **Core & Security (`5` from v2.0.0):** `test_ci_discovery_registry_epistemic_integrity` (`12` records: `6` Validated, `2` Exploratory, `3` Rejected, `1` Inconclusive + `15` BH-FDR tests), `test_ci_pydantic_contracts_and_device_literal` (`extra="forbid"`, `DeviceTypeLiteral`, `CounterfactualRecourseRequest` bounds), `test_ci_security_headers_and_optional_api_key_gate` (`nosniff`, `DENY`, `no-store`, global `401` on protected `/api/*`), `test_ci_rate_limiter_enforces_limit`, `test_ci_rate_limiter_deterministic_eviction_and_bound`.
   - **v2.1 M1–M5 CI-Safe Additions (`6`):**
     - `test_ci_experiment_autopsy_normalization_and_provenance` (`64` normalized records, `aug_orig_20k_append -0.000220` Rejected, `+GroupB_risk_interactions -0.000371`, `sparse_ohe_lr 0.937965` Failed alternative, `Block_D_3Way_4Way_TE` `fold0_probe`).
     - `test_ci_counterfactual_constraints_and_security_policy` (enforces `HARD_IMMUTABLE_FEATURES` & `AUTH_SECURITY_RANK` monotonic step-up).
     - `test_ci_batch_sweep_contract_validation` (`BatchSweepRequest` max `100` items, mismatched labels `ValidationError`).
     - `test_ci_prometheus_metrics_exposition_and_cardinality` (`GET /api/metrics` Prometheus 0.0.4 exposition & bounded route-template cardinality — unmatched URLs never create unbounded series).
     - `test_ci_redis_shared_rate_limiter_across_workers` (live stdlib RESP2 mock TCP server validating atomic shared counters across 2 limiter instances + failover `redis-degraded-memory-fallback` vs `NEXUS_REDIS_FAIL_CLOSED=1` `429`).
     - `test_ci_milestone5_codebook_and_family_contracts` (`_bh_fdr` monotonicity invariant + `CodebookInspectorResponse`/`FamilyRescueMatrixResponse` validation).
2. **Artifact-Backed Workbench Integration Tests (`@pytest.mark.requires_workbench_artifacts` — `8/8` passing locally):**
   - Includes `test_excavation_artifacts_and_sqlite_schema`, `test_api_analytics_endpoints_clean_and_aggregate_only`, `test_surrogate_scoring_and_strict_bounds`, `test_surrogate_bspline_reconstruction_matches_sklearn`, plus v2.1 additions:
     - `test_counterfactual_recourse_live_surrogate` (`POST /api/counterfactual` live `SurrogateEngine` beam search, immutability/monotonic auth checks, batch-vs-single parity `< 1e-6`, Safe Harbor `already_below_threshold=True`).
     - `test_batch_surrogate_sweep_parity_and_telemetry` (`POST /api/score/sweep` 5-step sweep parity against `/api/score` `< 1e-6` + `nexus_surrogate_sweep_items_total` increment).
     - `test_multiworker_uvicorn_concurrent_serving` (spawns live 2-worker `uvicorn --workers 2` querying `/api/health`, `/api/research/cube`, `/api/experiments`, `/api/research/robustness-ale`, `/api/research/codebook`, `/api/research/family-rescue` concurrently).
     - `test_milestone5_codebook_and_family_rescue_endpoints` (verifies `/api/research/codebook` `9` summaries, `>= 100` point-masses all `>= 50` support, `velocity_score=0.0` `> 6.5%` share; `/api/research/family-rescue` `98` cells, `12` coverage summaries, `Neural-Emb` solo rescues `> 50`).
3. **Headless Chromium E2E Walkthrough (`tests/e2e_nexus_playwright.py`) & CI / Supply Chain Checks:**
   - Launches real `uvicorn backend.main:app` (`127.0.0.1:8000`) + `vite preview` (`127.0.0.1:4173`) over SwiftShader WebGL Chromium across **Desktop (`1440×900`)** and **Mobile (`390×844`)** covering Env 00 Entry, Env 01 Command Center, Env 02 Discoveries, **Env 07 Autopsy Lab** (Compare modal + Rejected filter + `-0.000220`), **Env 03 Data & DuckDB Lab** (Codebook Inspector `velocity_score` -> `Exact Zero Safe-Harbor`, Stress Simulator `2.50x Velocity`, `Gift Cards` OLAP slice), **Env 04 Archetypes** (Bivariate ALE + A2 centroid launch), **Env 06 Live Simulation** (`Solve Minimal Recourse` + `Path #1` + `Non-Causal Caveat:`, `Run Sensitivity Sweep` `11 scenarios`, `GET /api/metrics`, `Safe Harbor < 5%`), and **Env 05 Ensemble & ROI** (`Six-Family` rescue matrix `Solo TPs: 113` + `FP Cleared by Challenger` + live ROI slider) with **0 console errors, 0 uncaught page errors, 0 HTTP >= 400 responses**.
   - CI `.github/workflows/ci.yml` adds `docker-smoke` (`docker compose config --quiet`, `--profile scaled config --quiet`, building both images & checking proxied `127.0.0.1:4173/api/health`).
   - Supply-chain & frozen `v2.0.0-nexus` audits (`pip check`, `npm audit --omit=dev`, `docker compose up` `ReadonlyRootfs=true` + auth audit) executed cleanly prior to tagging `c2d506e`.

## 7. Clean-Room NEXUS Verification Suite (`nexus/`, N0–N3)

1. **Contract, Security, Guard, API & Honesty Pytest (`nexus/tests/`, `33/33` passing):**
   - `test_contracts.py` (`5`): Draft 2020-12 meta-schema validation across manifest + discovery + `20` table schemas (`n >= 50` enforced on all cell tables), OpenAPI `3.1` 22-path completeness, mock bundle gate check, discovery projection.
   - `test_protected_paths.py` (`8`): Enforces working-tree immutability of competition paths, committed allowlist deltas, AST block of `src.*`/`backend.*` imports, and zero `playground-series-s6e11` literal references inside `nexus/api/`, `nexus/mock/`, `nexus/web/`.
   - `test_export_gate.py` (`9`): Missing manifest, forbidden keys (`id`), `n < 50`, unlisted files, tampered SHA-256 hash, causal wording (`Q10`), decimal precision `> 6`.
   - `test_web_honesty.py` (`2`): Static `Q11` lint forbidding misleading real-time terms (`live`, `real-time`, `analyzing`) and enforcing `SIMULATION` + `association, not causation` disclaimers.
   - `test_api_contract.py` & `test_api_security.py` (`9`): OpenAPI `1:1` path+method parity (`22` routes), ETag `304`, all analytical GETs, `POST /simulate` `SIMULATION` & bounds (`422`), `POST /report/export` Markdown, fail-closed tamper/missing (`BundleIntegrityError` & `503`), `20`-route crawl (`n >= 50`), `429`/`413` limits, and N3-6 latency (`startup = 225.44 ms`, warm `p50 = 1.66 ms`, `p95 = 2.87 ms < 100 ms`).
2. **Clean-Room Web Verification (`nexus/web/`):**
   - `npm --prefix nexus/web run check:react` (`react@19.3.1` single deduped copy), `npm --prefix nexus/web run build` (`1617` modules, `120.90 kB` gzip JS), `npm --prefix nexus/web test` (`2/2` Vitest across landing, design gallery, 2D SVG labs, simulator & export), `python -u nexus/web/e2e/n1_smoke.py` (Playwright Desktop `1440×900` + Mobile `390×844`, `0` errors), and `python -u nexus/web/e2e/n4_fullstack_mock.py` (live `uvicorn nexus.api.app.main:app` + Vite preview `?mode=api` Chromium E2E across `/api/v1/health`, `POST /api/v1/simulate`, and `POST /api/v1/report/export`).


## Security Hardening & E2E Verification (`2026-11-30`)

Expanded regression coverage added across `nexus/tests/security/`, `nexus/tests/contract/`, `nexus/tests/guard/`, `nexus/tests/research/test_common_stats.py`, `nexus/web/src/App.test.tsx`, `nexus/web/e2e/n1_smoke.py`, `nexus/web/e2e/n4_fullstack_mock.py`, and `nexus/web/e2e/n4b_real_bundle.py` (`58` pytest + `5` Vitest passing):

- **Export Gate Regressions:** Path traversal (`../`), mocked `is_symlink`, scientific notation (`1.234567e-05` vs `5.1e-05`), literal `NaN`/`Infinity`, 250+ depth JSON without `RecursionError`, `gate.passed: false`, duplicate keys, `manifest.discoveries` mismatch, `score_hist` `count=1`, global C0/`vbscript:`/`data:image/svg+xml`/`&#x3c;` HTML/XSS injection, `simulator` non-contiguous bins (`1e-7`) & mixed-type safety, `corr_matrix` `1e-7` symmetry, and `model_graph` vs `models` AUC mismatch.
- **API & ASGI Security Regressions:** Unicode/INT128 `cursor` fuzzing (`²`, `2^63` -> `422`), streamed chunked `413` without `Content-Length`, negative/vertical-tab `Content-Length` -> `400`, `CORSMiddleware` + CSP/cache headers across `400/413/429/404/405/500`, post-routing `304`, disabled `/docs`/`/redoc`/`/openapi.json`, sanitized `503`, `bool`/str/400-digit-int `OverflowError` (`422`) & strict POST duplicate JSON key rejection (`422 INVALID_JSON`), `\n`/dup rejection in `/report/export`, escaped `LIKE`, case-insensitive `/calibration`, multi-header XFF comma concatenation, threaded concurrency stress tests, OpenAPI `/features/{name}` + `/uncertainty` deep schema parity, `REQUIRED_TABLES`, `get_table()`/`query_dicts()` closed guards, and `SEC-` bundle leak guard.
- **N2 Clean-Room Statistical, Notebook & Container Gate (`test_common_stats.py` + `test_real_bundle_api.py`):** Verified BH-FDR monotonicity & bounds, Hanley-McNeil AUC SE/CI, deterministic stratified bootstrap CIs (`seed=42`), Haldane-Anscombe continuity stability, Cohen's `h` antisymmetry, `k_anonymize_cells` (`k >= 50`), `derive_blend_oof.py` zero outer-validation-label leakage (`max |diff| == 0.0` under fold-0 target permutation), 12-track `hypotheses.yaml` completeness, real gated bundle `nexus/artifacts/bundle/` serving (`Slot1 = 0.949421`, `45` models, `12` discoveries across all 4 rubric states, clean additive GAM `0.942682`), `nexus/notebooks/nexus_research_walkthrough.ipynb` syntax + clean isolation, and hardened read-only/cap-dropped `nexus/docker-compose.yml` policy checks.
- **Web Accessibility & State Regressions:** WCAG AA contrast (`>= 5.06:1` Light / `>= 6.43:1` Dark across `--nx-on-accent`, `#92400E`, `#FB7185`, synced in `tokens.ts`, plus Dark+Light Chromium DOM computed luminance audit `>= 4.5:1`), cleared `/report` preview on zero bookmarks & bookmark updates, `SimulatorView` full `apiResult` hydration + `AbortController` + dynamic `maxBin` clamping + dynamic `SimulationBanner` OOF AUC, `/lab/features` TreeSHAP (`T03`) attribution bars, `/lab/validity` covariate shift table, `/lab/models` dynamic edge list, `Discoveries` status-filter detail sync, `min-h-[44px]` on `Reset URL`, unknown route/discovery banners, and slider `nx-focus` rings.
- **Clean-Room WebGL2 Spatial UI & CI E2E Gate (`5/5` Vitest + 3 Chromium E2E Suites):** `npm --prefix nexus/web run check:react` (`react@19.3.1` deduped), `npm --prefix nexus/web run build` (`vite` manual chunks: `SpatialCanvases` `9.18 kB`, `mock-bundle` `231.45 kB`, max JS chunk `271.01 kB`, zero warnings), `npm --prefix nexus/web test` (**`5/5`** Vitest), `n1_smoke.py` (WebGL2 `<canvas data-spatial-scene="...">` rendering, ARIA camera presets `Isometric`/`Overhead`/`Side`/`Reset View`, `ArrowRight` orbit, `2D: WebGL Safe` SVG fallback swap, `<nav>`/`<main>` landmarks), `n4_fullstack_mock.py`, and `n4b_real_bundle.py` (real bundle `NEXUS_BUNDLE_DIR=nexus/artifacts/bundle` `?mode=api` asserting non-mock `API CONNECTED` badge, real `699,960`/`0.949421`, WebGL2 terrain & network, `T03` TreeSHAP, `T02` shift, real `/sim` GAM scoring + dynamic banner, `/report` export, Dark + Light WCAG AA DOM contrast, Desktop + Mobile `0` errors), orchestrated in CI via `.github/workflows/nexus.yml` (`e2e-playwright`, `playwright==1.65.2`).
