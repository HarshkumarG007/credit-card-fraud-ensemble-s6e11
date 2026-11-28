# Testing — Data, Leakage, Model, Reproducibility and Submission Checks

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v2 · 2026-11-28 · documents all `D`, `L`, `M`, `R`, `S` checks and the verified 9-test `tests/test_pipeline.py` suite (`9/9` local, `5/5` CI-safe after commit `3a864bc`)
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
- **Verification Cadence:** Run `python -m pytest -v tests/test_pipeline.py tests/test_workbench.py` locally (`13/13`), `python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py` (`5/5` CI-safe), and `npm --prefix frontend run build && npm --prefix frontend test` before pushing any commit.

## 5. Stage A & Stage B Workbench Verification Suite (`tests/test_workbench.py`, `frontend/`, Security Audit)

1. **Backend & Surrogate Verification (`tests/test_workbench.py` — `4/4` passing):**
   - `test_excavation_artifacts_and_sqlite_schema`: Verifies `reports/deep_excavation.json`, `statistical_tests.json`, `discovery_registry.json`, and all 7 SQLite tables (`metadata`, `models`, `ensembles`, `statistical_tests`, `discoveries`, `fraud_archetypes`, `operating_points`).
   - `test_api_analytics_endpoints_clean_and_aggregate_only`: Exercises `/api/health`, `/api/overview`, `/api/eda`, `/api/archetypes`, `/api/forensics-xai`, `/api/discoveries`, `/api/thresholds`, and `POST /api/simulate-threshold`; asserts aggregate-only privacy flags (`raw_data_exposed=False`).
   - `test_surrogate_scoring_and_strict_bounds`: Validates `POST /api/score` `[Synthetic Simulation]` tagging, finite risk probabilities, TreeSHAP top-contributor output, and Pydantic `422` rejection on invalid categorical/out-of-range inputs.
   - `test_surrogate_bspline_reconstruction_matches_sklearn`: Proves our pure-NumPy pickle-free Cox-de Boor B-Spline evaluator matches scikit-learn `SplineTransformer` within `< 1e-10` numerical tolerance.
2. **Frontend Build & UI Tests:**
   - `tsc && vite build` compiles all 6 views (`Executive`, `Explorer`, `Archetypes`, `Forensics`, `Decision`, `Sandbox`) cleanly with zero strict TypeScript errors.
   - `frontend/src/App.test.tsx` (`Vitest` + `@testing-library/react`, `1/1` passing) verifies initial data hydration, badge rendering, and interactive navigation across all 6 workbench views.
3. **Security, Handle Redaction & Same-Command HTTP Probe:**
   - Automated audit confirms `0` occurrences of personal Kaggle handle across `src/`, `backend/`, `frontend/src/`, `docs/`, `reports/`, `tests/`, `notebooks/`, and `README.md`; verifies `92` `oof/*.npy` and `6` `submissions/*.csv` remain untouched; confirms live Uvicorn `/api/health` responds cleanly.

## 6. NEXUS Workbench, DuckDB OLAP, Playwright E2E & Security Verification (Phases 02–10)

1. **Backend Integration & CI-Safe Security Suite (`tests/test_workbench.py` — `9` tests; `5` CI-safe + `4` artifact-backed):**
   - **CI-Safe (`-m "not requires_workbench_artifacts"` — `5` tests run in `.github/workflows/ci.yml`):** verifies [discovery_registry.json](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/discovery_registry.json) (`12` records: `6` Validated, `2` Exploratory, `3` Rejected, `1` Inconclusive) + BH-FDR ledger (`15` tests), Pydantic v2 `extra="forbid"` + synchronized `DeviceTypeLiteral`, HTTP security headers (`nosniff`, `DENY`, `no-store`) + global `/api/*` `X-NEXUS-API-Key` enforcement (`401` on all `13` data/inference endpoints, `200` on `/api/health`, `OPTIONS` allowed), XFF spoofing defense (`429` + `Retry-After`), and bounded `OrderedDict` LRU deterministic rate-limiter eviction (`test_ci_rate_limiter_deterministic_eviction_and_bound`).
   - **Full Workbench Integration (`@pytest.mark.requires_workbench_artifacts` — `4` tests):** verifies all `8` Parquet OLAP cubes (`artifacts/parquet/*.parquet`), read-only DuckDB (`workbench.duckdb`, `435` segment cubes) & SQLite (`workbench.db`), Bug #1 (`/api/simulate-threshold` cost/recovery math), Bug #2 (`/api/score` literal bounds), Export API (`md`/`json`/`csv`), and `< 1e-10` B-Spline equivalence.
2. **Production Build & Unit Suite (`frontend/`):**
   - `tsc && vite build` bundles lazy-loaded Three.js WebGL chunks, Plotly Cartesian, Recharts, Framer Motion, and GSAP cleanly with `0` external font CDN calls and live API metric provenance bindings.
   - `vitest run` verifies UI theme toggling, motion fallback, Discovery investigation focus, DuckDB Lab, Ensemble ROI, and Sandbox `[Synthetic Simulation]` rendering (`1/1` passed).
3. **Headless Chromium E2E Walkthrough (`tests/e2e_nexus_playwright.py`) & Supply Chain Audits:**
   - Launches real `uvicorn backend.main:app` (`127.0.0.1:8000`) + `vite preview` (`127.0.0.1:4173`) inside a self-contained runner over SwiftShader WebGL Chromium across **Desktop (`1440×900`)** and **Mobile (`390×844`)** with **0 console errors, 0 uncaught page errors, 0 HTTP >= 400 responses**.
   - `python -m pip check` (`0` broken dependencies), `npm --prefix frontend audit --omit=dev --audit-level=high` (`0` vulnerabilities), and live Docker Compose runtime verification (`docker compose config --quiet` + `docker compose up --build -d` over Docker `29.9.2`: `nexus-fraud-backend` healthy with `ReadonlyRootfs=true` & `User=nexus`, `:ro` volume write denial confirmed, Nginx proxy `127.0.0.1:4173/api/*` `200`, `NEXUS_API_KEY` `401` vs `200` enforcement, and clean restart recovery).
