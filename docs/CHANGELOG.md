# CHANGELOG

All notable changes to **NEXUS // FRAUD INTELLIGENCE** are documented in this file.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) conventions and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased] — NEXUS v2.1 (nexus-v2.1)

> Branch: `nexus-v2.1` · Code complete at commit `7cb9639` (+ synchronized `docs/`) · Pending Phase 11 v2.0.0 publication & post-competition authorization
>
> v2.1 is purely additive — `v2.0.0-nexus` remains frozen independently on `nexus-workbench` at `c2d506e`.

---

### Documentation & Release Prep Sync (2026-11-29)
- Updated all 14 governance & architecture files in `docs/`, authored `docs/CHANGELOG.md`, `docs/v21_release_notes.md`, and `docs/phase11_publication_checklist.md` strictly verified against executed code, Parquet cubes, and test output.

### Milestone 5 — Spatial Experience (commit `7cb9639`, 2026-11-29)

#### Added
- **Codebook Point-Mass Inspector (Env 03 panel):** New script `src/research/compute_family_and_codebook.py` analyzing `9` numeric/integer features × top-20 canonical values across `699,960` train & `20,000` orig rows (`138` point-mass records, Wilson 95% CIs, BH-FDR corrected 2×2 χ² tests where `40/138` have `q < 0.05`).
  - `MIN_PRIVACY_SUPPORT = 50` enforced globally (no group `< 50` rows exposed).
  - Tag classification (`_classify_point_mass_tag`): `Exact Zero Safe-Harbor`, `Canonical Integer Anchor`, `Synth Pool Amplified Spike`, `Low-Risk Harbor Spike`, `High-Risk Spike`, `.99 Retail Pricing Anchor`, `Neutral Codebook Point-Mass`.
  - Real findings: `velocity_score = 0.0` (`48,499` rows, `6.9288%` share, `0.0392%` fraud rate, `q = 5.19e-184`) → **Exact Zero Safe-Harbor**; `cvv_retry_count = 0` (`642,088` rows, `91.7321%`, `0.93%` fraud) → Neutral Codebook Point-Mass; `cvv_retry_count = 2` (`1,905` rows, `0.2722%`, `41.7323%` fraud rate vs `16.14%` orig) → **Canonical Integer Anchor**.
  - Added report `reports/family_and_codebook.json`, Parquet/DuckDB tables `codebook_feature_summaries` & `codebook_point_masses`, and `GET /api/research/codebook`.
- **Six-Family Directional Rescue/Conflict Matrix (Env 05 panel):** `7×7` directional anchor/challenger matrix across `Slot1_Ensemble` + 6 base families (`98` cells) and `2` queue regimes (`top_1_44_pct` `10,091` alerts, `top_1_00_pct` `7,000` alerts), plus `12` coverage summary rows (`family_coverage_summary`).
  - Metrics: `unique_solo_rescues`, `rescued_vs_lgb`, `cleared_fp_vs_lgb`, `spearman_r`, `residual_error_corr`, and `rank_blend_50_50_auc_delta_bps`.
  - Real findings (`top_1_44_pct`): `Neural-Emb` (`nn_emb_ve`) achieves **113 unique solo TPs**, rescues `287` TPs missed by `LightGBM`, and clears `921` LGB FPs; `TabM-PLE` `96 / 293 / 957`; `Spline-GAM` `41 / 222 / 699`; 6-family consensus `4,818` TPs; 6-family union **`6,181` TPs (`52.88%` recall)** of `11,689` positives.
  - Added `GET /api/research/family-rescue`.
- **Accessible 3D Camera Presets:** Added `frontend/src/components/three/CameraPresetControls.tsx` (`ThreeCameraRig` + `CameraPresetToolbar`, `role="toolbar"`, `aria-pressed`, `aria-live="polite"`, keyboard `[1–4]`/`R`/`+`/`-`/Arrow keys, `motionMode === "reduced"` instant-snap fallback) wired across all 4 Three.js canvases (`IntelligenceCoreCanvas`, `ModelDiversity3DCanvas`, `FeatureCopula3DCanvas` with dynamic `Focus Selected`, `ArchetypeLandscape3DCanvas`).
- **Docker Compose CI Smoke Job:** Added `docker-smoke` job in `.github/workflows/ci.yml` validating compose configs and Nginx/FastAPI `/api/health` bridge.
- Added `test_ci_milestone5_codebook_and_family_contracts` and `test_milestone5_codebook_and_family_rescue_endpoints`.

#### Verification
- `pytest 28/28` passed (`20.83s`; `5/5` CI-safe ML + `11/11` CI-safe workbench), Vitest `1/1`, Playwright E2E desktop (`1440×900`) + mobile (`390×844`) — 0 console/page/HTTP errors; `tsc && vite build` clean (`2,969` modules, `CameraPresetControls` lazy-split).

---

### Milestone 4 — Production Intelligence (commit `0c4295c`, 2026-11-29)

#### Added
- **Optional Shared Redis Sliding-Window Rate Limiter (`backend/rate_limit.py`):** Stdlib RESP2 TCP/TLS sorted-set sliding window activated via `NEXUS_REDIS_URL`; degrades to bounded in-memory LRU when `NEXUS_REDIS_FAIL_CLOSED=0` (default) or fails closed (`429`) when `NEXUS_REDIS_FAIL_CLOSED=1`.
- **Prometheus Telemetry Endpoint (`GET /api/metrics`, `backend/telemetry.py`):** Exposes bounded-cardinality counters, route latency histograms, surrogate score & sweep counts, and worker/DuckDB readiness (protected when `NEXUS_API_KEY` is set; zero transaction-level labels).
- **Vectorized Batch Surrogate Sweep (`POST /api/score/sweep`):** Evaluates up to **100** `TransactionSimulationInput` scenarios per request via `SurrogateEngine._predict_probs_batch()` (`11` scenarios dispatched from Sandbox UI sweep) with `is_surrogate_simulation: true` and threshold exceedance counts (`0.37622`, `0.26817`, `0.1656`).
- **Multi-Worker Verification:** Added optional `redis` `--profile scaled` service in `docker-compose.yml`, `NEXUS_WORKERS` configuration, and live 2-worker Uvicorn concurrency test `test_multiworker_uvicorn_concurrent_serving`.

---

### Milestone 3 — Research Visualization (commit `efc4dc1`, 2026-11-29)

#### Added
- **Second-Order Bivariate ALE Interaction Surfaces (Env 04):** Centered Apley-Zhu 2nd-order ALE in log-odds space over `8×8` quantile grids across `4` pairs (`mrs_x_vel`, `amt_x_mrs`, `vel_x_hrs`, `dist_x_vel`) on `20,000` Fold-0 held-out samples (`counts < 10` flagged sparse via `has_support=False`, non-causal caveat displayed).
- **Distribution-Shift Stress Simulator (Env 03):** `5` synthetic covariate/evasion/mix-shift scenarios (`mrs_inflation`, `velocity_burst`, `ticket_inflation`, `flag_evasion` 0%–100% VPN/IP flag masking, `regime_mix_shift` `Vel=0` mix surge) across `50,000` Fold-0 rows (`seed=42`, `3` surrogate families). Flag evasion 0% -> 100%: `Surrogate_Blend` ROC-AUC `0.951196 -> 0.940881` (`-0.010315`), PR-AUC `0.525542 -> 0.439337` (`-0.086205`), ECE-15 `0.000931 -> 0.001478` (`+0.000547`). Explicitly labeled synthetic stress, not observed drift.
- **Side-by-Side Experiment Comparison (Env 07):** `GET /api/experiments/compare` returning explicit `scope_mismatch_warning` when comparing mixed `5fold_oof` and `fold0_probe` runs.
- Added `src/research/compute_robustness_ale.py`, `reports/robustness_and_ale.json`, `GET /api/research/robustness-ale`, and `2` Parquet/DuckDB cubes (`18` tables).

---

### Milestone 2 — Scientific Validation (commit `168abd9`, 2026-11-29)

#### Added
- **Surrogate-vs-Slot-1 Discordance & Counterfactual Validation (`src/research/validate_counterfactuals.py`):** Full `699,960`-row approximation error analysis (`spearman_rho=0.982247`, `pearson_r=0.987695`, `mae=0.002988`) deriving the empirical local 5% false-clear safety bound **`0.1656`** (`10%` bound `0.1815` vs nominal F1-optimal `0.26817`).
- **Cohort Benchmarks (`n_cohort = 120`, 4 policies):** `100.0%` feasibility with `0` immutable violations and `0` security downgrades; cross-fold 5/5 unanimous agreement `90.83%–91.67%`; `conservative_margin_safe` (`85.0%–86.67%`).
- Added `reports/counterfactual_validation.json`, `GET /api/counterfactual/validation`, Env 06 M2 Validation Lab panel, and `2` Parquet/DuckDB cubes (`16` tables).

---

### Milestone 1 — Research Intelligence (commit `a2c7324`, 2026-11-29)

#### Added
- **Full DuckDB/Parquet Unification (`src/research/build_nexus_v21_olap.py`):** Migrated remaining SQLite/JSON runtime payloads into **`14`** unified read-only DuckDB/Parquet tables (`experiments_autopsy`, `error_subgroups_audit`, `ensembles_registry`, `fraud_archetypes`, `analytical_scalars`, `track_sections` added to `8` base cubes), eliminating runtime SQLite and monolithic `deep_excavation.json` reads.
- **Experiment Autopsy Lab (`Env 07`, `ExperimentAutopsyView.tsx`):** `64` normalized experiment records (`Hypothesis → Delta → Evidence → Decision`) + `20` residual audit subgroups + `GET /api/experiments`.
- **Constrained Counterfactual Recourse Solver (`backend/recourse_solver.py`, `POST /api/counterfactual`):** Vectorized beam search enforcing `HARD_IMMUTABLE_FEATURES` (`customer_age`, `card_age_months`, `prior_disputes`, `is_ai_generated_scam_attempt`), monotonic `AUTH_SECURITY_RANK` (never weakens `auth_method`), user locks, `is_surrogate_simulation: true`, `[Synthetic Simulation]`, and non-causal disclaimer.

---

## [2.0.0-nexus] — NEXUS v2.0.0 Release Candidate (commit `c2d506e`, branch `nexus-workbench`, 2026-11-29)

> Status: **FROZEN** — Annotated tag `v2.0.0-nexus` (`b9775292ffaa0949af87bb9363e79da25bd6a3fa`). Archive: `artifacts/nexus-workbench-release.zip` (`2,838,610` bytes, SHA-256: `239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b`). Competition deadline: `2026-11-30 23:59 UTC`. Phase 11 publication pending post-deadline authorization.

### Added
- **Full NEXUS Platform (`Phases 00–10D`):** `7` environments (`Env 00–06`), `8` Parquet/DuckDB OLAP cubes + read-only SQLite metadata, lazy-loaded Three.js R3F + GLSL scenes with `3D: Full / Motion: Reduced / 2D: WebGL Safe`, Dual Dark/Light themes.
- **Global `/api/*` API Key Gate (`NEXUS_API_KEY`):** Constant-time `hmac.compare_digest` returning `401` across all `/api/*` routes except `/api/health` and `OPTIONS`.
- **Bounded Deterministic LRU Rate Limiter:** `OrderedDict` sliding window (`NEXUS_RATE_LIMIT_MAX_CLIENTS=10000`) + trusted proxy CIDR `X-Forwarded-For` extraction (`NEXUS_TRUSTED_PROXIES`).
- **Hardened Docker Compose:** Non-root `nexus` user, `read_only: true` rootfs, `/tmp` tmpfs, `:ro` bind mounts, HTTP security headers.
- **12 Epistemic Discoveries (`DISC-01..12`):** `6 Validated`, `2 Exploratory` (`DISC-10`, `DISC-11`), `3 Rejected` (`DISC-02`, `DISC-03`, `DISC-09`), `1 Inconclusive` (`DISC-12`) across `15` BH-FDR statistical tests.
- **Pickle-Free `SurrogateEngine`:** `0.80 LightGBM + 0.20 Spline-GAM` (`0.948053` OOF ROC-AUC, `< 1e-10` B-spline parity) with live TreeSHAP waterfall.

### Verification
- `pytest 18/18` (`9` ML pipeline [`5` CI + `4` data] + `9` workbench [`5` CI + `4` artifact]), Vitest `1/1`, Playwright E2E desktop + mobile PASS, live Docker Compose + Nginx auth audit PASS.

---

## [1.0.0] — Stage A + Stage B Initial Foundation (`main` @ `a379233`, 2026-11-28)

### Added
- **Stage A — 12-Track Scientific Excavation (`src/deep_excavation.py`, `536.73s`):** Initial 9 discoveries `DISC-01..09`, `6` PNG figures (`assets/excavation_01..06.png`), `reports/deep_eda_report.md`, `notebooks/s6e11_deep_excavation.ipynb`.
- **Stage B — Initial Workbench:** Read-only SQLite store, FastAPI API, React/TS/Tailwind/Recharts 6-module SPA.

---

## [0.9.0] — Competition ML Pipeline Complete (`origin/main` @ `3a864bc`, 2026-11-28)

### Added
- **45-Model, 6-Family Ensemble:** `lgb_vd_3seed` (`0.948878`), `xgb_vd_3seed` (`0.948753`), `spline_gam_vd` (`0.948204`), `cat_vd_3seed` (`0.947628`), `nn_emb_ve` (`0.946834`), `tabm_ple` (`0.946589`).
- **Final Submissions:** Slot 1 `F1_Pruned_r0999_RankLogit_C0.10` (`0.949422` OOF ROC-AUC, Public LB `0.94960` `#1,700` peak / `0.94958` latest); Slot 2 `D_Nested_Rank_NM_AUC_ge_0.945` (`0.949371`); Safe `H` (`0.949131`).
- Feature Views `B -> C -> D (134) -> D+ (151) -> E (143)` all passing `max |va1 - va2| = 0.00e+00` permutation invariance.
- Self-contained Kaggle notebook `notebooks/s6e11_final_pipeline.ipynb`.

### Fixed
- CI compatibility (`3a864bc`): lazy `CatBoostClassifier` import inside `eval_fold0_catboost()`, deferred heavy imports inside data-gated tests, `pythonpath = ["src"]`.

### Verification
- `pytest 9/9` local, `5/5` CI-safe.

---

## [0.1.0] — Baseline (`1c4503d`, 2026-11-28)

### Added
- Initial pipeline: `baseline_lgb` (`0.945729`), shared `validate_submission()`, SHA-256 data hashes, `.github/workflows/ci.yml`, handle-redacted `assets/kaggle_leaderboard.png`.
