# Project Context & Persistent Memory Log (`playground-series-s6e11`)

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v11 · last updated 2026-11-30 · **Phase 11 COMPLETE — `v2.0.0-nexus` tag + `nexus/dev` pushed to GitHub; NEXUS N5 (`be575e5`) — 58/58 pytest, 3×Playwright PASS, 32/32 legacy gates, 8/8 protected-paths, clean tree**
- **Related:** [task.md](task.md) · [decisions.md](decisions.md) · [rules.md](rules.md) · [PRD.md](PRD.md) · [methodology.md](methodology.md)

---

## 0. Session Start Checklist

1. Competition CSVs (`playground-series-s6e11/*.csv`) remain **strictly read-only**.
2. Do not mutate or overwrite `oof/*.npy` (`92` `.npy` files) or `submissions/*.csv`.
3. Never expose raw data rows or personal Kaggle handle in docs, notebooks, or screenshots (`ADR-016`).
4. Only `docs/` updates / `pytest` / clean repo hygiene occur without explicit new modeling approval.

## 1. Project Overview

Competitive tabular ML engineering pipeline for **Kaggle Playground Series — Season 6, Episode 11: Predicting Credit Card Fraud** (`699,960` train rows, `299,984` test rows, `24` features, `1.6700%` fraud base rate, zero missing values, zero duplicates, evaluated strictly on **ROC-AUC**).

## 2. Current Phase, Git & Best-Known Results

- **GitHub Repository:** `HarshkumarG007/credit-card-fraud-ensemble-s6e11`
  - `1c4503d`: Initial full pipeline, `README.md`, `tests/test_pipeline.py`, `notebooks/s6e11_final_pipeline.ipynb`, `.github/workflows/ci.yml`, masked `assets/kaggle_leaderboard.png`.
  - `3a864bc`: CI fix — lazy `CatBoostClassifier` import inside `src/tune_view_d_fold0.py::eval_fold0_catboost()`, deferred `build_view_d`/`build_view_e` imports inside `@pytest.mark.requires_kaggle_data` test body, added `pythonpath = ["src"]` to `pyproject.toml`, narrowed CI `py_compile` to CI-safe modules. (Local CI-equivalent check `pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py` passed `5/5` before push.)
  - `c2d506e`: **`v2.0.0-nexus` FROZEN** (`b9775292ffaa0949af87bb9363e79da25bd6a3fa`) — Stage B NEXUS hardening complete (Phases 00–10D); `pytest 18/18` (`5/5` ML CI + `5/5` workbench CI), Vitest `1/1`, Playwright PASS; `8` Parquet/DuckDB cubes + SQLite; release ZIP [artifacts/nexus-workbench-release.zip](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/artifacts/nexus-workbench-release.zip) (`2,838,610` bytes). Branch: `nexus-workbench`.
  - `a2c7324`: NEXUS v2.1 M1 — Full DuckDB/Parquet unification (`8` -> `14` Parquet tables; eliminated runtime SQLite & monolithic `deep_excavation.json`), Experiment Autopsy Lab (Env 07), Constrained Counterfactual Recourse Solver (`POST /api/counterfactual`). Branch: `nexus-v2.1`.
  - `168abd9`: NEXUS v2.1 M2 — `699,960`-row Surrogate-vs-Slot-1 discordance & counterfactual validation (`+2` Parquet tables -> `16`), conservative target `0.1656`, 5-fold surrogate concordance analysis.
  - `efc4dc1`: NEXUS v2.1 M3 — Bivariate ALE Second-Order Interaction Surfaces & 5-scenario Distribution-Shift Stress Simulator (`+2` Parquet tables -> `18`, `GET /api/research/robustness-ale`), Experiment Side-by-Side Comparison (`GET /api/experiments/compare`).
  - `0c4295c`: NEXUS v2.1 M4 — Optional Redis shared rate limiter (`NEXUS_REDIS_URL`), Prometheus telemetry (`GET /api/metrics`), batch surrogate sweep (`POST /api/score/sweep`, max `100`), multi-worker Uvicorn concurrent verification.
  - `7cb9639`: **NEXUS v2.1 M5** — Codebook Point-Mass Inspector (`GET /api/research/codebook`), Six-Family Rescue/Conflict Matrix (`GET /api/research/family-rescue`), `+4` Parquet tables (`22` total), Accessible 3D Camera Presets (`CameraPresetControls.tsx` across all 4 3D canvases), CI `docker-smoke` job.
  - `972caf0`: **NEXUS N5 UI** — T03 TreeSHAP `ShapRankingBars` (`/lab/features`), T02 covariate shift `DataTableToggle` (`/lab/validity`), dynamic `SimulationBanner` (`surrogateAuc` from API), WCAG AA DOM contrast audit in `n4b_real_bundle.py`. (`nexus/dev`)
  - `be575e5`: **NEXUS N5 Containers/Notebook** — `nexus_research_walkthrough.ipynb` (clean-room 5-cell), `Dockerfile.api`, `nexus/web/Dockerfile`, `nginx.conf`, `docker-compose.yml` (non-root, `read_only:true`, `cap_drop:[ALL]`), `nexus/README.md`. (`nexus/dev`) **← HEAD**
- **Phase 11 Publication (`2026-11-30`):** Tag `v2.0.0-nexus` → `c2d506e854dbfc7e225de16bafd9fdd70ec68d73` pushed to `origin`; `nexus/dev` branch (`be575e5`) pushed to `origin`; archive `2,838,610` bytes SHA-256 `239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b` verified.
- **Observed Public Leaderboard:** Best **`0.94960` (`V4`, `#1,825` Global at ~15h remaining, peaked `#1,700` earlier)** from Item 9 View D+ pruned (`0.949416` CV); **`V5` (`submission.csv`, Slot 1 `0.949422` CV)** scored **`0.94958`**; **`V7` (`submission_rank_blend.csv`, Slot 2 `0.949371` CV)** scored **`0.94939`**; **`V6` (`submission_safe_blend.csv`, Reserve `0.949131` CV)** scored **`0.94904`**. Manual **`2/2` selection of `V5 + V7` confirmed complete** ahead of `2026-11-30 23:59 UTC`.

| Metric / Slot | Identity | OOF ROC-AUC | LogLoss | PR-AUC | File |
|---|---|---:|---:|---:|---|
| **Final Slot 1 (Final A)** | `F1_Pruned_r0999_RankLogit_C0.10` (`39/45` deduped at `r<=0.999`) | **`0.949422`** (`0.949457 ± 0.003501`) | **`0.044623`** | **`0.526712`** (`31.54x`) | [submissions/submission.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission.csv) |
| **Final Slot 2 (Final B)** | `D_Nested_Rank_NM_AUC_ge_0.945` (`44/45`, non-negative, `nn` excl.) | **`0.949371`** | `—` | `—` | [submissions/submission_rank_blend.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission_rank_blend.csv) |
| **Safe Hedge Reserve** | `H_Nested_CrossFamily_Top1_RankLogit_NonNeg` (`6` families) | `0.949131` | `0.044730` | `—` | [submissions/submission_safe_blend.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission_safe_blend.csv) |
| **Best Single Model** | `lgb_vd_3seed` (`lgb_L3_vd`, seeds `42,2026,777`) | **`0.948878`** (`0.948952 ± 0.003376`) | `0.044712` | `0.524819` | `oof/oof_lgb_vd_3seed.npy` |
| **Baseline (Phase 1)** | `baseline_lgb` (`num_leaves=31`, raw `24`) | `0.945729` (`0.945773 ± 0.003633`) | `0.046159` | `—` | `oof/baseline_lgb_oof.npy` |
| **Concordance & Noise Floor** | Slot 1 vs Slot 2 Spearman `r = 0.999283`; Safe `r = 0.998305` | Noise floor $\varepsilon = 0.000073$ (`View D` `0.000002–0.000039`); $\delta_{\min} = 0.000073$ | — | — | `reports/item9_ensemble_results.json` |

## 3. Completed Milestones (Summary)

- **EDA & Shift Verification (`src/eda*.py`):** Zero missingness, zero 24-col duplicates, `Adv AUC = 0.500631`, all `PSI < 0.0001`, flat `id` fraud rate (`1.587%–1.734%`), zero/near-zero fraud zones (`merchant_risk_score < 13.1`, `velocity_score == 0`), discrete `customer_age` spikes, and `LR+LGBM` Fold-0 synergy (`0.944693`).
- **Discrete Codebook Discovery & View B -> C -> D -> D+ -> E (`src/probe_error_and_exact_te.py`, `src/build_view_*.py`):** Discovered all 9 numeric columns derive from finite discrete pools (`98.3%–100%` collision rate, `84.8%–100%` overlap with `credit_card_fraud_2026.csv`); built leak-free inner-OOF log-odds TEs verified at `0.00e+00` permutation diff (`View D 134 cols`, `View E 143 cols`).
- **6-Family 45-Model Zoo (`oof/`):** `LightGBM` (`L=2..4`), `XGBoost CUDA` (`lossguide L=4`), `CatBoost GPU` (`d=3..4`), `Spline-GAM LR`, calibrated Kaggle `T4 TabM` (`tabm_ple = 0.946589`, `tabm_plr = 0.945051`), and CPU `PyTorch EntityGatedResMLP` (`nn_emb_ve = 0.946834`, `+0.006232` over `nn`).
- **Phases 8–9 Hygiene, Diagnostics, Pytest & Portfolio Packaging:** Root cleanup (`catboost_info/`, stale `oof/baseline_lgb_metrics.json`), `validate_submission()` centralized in `src/utils.py`, [reports/final_imbalanced_diagnostics.json](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/final_imbalanced_diagnostics.json) (`Brier=0.010799`, `F1-opt=0.5152`), `tests/test_pipeline.py` (`9/9` locally; `5/5` CI-safe), [notebooks/s6e11_final_pipeline.ipynb](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/notebooks/s6e11_final_pipeline.ipynb), `README.md`, `assets/*.png`, and full 12-file `docs/` sync.
- **Stage A (12-Track Research Excavation Engine, `src/deep_excavation.py`):** Completed in `536.73s` (`<= 0.40 GiB` RSS); uncovered generative balance/copula/CVV shifts, `K=4` stealth vs high-ticket fraud archetypes (`IsoForest=0.8666`), exact 2×2×2 Haldane-Anscombe geo/category saturation (`ST-10 beta=-0.7964, z=-11.801`), `TabM PLE` `+156 bps` regime lead on `velocity==0`, `230` Spline-GAM FN rescues, `15` BH-FDR tests + `9` formal discovery records (`DISC-01..09`), [reports/deep_eda_report.md](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/deep_eda_report.md), [notebooks/s6e11_deep_excavation.ipynb](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/notebooks/s6e11_deep_excavation.ipynb), and `assets/excavation_01..06.png`.
- **Stage B NEXUS Hardening (`nexus-workbench`, Phases 00–10):** Codified root `AGENTS.md`, enforced `n_jobs=10` in `src/baseline.py`, synced `deep_eda_report.md` (`12` discoveries), `PRD.md`, `deployment.md`, and `security.md`, enforced global `/api/*` `X-NEXUS-API-Key` protection (`401` on all endpoints except `/api/health`/`OPTIONS`), upgraded `SlidingWindowRateLimiter` to `OrderedDict` bounded LRU (`NEXUS_RATE_LIMIT_MAX_CLIENTS=10000`, deterministic dormant eviction), validated `NEXUS_TRUSTED_PROXIES` + `NEXUS_CORS_ORIGINS`, hardened `Dockerfile.backend` + `.dockerignore` + `docker-compose.yml` (`ReadonlyRootfs=true`), expanded `.github/workflows/ci.yml` (`workbench-verify`), bound frontend metrics to live APIs, and passed Phase 10C full regression (`18/18` pytest, Playwright Desktop+Mobile, live Nginx+Docker auth audit). **Tag: `v2.0.0-nexus` @ `c2d506e` (FROZEN).**
- **NEXUS v2.1 (Milestones 1–5, `nexus-v2.1` branch, HEAD `7cb9639`):**
  - **M1 (`a2c7324`):** DuckDB/Parquet unification (`8` -> `14` Parquet tables, eliminating runtime SQLite & monolithic `deep_excavation.json`); Experiment Autopsy Lab (Env 07, `64` experiment records, `20` residual subgroups); Constrained Counterfactual Recourse Solver (`POST /api/counterfactual`).
  - **M2 (`168abd9`):** Full `699,960`-row Surrogate-vs-Slot-1 discordance audit & `120`-profile counterfactual stability/feasibility/minimality validation (`16` Parquet tables, `GET /api/counterfactual/validation`), deriving local 5% discordance target `0.1656`.
  - **M3 (`efc4dc1`):** Centered 2nd-order Bivariate ALE interaction surfaces (`4` pairs, `20,000` Fold-0 rows) & `5`-scenario Distribution-Shift Stress Simulator (`50,000` Fold-0 rows, `18` Parquet tables, `GET /api/research/robustness-ale`), plus scope-guarded Experiment Side-by-Side Comparison (`GET /api/experiments/compare`).
  - **M4 (`0c4295c`):** Optional Redis shared RESP2 rate limiter (`NEXUS_REDIS_URL`), Prometheus 0.0.4 telemetry (`GET /api/metrics`), vectorized 5-fold batch sweep (`POST /api/score/sweep`, max `100` scenarios), multi-worker Uvicorn verification.
  - **M5 (`7cb9639`):** Codebook Point-Mass Inspector (Env 03; `138` BH-FDR χ² records, `9` features, `MIN_PRIVACY_SUPPORT=50`; note peak RSS during full-OOF script logged `11.9 GiB`, warranting explicit `gc.collect()` monitoring against `11.5 GiB` guardrail); Six-Family Rescue/Conflict Matrix (Env 05; `98`-cell `7×7` matrix across `2` queue regimes); `22` total Parquet/DuckDB tables; Accessible 3D Camera Presets (`CameraPresetControls.tsx`, `role="toolbar"`, `aria-live`, `[1-4]/R/+/-/Arrow`, `reduced` instant-snap / `safe-2d` SVG fallback across all 4 canvases).
  - **Final verification (`nexus-v2.1`):** `pytest 28/28` (`5/5` CI-safe ML + `11/11` CI-safe workbench), `tsc && vite build` clean (`2,969` modules), Vitest `1/1`, Playwright E2E desktop (`1440×900`) + mobile (`390×844`) PASS (`0` console/page/HTTP errors).

## 4. Complete Benchmark Ledger (Key Experiments)

| Run / Experiment | Cols / Pool | Full 5-Fold OOF ROC-AUC | Key Insight |
| :--- | :---: | :---: | :--- |
| `baseline_lgb` (`leaves=31, lr=0.05`) | 24 | `0.945729` | Official baseline; `LogLoss=0.046159`, `25.7s` |
| `raw_leaves11` / `raw_leaves7` / `raw_leaves5` | 24 | `0.946906 -> 0.947318` | Monotonic gain (`+0.001589`) from shallow capacity |
| `+GroupA+B` -> `raw+E2_only` -> `anchor_lgb_raw_e2` | 48..67 -> 38 | `0.946947 -> 0.947509` | Rejected ratio bloat; inner-OOF WOE TEs won early wave |
| `raw_L4_b1024_cs045` (`lgb_L4_b1024`) | 24 | `0.948062` | Item 4 Winner (`LogLoss=0.045125`, `336.5s` saved) |
| `orig_aug_L4_b1024` (raw 20k orig rows in `X_tr`) | 25 | `0.947842` | Rejected (`-0.000220` vs `0.948062`, `keep_orig_train_aug=False`) |
| `cat_d3` / `xgb_d2` / `lgb_et` / `spline_gam` / `nn` | 24 / emb | `0.946426 / 0.945933 / 0.945842 / 0.945336 / 0.940602` | Item 5 diverse base zoo (`E_Nested_RankLogit = 0.948397`) |
| `lgb_view_b` / `xgb_view_b` / `spline_gam_view_b` / `cat_view_b` | 96 | `0.948115 / 0.948004 / 0.947032 / 0.946479` | View B + v1 orig oracle (`F1` 14 models `0.948868`, LB `0.94865`) |
| `lgb_vc` / `xgb_lg4_vc` / `cat_vc` -> `lgb_3seed` | 125 | `0.948227 / 0.948204 / 0.946766 -> 0.948310` | View C pruned + lossguide + 3-seed bagging |
| `tabm_ple` / `tabm_plr` (`calibrate_tabm.py`) | Kaggle T4 | **`0.946589` / `0.945051`** | Per-fold `rank_logit + brentq` calibration -> 24-model `0.948917` |
| Fold-0 Probe Blocks A–E (`probe_breakthrough_signals.py`) | +7..+36 | `0.946405 – 0.946658` | All `-0.000110` to `-0.000363` vs `0.946768` -> Rejected |
| `lgb_vd` / `xgb_lg4_vd` / `spline_gam_vd` / `cat_vd` | 134 | `0.948790 / 0.948701 / 0.948204 / 0.947354` | View D codebook TEs (`+0.001349` GAM; 28-model `0.949394`, LB `0.94941`) |
| `lgb_L3_vd` / `lgb_vdp` / `cat_vdp` / `cat_d3_vd` | 134 / 151 | `0.948823 / 0.948822 / 0.947438 / 0.947385` | Item 9 shallow L=3 & View D+ gains |
| **`lgb_vd_3seed`** / `xgb_vd_3seed` / `cat_vd_3seed` | 134 / 151 | **`0.948878`** / `0.948753` / `0.947628` | **#1 Single Model** (`lgb_vd_3seed`); 32/38 `E_Pruned = 0.949416` (**LB `0.94960` `#1,700`**) |
| `orig_lgb_stump` / `orig_cat_d2` / `orig_spline_gam` | 24 / 295 | `0.942901` (`0.933789` transfer) | View E upgraded shallow oracles (`38.7s`) |
| `lgb_ve` / `xgb_lg4_ve` / `lgb_stump_ve` / `cat_ve_3seed` | 143 | `0.948763 / 0.948539 / 0.948496 / 0.947545` | View E (`143` cols, 6 exact 2-way TEs `m=15`) |
| **`nn_emb_ve`** (`EntityGatedResMLP`, CPU 10T) | 143+emb | **`0.946834`** | `+0.006232` over `nn` (`LL=0.047069`, `645.9s`, `+0.07758` weight in Slot 1) |
| `H_Nested_CrossFamily_Top1_RankLogit_NonNeg` | 6 families | `0.949131` | 6-family convex (`submissions/submission_safe_blend.csv`) |
| `D_Nested_Rank_NM_AUC_ge_0.945` | 44/45 | `0.949371` | **Recommended Slot 2** (`submissions/submission_rank_blend.csv`) |
| **`F1_Pruned_r0999_RankLogit_C0.10`** | 39/45 | **`0.949422`** | **Recommended Slot 1** (`submissions/submission.csv`, **LB `0.94958`**) |

## 5. Key Environment & Implementation Details

- **Hardware & Runtime:** Windows host, `24` logical CPUs (`15.73 GiB` RAM, guarded `< 11.5 GiB` via `float32` + `gc.collect()`), `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188 MiB`). Concurrency policy: max `1` GPU worker (`gpu_ram_part=0.75`) + `10` CPU threads.
- **Exact Versions:** Python `3.13.5`, `numpy 2.2.4`, `pandas 2.3.3`, `scipy 1.15.2`, `scikit-learn 1.6.1`, `lightgbm 4.6.0`, `xgboost 3.0.5`, `catboost 1.2.8`, `torch 2.8.0+cpu`, `matplotlib 3.10.6`, `seaborn 0.13.2`, `nbformat 5.10.4`, `pytest 9.1.1`, `psutil 7.0.0`.
- **Entry Points:** `src/baseline.py`, `src/train_orig_oracle_v2.py`, `src/build_view_{b,c,d,d_plus,e}.py`, `src/train_nn_emb_ve.py`, `src/ensemble.py`, `src/evaluate_imbalanced.py`.

## 6. Known Issues, Bugs Resolved & Architectural Changes Log

| Date | Symptom / Change | Root Cause / Reason | Resolution / Impact | Test / Check |
|---|---|---|---|---|
| 2026-11-28 | `bool` `np.percentile` TypeError in `eda.py` | Bool columns passed to numeric rounding | Cast booleans to `np.float64` / `int8` | Verified in `eda.py` |
| 2026-11-28 | Slow inner-CV string groupby TE (`~50s/fold`) | Pandas object groupby overhead | Vectorized `pd.factorize` / `np.bincount` in `features.py` | `< 1s/fold` |
| 2026-11-28 | Stale `oof/baseline_lgb_metrics.json` & root `catboost_info/` | Unsynced baseline summary & CatBoost root folder | Deleted stale JSON + routed `cb_dir` to `reports/` | `test_baseline_uses_shared_validate_submission_and_clean_artifacts` |
| 2026-11-28 | Duplicated `validate_submission()` in `baseline.py` | Copy-pasted validator helper | Refactored to import shared helper from `src/utils.py` | Same unit test |
| 2026-11-28 | Test assertion assumed wrong `PR-AUC > 0.70` | Unrealistic threshold for `1.67%` fraud rate | Corrected to `s1["pr_auc"] > single["pr_auc"] > 10 * base_rate` | `test_imbalanced_diagnostics_artifact_sanity` |
| 2026-11-28 | GitHub CI `#1` `ModuleNotFoundError: catboost` | `test_pipeline.py` imported `build_view_d` -> `tune_view_d_fold0` -> top-level `CatBoostClassifier` | Lazy catboost import inside `eval_fold0_catboost()`, deferred heavy view imports inside test body, `pythonpath = ["src"]` (`3a864bc`) | Local `-m "not requires_kaggle_data"` `5/5` passed |
| 2026-11-28 | Personal Kaggle handle visible in screenshot & draft docs | User privacy request (`ADR-016`) | Redacted `assets/kaggle_leaderboard.png` and scrubbed literal handle across `docs/` | `Select-String` zero matches |
| 2026-11-29 | Track 6 L-BFGS interaction GLM gave wrong sign on `No Auth x cvv >= 2` | L-BFGS early stopping on unbalanced 4th cell (`n_11=404 << n_00=631,374`) | Replaced with exact closed-form 2×2×2 Haldane-Anscombe MLE in `track_archetypes_forensics.py`; updated `ST-10`/`ST-11`/`DISC-05` + plots `05`/`06` | Exact sign parity & `13/13` pytest |
| 2026-11-29 | Pre-NEXUS ROI schema & `device_type` mismatch | Extra-key mismatch ignored `review_cost_usd` & `DeviceTypeLiteral` used non-dataset labels (`MacBook`, `Desktop`) | Synchronized `ThresholdSimulationRequest` (`manual_review_cost_usd`, `recovery_rate`, `extra="forbid"`) & `DeviceTypeLiteral` in `backend/schemas.py` | `tests/test_workbench.py` (`422` + sensitivity assertions) |
| 2026-11-29 | Air-gapped headless errors / Vitest `ScrollTrigger.matchMedia` | External Google Fonts CDN failed DNS in offline sandbox; GSAP `ScrollTrigger` crashed jsdom without `window.matchMedia` | Removed external CDN `<link>` tags in `frontend/index.html`; removed `ScrollTrigger` below-fold opacity trap + guarded `matchMedia` in `CinematicEntryView.tsx` | Vitest `1/1` & Playwright E2E `0 console errors` |
| 2026-11-29 | Same-ms Redis ZSET key collision across multi-worker limiters | `RedisSlidingWindowRateLimiter` nonces started at `_seq=1` per instance without a worker/instance token (`{now_ms}:{_seq}`) | Added per-instance `uuid.uuid4().hex[:8]` prefix in `backend/rate_limit.py::_next_nonce()` | `test_ci_redis_shared_rate_limiter_across_workers` |

## 7. Lessons Learned & Open Approvals

- **Discrete codebooks > blind ratios:** Identifying `98.3%–100%` discrete value repetition unlocked `+0.000477` in one stage via vectorized inner-OOF exact-value TEs.
- **Shallow trees (`L=2..4`) prevent majority-class variance:** Lowering leaves from `31` -> `3..4` boosted CV smoothly across `LightGBM`, `XGBoost lossguide`, and `CatBoost`.
- **Non-tree orthogonal diversity pays:** `Spline-GAM` (`0.948204`), `TabM PLE` (`0.946589`), and `EntityGatedResMLP` (`0.946834`) added real blend lift despite lower standalone AUC than `lgb_vd_3seed`.
- **All participant approvals resolved:** Solo entry, CC0 oracle-only external data, minimal-exposure AI workflow, RTX 4060 / 10-thread concurrency cap, GitHub public portfolio with masked handle.
- **Counterfactual recourse requires explicit immutability and auth-strength safeguards:** Four hard-immutable demographic/scam-flag features (`customer_age`, `card_age_months`, `prior_disputes`, `is_ai_generated_scam_attempt`) plus optional user-locked features (`locked_features`, `allow_amount_reduction`) are enforced in `backend/recourse_solver.py`; monotonic authentication security (`AUTH_SECURITY_RANK`) ensures `auth_method` steps up only (`No Authentication < PIN < OTP < 3D Secure < Biometric`) and never downgrades authentication posture. Conservative target `0.1656` (empirical local boundary where `P(Slot1 >= 0.26817) <= 5%` within `±0.015` around the surrogate threshold, vs F1-optimal `0.26817`) protects against surrogate-vs-Slot-1 false-clear discordance in the evaluated score region.
- **ALE surfaces are observational, not causal:** Centered second-order Bivariate Apley-Zhu ALE surfaces (`4` pairs, `20,000` Fold-0 held-out rows) quantify non-additive marginal prediction sensitivity in `SurrogateEngine` log-odds space, not real-world causal mechanisms; grid cells with `< 10` observations (`has_support = False`) are flagged as sparse.
- **Codebook point-mass safe-harbor discovery:** BH-FDR corrected χ² analysis (`138` point-masses across `9` features, `MIN_PRIVACY_SUPPORT=50`, `40/138` at `q < 0.05`) confirmed `velocity_score = 0.0` (`48,499` rows, `6.9288%` train share, `0.0392%` fraud rate, `q = 5.19e-184`) as an `Exact Zero Safe-Harbor`, `cvv_retry_count = 0` (`642,088` rows, `91.7321%` share, `0.93%` fraud) as `Neutral Codebook Point-Mass`, and `cvv_retry_count = 2` (`1,905` rows, `0.2722%`, `41.7323%` fraud) as a `Canonical Integer Anchor`. These are descriptive synthetic-pool statistical classifications — never causal guarantees.

## 8. Next Step — Phase 11 Publication Checklist

**Competition deadline: `2026-11-30 23:59 UTC` (`2026-12-01 05:29 IST`).**

> [!IMPORTANT]
> **HOLD:** Do NOT push tags, create releases, or merge branches until the competition deadline passes and explicit user authorization is granted. The v2.0.0 release candidate is frozen at `c2d506e` on `nexus-workbench` (`v2.0.0-nexus` tag `b9775292ffaa0949af87bb9363e79da25bd6a3fa`).

Phase 11 publication steps (see [phase11_publication_checklist.md](phase11_publication_checklist.md) — execute only after `2026-11-30 23:59 UTC` with explicit user approval):

1. **Verify frozen release integrity:** Confirm `nexus-workbench` HEAD is `c2d506e`, tag `v2.0.0-nexus` points to `c2d506e`, and verify [artifacts/nexus-workbench-release.zip](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/artifacts/nexus-workbench-release.zip) (`2,838,610` bytes, SHA-256 `239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b`).
2. **Confirm competition closure & record Private LB outcome (`M6-6`):** Log final Private LB score and rank in `memory.md §2` and `task.md` after reveal.
3. **Publish frozen v2.0.0 tag & GitHub release (without v2.1 changes):** Push `v2.0.0-nexus` (and `nexus-workbench` if authorized), then create the GitHub Release attaching `artifacts/nexus-workbench-release.zip` and documenting its SHA-256.
4. **Post-release v2.1 governance decision (separate authorization):** Decide whether to merge `nexus-v2.1` (`7cb9639` + docs) to `main` or preserve `nexus-v2.1` as the showcase research branch.

## 10. NEXUS Multi-Team Security & QA Hardening (`2026-11-30`, `nexus/dev`)

**Completed two-pass 4-team audit & verification** (`White-Box`, `Grey-Box`, `Black-Box`, `Red/Black-Hat`). Initial Wave-4 subagent check (`186d01b2`, `272a8f49`) hit `429 RESOURCE_EXHAUSTED`; full live Wave-4 team (`5ff0e85c`, `18044a23`, `59b5cd9f`, `e5cc93b0`) re-executed and verified all fixes (`731/731` blind API fuzzing, `608/608` Dark+Light Desktop+Mobile Playwright checks) plus closed secondary discoveries (`500` security/CORS header propagation, huge-int `OverflowError -> 422`, multi-`XFF` concatenation, POST strict JSON key uniqueness, `manifest.discoveries` + C0/`vbscript:`/`data:image/svg+xml`/`&#x3c;`/`corr_matrix` symmetry + type-safe Section 4 checks, `Reset URL` `>= 44px`, and full `SimulatorView` API hydration).

| Metric | Result |
|---|---|
| `GATE_VERSION` | `1.2.0` |
| pytest (`nexus/tests/`) | **58/58 PASS** (`47` security/contract/guard + `7` N2 stats/blender + `4` real-bundle/notebook/Docker) ✅ |
| Vitest (`nexus/web/`) | **5/5 PASS** ✅ |
| ruff check `nexus/` | **0 errors** ✅ |
| Playwright E2E (`n1_smoke.py` + `n4_fullstack_mock.py` + `n4b_real_bundle.py`) | **PASS** (`0` console/page/HTTP/a11y/WCAG-AA errors, Dark+Light, Desktop+Mobile, WebGL2 3D + `2D: WebGL Safe`, mock & real `1.0.0` bundles) ✅ |
| Legacy pytest (`tests/test_pipeline.py` + `tests/test_workbench.py`) | **32/32 PASS** (CI-safe `9/9` pipeline, `11/11` workbench) ✅ |

- **Full Clean-Room N2 Real Bundle, N4b-Real & N5/N6 Packaging (`nexus/dev`, `2026-11-30`):** Executed `nexus/research/build_bundle.py` strictly read-only across `playground-series-s6e11/` (`699,960` train, `299,984` test, `20,000` external) + `45` aligned `oof/*.npy` arrays (`T01..T12`, `KMeans ARI = 0.982`, 5-fold TreeSHAP, clean 5-fold additive Binned GAM `0.942682`, `HO-003` Slot 1 **`0.949421`** `[0.947402, 0.951348]` vs Slot 2 `0.949380` vs CrossFamilyTop6 `0.949099` vs `lgb_vd_3seed = 0.948878`, `8 Validated / 2 Exploratory / 1 Rejected / 1 Inconclusive` discoveries in `D001..D012`), outputting `nexus/artifacts/bundle/` (`20` contracted JSON tables + `manifest.json`, `222,814` bytes total, `is_mock: false`, strict `export_gate v1.2.0` PASS). Upgraded `nexus/web/` (`client.ts`/`App.tsx`/`Views.tsx`/`Charts2D.tsx`/`Primitives.tsx`) with live `manifest.is_mock` propagation, top-10 TreeSHAP (`T03`) attribution chart, `T02` covariate shift panel, dynamic `SimulationBanner` OOF AUC, `maxBin` simulator clamping, and zero chunk warnings (`max JS = 271.01 kB`, `SpatialCanvases = 9.18 kB`); added Chromium DOM WCAG AA luminance contrast + keyboard Tab checks (`n4b_real_bundle.py`), clean walkthrough notebook `nexus/notebooks/nexus_research_walkthrough.ipynb`, `nexus/README.md`, and hardened read-only non-root `nexus/docker-compose.yml` (`nexus/Dockerfile.api`, `nexus/web/Dockerfile`, `nexus/web/nginx.conf`).

**Full Audit Dossier:** [`docs/nexus/qa_security_audit.md`](nexus/qa_security_audit.md) (`SEC-01..SEC-12` Closed; Legacy `[RH-08..RH-12]` preserved untouched on `nexus/dev` for post-freeze deprecation).

## 9. Clean-Room NEXUS Agentic N0–N1 Execution Log (`2026-11-30`)

- **Autopsy & Claimed-vs-Reality Audit Reconciliation:** Identified legacy `v2.1` workbench gaps (`163/435` OLAP cells `< 50`, `23` vs `22` API routes, sync Redis stall, Fold-0-only TreeSHAP, ADRs ending at `ADR-018`) and initiated clean-room `nexus/` deliverables strictly separated from protected competition paths (`ADR-019..023`).
- **Pre-Freeze Deliverables Verified (`N0`, `N1`, & Mock-Backed `N3`):** Complete `nexus/contracts/` (manifest, discovery, `20` table schemas, OpenAPI 3.1 `22` routes), fail-closed `nexus/research/export_gate.py` (`GATE_VERSION=1.1.0`, `K_MIN=50`), `nexus/mock/make_mock_bundle.py` (`0` violations under `--strict-schemas`), clean-room FastAPI + in-memory DuckDB `nexus/api/` serving all `22` OpenAPI routes over mock bundle (`startup = 225.44 ms`, warm `p95 = 2.87 ms`, fail-closed `503` & crawl verified), protected-path + AST isolation tests (`nexus/tests/`: `33/33` passing), `.github/workflows/nexus.yml`, and `nexus/web/` clean React `19.3.1` 2D mock prototype (`89.28 kB` gzip JS, `3/3` Vitest, Playwright Desktop+Mobile `0` errors).
- **Remaining Competition Milestone:** `playground-series-s6e11/` inputs, `92` top-level OOF arrays, and `6` competition submissions remained 100% immutable throughout N2–N4b; only post-close `M6-6` Private LB reveal logging and Phase 11 `v2.0.0-nexus` remote release await explicit user trigger after `2026-11-30 23:59 UTC`.
