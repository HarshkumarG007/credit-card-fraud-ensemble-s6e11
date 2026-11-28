# Project Context & Persistent Memory Log (`playground-series-s6e11`)

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v4 · last updated 2026-11-29 · **Phases 1–9 + Stage A + Stage B NEXUS // FRAUD INTELLIGENCE Phases 00–06 Complete** (only post-deadline Private LB retrospective `M6-6` remains)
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
- **Observed Public Leaderboard:** Best **`0.94960` (#1,700 Global)** from Item 9 View D+ pruned (`0.949416` CV); latest submission **`0.94958`** from Slot 1 (`0.949422` CV); earlier milestones `0.94941 (#1,713)` (Item 8 View D `0.949394`) and `0.94865` (Item 6 View B `0.948868`).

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
- **Stage B NEXUS Upgrade (Phases 00–06, branch `nexus-workbench`):** Upgraded backend with `8` Parquet OLAP cubes (`artifacts/parquet/`) + read-only DuckDB (`backend/data/workbench.duckdb`, `435` segment cubes), fixed Bug #1 (`/api/simulate-threshold` cost/recovery scaling + `extra="forbid"`) & Bug #2 (`DeviceTypeLiteral` exact vocab), expanded Discovery Registry to `12` epistemic records (`6 Validated / 2 Exploratory / 3 Rejected / 1 Inconclusive`) with Compare/Export APIs, rebuilt frontend into NEXUS // FRAUD INTELLIGENCE (`7` environments `00..06`, lazy Three.js/R3F + GLSL core, 3D MDS diversity matrix, 3D Copula graph, 3D Archetype terrain, Plotly + Recharts, Framer Motion + GSAP, WebGL-safe 2D & Reduced-Motion modes, Dark/Light themes, `Ctrl+K`), packaged multi-stage Docker Compose (`127.0.0.1`), and verified end-to-end with Chromium Playwright (`tests/e2e_nexus_playwright.py`: Desktop + Mobile, `0` console/page/HTTP errors).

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

## 7. Lessons Learned & Open Approvals

- **Discrete codebooks > blind ratios:** Identifying `98.3%–100%` discrete value repetition unlocked `+0.000477` in one stage via vectorized inner-OOF exact-value TEs.
- **Shallow trees (`L=2..4`) prevent majority-class variance:** Lowering leaves from `31` -> `3..4` boosted CV smoothly across `LightGBM`, `XGBoost lossguide`, and `CatBoost`.
- **Non-tree orthogonal diversity pays:** `Spline-GAM` (`0.948204`), `TabM PLE` (`0.946589`), and `EntityGatedResMLP` (`0.946834`) added real blend lift despite lower standalone AUC than `lgb_vd_3seed`.
- **All participant approvals resolved:** Solo entry, CC0 oracle-only external data, minimal-exposure AI workflow, RTX 4060 / 10-thread concurrency cap, GitHub public portfolio with masked handle.

## 8. Next Step & Final Kaggle Submission Slots

1. **Confirm Final 2 Private LB Selections in Kaggle UI** (before `2026-11-30 23:59 UTC` / `2026-12-01 05:29 IST`):
   - **Slot 1:** [submissions/submission.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission.csv) (`F1_Pruned_r0999_RankLogit_C0.10`, `0.949422` OOF AUC, `0.044623` LogLoss, `PR-AUC = 0.526712`).
   - **Slot 2:** [submissions/submission_rank_blend.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission_rank_blend.csv) (`D_Nested_Rank_NM_AUC_ge_0.945`, `0.949371` non-negative rank blend, Spearman `r = 0.999283`).
2. **Verify GitHub Actions CI run (`3a864bc` + docs sync)** and log final Private LB rank after competition close (`M6-6`).
