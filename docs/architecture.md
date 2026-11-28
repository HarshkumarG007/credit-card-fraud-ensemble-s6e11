# Architecture — System Architecture

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v3 · 2026-11-29 · maps the competition ML pipeline + **NEXUS // FRAUD INTELLIGENCE** DuckDB/FastAPI/Three.js workbench
- **Related:** [PRD.md](PRD.md) · [methodology.md](methodology.md) · [rules.md](rules.md) · [testing.md](testing.md) · [deployment.md](deployment.md) · [nexus_design_system.md](nexus_design_system.md)
- **One-line summary:** Offline, hardware-bounded multi-view batch ML pipeline (`playground-series-s6e11/*.csv` → `oof/*.npy` → nested-CV ensemble → `submissions/*.csv` + Kaggle `.ipynb`) paired with an aggregate-only **NEXUS // FRAUD INTELLIGENCE** research command center (`artifacts/parquet/*.parquet` + read-only `DuckDB`/`SQLite` -> FastAPI -> React/Three.js/Plotly SPA, `ADR-017`).

---

## 1. Scope

Documents the shipped workspace stages, module responsibilities, data/artifact contracts, technology stack (with exact observed versions), and architectural trade-offs without modifying the on-disk folder structure.

## 2. High-level architecture

```
playground-series-s6e11/ (READ-ONLY)
  ├── train.csv (699,960 × 26), test.csv (299,984 × 25), sample_submission.csv
  └── External/credit_card_fraud_2026.csv (20,000 × 26, optional CC0 oracle)
      │
      ▼
[1 Data Access & Validation] ── src/utils.py::load_raw_data(), load_original_data()
      │                         Immediate float32 / int8 / int32 downcasting + gc.collect()
      ▼
[2 Locked CV Splits] ────────── src/utils.py::get_cv_splits()
      │                         StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
      ▼
[3 Out-of-Dataset Oracles] ──── src/train_orig_oracle.py (v1) & src/train_orig_oracle_v2.py (v2)
      │                         20k orig 5-fold CV logits + priors → oof/orig_oracle*.npz
      ▼
[4 Multi-View Feature Engine] ─ src/build_view_b.py -> c.py (125) -> d.py (134) -> d_plus.py (151) -> e.py (143)
      │                         Deterministic static transforms + inner-5-fold bincount WOE TEs (0.00e+00 invariance)
      ▼
[5 Level-1 Trainers (45 Models Across 6 Families)]
      │  LightGBM (CPU 10T) · XGBoost CUDA Lossguide · CatBoost GPU · Spline-GAM LR · TabM (Kaggle T4 + Brent) · PyTorch EntityGatedResMLP
      │            ├── oof/oof_<model>.npy      float64, shape (699960,)   [+ baseline_lgb_oof.npy]
      │            ├── oof/pred_<model>.npy     float64, shape (299984,)   [+ baseline_lgb_test.npy]
      │            └── reports/<model>_metrics.json
      ▼
[6 Nested-CV Ensembler] ─────── src/ensemble.py (reads saved OOF/test .npy arrays only)
      │                         Greedy collinearity dedup (r <= 0.999 -> 39/45) + Rank-Logit LR (C=0.10) + NM Rank + Cross-Family H
      ▼
[7 Imbalanced Audit & Submitter] src/evaluate_imbalanced.py -> reports/final_imbalanced_diagnostics.json
      │                         submissions/{submission,submission_rank_blend,submission_safe_blend}.csv
      ▼
[8 Submission Gate & Tests] ──── src/utils.py::validate_submission() & tests/test_pipeline.py
```

## 3. Components (Actual Module Mapping)

| Component | Target Doc Role | Actual Location(s) | Input → Output |
|---|---|---|---|
| Data access & splits | `src/data.py`, `src/cv.py` | `src/utils.py` | Read-only CSVs → downcast DataFrames + 5-fold splits |
| Submission gate | `scripts/validate_submission.py` | `src/utils.py::validate_submission()` | DataFrame + `sample_submission.csv` → pass or `AssertionError` |
| EDA & Error forensics | Exploratory scripts | `src/eda*.py`, `src/probe_error_and_exact_te.py`, `src/probe_*` | CSVs & OOFs → `reports/*.json`, `.csv`, `.png` |
| Baseline trainer | Initial trainer | `src/baseline.py` | Raw `24` features → `baseline_lgb_{oof,test}.npy`, `submissions/baseline_lgb.csv` |
| Original-data oracles | Out-of-dataset priors | `src/train_orig_oracle.py`, `src/train_orig_oracle_v2.py` | `credit_card_fraud_2026.csv` → `oof/orig_oracle*.npz` |
| Feature views (B → E) | `src/features.py` | `src/features.py`, `src/build_view_{b,c,d,d_plus,e}.py` | DataFrames + fold idx → `(X_tr, X_va, X_te)` (`96`..`151` cols) |
| Level-1 trainers | `src/train.py`, `src/models.py` | `src/train_*.py`, `src/run_item*_*.py`, `src/calibrate_tabm.py` | Feature views → `oof/oof_*.npy`, `oof/pred_*.npy`, `reports/*_metrics.json` |
| Ensembler & Submitter | `src/ensemble.py`, `src/submit.py` | `src/ensemble.py` | Saved `oof/*.npy` → 3 validated CSVs + `reports/item9_ensemble_results.json` |
| Imbalanced diagnostics | Evaluation reporter | `src/evaluate_imbalanced.py` | OOF arrays → `reports/final_imbalanced_diagnostics.json` |
| Kaggle packaging | Deployment notebook | `notebooks/s6e11_final_pipeline.ipynb` | Self-contained 8-cell `.ipynb` |
| Automated tests & CI | Verification suite | `tests/test_pipeline.py`, `tests/test_workbench.py`, `frontend/src/App.test.tsx`, `.github/workflows/ci.yml` | `pytest` (`13` tests locally, `5` CI-safe) + Vitest + Vite build |
| Stage A Research Engine | 12-track excavation + OLAP cubes | `src/research/*.py`, `src/deep_excavation.py`, `src/research/nexus_olap.py` | Aggregate JSONs, `8` Parquet cubes (`artifacts/parquet/`), `workbench.duckdb`, `deep_eda_report.md`, `.ipynb` |
| Stage B Backend & Surrogate | Workbench API | `backend/{main,db,schemas,surrogate_scorer}.py`, `backend/data/workbench.{duckdb,db}` | Read-only DuckDB + SQLite analytics, Discovery/Compare/Export API, fixed ROI, TreeSHAP surrogate (`0.948053` OOF) |
| Stage B Frontend UI | NEXUS Spatial Workbench | `frontend/src/{App,api,types,components/*,views/*}` | 7-environment (`00..06`) React 18 / TS / Three.js R3F / Plotly / Recharts / GSAP / Framer Motion UI |
| Local Container Packaging | Multi-stage Docker Compose | `Dockerfile.backend`, `Dockerfile.frontend`, `frontend/nginx.conf`, `docker-compose.yml` | Air-gapped local-first containers (`127.0.0.1:4173` & `127.0.0.1:8000`) mounting aggregates `:ro` |

**Dependency invariant:** Neither `src/` nor `tests/` executes `notebooks/`; `ensemble.py` and `evaluate_imbalanced.py` consume only persisted `oof/*.npy` arrays and `reports/item9_ensemble_results.json` without retraining any Level-1 model. Note also: `build_view_d.py` imports `EXACT_CODEBOOK_9` / `multismooth_woe_te` from `tune_view_d_fold0.py`, which lazy-imports `CatBoostClassifier` inside `eval_fold0_catboost()` (`3a864bc`) so CI collection stays free of heavy GPU packages. Stage B FastAPI opens `backend/data/workbench.db` strictly in read-only SQLite URI mode (`mode=ro`) with parameterized queries, never reading competition CSVs (`playground-series-s6e11/`).

## 4. Technology stack (Verified Environment)

| Layer | Choice | Observed Local Version | License (Standard OSI) |
|---|---|---|---|
| Runtime | Python | `3.13.5` | PSF |
| Numerical arrays | `numpy`, `pandas`, `scipy` | `2.2.4`, `2.3.3`, `1.15.2` | BSD-3-Clause |
| Classical ML & metrics | `scikit-learn` | `1.6.1` | BSD-3-Clause |
| Gradient boosting | `lightgbm`, `xgboost`, `catboost` | `4.6.0`, `3.0.5`, `1.2.8` | MIT, Apache-2.0, Apache-2.0 |
| Deep learning | `torch` | `2.8.0+cpu` | BSD-3-Clause |
| Visualization & XAI | `matplotlib`, `seaborn`, `shap` | `3.10.6`, `0.13.2`, verified | PSF-based, BSD-3-Clause, MIT |
| Workbench Backend | `fastapi`, `uvicorn`, `pydantic`, `duckdb`, `pyarrow`, SQLite | Verified live | MIT, BSD-3-Clause, MIT, MIT, Apache-2.0, Public Domain |
| Workbench Frontend | Node `v22.17.0`, React `18.3.1`, TypeScript, Vite, Tailwind v4, Three.js / R3F / Drei, Plotly.js, Recharts, Framer Motion, GSAP, Vitest | Verified live | MIT |
| Notebook, E2E & testing | `nbformat`, `pytest`, `psutil`, `playwright` | `5.10.4`, `9.1.1`, `7.0.0`, `1.65.2` | BSD-3-Clause, MIT, BSD-3-Clause, Apache-2.0 |

Note: `polars` / `optuna` are not required by `requirements.txt`; GitHub Actions CI runs Python CI-safe tests (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `nbformat`, `pytest`) alongside a dedicated Node `22` `frontend-verify` job (`npm ci && npm run build && npm test`).

... (Stage B workbench architecture finalized under `ADR-017`)

## 5. Data flow and contracts

| Artifact Group | Actual Path | Format & Precision | Verified Contract |
|---|---|---|---|
| Raw competition CSVs | `playground-series-s6e11/{train,test,sample_submission}.csv` | CSV (strictly read-only, gitignored) | Exact row counts `699,960` / `299,984`; SHA-256 recorded in [data_card.md](data_card.md) |
| External original CSV | `playground-series-s6e11/External/credit_card_fraud_2026.csv` | CSV (`20,000 × 26`, read-only) | Exact 24-feature alignment; oracle-only usage (`keep_orig_train_aug = False`) |
| Oracle logit caches | `oof/orig_oracle_features.npz`, `oof/orig_oracle_v2_features.npz` | Compressed NPZ | Out-of-fold on orig + fold-averaged logits on comp (`tr`/`te`) |
| Level-1 OOF arrays | `oof/oof_<model>.npy` (`45` models) + `oof/baseline_lgb_oof.npy` | `float64`, shape `(699960,)` | Row `i` matches `train.csv` index `i`; produced strictly out-of-fold |
| Level-1 test arrays | `oof/pred_<model>.npy` (`45` models) + `oof/baseline_lgb_test.npy` | `float64`, shape `(299984,)` | Row `j` matches `test.csv` index `j`; 5-fold arithmetic or logit mean |
| Experiment metrics | `reports/*_metrics.json`, `reports/item9_ensemble_results.json` | UTF-8 JSON | Overall AUC, LogLoss, fold AUCs, weights, dedup cutoffs |
| Submission CSVs | `submissions/{submission,submission_rank_blend,submission_safe_blend}.csv` + legacy anchors | CSV `id,is_fraud` (`299,984` rows) | Verified via `validate_submission()`; `id` matches `sample_submission.csv` |
| Imbalanced diagnostics | `reports/final_imbalanced_diagnostics.json` | JSON | Slot 1 & `lgb_vd_3seed` ROC-AUC, PR-AUC, Brier, LogLoss, Top-K%/F1-opt CM |

## 6. Preprocessing & Multi-View Feature Architecture

1. **Downcasting & Memory Hygiene (`utils.load_raw_data`):** Booleans → `int8`, floats → `float32`, non-ID ints → `int32`; raw DataFrames freed via `gc.collect()` immediately.
2. **Label-Free Combined Transforms:** Finite discrete-codebook frequency counts (`train + test` combined, zero labels), ratio/difference domain checks, and `q32`/`q64` fold-fit quantile bins. Note: quantiles fit on `X_tr` only inside fold transforms (`build_view_*_fold`).
3. **Strict Inner-OOF Target Encoding (`features._smoothed_woe_te` & `tune_view_d_fold0.multismooth_woe_te`):** Fit strictly via inner 5-fold Stratified CV inside `X_tr` using vectorized `pd.factorize` / `np.unique` + `np.bincount` smoothed centered log-odds (`prior = y_in_tr.mean()`).
   - **View B (`96` cols):** Oracle v1 meta-logits + priors + domain + 18 2-way inner-OOF TEs (`smooth_m=20`).
   - **View C (`125` cols):** Pruned top `74/96` View B cols + feature-only group z-scores/pct-ranks/diffs + `cvv_auth_interaction`.
   - **View D (`134` cols):** View C + `9` exact discrete-numeric codebook inner-OOF log-odds TEs (`EXACT_CODEBOOK_9`, `smooth_m=10.0`).
   - **View D+ (`151` cols):** View D + `9` codebook `log1p(count)` + `8` discrete/bin TEs (`smooth_m=10.0`).
   - **View E (`143` cols):** View D (`134`) + `3` upgraded v2 oracle logits (`orig_stump_logit`, `orig_gam_logit`, `orig_v2_blend_logit`) + `6` exact 2-way codebook TEs (`EXACT_2WAY_PAIRS_6`, `smooth_m=15.0`).

## 7. Scalability, Concurrency & Architectural Trade-Offs

- **Concurrency Gate (`RAM < 11.5 GiB`):** Maximum `1` GPU worker (`RTX 4060`, `gpu_ram_part=0.75`) + `10`-thread CPU worker (`OMP/MKL/NUMEXPR_NUM_THREADS=10`, `n_jobs=10`), serializing GPU runs and CPU neural training (`torch 2.8.0+cpu`, `nn_emb_ve` `645.9s`).
- **Why Oracle Meta-Features Beat Row Appending:** Appending `20,000` original rows directly into outer training folds degraded 5-fold CV by `-0.000220` (`0.947842` vs `0.948062`) due to synthetic calibration drift; out-of-dataset 5-fold oracles transferred cleanly via View B–E.
- **Why Rank-Logit LR + `r <= 0.999` Pruning:** Rank-logit preserves heavy tail discrimination; deduplicating near-clones at Spearman `r <= 0.999` (`39/45` models kept, dropping `6` clones `> 0.999`) with L2 `C=0.10` achieved **`0.949422`**, outperforming aggressive pruning (`r <= 0.997` → `0.949360`, `r <= 0.995` → `0.949365`) and unpruned `F1` (`0.949379`).
- **Why CI Decoupling Instead of Heavy Cloud Dependencies:** Deferring `build_view_d`/`build_view_e` imports inside `@pytest.mark.requires_kaggle_data` tests and lazy-importing `CatBoostClassifier` in `tune_view_d_fold0.py` keeps GitHub Actions fast (`< 5s`) without `catboost`/`xgboost`/`torch`.

## 8. Maintenance

Matches the actual repository at commit `3a864bc` (+ synced `docs/`). Code behavior wins if any discrepancy arises.
