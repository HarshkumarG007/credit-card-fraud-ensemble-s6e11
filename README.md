# Credit Card Fraud Detection — Leakage-Free 6-Family Stacking Pipeline (Kaggle S6E11)

[![ML Pipeline CI](https://github.com/HarshkumarG007/credit-card-fraud-ensemble-s6e11/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshkumarG007/credit-card-fraud-ensemble-s6e11/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Nested OOF ROC-AUC](https://img.shields.io/badge/Nested%20CV%20ROC--AUC-0.949422-1f4e79)
![Public LB](https://img.shields.io/badge/Public%20LB-0.94960%20(%231%2C700)-d95f02)
![PR-AUC](https://img.shields.io/badge/PR--AUC-0.5267%20(31.5x%20Prior)-2ca02c)

An end-to-end, hardware-bounded tabular ML engineering system built for **Kaggle Playground Series — Season 6, Episode 11 (*Predicting Credit Card Fraud*)** (`699,960` train rows, `299,984` test rows, `1.670%` positive fraud base rate, zero exact row duplicates).

Instead of deep black-box feature bloat, forensic error analysis uncovered **finite discrete numeric codebooks** (`98.3%–100%` exact repetition across `999,944` rows), unlocking a **+0.003693 ROC-AUC climb** from a tuned baseline (`0.945729 -> 0.949422` strict nested CV, **`0.94960` Public LB / #1,700 Global**) under an **11.5 GB RAM concurrency ceiling** and strict `0.00e+00` permutation-leakage audits.

---

## Kaggle Leaderboard Verification & CV-to-LB Progression

<p align="center">
  <img src="assets/kaggle_leaderboard.png" width="760" alt="Kaggle Global Leaderboard Rank #1700 with 0.94960 best Public LB and 0.94958 latest submission">
</p>

<p align="center">
  <em>Live Kaggle Public Leaderboard screenshot: Global Rank <strong>#1,700</strong> (<code>0.94960</code> best Public LB, <code>0.94958</code> latest submission) demonstrating tight offline-to-online alignment.</em>
</p>

<p align="center">
  <img src="assets/cv_lb_progression.png" width="960" alt="CV Progression and Six-Family Meta-Ensemble Diversity">
</p>

| Engineering Stage / View | Models / Cols | Nested OOF ROC-AUC | OOF LogLoss | PR-AUC | Public LB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline LightGBM (`num_leaves=31`, `View A`) | `1` model / `24` | `0.945729` | `0.046159` | — | — |
| Shallow Capacity & Binning (`num_leaves=4, max_bin=1024`) | `1` model / `24` | `0.948062` | `0.045125` | — | — |
| Original Oracle (`v1`) + Domain `View B` (`F1 C=0.10`) | `14` models / `96` | `0.948868` | `0.044875` | — | `0.94865` |
| Gain-Pruned `View C` + Lossguide XGB + Kaggle `T4 TabM` | `24` models / `125` | `0.948917` | `0.044849` | — | — |
| **Discrete-Codebook `View D` (`E_RankLogit C=1.0`)** | `28` models / `134` | `0.949394` | `0.044646` | — | `0.94941` (`#1,713`) |
| `View D+` + Additive `L3` + Clone Pruning (`r <= 0.999`) | `32/38` / `151` | `0.949416` | `0.044625` | — | **`0.94960` (`#1,700`)** |
| **Final Slot 1 (`F1_Pruned_r0999_RankLogit_C0.10`, `View E + NN`)** | **`39/45` / `143`** | **`0.949422`** | **`0.044623`** | **`0.526712`** | `0.94958` |
| Final Slot 2 (`D_Nested_Rank_NM_AUC_ge_0.945`, Non-Negative) | `44/45` | `0.949371` | — | — | Spearman `0.999283` vs Slot 1 |
| Safe Blend (`H_Nested_CrossFamily_Top1_RankLogit_NonNeg`) | `6` families | `0.949131` | `0.044730` | — | Non-negative 1-per-family |

---

## System Architecture

```mermaid
flowchart TB
    Raw["Competition CSVs (699,960 train / 299,984 test, 24 raw cols)"] --> Splits["Canonical StratifiedKFold (5 folds, seed=42)"]
    Orig["External Oracle CSV (20,000 rows, read-only 5-fold CV)"] -->|"v1 LGBM+CatB & v2 Stump/D2/GAM Logits + 7 Priors"| Features
    Splits --> Features["Leak-Free View Engine: View B -> C -> D (134) -> E (143)"]
    Features -->|"max |va1 - va2| = 0.00e+00"| Models
    subgraph Models["6-Family Level-1 Model Zoo (RAM < 11.5 GB Gate: 1 GPU + 10 CPU Threads)"]
        LGB["LightGBM (L=2..4, 3-seed)"]
        XGB["XGBoost CUDA Lossguide (L=4, 3-seed)"]
        CAT["CatBoost GPU (depth=3..4, 3-seed)"]
        GAM["Spline-GAM (Spline16/24 + OHE + Exact TEs)"]
        NN["PyTorch SwiGLU EntityGatedResMLP (nn_emb_ve)"]
        TABM["Kaggle T4 TabM PLE & PLR (brentq rank-calibrated)"]
    end
    Models -->|"45 Aligned OOFs"| Dedup["Collinearity Dedup (Spearman r <= 0.999 -> 39/45 Kept)"]
    Dedup --> Stack["Strict Nested-CV Rank-Logit LR (C=0.10) & Nelder-Mead Rank Blend"]
    Stack --> Diag["Imbalanced Risk Audit (ROC-AUC, PR-AUC, Brier, Confusion Matrix) & Submission Gate"]
```

---

## Key Engineering Findings & Forensics

### 1. Discrete-Codebook Discovery ([`src/probe_error_and_exact_te.py`](src/probe_error_and_exact_te.py), [`src/build_view_d.py`](src/build_view_d.py), [`src/build_view_e.py`](src/build_view_e.py))
- **Where Error Concentrated:** Residual forensics on `lgb_3seed` revealed **`72.58%` of total binary log-loss** came from positive cases, spiking `5.15x–8.57x` above global mean log-loss on exact numeric values (e.g., `hours_since_last_txn = 3.56`, `amount_usd = 648.66`, `merchant_risk_score = 72.9`).
- **Finite Codebook Structure:** Across `999,944` combined rows, all 9 numeric features stem from discrete value pools (`98.3%–100.0%` repetition, `84.8%–100%` overlap with `credit_card_fraud_2026.csv`), including `customer_age` (`64`), `velocity_score` (`674`), `merchant_risk_score` (`959`), `hours_since_last_txn` (`3,755`), `distance_from_home_km` (`4,465`), `amount_usd` (`14,800`), and `account_balance_usd` (`49,123`).
- **Vectorized Inner-CV Encoding:** Computing strict inner-5-fold smoothed centered log-odds WOE target encodings (`smooth_m = 10.0` in `View D`, plus 6 exact 2-way codebooks at `smooth_m = 15.0` in `View E`) via `np.unique` + `np.bincount` boosted LightGBM Fold-0 AUC by `+0.000829` and lifted 5-fold `Spline-GAM` by **`+0.001349`** (`0.946855 -> 0.948204`).

### 2. Disciplined Negative Ablations ("What We Rejected & Why")
Every hypothesis was screened on Fold 0 or isolated 5-fold runs before touching the final ensemble:

| Rejected Experiment | Fold-0 / OOF Result | Delta vs Ref | Root Cause & Engineering Decision |
| :--- | :---: | :---: | :--- |
| Append 20k original rows to `X_tr` | `0.947842` (5-fold) | `-0.000220` | Synthetic covariate calibration shift hurt comp calibration -> kept out-of-dataset oracle meta-logits instead (`keep_aug=False`) |
| 40+ engineered ratios (`Groups A+B`) | `0.946947` (5-fold) | `-0.000371` | Collinear ratios diluted `colsample_bytree` across shallow trees |
| High-order 3/4-way TEs, kNN & `id` diffs (`Blocks A–E`) | `0.946405–0.946658` | `-0.00011` to `-0.00036` | Memorized noisy sub-buckets (`id` target rate flat across deciles) |
| Joint `62k` Sparse Exact-OHE LR | `0.937965` (5-fold) | `-0.000327` as meta-col | High-dim sparsity lacked regularization efficiency -> excluded `< 0.9450` |
| Aggressive clone pruning (`r <= 0.995` / `0.997`) | `0.949365` / `0.949367` | `-0.000057` vs `r<=0.999` | Pruned useful cross-view variance (`20/45` and `26/45` kept vs optimal `39/45` at `r <= 0.999`) |

---

## Production Fraud Risk & Threshold Calibration

Beyond competition ROC-AUC, [`src/evaluate_imbalanced.py`](src/evaluate_imbalanced.py) audits calibrated probabilities (`pred_mean = 0.016700`, zero validation labels touched in [`src/train_nn_emb_ve.py`](src/train_nn_emb_ve.py) and [`src/calibrate_tabm.py`](src/calibrate_tabm.py) via per-fold `rank_logit + brentq`) across real operational alert capacities:

<p align="center">
  <img src="assets/operational_pr_tradeoff.png" width="940" alt="Operational Alert Queue Tradeoff and F1-Optimal Confusion Matrix">
</p>

| Operating Tier | Threshold | Alert Volume (`Rate`) | Precision | Recall | F1-Score | Lift vs `1.67%` Prior | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Top 1.0%** | `0.37622` | `7,000` (`1.00%`) | **`0.6624`** | `0.3967` | `0.4962` | **`39.67x`** | `[[685908, 2363], [7052, 4637]]` |
| **F1-Optimal** | `0.26817` | `10,091` (`1.44%`) | `0.5559` | `0.4799` | **`0.5152`** | `33.29x` | `[[683790, 4481], [6079, 5610]]` |
| **Top 2.0%** | `0.18943` | `13,999` (`2.00%`) | `0.4591` | `0.5498` | `0.5004` | `27.49x` | `[[680699, 7572], [5262, 6427]]` |
| **Top 5.0%** | `0.06137` | `34,998` (`5.00%`) | `0.2424` | **`0.7259`** | `0.3635` | `14.52x` | `[[661758, 26513], [3204, 8485]]` |

<details>
<summary>Exploratory Data Diagnostics &amp; Full EDA Report</summary>

Full retrospective EDA & shipped architecture write-up: [`reports/eda_and_modeling_plan.md`](reports/eda_and_modeling_plan.md).  
Full 12-track scientific excavation & FDR-adjusted discovery report: [`reports/deep_eda_report.md`](reports/deep_eda_report.md) · Interactive Plotly notebook: [`notebooks/s6e11_deep_excavation.ipynb`](notebooks/s6e11_deep_excavation.ipynb).

| Signal / Integrity Check | Observed Diagnostic ([`reports/eda_overview.png`](reports/eda_overview.png), [`reports/eda_quantiles.png`](reports/eda_quantiles.png)) |
| :--- | :--- |
| Train/Test Covariate Shift | Adversarial 3-fold LGBM AUC = `0.500631` (all `PSI < 0.00014`, zero duplicates) |
| Near-Zero Fraud Gates | `velocity_score == 0.0` (`48,499` rows): **`0.039%`** fraud (`OR=0.0221`); `merchant_risk_score < 13.1` (`12,736` rows): **`0.000%`** |
| Risk-Flag Stacking (`0 -> 5` flags) | Escalation: `0.705% -> 3.610% -> 18.175% -> 51.893% -> 83.929% -> 100.0%` + selective geo/category sub-additive saturation (`beta=-0.7964`) |
| Orig (`20k`) vs Synth (`700k`) Shift | `account_balance_usd KS=0.1880 (nWD=0.3971)`, Copula Frobenius `0.2205`, `cvv_retry=2` `16.14% -> 41.73%` |
| Six-Family Regime Complementarity | `TabM PLE` (`0.942546`) / `NN` (`0.941869`) lead `velocity == 0` by `+156 bps`; `Spline-GAM` rescues `230` LGB FNs |

<p align="center">
  <img src="assets/excavation_01_orig_vs_synth_shift.png" width="460" alt="Orig vs Synth Distribution and Copula Shift">
  <img src="assets/excavation_03_archetypes_anomaly.png" width="460" alt="Fraud Archetypes and IsolationForest Contrast">
</p>
<p align="center">
  <img src="assets/excavation_05_xai_shap_ale.png" width="460" alt="Surrogate TreeSHAP and ALE Non-Linearity">
  <img src="assets/excavation_06_cal_roi_complementarity.png" width="460" alt="Calibration, Dollar ROI and Regime Lift">
</p>

</details>

---

## NEXUS // FRAUD INTELLIGENCE — Spatial Research & Decision Command Center

> *"See the patterns. Understand the risk. Reveal the unseen."*

Beyond competition scoring, the `nexus-workbench` release elevates this project into an air-gapped, aggregate-only **Fraud Intelligence & Research Platform** backed by **8 Parquet OLAP cubes** (`artifacts/parquet/`), read-only **DuckDB** (`backend/data/workbench.duckdb`) + SQLite (`workbench.db`), **FastAPI** (`backend/main.py`), an isolated pickle-free LightGBM + Spline-GAM surrogate (`0.948053` OOF with live TreeSHAP, labeled **`[Synthetic Simulation]`**), and a dual-theme **React 18 + TypeScript + Three.js R3F + Plotly + Recharts + Framer Motion + GSAP** interface (`frontend/`):

<p align="center">
  <img src="assets/nexus_entry_landing.png" width="460" alt="NEXUS Intelligence Core 3D Fresnel Landing Portal">
  <img src="assets/nexus_command_center.png" width="460" alt="NEXUS Executive Command Center and 3D Six-Family MDS Matrix">
</p>
<p align="center">
  <img src="assets/nexus_discovery_engine.png" width="760" alt="NEXUS Intelligence Discovery Engine with Epistemic Filtering and Compare/Export">
</p>

### Seven Spatial Environments (`Env 00..06`)
- **`00 Intelligence Core`**: Interactive **3D R3F + custom GLSL Fresnel core** surrounded by 6 model families and 24 outer signal nodes, with Dark/Light theme toggle and `3D: Full / Motion: Reduced / 2D: WebGL Safe` accessibility switcher.
- **`01 Command Center`**: Slot 1 (`0.949422` / LB `0.94960`) telemetry, filterable 45-model leaderboard, and **3D classical MDS model disagreement space** (`1 - Spearman r`).
- **`02 Discovery Engine`**: Search & filter **`12` Epistemic Discoveries** (`6 Validated · 2 Exploratory · 3 Rejected · 1 Inconclusive`) + `15` BH-FDR tests, dedicated Investigation views with tailored Plotly verification charts, bookmarking, side-by-side comparison modal, and `.md`/`.json`/`.csv` report export (`Ctrl/Cmd + K` quick jump).
- **`03 Data & DuckDB Lab`**: Rotatable **3D Feature-Copula Dependence Graph**, dynamic **DuckDB + Parquet OLAP slicer** across `435` segment cubes (`GET /api/research/cube`), and Orig-vs-Synth Wasserstein/KS/PSI/JSD shift explorer.
- **`04 Archetype & Failures`**: Zoomable **3D Fraud Archetype & Stealth Density Landscape** (`K=4`), `IsolationForest` (`0.8666`) failure contrast, exact 2×2×2 Haldane-Anscombe saturation tests (`ST-10`), `FN vs TP` rank-biserial forensics, and 1-click centroid launch into Simulation.
- **`05 Ensemble & ROI`**: Six-family regime dominance (`TabM PLE +156 bps` on `vel==0`, `230` Spline-GAM FN rescues), reliability calibration, and live `POST /api/simulate-threshold` capacity/cost/recovery ROI optimizer across `$1,291,687.48` exposure.
- **`06 Live Simulation`**: 24-feature scenario builder (`DeviceTypeLiteral` synchronized, `[Synthetic Simulation]`), Safe Harbor (`< 5%`) & A0–A3 presets, and real-time TreeSHAP log-odds waterfall.

<details>
<summary>12 Epistemic Research Discoveries (DISC-01..12 · Benjamini-Hochberg FDR Registry)</summary>

| ID | Epistemic State | Finding | Measured Effect |
| :--- | :--- | :--- | :--- |
| `DISC-01` | `Validated` | Continuous numerics stem from discrete pools (`98.3%–100%` collision) | `+0.000477` CV (`Spline-GAM +0.001349`) |
| `DISC-02` | `Rejected` | Sequential `id` carries zero target leakage (`r=-0.000644, q=0.5898`) | `-0.000110` Fold-0 AUC |
| `DISC-03` | `Rejected` | Appending 20k raw orig rows degrades CV (`balance KS=0.1880`) | `-0.000220` CV (kept v2 oracle logits `0.933789`) |
| `DISC-04` | `Validated` | `velocity==0` (`0.039%`) & `mrs<13.1` (`0.000%`) safe harbors | `42x–100x+` risk reduction (`q < 1e-48`) |
| `DISC-05` | `Validated` | Binary flags stack log-linearly except geo/category saturation | Geo `beta=-0.7964`, `z=-11.80` |
| `DISC-06` | `Validated` | Fraud splits into `K=4` behavioral regimes beyond global outliers | `IsoForest 0.8666` vs `0.949422` (`+0.0828`) |
| `DISC-07` | `Validated` | FNs concentrate in low-flag stealth txns & Top-8 collisions | `cvv r_rb=-0.4489`, `mrs r_rb=-0.2589` |
| `DISC-08` | `Validated` | Six-family Rank-Logit (`r<=0.999`) beats best single model `5/5` folds | `+0.000544` ROC-AUC / `+0.001893` PR-AUC |
| `DISC-09` | `Rejected` | Intraday hour (`0..23`) carries negligible fraud seasonality | `Cramer's V = 0.00341`, `q = 0.1499` |
| `DISC-10` | `Exploratory` | Neural tabular models lead GBDTs inside `velocity==0` (`k=19`) | `+156.3 bps` (`TabM 0.942546` vs `LGB 0.926920`) |
| `DISC-11` | `Exploratory` | Integer `.00` dollar amounts show weak elevation (`OR=1.264`) | `Cramer's V = 0.00295` (tiny standalone gain) |
| `DISC-12` | `Inconclusive` | All 5 binary flags active (`n=4`, `4/4`) has wide tail interval | Wilson `95% CI [51.01%, 100.0%]` |

</details>

---

## Repository Structure & Documentation

```text
├── .github/workflows/ci.yml              # ML verify + Workbench API verify + Node 22 build/Vitest CI
├── AGENTS.md                             # NEXUS three-layer constitution & engineering governance rules
├── artifacts/parquet/                    # 8 pre-aggregated OLAP Parquet cubes & 3D spatial embeddings
├── assets/                               # Kaggle screenshots, excavation plots & NEXUS UI captures
├── backend/                              # FastAPI read-only DuckDB+SQLite analytics, Auth/RateLimit & XAI
├── docs/                                 # Governance specs, NEXUS design system & ADR-001..ADR-017
├── frontend/                             # React 18 + TS + Three.js R3F + Plotly + Recharts + Motion UI
├── notebooks/
│   ├── s6e11_final_pipeline.ipynb        # Self-contained Kaggle-ready dual-path pipeline
│   └── s6e11_deep_excavation.ipynb       # 12-track interactive Plotly scientific notebook
├── reports/                              # Verified JSON metrics, deep_eda_report.md & release_readiness.md
├── src/
│   ├── research/                         # 12-track excavation engine, Haldane GLMs, TreeSHAP, nexus_olap.py
│   ├── deep_excavation.py                # Reproducible research runner + workbench DB builder
│   ├── build_deep_notebook.py            # Aggregate-driven Plotly research notebook builder
│   ├── utils.py                          # Shared data loader, canonical CV splits, & submission gate
│   ├── baseline.py ... ensemble.py       # Multi-view 6-family training & strict nested stacking
│   └── evaluate_imbalanced.py            # PR-AUC, Brier, LogLoss, Top-K%, & F1-optimal diagnostics
├── tests/
│   ├── test_pipeline.py                  # ML & leakage verification suite (9/9 locally; 5/5 CI-safe)
│   ├── test_workbench.py                 # API/Security/Registry & DuckDB/B-Spline tests (9/9; 5/5 CI-safe)
│   └── e2e_nexus_playwright.py           # Live headless Chromium E2E & WebGL/a11y/mobile suite
├── Dockerfile.backend                    # Non-root read-only FastAPI + DuckDB + TreeSHAP container
├── Dockerfile.frontend                   # Multi-stage Vite build + Nginx SPA/API proxy
└── docker-compose.yml                    # Local-first 127.0.0.1 stack mounting aggregates :ro
```

- Release Readiness & Hardening Audit: [`reports/release_readiness.md`](reports/release_readiness.md)
- Product & Visual Design System: [`docs/nexus_design_system.md`](docs/nexus_design_system.md)
- Deep 12-Track Scientific Excavation Report: [`reports/deep_eda_report.md`](reports/deep_eda_report.md)
- Retrospective EDA & Shipped Summary: [`reports/eda_and_modeling_plan.md`](reports/eda_and_modeling_plan.md)
- Architecture Decision Records: [`docs/decisions.md`](docs/decisions.md) (`ADR-001` through `ADR-017`)
- Persistent Experiment Log: [`docs/memory.md`](docs/memory.md)

---

## Reproducibility Quickstart

```bash
# 1. Install Python dependencies & run CI-safe verification checks
pip install -r requirements.txt
python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py

# 2. Place Kaggle competition files in playground-series-s6e11/ (read-only), then run full suite:
python -m pytest -v tests/test_pipeline.py tests/test_workbench.py

# 3. Reproduce full 12-track excavation, Parquet OLAP cubes, DuckDB/SQLite stores & surrogate:
python -u src/deep_excavation.py
python -u src/research/nexus_olap.py
python -u src/build_deep_notebook.py

# 4. Launch Local-First NEXUS Command Center via Docker Compose (127.0.0.1:4173):
docker compose up --build

# 5. Or run natively in two terminals + run Frontend Unit & Playwright Chromium E2E suites:
uvicorn backend.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend install && npm --prefix frontend run dev
npm --prefix frontend run build && npm --prefix frontend test
python tests/e2e_nexus_playwright.py
```

For single-click end-to-end execution on Kaggle GPU (`T4`/`P100`), upload [`notebooks/s6e11_final_pipeline.ipynb`](notebooks/s6e11_final_pipeline.ipynb) (auto-detects `/kaggle/input/playground-series-s6e11/` and optional external `credit_card_fraud_2026.csv`).
