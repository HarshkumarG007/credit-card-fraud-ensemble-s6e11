# NEXUS // FRAUD INTELLIGENCE — 6-Family Tabular Stacking Pipeline & Spatial Research Platform (`S6E11`)

[![ML & NEXUS CI](https://github.com/HarshkumarG007/credit-card-fraud-ensemble-s6e11/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshkumarG007/credit-card-fraud-ensemble-s6e11/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.13.5-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React%2018%20%2B%20Three.js-R3F%20%2B%20Plotly-00b4d8)
![DuckDB](https://img.shields.io/badge/OLAP-22%20DuckDB%20%2F%20Parquet%20Cubes-fff000?logo=duckdb&logoColor=black)
![Nested OOF ROC-AUC](https://img.shields.io/badge/Nested%20OOF%20ROC--AUC-0.949422-1f4e79)
![Public LB](https://img.shields.io/badge/Public%20LB-0.94960%20(%231%2C700)-d95f02)
![PR-AUC](https://img.shields.io/badge/PR--AUC-0.526712%20(31.54x%20Prior)-2ca02c)
![Verification](https://img.shields.io/badge/Checks-58%2F58%20NEXUS%20%C2%B7%2032%2F32%20Legacy%20Pytest%20%C2%B7%204%C3%97E2E-10b981)

> *"See the patterns. Understand the risk. Reveal the unseen."*

An end-to-end, leakage-audited, hardware-bounded tabular ML system and air-gapped **Fraud Intelligence & Research Platform** built for **Kaggle Playground Series — Season 6, Episode 11 (*Predicting Credit Card Fraud*)** (`699,960` train rows · `299,984` test rows · `20,000` external CC0 oracle rows · `1.6700%` fraud base rate · `0` exact 24-feature duplicates).

This document serves as both the **System Architecture Reference** and the chronological **Engineering & Research Journal**—tracing every architectural decision (`ADR-001` through `ADR-018`), dead-end failure, root-cause fix, and structural breakthrough from a `0.945729` baseline LightGBM up to a **45-model, 6-family Rank-Logit ensemble (`0.949422` OOF ROC-AUC · `0.94960` Public LB / Global Rank `#1,700`)** and the **NEXUS v2.1 Research Intelligence Platform** (`nexus-v2.1`).

---

## Navigation

1. [Executive Benchmarks & Visual Tour](#executive-benchmarks--visual-tour)
2. [System Architecture: Three-Layer Constitution (`Mermaid` + `ASCII`)](#system-architecture-three-layer-constitution)
3. [Engineering Journal — Part I: Competition ML Pipeline (Phases 0–9)](#engineering-journal--part-i-competition-ml-pipeline-phases-09)
4. [Engineering Journal — Part II: 12-Track Scientific Excavation (Stage A)](#engineering-journal--part-ii-12-track-scientific-excavation-stage-a)
5. [Engineering Journal — Part III: NEXUS v2.0.0 Hardened Release Candidate (`c2d506e`)](#engineering-journal--part-iii-nexus-v200-hardened-release-candidate-c2d506e)
6. [Engineering Journal — Part IV: NEXUS v2.1 Research Intelligence (`M1`–`M5`)](#engineering-journal--part-iv-nexus-v21-research-intelligence-m1m5)
7. [Production Failure & Root-Cause Resolution Ledger](#production-failure--root-cause-resolution-ledger)
8. [API Contract, Security & Governance Boundary](#api-contract-security--governance-boundary)
9. [Repository Map & Full Documentation Index](#repository-map--full-documentation-index)
10. [Quality Gates, Branch Policy & Reproducibility Quickstart](#quality-gates-branch-policy--reproducibility-quickstart)

---

## Executive Benchmarks & Visual Tour

| Dimension | Verified Metric / State | Source of Truth |
|---|---|---|
| **Slot 1 Ensemble (`F1_Pruned_r0999_RankLogit_C0.10`)** | **`0.949422` OOF ROC-AUC** (`0.044623` LogLoss · **`0.526712` PR-AUC** [`31.54×` prior] · `0.010799` Brier) | [`reports/final_imbalanced_diagnostics.json`](reports/final_imbalanced_diagnostics.json) |
| **Kaggle Public Leaderboard** | **`0.94960` Peak (`#1,700` Global)** from View D+ pruned (`0.949416` CV); **`0.94958`** Latest from Slot 1 | [`assets/kaggle_leaderboard.png`](assets/kaggle_leaderboard.png) |
| **Best Single Model** | **`0.948878` OOF ROC-AUC** (`lgb_vd_3seed`, 3 seeds `{42, 2026, 777}`, `+0.003149` over baseline) | [`reports/item9_ensemble_results.json`](reports/item9_ensemble_results.json) |
| **Slot 2 Non-Negative Hedge** | **`0.949371` OOF ROC-AUC** (`D_Nested_Rank_NM_AUC_ge_0.945`, Spearman `r = 0.999283` vs Slot 1) | [`src/ensemble.py`](src/ensemble.py) |
| **Zero-Leakage Guarantee** | **`max \|va1 - va2\| = 0.00e+00`** across Views B, C, D (`134`), D+ (`151`), E (`143`) | [`tests/test_pipeline.py`](tests/test_pipeline.py) |
| **Interactive Surrogate (`[Synthetic Simulation]`)** | **`0.948053` OOF ROC-AUC** (`0.80 LightGBM + 0.20 Spline-GAM`, Spearman `r = 0.982247` vs Slot 1, B-spline error `< 1e-10`) | [`backend/surrogate_scorer.py`](backend/surrogate_scorer.py) |
| **Unified Analytics Layer (`nexus-v2.1`)** | **`22` Parquet OLAP Cubes + Read-Only DuckDB** (`0` runtime SQLite or monolithic JSON reads) | [`src/research/build_nexus_v21_olap.py`](src/research/build_nexus_v21_olap.py) |
| **Verification Matrix** | **`58/58` NEXUS pytest · `32/32` legacy pytest** (`9/9` ML CI + `11/11` WB CI), **`1,620` / `2,969` Vite modules**, **Vitest `5/5` + `1/1`**, **Playwright 4×E2E `0` errors** | [`docs/testing.md`](docs/testing.md) |

### Kaggle Public Leaderboard Verification

<p align="center">
  <img src="assets/kaggle_leaderboard.png" width="840" alt="Kaggle Global Leaderboard Rank #1700 with 0.94960 Best Public LB and 0.94958 Latest Submission">
</p>

<p align="center">
  <em>Live Kaggle Public Leaderboard verification (personal handle cleanly redacted per <code>ADR-016</code>): Global Rank <strong>#1,700</strong> at <code>0.94960</code> peak Public LB and <code>0.94958</code> latest Slot 1 submission, confirming tight offline-to-online alignment.</em>
</p>

### NEXUS // FRAUD INTELLIGENCE v2.1 Flagship Platform (`Env 00` – `Env 07` + Mobile)

<p align="center">
  <img src="assets/nexus_entry_landing.png" width="465" alt="NEXUS Env 00 Intelligence Core 3D Fresnel Portal with Camera Preset Controls">
  <img src="assets/nexus_command_center.png" width="465" alt="NEXUS Env 01 Command Center showing 45-model leaderboard and 3D MDS Space">
</p>
<p align="center">
  <em>Top Left (<code>Env 00</code>): Three.js/R3F GLSL Fresnel Intelligence Core with accessible camera toolbar (<code>Core Orbit [1]</code>..<code>Core Zoom [4]</code>) and telemetry strip.<br>
  Top Right (<code>Env 01</code>): Executive Command Center displaying Slot 1 telemetry (<code>0.949422</code> / <code>0.526712</code> PR-AUC / <code>0.010799</code> Brier), 3D MDS Disagreement Space (<code>Top Manifold [2]</code>), and filterable 45-model leaderboard.</em>
</p>

<p align="center">
  <img src="assets/nexus_discovery_engine.png" width="465" alt="NEXUS Env 02 Epistemic Discovery Engine with Validated, Exploratory, Rejected, Inconclusive filtering and Markdown/JSON/CSV export">
  <img src="docs/screenshots/v21_env07_autopsy_lab.png" width="465" alt="NEXUS Env 07 Experiment Autopsy Lab showing 64 Controlled Runs Ledger and Causal Post-Mortem Dossier">
</p>
<p align="center">
  <em>Left (<code>Env 02</code>): Epistemic Discovery Engine (<code>12</code> formal findings across <code>6 Validated · 2 Exploratory · 3 Rejected · 1 Inconclusive</code>) with bookmarking, comparison, and <code>.md</code>/<code>.json</code>/<code>.csv</code> export.<br>
  Right (<code>Env 07</code>): Experiment Autopsy Lab indexing <code>64</code> normalized ablation runs (<code>24</code> 5-fold OOF vs <code>35</code> Fold-0 probes vs <code>5</code> transfer checks) with Hypothesis → Delta → Causal Post-Mortem dossiers.</em>
</p>

<p align="center">
  <img src="docs/screenshots/v21_env03_data_duckdb.png" width="465" alt="NEXUS Env 03 Data and DuckDB Lab with 3D Feature Copula Graph, OLAP Slicer, Distribution-Shift Stress Simulator, and Codebook Inspector">
  <img src="docs/screenshots/v21_env04_archetype_ale.png" width="465" alt="NEXUS Env 04 Archetypes and Failures with 3D Fraud Density Terrain, Haldane-Anscombe Interaction GLMs, TreeSHAP, and Bivariate ALE Surfaces">
</p>
<p align="center">
  <em>Left (<code>Env 03</code>): Data &amp; DuckDB Lab — Interactive 3D Feature-Copula Graph, parameterized OLAP segment explorer (<code>435</code> cells), 5-scenario Stress Simulator, and BH-FDR Codebook Point-Mass Inspector (<code>velocity_score = 0.0</code> safe harbor at <code>q &lt; 1e-4</code>).<br>
  Right (<code>Env 04</code>): Archetype &amp; Failures — 3D Density Terrain (<code>K=4</code> regimes), closed-form <code>2×2×2</code> Haldane-Anscombe GLMs (<code>beta=-0.7964, z=-11.80</code>), FN-vs-TP shifts (<code>r=-0.4489</code>), TreeSHAP, 1D ALE, and centered 2nd-order Bivariate ALE surface.</em>
</p>

<p align="center">
  <img src="docs/screenshots/v21_env05_ensemble_rescue.png" width="465" alt="NEXUS Env 05 Ensemble and ROI with Decision Policy Simulator, 15-Bin Reliability Curve, Regime Matrix, and 7x7 Six-Family Rescue Matrix">
  <img src="docs/screenshots/v21_env06_simulation_cf.png" width="465" alt="NEXUS Env 06 Live Simulation with 24-Feature Scorer, Live TreeSHAP, Constrained Counterfactual Recourse Paths, Sensitivity Sweep, and M2 Lab">
</p>
<p align="center">
  <em>Left (<code>Env 05</code>): Ensemble &amp; ROI Studio — Synchronized financial ROI optimizer (<code>$428,036</code> net benefit, <code>4.53x</code> ROI), Dollar vs Case Capture, Operational Regime Matrix, 15-bin Reliability Curve (<code>ECE=0.00039</code>), and <code>7×7</code> Six-Family Rescue/Conflict Matrix (<code>Neural-Emb</code> <code>113</code> solo TPs / <code>287</code> LGB rescues).<br>
  Right (<code>Env 06</code>): Live Simulation &amp; Recourse Sandbox — <code>[Synthetic Simulation]</code> 24-feature surrogate scorer, TreeSHAP waterfall, Constrained Beam-Search Counterfactual paths (<code>0</code> immutable violations), Batch Sensitivity Sweep (<code>11</code> scenarios in <code>25.4 ms</code>), and M2 699,960-row discordance lab (<code>0.1656</code> bound).</em>
</p>

<p align="center">
  <img src="docs/screenshots/v21_mobile_command.png" width="320" alt="NEXUS v2.1 Mobile Responsive Command Center at 390x844">
</p>
<p align="center">
  <em><strong>NEXUS v2.1 Mobile Layout (<code>390×844</code>)</strong> — Responsive navigation and stacked KPI cards verified by Playwright E2E with <code>0</code> horizontal overflow or console/HTTP errors.</em>
</p>

### Clean-Room NEXUS Research Portal (`nexus/`, N1–N5 — All 14 Real-Bundle Routes, Accessibility & Design Tokens)

> Hydrated strictly from `nexus/artifacts/bundle/` (`bundle v1.0.0`, `is_mock: false`, `export_gate v1.2.0 PASS`) over FastAPI + in-memory DuckDB (`?mode=api`), with zero raw competition rows and `n >= 50` cell enforcement.

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_landing_desktop.png" width="465" alt="Clean-Room NEXUS Landing Page with WebGL2 49-Column Risk Lattice and Real Bundle v1.0.0">
  <img src="docs/nexus/screenshots/n4b_real_command_desktop.png" width="465" alt="Clean-Room NEXUS Command Center showing Slot1 0.949421, 95% CI Whiskers, Clone-Pruning Trajectory, Gate PASS v1.2.0, and 12 Discoveries">
</p>
<p align="center">
  <em>Left (<code>/</code> Entry): WebGL2 49-column risk lattice (<code>Isometric / Overhead / Side / Reset View</code>) connected cleanly to <code>/api/v1/overview + /api/v1/health</code>.<br>
  Right (<code>/command</code>): Headline KPIs (<code>0.949421</code> Slot 1 / <code>0.949380</code> Slot 2 / <code>0.948878</code> single), 95% CI whiskers, Clone-Pruning Trajectory (peak <code>n=38</code> at <code>0.94942</code>), Bundle Integrity (<code>VERIFIED · PASS v1.2.0 · 20 tables</code>), and 12-discovery epistemic snapshot.</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_discoveries_desktop.png" width="465" alt="Clean-Room NEXUS Discovery Feed and Epistemic Evidence Trail D001 to D012">
  <img src="docs/nexus/screenshots/n4b_real_models_desktop.png" width="465" alt="Clean-Room NEXUS Models Lab with 6-Family Filters, Correlation Heatmap, Collinearity Pairs, and 45-Model Registry">
</p>
<p align="center">
  <em>Left (<code>/lab/discoveries</code>): Full <code>D001..D012</code> Epistemic Ledger with status filters (<code>ALL / Validated / Exploratory / Rejected / Inconclusive</code>) and support counts.<br>
  Right (<code>/lab/models</code>): 6-Family filters, interactive correlation cutoff slider (<code>r &gt;= 0.95</code>, <code>300</code> edges), strong collinearity pairs, and 45-model leaderboard table.</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_features_desktop.png" width="465" alt="Clean-Room NEXUS Features Lab with WebGL2 3D Feature Network, Discrete Codebook Table, and T03 Out-of-Fold TreeSHAP Ranking">
  <img src="docs/nexus/screenshots/n4b_real_archetypes_desktop.png" width="465" alt="Clean-Room NEXUS Archetypes Lab with WebGL2 3D Risk Terrain and K=5 Behavioural Cluster Aggregates ARI=0.982">
</p>
<p align="center">
  <em>Left (<code>/lab/features</code>): WebGL2 Feature Network, Discrete Codebook collision table (<code>4..49,123</code> unique values, `1.000` orig overlap), and <strong>T03 Out-of-Fold TreeSHAP Attribution Ranking</strong> (<code>#1 merchant_risk_score 0.6702</code>, <code>#2 velocity_score 0.5345</code>).<br>
  Right (<code>/lab/archetypes</code>): WebGL2 <code>10×10</code> Fraud Risk Terrain (every cell <code>n &gt;= 50</code>) paired with reproducible <code>K=5</code> clusters (<code>ARI = 0.982</code>).</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_errors_desktop.png" width="465" alt="Clean-Room NEXUS Hard-Miss Errors Segments Table">
  <img src="docs/nexus/screenshots/n4b_real_calibration_desktop.png" width="465" alt="Clean-Room NEXUS 15-Bin Calibration Reliability Curve SVG and Subgroup Table">
</p>
<p align="center">
  <em>Left (<code>/lab/errors</code>): Hard-Miss False Negative segment table with Wilson CIs (<code>no_flags_active FN Rate 0.749</code> across <code>3,984</code> positives).<br>
  Right (<code>/lab/calibration</code>): Interactive Model &amp; Subgroup Reliability Curve SVG against the ideal diagonal with 11+ probability support bins.</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_operating_desktop.png" width="465" alt="Clean-Room NEXUS Operating Points and Client-Side Cost-Ratio Threshold Simulator">
  <img src="docs/nexus/screenshots/n4b_real_validity_desktop.png" width="465" alt="Clean-Room NEXUS Validity Audits, Rejected Experiments Table, and T02 Covariate Shift Controls">
</p>
<p align="center">
  <em>Left (<code>/lab/operating</code>): Client-side score threshold &amp; cost-ratio simulator (<code>56.6% / 49.3%</code>, <code>10,166</code> flagged) paired with Top-<code>1%..20%</code> operational alert tiers.<br>
  Right (<code>/lab/validity</code>): Leakage audit matrix (<code>leakage_permutation_max_delta = 0</code>, <code>adversarial_auc = 0.500144</code>), Rejected experiments ledger, and <strong>T02 Covariate Shift Controls</strong> (<code>train_vs_test = 0.500144</code> vs <code>train_vs_external = 0.88703</code>).</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_sim_desktop.png" width="465" alt="Clean-Room NEXUS Simulation View in Dark Theme with Dynamic 0.942682 OOF AUC Banner and API Connected Score">
  <img src="docs/nexus/screenshots/n4b_real_sim_light_desktop.png" width="465" alt="Clean-Room NEXUS Simulation View in WCAG AA Verified Light Theme">
</p>
<p align="center">
  <em>Left (<code>/sim</code> Dark) &amp; Right (<code>/sim</code> Light): Transparent Additive Surrogate Playground hydrated from <code>/api/v1/simulate</code> — dynamic <code>0.942682 reference OOF AUC</code> banner, top-6 numeric feature bin sliders, <code>SIMULATION</code> label, log-odds contribution bars, and Playwright-verified WCAG AA contrast (<code>&gt;= 4.5:1</code>) in both themes.</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_2dsafe_features_desktop.png" width="465" alt="Clean-Room NEXUS 2D WebGL Safe Fallback SVG Feature Constellation">
  <img src="docs/nexus/screenshots/n4b_real_2dsafe_archetypes_desktop.png" width="465" alt="Clean-Room NEXUS 2D WebGL Safe Fallback 10x10 Terrain Heatmap">
</p>
<p align="center">
  <em><strong><code>2D: WebGL Safe: ON</code> Accessibility Mode:</strong> Instant SVG fallbacks replace WebGL2 canvases without losing interactivity — Feature Constellation + TreeSHAP (Left) and <code>10×10</code> Archetype Risk Heatmap (Right).</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n4b_real_report_desktop.png" width="465" alt="Clean-Room NEXUS Markdown Report Export Preview from /api/v1/report/export">
  <img src="docs/nexus/screenshots/n4b_real_about_desktop.png" width="465" alt="Clean-Room NEXUS About Boundaries and Verified Bundle v1.0.0 Attestations">
</p>
<p align="center">
  <em>Left (<code>/report</code>): Live Markdown Discovery Export Preview hydrated from <code>POST /api/v1/report/export</code> with SHA-256 bundle hash &amp; non-causal caveats.<br>
  Right (<code>/about</code>): Dynamic boundary attestation reflecting active bundle metadata (<code>v1.0.0 · gate v1.2.0 · 20 verified tables · K_MIN = 50</code>).</em>
</p>

<p align="center">
  <img src="docs/nexus/screenshots/n1_design_desktop.png" width="465" alt="Clean-Room NEXUS Design Tokens and Accessible Colour Palette WCAG AA Ratios">
  <img src="docs/nexus/screenshots/n1_command_desktop.png" width="465" alt="Clean-Room NEXUS N1 Mock Bundle Command Center Verification View">
</p>
<p align="center">
  <img src="docs/nexus/screenshots/n1_sim_desktop.png" width="465" alt="Clean-Room NEXUS N1 Mock Bundle Simulator in Light Theme">
  <img src="docs/nexus/screenshots/n4b_real_command_mobile.png" width="240" alt="Clean-Room NEXUS Command Center Mobile 390x844 Connected to Real Bundle API">
</p>
<p align="center">
  <em><strong>Design System, Mock Isolation &amp; Mobile Parity:</strong> Design Token palette with exact Dark/Light WCAG AA contrast ratios (Top Left), standalone <code>N1 MOCK BUNDLE</code> Command &amp; Light Simulator verification views (Top Right / Bottom Left), and <code>390×844</code> Mobile Command Center connected to the real bundle API (Bottom Right).</em>
</p>

---

## System Architecture: Three-Layer Constitution

Governed by root [`AGENTS.md`](AGENTS.md), the repository enforces strict decoupling across three layers—guaranteeing that exploration, web serving, and interactive 3D visualization can evolve independently without touching raw competition CSVs or leaking validation labels.

### Layer Separation & Data Flow (`Mermaid`)

```mermaid
flowchart TB
    subgraph L1["LAYER 1 — NEXUS RESEARCH (src/, src/research/, reports/, notebooks/)"]
        Vault["Read-Only Competition Vault (699,960 train / 299,984 test / 20k CC0 orig)"]
        Splits["Locked StratifiedKFold(n_splits=5, shuffle=True, random_state=42)"]
        Oracles["Out-of-Dataset 20k Oracles (v1 LGBM+CatBoost & v2 Stump/D2/GAM)"]
        Views["Leak-Free Feature Views: B (96) -> C (125) -> D (134) -> D+ (151) -> E (143)"]
        Zoo["45 Level-1 Models Across 6 Families (LGBM, XGB CUDA, CatBoost, Spline-GAM, TabM, ResMLP)"]
        Ens["Collinearity Dedup (r <= 0.999 -> 39/45) + Nested Rank-Logit LR (0.949422)"]
        Exc["12-Track Excavation + M1-M5 Research Compute (Autopsy, CF Audit, ALE, Stress, Codebook, Rescue)"]
        Vault --> Splits --> Views
        Oracles --> Views --> Zoo --> Ens
        Vault & Ens --> Exc
    end

    subgraph L2["LAYER 2 — NEXUS INTELLIGENCE (backend/, artifacts/)"]
        Parquet["22 Columnar Parquet OLAP Cubes (artifacts/parquet/*.parquet)"]
        Duck["Read-Only DuckDB Engine (workbench.duckdb, read_only=True, '?' Bound SQL)"]
        Surr["Pickle-Free SurrogateEngine (0.80 LGBM + 0.20 Cox-de Boor B-Spline, 0.948053)"]
        Recourse["Beam-Search Counterfactual Solver (HARD_IMMUTABLE + AUTH_SECURITY_RANK)"]
        Sec["Security Middleware (XFF CIDR + LRU/Redis Limiter + X-NEXUS-API-Key + /api/metrics)"]
        FastAPI["FastAPI Service Layer (22 REST Endpoints, Pydantic v2 extra='forbid')"]
        Parquet --> Duck --> FastAPI
        Surr --> Recourse --> FastAPI
        Surr --> FastAPI
        Sec --> FastAPI
    end

    subgraph L3["LAYER 3 — NEXUS EXPERIENCE (frontend/, Docker Compose)"]
        SPA["React 18 + TS + Tailwind v4 SPA (Env 00..07, Dark/Light Themes, Ctrl+K Dock)"]
        Three["4 Lazy-Loaded Three.js / R3F Scenes + CameraPresetControls (ARIA + Keyboard)"]
        Charts["Exact 2D Scientific Plots (Plotly Cartesian + Recharts + Non-Causal Notices)"]
        Nginx["Nginx Proxy (:4173) + Docker ReadonlyRootfs=true + Optional Redis (:6379)"]
        FastAPI <--> Nginx <--> SPA
        SPA --> Three & Charts
    end

    Exc -->|"Offline ETL (Zero runtime CSV/SQLite/JSON access)"| Parquet
    Vault -.->|"FORBIDDEN: Raw rows never cross L1 -> L2"| L2
```

### Physical Storage, Network & Serving Topology (`ASCII Architecture`)

```text
+===================================================================================================+
| OFFLINE LAYER 1: RESEARCH & COMPETITION PIPELINE (Strict Guardrail: RAM < 11.5 GiB | 10 CPU | 1 GPU) |
+===================================================================================================+
| playground-series-s6e11/ (READ-ONLY)       External/credit_card_fraud_2026.csv (20,000 x 26 CC0)  |
|   ├── train.csv (699,960 x 26, SHA Verified)   └──► train_orig_oracle{,_v2}.py -> oof/*.npz       |
|   └── test.csv  (299,984 x 25, SHA Verified)                                                      |
|         │                                                                                         |
|         ▼  utils.py::load_raw_data() [float32/int8/int32 downcast + gc.collect()]                 |
|   Inner-5-Fold bincount WOE TEs (0.00e+00 permutation diff) -> Views B(96)..D(134)..D+(151)..E(143)|
|         │                                                                                         |
|         ▼  6-Family Zoo (45 aligned OOF + Test arrays in oof/*.npy) -> src/ensemble.py            |
|   Slot 1: submissions/submission.csv (0.949422 OOF / 0.94960 LB Peak / PR-AUC 0.526712)           |
|   Slot 2: submissions/submission_rank_blend.csv (0.949371, r=0.999283)                            |
|         │                                                                                         |
|         ▼  src/deep_excavation.py + src/research/{validate_counterfactuals,compute_robustness_ale, |
|            compute_family_and_codebook,experiment_autopsy,build_nexus_v21_olap}.py                |
+=========|=========================================================================================+
          | Materializes immutable aggregates + pickle-free tree/spline weights (:ro in containers)
          ▼
+===================================================================================================+
| SERVING LAYER 2: NEXUS INTELLIGENCE (127.0.0.1:8000 · backend/main.py · FastAPI 2.1.0)            |
+===================================================================================================+
| [artifacts/parquet/*.parquet — 22 Cubes] ──► backend/data/workbench.duckdb (duckdb read_only=True)|
|   ├── Core (8): models_registry, feature_copula_3d, copula_edges, archetype_manifold_3d,          |
|   │             olap_segment_cubes, discoveries, statistical_tests, operating_points              |
|   ├── M1  (+6): experiments_autopsy (64), error_subgroups_audit (20), ensembles_registry,         |
|   │             fraud_archetypes, analytical_scalars, track_sections                              |
|   ├── M2  (+2): surrogate_approximation_bins, counterfactual_validation_cohorts (4 policies)      |
|   ├── M3  (+2): bivariate_ale_surfaces (256 cells), distribution_shift_stress (75 points)         |
|   └── M5  (+4): codebook_feature_summaries (9), codebook_point_masses (138),                      |
|                 six_family_rescue_matrix (98), family_coverage_summary (12)                       |
|                                                                                                   |
| [artifacts/surrogate/] (Pickle-Free JSON/Boosters) ──► SurrogateEngine (0.948053 OOF) + TreeSHAP  |
|                                                         └──► solve_counterfactual_recourse()      |
| [Middleware Chain]:                                                                               |
|   1. _extract_client_ip() -> Honors X-Forwarded-For ONLY for NEXUS_TRUSTED_PROXIES CIDRs          |
|   2. _check_rate_limit()  -> RedisSlidingWindowRateLimiter (RESP2 TCP/TLS) OR OrderedDict LRU     |
|   3. _is_auth_protected() -> Constant-time X-NEXUS-API-Key (401 on /api/* except /api/health)     |
|   4. _METRICS             -> Bounded-cardinality Prometheus 0.0.4 (GET /api/metrics)              |
|   5. Security Headers     -> nosniff · DENY · strict-origin · Cache-Control: no-store             |
+=========|=========================================================================================+
          | HTTP/JSON over loopback or Docker internal bridge (`frontend/nginx.conf`)
          ▼
+===================================================================================================+
| EXPERIENCE LAYER 3: NEXUS EXPERIENCE (127.0.0.1:4173 · React 18 / TypeScript / Vite / R3F)        |
+===================================================================================================+
| Env 00: Intelligence Core   ── GLSL Fresnel Core + 6 Families + 24 Signals   (CameraPresetToolbar)|
| Env 01: Command Center      ── 45-Model Leaderboard + 3D MDS Disagreement     (CameraPresetToolbar)|
| Env 02: Discovery Engine    ── 12 DISC Records + Compare + .md/.json/.csv Export                  |
| Env 03: Data & DuckDB Lab   ── 3D Copula Network + Stress Simulator + Codebook Inspector          |
| Env 04: Archetype & Failure ── 3D Density Terrain + Haldane GLMs + 2D Bivariate ALE Surfaces      |
| Env 05: Ensemble & ROI      ── Regime Dominance + 15-Bin Calibration + ROI + 7x7 Rescue Matrix    |
| Env 06: Live Simulation     ── 24-Feature Scenario + TreeSHAP + Counterfactual + Sweep + M2 Lab   |
| Env 07: Autopsy Lab         ── 64 Experiment Ledger + Causal Dossier + Scope-Checked Compare      |
+===================================================================================================+
```

### Live Request Lifecycle & Security Boundary (`POST /api/counterfactual`)

```mermaid
sequenceDiagram
    autonumber
    participant UI as Env 06 Simulation UI
    participant MW as Security Middleware
    participant RL as Redis / OrderedDict Limiter
    participant API as FastAPI + Pydantic v2 (extra="forbid")
    participant Solver as Beam-Search Recourse Solver
    participant Surr as SurrogateEngine + DuckDB

    UI->>MW: POST /api/counterfactual (24 features, target=0.1656)
    MW->>MW: Extract IP (XFF checked strictly against NEXUS_TRUSTED_PROXIES)
    MW->>RL: allow(client_ip, limit_per_min)
    alt Rate exceeded or fail-closed Redis error
        RL-->>UI: 429 Too Many Requests + Retry-After: 60
    end
    MW->>MW: Verify X-NEXUS-API-Key via hmac.compare_digest (if NEXUS_API_KEY set)
    MW->>API: Forward request
    API->>API: Validate DeviceTypeLiteral / MerchantCategoryLiteral / numeric bounds
    API->>Solver: solve_counterfactual_recourse(req)
    Solver->>Solver: Enforce HARD_IMMUTABLE_FEATURES + monotonic AUTH_SECURITY_RANK
    Solver->>Surr: Batch score depth 1..max_changes beam candidates + 5 fold probs
    Surr->>Surr: Query surrogate_approximation_bins (DuckDB read_only=True)
    Surr-->>Solver: Slot-1 discordance risk % + fold dispersion
    Solver-->>MW: is_surrogate_simulation: true + Non-Causal epistemic_warning
    MW-->>UI: 200 OK + Cache-Control: no-store + nosniff
```

---

## Engineering Journal — Part I: Competition ML Pipeline (Phases 0–9)

Every modeling choice across Phases 0–9 followed a disciplined scientific loop (`ADR-0001`–`ADR-016`): **Hypothesis → Single-Variable Test on Locked 5 Folds → Effect vs Empirical Noise Floor ($\varepsilon = 0.000073$) → Promote or Reject & Document**.

### 1. Foundations, Memory Engineering & Negative Ablation Discipline

- **Challenge 1 — Raw Data Integrity & Split Design:**
  - Inspected `699,960` train rows (`11,689` positives, `1.66995%`) and `299,984` test rows with sequential disjoint IDs (`0..699,959` vs `699,960..999,943`).
  - **Key Finding:** Zero NaNs, zero exact 24-feature duplicates, flat target rate across `id` deciles (`1.587%–1.734%`), and Adversarial 3-fold LightGBM AUC = **`0.500631`** (`PSI < 0.00014` across all numerics, zero unseen test categories).
  - **Decision (`ADR-001`):** Locked canonical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` in [`src/utils.py`](src/utils.py) for every feature view, model trainer, and nested meta-learner.
- **Challenge 2 — Hardware & Latency Bottlenecks (`15.73 GiB` Host RAM):**
  - Pandas `float64` views multiplied memory across 5 folds; naive Pandas object-groupby target encoding inside inner folds took **`~50s/fold`** and triggered a `bool` `np.percentile` TypeError in early EDA.
  - **Solution:** Immediate in-place downcasting (`bool -> int8`, `float64 -> float32`, `int -> int32` in [`utils.load_raw_data()`](src/utils.py)) paired with explicit `gc.collect()`, and rewriting inner-5-fold centered log-odds WOE TE using vectorized `pd.factorize` / `np.unique` + `np.bincount` in [`src/features.py`](src/features.py) (**`< 1s/fold`**, `max |va1 - va2| = 0.00e+00`).

<p align="center">
  <img src="reports/eda_overview.png" width="465" alt="Top-12 LGBM Feature Gain, Binary Flag Risk Stacking, CVV Retry Density, and Merchant Category Fraud Rates">
  <img src="reports/eda_quantiles.png" width="465" alt="15-Quantile Fraud Escalation Curves for merchant_risk_score, velocity_score, customer_age, and amount_usd">
</p>
<p align="center">
  <em>Left (<a href="reports/eda_overview.png"><code>reports/eda_overview.png</code></a>): Top LightGBM split gains (<code>cvv_retry_count</code>, <code>merchant_risk_score</code>, <code>velocity_score</code>), exponential binary-flag escalation (<code>0 -> 5</code> flags: <code>0.705% -> 100.0%</code>), zero-spiked <code>cvv_retry_count</code> density, and high-risk merchant categories (<code>Gift Cards 7.30%</code>, <code>Crypto Exchange 6.55%</code>).<br>
  Right (<a href="reports/eda_quantiles.png"><code>reports/eda_quantiles.png</code></a>): 15-quantile risk escalation showing smooth tail acceleration on <code>merchant_risk_score</code>/<code>velocity_score</code> alongside non-monotone discrete spikes in <code>customer_age</code> and bimodal tail behavior in <code>amount_usd</code>.</em>
</p>

### 2. Capacity Control, Oracle Discovery & The View D Codebook Breakthrough

- **Why Shallow Trees Beat Default Trees (`ADR-003`, `ADR-007`):** With a `58.88:1` negative-to-positive ratio, default LightGBM (`num_leaves=31`, `0.945729`) memorized majority-class noise. Sweeping tree capacity downward paired with finer split binning (`num_leaves=4, max_bin=1024, colsample_bytree=0.45`) climbed `+0.002333` on raw 24 features alone (`lgb_L4_b1024 = 0.948062`, `LogLoss = 0.045125`).
- **Why Row Appending Failed & Oracle Logits Won (`ADR-006`, `ADR-009`):** Appending the `20,000` CC0 `credit_card_fraud_2026.csv` rows directly into outer training folds degraded 5-fold CV by **`-0.000220`** (`0.947842` vs `0.948062`) due to synthetic-vs-original copula & balance drift (`account_balance_usd KS = 0.1880`). Setting `keep_orig_train_aug = False` and instead transferring out-of-dataset 5-fold oracle predictions (`orig_lgb_stump = 0.933789` transfer AUC) anchored **View B (`96` cols -> `0.948868` CV / `0.94865` LB)** and gain-pruned **View C (`125` cols -> `0.948917` CV)**.
- **What Turned the Tide — Residual Forensics (`src/probe_error_and_exact_te.py`, `ADR-012`):** Inspecting per-row validation error on `lgb_3seed` showed **`72.58%` of global binary log-loss came from the 11,689 positives**, spiking `5.15×–8.57×` at exact recurring continuous values (`hours_since_last_txn = 3.56`, `merchant_risk_score = 72.9`). Auditing unique counts across `999,944` combined rows proved **every continuous-looking feature drew from a finite synthetic codebook** (`98.3%–100.0%` collision rate). Computing leak-free inner-OOF centered log-odds target encodings across **`EXACT_CODEBOOK_9`** (`smooth_m = 10.0`, **View D `134` cols**) boosted Fold-0 LGB `+0.000829`, surged **5-fold `Spline-GAM` by `+0.001349` to `0.948204`**, and lifted the stack by **`+0.000477`** in one stage (`0.948917 -> 0.949394`, Public LB `0.94941 #1,713`).
- **Disciplined Negative Ablations (Rejected & Logged):**

| Rejected Hypothesis | Scope | Measured Result | Delta vs Ref | Root Cause & Action |
|---|---|---|---|---|
| **Append 20k Original Rows (`aug_orig_20k_append`)** | 5-Fold OOF | `0.947842` | **`-0.000220`** | Balance/copula generative shift degraded comp calibration (`ADR-009`) |
| **43 Engineered Ratios (`+GroupA+B`)** | 5-Fold OOF | `0.946947` | **`-0.000371`** | Collinear ratios diluted `colsample_bytree` across shallow `L=3..5` splits |
| **5 Speculative Signal Blocks (`A..E`)** | Fold-0 Probe | `0.946405–0.946658` | **`-0.000110..-0.000363`** | Row `id` diffs, orig kNN, 3/4-way TEs, kinematic ratios all overfit noise |
| **Joint 62k Sparse OHE LogisticRegression (`sparse_ohe_lr`)** | 5-Fold OOF | `0.937965` | `-0.000327` meta | Unregularized sparsity underperformed; excluded `< 0.9450` gate |
| **Aggressive Clone Pruning (`r <= 0.995` / `0.997`)** | Nested 5-Fold | `0.949365` / `0.949367` | `-0.000057` | Dropped useful cross-view GBDT variance vs optimal `r <= 0.999` (`39/45`) |

### 3. Six-Family Diversity, Rank-Logit Stacking & Operational Calibration

- **View D+ (`151` cols)** added `+9` codebook `log1p(count)` + `8` discrete TEs (`lgb_vd_3seed = 0.948878` **#1 Single Model**, **Public LB Peak `0.94960` / `#1,700` Global**).
- **View E (`143` cols)** paired View D (`134`) + `3` v2 shallow stump/D2/GAM logits + `6` exact 2-way codebook TEs (`smooth_m=15.0`) and unlocked **`nn_emb_ve`** (`EntityGatedResMLP`: SwiGLU + rare-tail `min_freq=5` codebook embeddings + linear skip, `645.9s` CPU 10T, per-fold `rank_logit + brentq` calibration), surging **`+0.006232`** over raw MLP (`0.940602 -> 0.946834`, earning `+0.07758` weight in Slot 1).
- **Nested-CV Selection Across `45` Aligned Models (`src/ensemble.py`):** Greedy collinearity deduplication at Spearman `r <= 0.999` removed `6` near-clones and stacked `39` models via L2 Rank-Logit LR (`C=0.10`), reaching **`0.949422` OOF ROC-AUC** (`0.044623` LogLoss, **`0.526712` PR-AUC**).

<p align="center">
  <img src="assets/cv_lb_progression.png" width="465" alt="Monotonic 5-Fold CV to Public LB Progression and Six-Family Non-Negative Meta Weights">
  <img src="assets/operational_pr_tradeoff.png" width="465" alt="Slot 1 Operational Alert Queue Precision Recall Tradeoff and F1-Optimal Confusion Matrix">
</p>
<p align="center">
  <em>Left (<a href="assets/cv_lb_progression.png"><code>assets/cv_lb_progression.png</code></a>): Systematic validation climb from Baseline <code>0.94573</code> through Shallow Raw, View B..D+ (<code>0.94960</code> LB), and Slot 1 <code>0.949422</code> alongside the six structurally distinct model families.<br>
  Right (<a href="assets/operational_pr_tradeoff.png"><code>assets/operational_pr_tradeoff.png</code></a>): Non-selecting imbalanced diagnostics (<code>src/evaluate_imbalanced.py</code>) — <code>Top 1.0%</code> (7,000 alerts: <strong>66.24% precision</strong>, 39.67x lift) and <code>F1-Optimal</code> (<code>thr=0.26817</code>, 10,091 alerts: <strong>51.52% F1</strong>, <code>TN=683,790 / FP=4,481 / FN=6,079 / TP=5,610</code>).</em>
</p>

<details>
<summary>Complete Level-1 Model Family &amp; Final Ensemble Benchmark Table</summary>

| Family / Candidate | Key Config / Pool | 5-Fold OOF ROC-AUC | OOF LogLoss | Role |
|---|---|---:|---:|---|
| **Baseline LightGBM** | `num_leaves=31`, 24 raw cols | `0.945729` | `0.046159` | Phase 1 anchor |
| **LightGBM (`lgb_vd_3seed`)** | View D, `L=3`, seeds `42,2026,777` | **`0.948878`** | `0.044712` | **#1 Single Model** (`PR-AUC 0.524819`) |
| **XGBoost CUDA (`xgb_vd_3seed`)** | View D, `lossguide max_leaves=4` | `0.948753` | `0.044770` | GPU GBDT (`PR-AUC 0.523441`) |
| **Spline-GAM LR (`spline_gam_vd`)** | View D, Spline-16 + OHE + TEs | `0.948204` | `0.045052` | Orthogonal linear-basis model |
| **CatBoost GPU (`cat_vd_3seed`)** | View D+, `depth=4`, 3 seeds | `0.947628` | `0.045191` | Oblivious-tree symmetry family |
| **PyTorch MLP (`nn_emb_ve`)** | View E, SwiGLU + Entity Emb + Brent | `0.946834` | `0.047069` | Deep neural (+623 bps vs raw NN) |
| **TabM PLE (`tabm_ple`)** | Kaggle T4 + `rank_logit + brentq` | `0.946589` | `0.047163` | Parameter-efficient ensemble MLP |
| **Safe Blend (`H_Nested_CrossFamily`)** | Top-1 per family (`6` convex weights) | `0.949131` | `0.044730` | `submissions/submission_safe_blend.csv` |
| **Slot 2 (`D_Nested_Rank_NM`)** | `44/45` models, Nelder-Mead non-neg | **`0.949371`** | `—` | **`submissions/submission_rank_blend.csv`** |
| **Slot 1 (`F1_Pruned_r0999_RankLogit_C0.10`)** | `39/45` (`r<=0.999`), L2 `C=0.10` | **`0.949422`** | **`0.044623`** | **`submissions/submission.csv` (`PR-AUC 0.526712`)** |

</details>

---

## Engineering Journal — Part II: 12-Track Scientific Excavation (Stage A)

With competition models locked, [`src/deep_excavation.py`](src/deep_excavation.py) (`536.73s` total runtime, `<= 0.40 GiB` RSS) executed **12 systematic scientific tracks** across all `699,960` train rows, `45` OOF models, and `20,000` original rows—publishing `15` Benjamini-Hochberg FDR-corrected statistical tests (`ST-01..15`) and **`12` formal Epistemic Discovery Records (`DISC-01..12`)**: **`6` Validated · `2` Exploratory · `3` Rejected · `1` Inconclusive** ([`reports/deep_eda_report.md`](reports/deep_eda_report.md)).

### The Six Scientific Excavation Exhibits

<p align="center">
  <img src="assets/excavation_01_orig_vs_synth_shift.png" width="465" alt="Orig 20k vs Synth 700k Distribution Shift and Copula Frobenius Divergence">
  <img src="assets/excavation_02_codebooks_mi.png" width="465" alt="Non-Linear Mutual Information Ranking vs Finite Synthetic Codebook Repetition Rates">
</p>
<p align="center">
  <em><strong>Tracks 2–4: Generative Mechanics (<a href="assets/excavation_01_orig_vs_synth_shift.png">01</a> &amp; <a href="assets/excavation_02_codebooks_mi.png">02</a>):</strong> Left measures orig-vs-synth shift (<code>distance_from_home_km</code> &amp; <code>account_balance_usd KS=0.1880</code>, Copula Frobenius delta <code>0.2205</code>, explaining why raw appending hurt CV by <code>-0.000220</code>). Right contrasts nonlinear Mutual Information against <code>99.6%–100.0%</code> discrete value repetition across numeric columns.</em>
</p>

<p align="center">
  <img src="assets/excavation_03_archetypes_anomaly.png" width="465" alt="2D Binned t-SNE Fraud Archetype Landscape and IsolationForest Anomaly Score Decile Contrast">
  <img src="assets/excavation_04_error_conflict.png" width="465" alt="Slot 1 False Negative vs True Positive Rank-Biserial Shifts and Multi-Resolution Collision Ceiling">
</p>
<p align="center">
  <em><strong>Tracks 5 &amp; 7: Stealth Fraud Archetypes &amp; Residual Error Forensics (<a href="assets/excavation_03_archetypes_anomaly.png">03</a> &amp; <a href="assets/excavation_04_error_conflict.png">04</a>):</strong> Privacy-safe binned t-SNE (split-half <code>ARI=0.460</code>) splits fraud into <code>K=4</code> behavioral regimes (<code>A0..A3</code>), while unsupervised <code>IsolationForest</code> lags at <code>0.8666</code> AUC because stealth fraud mimics normal profiles (<strong><code>r_rb = -0.4489</code></strong> on <code>cvv_retry_count</code> across the <code>6,079</code> Slot 1 FNs vs <code>5,610</code> TPs).</em>
</p>

<p align="center">
  <img src="assets/excavation_05_xai_shap_ale.png" width="465" alt="Surrogate TreeSHAP Global Drivers and First-Order ALE Log-Odds Escalation Curves">
  <img src="assets/excavation_06_cal_roi_complementarity.png" width="465" alt="Quantile Reliability Curve ECE 0.00039, Fraud Dollar Capture Curve, and Six-Family Regime Lift">
</p>
<p align="center">
  <em><strong>Tracks 6, 8, 9, 11 &amp; 12: XAI, Calibration &amp; Financial ROI (<a href="assets/excavation_05_xai_shap_ale.png">05</a> &amp; <a href="assets/excavation_06_cal_roi_complementarity.png">06</a>):</strong> TreeSHAP + First-Order ALE quantify threshold steps on <code>velocity_score</code> and <code>merchant_risk_score</code>; Slot 1 achieves <code>ECE-15 = 0.00039</code> reliability across <code>$1,291,687.48</code> fraud exposure, while neural families (<code>TabM PLE</code> / <code>NN</code>) lead by <strong><code>+156.3 bps</code></strong> inside <code>velocity_score == 0.0</code> (`DISC-10` Exploratory, <code>k=19</code> frauds).</em>
</p>

- **Major Stage A Mathematical Catch (`Track 6`):** Standard L-BFGS interaction GLM optimization stalled on an unbalanced `2×2×2` geo/category cell (`n_11 = 404 << n_00 = 631,374`) and returned an inverted interaction sign on `No Auth × cvv >= 2`. Replacing iterative fitting with exact closed-form `2×2×2` Haldane-Anscombe MLE in [`track_archetypes_forensics.py`](src/research/track_archetypes_forensics.py) established exact log-odds saturation (`ST-10`: redundant geo/category flags saturate sub-additively at **`beta = -0.7964, z = -11.801`**; `ST-11`: `p = 0.361` additive behavior on auth × CVV).

---

## Engineering Journal — Part III: NEXUS v2.0.0 Hardened Release Candidate (`c2d506e`)

Before launching WebGL/DuckDB expansion, [`docs/phase00_repository_autopsy.md`](docs/phase00_repository_autopsy.md) uncovered **2 silent API bugs** and **4 stack gaps**, resolved systematically in [`nexus-workbench`](docs/CHANGELOG.md#200--nexus-v200-commit-c2d506e-branch-nexus-workbench-2026-11-29) (tagged frozen **`v2.0.0-nexus`** @ `c2d506e`):

1. **Fixed Silent Schema Mismatch (`Bug #1`):** Early UI sent `{ avg_investigation_cost_usd, recovery_rate }` while Pydantic v2 (`extra="ignore"`) silently dropped unknown keys and fell back to `tp * 165.0` constants. Unified [`ThresholdSimulationRequest`](backend/schemas.py) (`manual_review_cost_usd`, `recovery_rate`, `extra="forbid"`) over true interpolated `fraud_dollars_captured`.
2. **Eliminated Category Drift (`Bug #2`):** Synchronized `DeviceTypeLiteral` (`"ATM Machine"`, `"Android Phone"`, `"Mac"`, `"POS Terminal"`, `"Smart Watch"`, `"Tablet"`, `"Windows PC"`, `"iPhone"`) and `MerchantCategoryLiteral` verbatim against `surrogate_meta.json` `cat_levels`.
3. **DuckDB OLAP & Three.js Bundle Split (`Phases 02–06`):** Built 8 core Parquet OLAP cubes (`435` slice cells in `olap_segment_cubes.parquet`), split WebGL Three.js canvases behind `React.lazy` (eliminating the single `653 kB` bundle warning), removed external font CDNs for true offline operation, and built full Chromium E2E tests (`Env 00..06`).
4. **Hardened Container & Global Auth Architecture (`Phases 07–10D`):** Enforced global `X-NEXUS-API-Key` across all `/api/*` endpoints (except `/api/health`/`OPTIONS`), deterministic `OrderedDict` LRU rate limiting (`NEXUS_RATE_LIMIT_MAX_CLIENTS=10000`), `NEXUS_TRUSTED_PROXIES` CIDR extraction, read-only `:ro` Docker volume mounts with `ReadonlyRootfs=true` and non-root `nexus` user, and archived [`artifacts/nexus-workbench-release.zip`](artifacts/nexus-workbench-release.zip) (`2,838,610` bytes, SHA-256 `239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b`).

---

## Engineering Journal — Part IV: NEXUS v2.1 Research Intelligence (`M1`–`M5`)

Preserving `v2.0.0-nexus` frozen at `c2d506e`, the **`nexus-v2.1`** branch executed **5 additive architectural milestones** (`a2c7324` → `40ffeb1`) elevating NEXUS from static exploration to interactive failure autopsies, validated counterfactual recourse, robustness stress testing, distributed-ready telemetry, and accessible 3D UX:

### Storage & Capability Evolution (`ASCII`)

```text
v2.0.0-nexus (c2d506e, FROZEN)               nexus-v2.1 (40ffeb1, Complete M1–M5)
───────────────────────────────              ──────────────────────────────────────
• 8 Parquet/DuckDB Cubes                     • 22 Unified Parquet Cubes & DuckDB Tables
+ SQLite (workbench.db) runtime                (Zero runtime SQLite or monolithic JSON reads)
+ Monolithic deep_excavation.json            • +Env 07 Experiment Autopsy Lab (64 runs, 20 subgroups)
• 7 UI Environments (Env 00..06)             • +Constrained Beam-Search Counterfactual Recourse Solver
• In-memory single-worker rate limit         • +699,960-row Surrogate Discordance Bound (0.1656 @ 5%)
• 18/18 Pytest checks                        • +4 Centered 2D Bivariate ALE Surfaces & 5 Stress Scenarios
                                             • +Optional Redis Limiter + /api/metrics + /api/score/sweep
                                             • +138 BH-FDR Codebook Inspector + 7x7 Family Rescue Matrix
                                             • +CameraPresetControls ARIA/Keyboard across all 4 3D Scenes
                                             • 28/28 Pytest (5/5 ML CI + 11/11 WB CI + 0-error E2E)
```

- **Milestone 1 (`a2c7324`) — Unified DuckDB, Autopsy Lab (`Env 07`) & Counterfactual Recourse Solver:**
  - Unpacked ensembles, archetypes, error subgroups, track sections, and analytical scalars into `14` Parquet cubes / read-only DuckDB tables ([`build_nexus_v21_olap.py`](src/research/build_nexus_v21_olap.py)), removing runtime SQLite and `deep_excavation.json` loads.
  - Built **`Env 07` (`ExperimentAutopsyView.tsx`)** connecting `64` normalized runs (`24` `5fold_oof`, `35` `fold0_probe`, `5` `cross_domain_transfer`) and `20` residual log-loss subgroups across `Hypothesis → Delta → Evidence → Decision` ([`experiment_autopsy.py`](src/research/experiment_autopsy.py)).
  - Built [`backend/recourse_solver.py`](backend/recourse_solver.py): vectorized depth-bounded beam search over domain-valid monotonic edits enforcing **`HARD_IMMUTABLE_FEATURES`** (`customer_age`, `card_age_months`, `prior_disputes`, `is_ai_generated_scam_attempt`), caller `locked_features`, and monotonic authentication policy (`AUTH_SECURITY_RANK`: `No Auth < PIN < OTP < 3D Secure < Biometric`—recourse steps authentication UP only, never downward).

- **Milestone 2 (`168abd9`) — Surrogate Approximation Discordance & Recourse Validation:**
  - Audited all `699,960` OOF predictions comparing `SurrogateEngine` vs Slot 1 ([`validate_counterfactuals.py`](src/research/validate_counterfactuals.py): `spearman_rho = 0.982247`, `pearson_r = 0.987695`, `mae = 0.002988`, `p95_abs_diff = 0.01255`).
  - Quantified local threshold discordance and derived **`0.1656`** as the tightest empirical local threshold keeping `P(Slot1 >= 0.26817) <= 5%` within a `±0.015` band (`0.1815` for `<= 10%`), documented explicitly as an **empirical local bound**, not a universal causal guarantee.
  - Across `4` benchmark policies over `n_cohort = 120` high-risk profiles: **`100.0%` feasibility**, **`0` immutable violations**, **`0` security downgrades**, and **`85.0%–86.67%` conservative margin safe** (`90.83%–91.67%` unanimous across all `5` surrogate folds).

- **Milestone 3 (`efc4dc1`) — Bivariate ALE, Stress Simulator & Scope-Safe Experiment Compare:**
  - Computed exact centered 2nd-order Apley-Zhu Bivariate ALE surfaces across `4` pairs (`mrs_x_vel`, `amt_x_mrs`, `vel_x_hrs`, `dist_x_vel`) on `20,000` Fold-0 held-out samples (`8×8` quantile grids, flagging `< 10`-sample cells sparse via `has_support = False`, with strict non-causal notices) ([`compute_robustness_ale.py`](src/research/compute_robustness_ale.py)).
  - Simulated `5` synthetic covariate/adversarial-evasion scenarios on `50,000` Fold-0 rows (`seed=42`, `3` surrogate families): e.g., **VPN/IP flag masking (`0% -> 100%`)** shifts `Surrogate_Blend` ROC-AUC `0.951196 -> 0.940881` (`-0.010315`), PR-AUC `0.525542 -> 0.439337` (`-0.086205`), and ECE-15 `0.000931 -> 0.001478`.
  - Added `GET /api/experiments/compare` returning an automatic **`scope_mismatch_warning`** whenever `5fold_oof` and `fold0_probe` experiments are compared side by side.

- **Milestone 4 (`0c4295c` + `40ffeb1`) — Production Intelligence (Redis, Prometheus, Batch Sweep, Multi-Worker):**
  - Added stdlib RESP2 TCP/TLS [`RedisSlidingWindowRateLimiter`](backend/rate_limit.py) (`NEXUS_REDIS_URL`) with graceful fallback (`NEXUS_REDIS_FAIL_CLOSED=0`) or strict `429` (`1`), [`NexusMetricsRegistry`](backend/telemetry.py) exposing Prometheus 0.0.4 telemetry at `GET /api/metrics` (bounded route-template labels only), max-100 vectorized `POST /api/score/sweep` (`11` scenarios in Env 06 UI), and verified multi-worker Uvicorn concurrency.
  - Caught & fixed a real multi-worker race condition during testing in `40ffeb1` (unique `uuid.uuid4().hex[:8]` per-instance ZSET nonce preventing same-millisecond member overwrites across independent worker limiters).

- **Milestone 5 (`7cb9639`) — Codebook Inspector, Six-Family Rescue Matrix & Accessible 3D Presets:**
  - **Codebook Point-Mass Inspector (`Env 03`, `GET /api/research/codebook`):** Audited `9` features × top-20 canonical values strictly obeying **`MIN_PRIVACY_SUPPORT = 50`** (`138` aggregate records, Wilson 95% CIs, BH-FDR 2×2 χ² tests where `40/138` have `q < 0.05`). Confirmed `velocity_score = 0.0` (`48,499` rows, `6.9288%` share, **`0.0392%` fraud**, `q = 5.19e-184`) as `Exact Zero Safe-Harbor`, `cvv_retry_count = 0` (`642,088` rows, `91.7321%`, `0.93%` fraud) as `Neutral Codebook Point-Mass`, and `cvv_retry_count = 2` (`1,905` rows, `0.2722%`, **`41.7323%` fraud** vs `16.14%` orig) as `Canonical Integer Anchor`.
  - **Six-Family Rescue/Conflict Matrix (`Env 05`, `GET /api/research/family-rescue`):** Computed `7×7` pairwise rescue/FP-clearing across `top_1_44_pct` (`10,091` alerts) and `top_1_00_pct` (`7,000` alerts). At F1-optimal queue, **`Neural-Emb` (`nn_emb_ve`) captures `113` unique solo TPs**, rescues `287` TPs missed by `LightGBM`, and clears `921` LGB FPs; **`TabM-PLE` rescues `293` / clears `957`**; **`Spline-GAM` rescues `222` / clears `699`**; 6-family consensus captures `4,818` TPs while the union reaches **`6,181` TPs (`52.88%` recall)** of `11,689` positives ([`compute_family_and_codebook.py`](src/research/compute_family_and_codebook.py)).
  - **Accessible 3D Camera Presets ([`CameraPresetControls.tsx`](frontend/src/components/three/CameraPresetControls.tsx)):** Unified `role="toolbar"`, `aria-pressed`, `aria-live="polite"`, keyboard shortcuts (`[1–4]`, `R`, `+`/`-`, Arrow keys), `reduced` instant-snap and `2D: WebGL Safe` fallbacks across all 4 Three.js canvases.

---

## Production Failure & Root-Cause Resolution Ledger

| Stage | Issue / Symptom Encountered | Root Cause | Solution Implemented | Verified Proof |
|---|---|---|---|---|
| **EDA / FE** | `np.percentile` TypeError & `~50s/fold` groupby TE | Booleans passed to numeric percentile; Pandas object groupby overhead | `int8` casting + vectorized `pd.factorize` / `np.bincount` in `src/features.py` | `< 1s/fold`, `0.00e+00` diff |
| **CI Run `#1`** | `ModuleNotFoundError: catboost` at pytest collection (`3a864bc`) | Module-level `build_view_d` -> `tune_view_d_fold0` -> `CatBoostClassifier` | Lazy-imported `CatBoostClassifier` inside `eval_fold0_catboost()`, deferred heavy view imports inside data tests | `5/5` CI-safe ML tests pass |
| **Stage A Track 6** | L-BFGS interaction GLM gave wrong sign on `No Auth × cvv>=2` | Unbalanced `2×2×2` cell (`n_11=404 << n_00=631,374`) stalled L-BFGS | Replaced with exact closed-form `2×2×2` Haldane-Anscombe MLE in `track_archetypes_forensics.py` | Exact sign (`beta=-0.7964`) |
| **Phase 00 Bugs** | ROI sliders ignored (`Bug #1`) & `device_type="MacBook"` drift (`Bug #2`) | Pydantic `extra="ignore"` dropped UI keys; non-dataset enum labels | Enforced `extra="forbid"`, true `fraud_dollars_captured` math & synchronized Literals | `422` + sensitivity asserts pass |
| **Headless UI** | Offline Google Fonts DNS errors & Vitest `ScrollTrigger.matchMedia` crash | External `<link>` CDN calls & unguarded GSAP `matchMedia` | Self-contained fonts/styles, guarded `matchMedia`, removed below-fold opacity trap | Vitest `1/1` & `0` console errs |
| **M5 Canvas** | Duplicate `OrbitControls` & `ThreeCameraRig` context conflict | R3F hooks require `<Canvas>` context; duplicate controls broke ref | Isolated inner `CoreOrbitControlsWrapper` inside `IntelligenceCoreCanvas.tsx` | Vite `2,969` modules clean |
| **M5 E2E** | Strict-mode Playwright failure clicking `velocity_score` tab | Two `velocity_score` buttons existed (Stress Simulator & Codebook tabs) | Scoped click (`nth(1)`) cleanly to Codebook Inspector feature tab | Desktop & Mobile E2E PASS |
| **M4 Redis** | Shared worker limiter allowed 4th request under `limit=3` (`40ffeb1`) | Independent instances both initialized `_seq=1`, colliding `{ms}:1` in same ms | Added per-instance `uuid.uuid4().hex[:8]` prefix in `_next_nonce()` | `test_ci_redis_shared...` PASS |

---

## API Contract, Security & Governance Boundary

- **Authentication & Network Isolation:** FastAPI binds strictly to `127.0.0.1:8000` (`Nginx` on `127.0.0.1:4173`). Setting `NEXUS_API_KEY` enables constant-time (`hmac.compare_digest`) `X-NEXUS-API-Key` verification returning `401` on all `/api/*` endpoints except `/api/health` and `OPTIONS`.
- **Rate Limiting & Telemetry:** `OrderedDict` bounded LRU (`NEXUS_RATE_LIMIT_MAX_CLIENTS=10000`, `300/min` default) or shared Redis via `NEXUS_REDIS_URL` (`--profile scaled`), honoring `X-Forwarded-For` strictly from `NEXUS_TRUSTED_PROXIES` CIDRs; bounded-cardinality Prometheus telemetry served at `GET /api/metrics`.
- **Container Hardening:** Non-root `nexus` user (`Dockerfile.backend`), `read_only: true`, `/tmp` tmpfs, `no-new-privileges:true`, and `:ro` bind mounts for `./backend/data`, `./artifacts`, and `./reports`.

<details>
<summary>Complete FastAPI Endpoint Registry (22 Endpoints Across Research, Autopsy, Counterfactuals, Simulation &amp; Telemetry)</summary>

| Category | Method & Path | Response / Purpose | Source Engine |
|---|---|---|---|
| **Health & Telemetry** | `GET /api/health` | Service readiness, `worker_pid`, DuckDB unified check, `rate_limiter_scope`, `batch_sweep_max_items=100` | Process + DuckDB check |
| **Prometheus Metrics** | `GET /api/metrics` | Prometheus `0.0.4` route counts, latency histograms, rate-limit/auth counters, sweep volume (protected when key set) | In-process thread-safe registry |
| **Executive Overview** | `GET /api/overview` | Slot 1 & best-single KPIs, 45-model registry + 3D MDS coords, ensemble weights, discovery counts | DuckDB (`read_only=True`) |
| **Spatial Coordinates** | `GET /api/spatial` | Pre-computed 3D coordinates for MDS Diversity, Feature Copula Graph, Archetype Density Terrain | DuckDB (`read_only=True`) |
| **EDA & Tracks** | `GET /api/eda`, `GET /api/archetypes`, `GET /api/forensics-xai` | Pre-computed Track 1–11 scientific payloads from unified Parquet `track_sections` | DuckDB (`read_only=True`) |
| **Dynamic OLAP Slicer** | `GET /api/research/cube` | Parameterized multi-dimensional filtering across `435` segment cubes (`merchant_category`, `auth_method`, `active_flags_bucket`, `is_velocity_zero`) | DuckDB (`?` bound params) |
| **Experiment Autopsy** | `GET /api/experiments`, `GET /api/experiments/compare` | Query `64` experiments & `20` residual subgroups; compare `2–6` runs with `scope_mismatch_warning` | DuckDB (`read_only=True`) |
| **Discovery Investigation** | `GET /api/discoveries`, `GET /api/discoveries/compare`, `GET /api/discoveries/{id}` | Filter `DISC-01..12`, inspect individual evidence trails, compare side-by-side (`15` BH-FDR tests) | DuckDB (`read_only=True`) |
| **Report Export** | `GET /api/export/report` | Export selected or all findings as downloadable `markdown`, `json`, or `csv` brief | DuckDB (`read_only=True`) |
| **ROI & Thresholds** | `GET /api/thresholds`, `POST /api/simulate-threshold` | Operational recall/dollar curves & synchronized `manual_review_cost_usd` / `recovery_rate` ROI simulation | DuckDB (`read_only=True`) |
| **Robustness & 2D ALE** | `GET /api/research/robustness-ale` | `4` centered Apley-Zhu Bivariate ALE surfaces (`256` cells) & `5` synthetic Fold-0 stress scenarios (`75` points) | DuckDB (`read_only=True`) |
| **Codebook & Rescue** | `GET /api/research/codebook`, `GET /api/research/family-rescue` | `9` features × `138` BH-FDR point-masses (`n>=50`); `7×7` 6-family directional rescue/conflict (`98` cells) | DuckDB (`read_only=True`) |
| **Live Surrogate & Sweep** | `POST /api/score`, `POST /api/score/sweep` | Single-row `[Synthetic Simulation]` + TreeSHAP waterfall; vectorized batch sweep up to `100` items | `SurrogateEngine` (no pickle) |
| **Counterfactuals** | `POST /api/counterfactual`, `GET /api/counterfactual/validation` | Policy-constrained beam search (`HARD_IMMUTABLE` + monotonic auth); `699,960`-row fidelity & `0.1656` bound | `SurrogateEngine` + DuckDB |

</details>

---

## Repository Map & Full Documentation Index

```text
├── .github/workflows/{ci,nexus}.yml      # CI suites: ML/Workbench/Docker + Clean-Room NEXUS Guard/Ruff/E2E
├── AGENTS.md                             # Persistent three-layer engineering constitution & verification cadence
├── Dockerfile.{backend,frontend}         # Non-root read-only Python 3.13 DuckDB/SHAP + Vite/Nginx containers
├── docker-compose.yml                    # Local-first 127.0.0.1 stack (:4173 & :8000, :ro mounts, optional redis profile)
├── nexus/                                # Clean-room NEXUS N0-N5 portal (research, contracts, export gate, DuckDB API, React 19 UI, notebook, compose)
├── artifacts/
│   ├── parquet/                          # 22 unified columnar Parquet OLAP cubes (8 core -> 22 in v2.1)
│   ├── surrogate/                        # Pickle-free LightGBM boosters + B-spline metadata JSON (0.948053 OOF)
│   └── nexus-workbench-release.zip       # Frozen v2.0.0-nexus RC archive (2,838,610 bytes, SHA-256 verified)
├── assets/                               # Kaggle leaderboard proof, CV/PR figures, 6 excavation PNGs, NEXUS captures
├── backend/
│   ├── main.py                           # FastAPI 2.1.0 app, security/XFF/auth middleware, 22 routes
│   ├── db.py                             # Read-only DuckDB query layer (0 runtime SQLite/monolithic JSON reads)
│   ├── schemas.py                        # Pydantic v2 extra="forbid" contracts & dataset-synced Literals
│   ├── surrogate_scorer.py               # Pure-NumPy Cox-de Boor B-spline + LightGBM + TreeSHAP scorer
│   ├── recourse_solver.py                # Beam-search counterfactual recourse with hard immutability & auth rank
│   ├── rate_limit.py                     # Bounded OrderedDict LRU + shared RESP2 Redis sliding-window limiter
│   └── telemetry.py                      # Thread-safe Prometheus 0.0.4 registry with bounded route cardinality
├── docs/                                 # Synced architecture, governance, ADRs, screenshots/ (v2.1 + clean-room) & release docs
├── frontend/                             # React 18 + TS + Tailwind v4 + Three.js R3F + Plotly + Recharts SPA (Env 00..07)
├── notebooks/
│   ├── s6e11_final_pipeline.ipynb        # Self-contained 8-cell Kaggle competition reproduction notebook
│   └── s6e11_deep_excavation.ipynb       # 12-track interactive Plotly scientific excavation notebook
├── reports/                              # Verified JSON metrics, deep_eda_report.md, eda_{overview,quantiles}.png
├── src/
│   ├── utils.py ... ensemble.py          # Hardware-bounded 6-family pipeline & nested Rank-Logit stacking
│   ├── evaluate_imbalanced.py            # PR-AUC, Brier, LogLoss, Top-K% & F1-optimal confusion matrix diagnostics
│   ├── deep_excavation.py                # Stage A 12-track scientific runner
│   └── research/                         # Stage A & v2.1 compute modules + build_nexus_v21_olap.py
└── tests/
    ├── test_pipeline.py                  # ML & leakage verification (9 total: 5 CI-safe + 4 requires_kaggle_data)
    ├── test_workbench.py                 # API/Security/Counterfactual/Rescue (19 total: 11 CI-safe + 8 artifact)
    └── e2e_nexus_playwright.py           # Live Uvicorn + Vite Preview Chromium E2E (desktop 1440x900 + mobile 390x844)
```

| Documentation | Purpose |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | System layers, verified dependency versions, module contracts, v2.1 OLAP & Redis topology |
| [`docs/decisions.md`](docs/decisions.md) | All Governance (`ADR-0001..0010`) and Technical ADRs (`ADR-001..018`) |
| [`docs/methodology.md`](docs/methodology.md) | Validation protocol, noise floor, ablations, ensemble weights & v2.1 Autopsy/Recourse/ALE/Stress/Codebook methods |
| [`docs/data_card.md`](docs/data_card.md) | 26-column dataset profile, SHA-256 lineage log & v2.1 Codebook Point-Mass statistical audit |
| [`docs/nexus_design_system.md`](docs/nexus_design_system.md) | Visual Direction `01` tokens, 8 environments (`Env 00..07`), 3D vs 2D charter & `CameraPresetControls` |
| [`docs/design.md`](docs/design.md) & [`docs/PRD.md`](docs/PRD.md) | Product objectives, non-functional guardrails & visualization standards |
| [`docs/security.md`](docs/security.md) & [`docs/rules.md`](docs/rules.md) | Competition compliance, zero-raw-row boundary, immutability, privacy (`n>=50`) & RAM ceiling rules |
| [`docs/testing.md`](docs/testing.md) & [`docs/deployment.md`](docs/deployment.md) | Full 28-test breakdown, reproduction recipe, Docker Compose & Prometheus/Redis operations |
| [`docs/task.md`](docs/task.md) & [`docs/memory.md`](docs/memory.md) | Persistent session memory, full benchmark ledger, resolved bugs & Phase 11 checklist |
| [`docs/phase00_repository_autopsy.md`](docs/phase00_repository_autopsy.md) | Archived Phase 00 audit tracing Bug #1/#2 & Gap #3/#4 resolutions |
| [`docs/CHANGELOG.md`](docs/CHANGELOG.md) & [`docs/v21_release_notes.md`](docs/v21_release_notes.md) | Complete version changelog & NEXUS v2.1 release notes |
| [`docs/phase11_publication_checklist.md`](docs/phase11_publication_checklist.md) | Post-competition publication runbook (held until after `2026-11-30 23:59 UTC`) |
| [`reports/release_readiness.md`](reports/release_readiness.md) | Phase 07–10D security & container hardening verification sign-off |

---

## Quality Gates, Branch Policy & Reproducibility Quickstart

### Executed Verification Summary

| Verification Gate | Command | Result |
|---|---|---|
| **Clean-Room NEXUS Suite** | `python -m pytest nexus/tests/ -v` | **58/58 passed** (`13.40s`) |
| **Full Legacy Suite (Local)** | `python -m pytest -v tests/test_pipeline.py tests/test_workbench.py` | **32/32 passed** (`19.03s`) |
| **CI-Safe ML Gate** | `python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py` | **9/9 passed** (`3.84s`) |
| **CI-Safe Workbench Gate** | `python -m pytest -v -m "not requires_workbench_artifacts" tests/test_workbench.py` | **11/11 passed** (`5.92s`) |
| **Clean-Room Web Build & Vitest** | `npm --prefix nexus/web run build && npm --prefix nexus/web test` | **Clean** (`1,620` modules, max `271.45 kB`) · **5/5 Vitest** |
| **NEXUS Playwright E2E (3 Suites)** | `python -u nexus/web/e2e/{n1_smoke,n4_fullstack_mock,n4b_real_bundle}.py` | **3× PASS** — WCAG AA DOM audit + `0` errors |
| **v2.1 Frontend Build & Vitest** | `npm --prefix frontend run build && npm --prefix frontend test` | **Clean** (`2,969` modules, `8.03s`) · **1/1 Vitest** |
| **v2.1 Playwright E2E** | `python tests/e2e_nexus_playwright.py` | **PASS** — `1440×900` desktop + `390×844` mobile (`0` errors) |

### Branch & Release Preservation Map

| Branch / Tag | Commit | Role & Governance Status |
|---|---|---|
| **`main`** | `a379233` | Stage A+B baseline — **untouched** until explicit post-competition authorization |
| **`origin/main`** | `3a864bc` | Remote ML pipeline + CI fix anchor — **untouched** |
| **`nexus-workbench` / `v2.0.0-nexus`** | `c2d506e` | Frozen v2.0.0 release candidate (`artifacts/nexus-workbench-release.zip`, tag **pushed** `2026-11-30`) |
| **`nexus-v2.1`** | `40ffeb1` (+ `README.md`) | Completed v2.1 Research Intelligence Platform (`M1`–`M5`, additive evolution) |
| **`nexus/dev`** | `26f7c6c` | Clean-room NEXUS N0–N5: 12-track research, DuckDB API, WebGL2 UI, T03 TreeSHAP, T02 Shift, WCAG AA E2E, containers, notebook — **pushed** `2026-11-30` |

### Reproducibility Quickstart

```bash
# 1. Install pinned Python dependencies & run CI-safe verification suites (no Kaggle CSVs needed)
pip install -r requirements.txt
python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py
python -m pytest -v -m "not requires_workbench_artifacts" tests/test_workbench.py

# 2. Place read-only Kaggle competition files in playground-series-s6e11/, then run full local verification:
python -m pytest -v tests/test_pipeline.py tests/test_workbench.py

# 3. Rebuild full Stage A + NEXUS v2.1 research compute & 22-table DuckDB/Parquet store:
python -u src/deep_excavation.py
python -u src/research/validate_counterfactuals.py
python -u src/research/compute_robustness_ale.py
python -u src/research/compute_family_and_codebook.py
python -u src/research/build_nexus_v21_olap.py

# 4. Launch Local-First NEXUS Platform via Docker Compose (127.0.0.1:4173, optional shared Redis profile):
docker compose up --build                    # or: docker compose --profile scaled up --build

# 5. Or run natively in two terminals + verify Production Frontend Build, Vitest & Chromium E2E:
uvicorn backend.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend install && npm --prefix frontend run dev
npm --prefix frontend run build && npm --prefix frontend test
python tests/e2e_nexus_playwright.py
```

For reproducible cloud GPU/CPU competition execution (`TabM`/`LightGBM`/`XGBoost`/`CatBoost`/`Spline-GAM`/`MLP`), upload [`notebooks/s6e11_final_pipeline.ipynb`](notebooks/s6e11_final_pipeline.ipynb) directly to Kaggle Notebooks (auto-detects `/kaggle/input/playground-series-s6e11/` and optional CC0 external oracle `credit_card_fraud_2026.csv`).

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (`Apache-2.0`). See [NOTICE](NOTICE) for copyright attribution, Kaggle S6E11 dataset non-redistribution boundaries, and third-party open-source component notices.
