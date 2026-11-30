# Design — Interfaces, Visualization and Reporting Standards

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v3 · 2026-11-29 · updated to document shipped CLI/research scripts, 8 interactive environments (`Env 00..07`), report schemas, palette standards, and portfolio visual assets
- **Related:** [architecture.md](architecture.md) · [rules.md](rules.md) · [methodology.md](methodology.md) · [testing.md](testing.md) · [nexus_design_system.md](nexus_design_system.md)

---

## 1. Scope & Stance

During Kaggle Phases 1–9 (`ADR-0002`), no web UI existed. Under **`ADR-017` & `ADR-018`**, scope extends into a layered **NEXUS // FRAUD INTELLIGENCE Research Platform**:
1. Script & notebook research engine (`src/deep_excavation.py`, `src/research/*.py`, `notebooks/s6e11_deep_excavation.ipynb`, `reports/deep_eda_report.md`).
2. Local-first **NEXUS // FRAUD INTELLIGENCE Workbench** (`backend/` FastAPI + unified DuckDB/Parquet, `frontend/` React 18 + TypeScript + Vite + Tailwind v4 + Three.js R3F + Plotly + Recharts) featuring **8 interactive environments (`Env 00..07`)**: `00 Intelligence Core`, `01 Command Center`, `02 Discovery Engine`, `03 Data & DuckDB Lab` (including Distribution-Shift Stress Simulator & Codebook Point-Mass Inspector), `04 Archetype & Failures` (including Second-Order Bivariate ALE surfaces), `05 Ensemble & ROI` (including Six-Family Rescue Matrix), `06 Live Simulation` (including Constrained Counterfactual Recourse Solver, Batch Sweep & M2 Validation Lab), and `07 Autopsy Lab` (v2.1 `Hypothesis -> Delta -> Evidence -> Decision` ledger).
3. Strict design discipline: calm analytical precision, quantitative evidence cards (Hypothesis/Method/N/Effect/CI/Limitations), explicit `[Synthetic Simulation]` and non-causal disclaimers on surrogate/ALE/recourse panels, accessible 3D camera presets (`CameraPresetControls.tsx`), and zero raw competition rows exposed.

## 2. Actual Pipeline Interfaces (`src/`)

All scripts run from the project root cleanly with `python -u src/<script>.py` (unbuffered streaming output):

| Command | Purpose | Primary Output Artifacts |
|---|---|---|
| `python -u src/eda*.py` | EDA profiling, quantile plots, adversarial AUC, domain checks | `reports/eda_summary.json`, `reports/eda_*.png`, `reports/eda_numeric_summary.csv` |
| `python -u src/baseline.py` | Phase 1 5-fold LightGBM baseline | `oof/baseline_lgb_{oof,test}.npy`, `submissions/baseline_lgb.csv`, `reports/baseline_metrics.json` |
| `python -u src/train_orig_oracle_v2.py` | Upgraded shallow 20k original-data oracle logits | `oof/orig_oracle_v2_features.npz`, `reports/orig_oracle_v2_metrics.json` |
| `python -u src/build_view_{b,c,d,d_plus,e}.py --verify` | Zero-leakage fold invariance & finite checks | Console verification (`max\|va1-va2\|=0.00e+00`, `134` / `143` / `151` cols) |
| `python -u src/train_nn_emb_ve.py` | SwiGLU Entity-Embedding MLP + Brent calibration | `oof/oof_nn_emb_ve.npy`, `oof/pred_nn_emb_ve.npy`, `reports/nn_emb_ve_metrics.json` |
| `python -u src/ensemble.py` | 45-model dedup sweep, Rank-Logit LR, NM Rank, Caruana-50, Safe H | `submissions/{submission,submission_rank_blend,submission_safe_blend}.csv`, `reports/item9_ensemble_results.json` |
| `python -u src/evaluate_imbalanced.py` | ROC-AUC, PR-AUC, Brier, LogLoss, Top-K% & F1-opt Confusion Matrix | `reports/final_imbalanced_diagnostics.json` |
| `python -u src/research/compute_family_and_codebook.py` | Codebook point-mass BH-FDR audit + 6-family directional rescue matrix | `reports/family_and_codebook.json` |
| `python -u src/research/build_nexus_v21_olap.py` | Unify all research layers into `22` Parquet cubes & read-only DuckDB | `artifacts/parquet/*.parquet`, `backend/data/workbench.duckdb` |
| `python -m pytest -v tests/test_pipeline.py tests/test_workbench.py` | Automated local verification suite (`28` checks on `nexus-v2.1`; `9` ML + `19` workbench) | Console pass/fail |

Shared path/seed configuration is centralized in `src/utils.py`:
`SEED = 42`, `N_SPLITS = 5`, `DATA_DIR = Path("playground-series-s6e11")`, `OOF_DIR = Path("oof")`, `SUB_DIR = Path("submissions")`, `REP_DIR = Path("reports")`.

## 3. Precision & Artifact Naming Standards

| Artifact / Field | Convention Used in Shipped Repo |
|---|---|
| Metric precision | `6` decimals for OOF ROC-AUC / PR-AUC / LogLoss (`0.949422`, `0.526712`, `0.044623`); `5–6` decimals in fold summaries (`0.949457 ± 0.003501`) |
| Signed delta format | Six decimals (`+0.000544` vs best single; `-0.000220` raw orig aug) |
| Level-1 prediction arrays | `oof/oof_<model>.npy` (`(699960,) float64`), `oof/pred_<model>.npy` (`(299984,) float64`); baseline uses `baseline_lgb_{oof,test}.npy` |
| Metrics summaries | `reports/<exp>_metrics.json` and `reports/item*_ensemble_results.json` |
| Submission files | `submissions/submission.csv` (Slot 1), `submissions/submission_rank_blend.csv` (Slot 2), `submissions/submission_safe_blend.csv` (Reserve) |

## 4. Visualization Standards & Produced Assets

Figures export cleanly as `PNG` (`plt.tight_layout()`, `plt.close()`), contrasting distinct model families with accessible colorblind-aware tones and clear axis units (`Fraud Rate (%)`, `Precision`, `Recall`, `Total Split Gain`, `Row Proportion`):

| Produced Asset | Content & Verified Analytical Purpose |
|---|---|
| [assets/cv_lb_progression.png](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/assets/cv_lb_progression.png) | Monotonic CV climb (`0.945729 -> 0.949422`) and Public LB progression alongside six-family contribution |
| [assets/operational_pr_tradeoff.png](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/assets/operational_pr_tradeoff.png) | Alert-queue precision/recall/F1 tradeoff (`Top 1%`, `F1-Optimal 1.44%`, `Top 2%`, `Top 5%`) and F1-optimal Confusion Matrix (`[[683790, 4481], [6079, 5610]]`, `33.3x` lift) |
| [assets/kaggle_leaderboard.png](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/assets/kaggle_leaderboard.png) | Verified Public LB Rank `#1,700` (`0.94960` best, `0.94958` latest) with personal handle cleanly masked |
| [reports/eda_overview.png](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/eda_overview.png) | Top-12 LGBM Gain (`cvv_retry_count`, `merchant_risk_score`), fraud rate by active flag count (`0.705% -> 100%`), `cvv_retry_count` target density, category fraud rates |
| [reports/eda_quantiles.png](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/eda_quantiles.png) | 15-quantile fraud curves for `merchant_risk_score`, `velocity_score`, `customer_age` (non-monotone mode spikes), `amount_usd` |
| Distribution-Shift Stress Simulator (`Env 03`, Plotly + Table) | `5` synthetic Fold-0 stress scenarios (`50,000` rows, `seed=42`) measuring ROC-AUC, PR-AUC, ECE-15 & LogLoss (e.g., VPN/IP flag evasion 0% -> 100%: `0.95120 -> 0.94088` AUC, `0.52554 -> 0.43934` PR-AUC, `0.00093 -> 0.00148` ECE-15) |
| Bivariate ALE Interaction Surfaces (`Env 04`, Plotly) | Centered 2nd-order Apley-Zhu ALE log-odds heatmaps (`4` pairs, `20k` rows, `8×8` quantile grids) reporting per-cell support and flagging `< 10`-sample sparse regions |
| Codebook Point-Mass Inspector (`Env 03`, Plotly + FDR Table) | Grouped Synth-vs-Orig bar + Fraud Rate % dual-axis charts and BH-FDR table across `9` features × top-20 canonical values (`138` records, `MIN_PRIVACY_SUPPORT=50`) with `Exact Zero Safe-Harbor` / `Canonical Integer Anchor` pills |
| Six-Family Rescue/Conflict Matrix (`Env 05`, Plotly Heatmap) | `7×7` directional anchor/challenger rescue, FP-clearing, Spearman correlation & 50/50 blend gain matrix across `top_1_44_pct` / `top_1_00_pct` regimes (`Neural-Emb` `113` solo TPs) |

## 5. Kaggle Notebook Design (`notebooks/s6e11_final_pipeline.ipynb`)

Validated `8`-cell self-contained notebook (`6` Python cells + `2` markdown narrative sections):
1. Title, competition framing, and verified OOF/LB progression summary
2. Imports, hardware/thread bounds (`OMP=10`, `gc`), dual-path input resolution (`/kaggle/input/playground-series-s6e11/` + local fallback)
3. Data Integrity & Discrete-Codebook Discovery Audit
4. Out-of-Dataset 20k Original Oracles (`compute_orig_oracles`)
5. Leak-Free Multi-View Engineering Engine (`View C -> View D [134] -> View E [143]`)
6. Level-1 Multi-Family Training (`LightGBM L=3/2`, `XGBoost Lossguide`, `CatBoost GPU`, `Spline-GAM`, `MLP`)
7. Anti-Collinearity Pruning (`r <= 0.999`), Nested-CV Rank-Logit Stacking & Imbalanced Diagnostics
8. Conclusions & strict `validate_submission()` export check

## 6. Assistant Report Structure & Accessibility

Every engineering update cites executed commands, exact printed metrics (`ROC-AUC`, `PR-AUC`, `LogLoss`, runtime), file paths, ADR links, and explicit open next steps. In `nexus-v2.1`, Bivariate ALE and Counterfactual Recourse outputs carry explicit non-causal epistemic notices (observational surrogate prediction surface, never proven real-world interventions), and stress tests are explicitly labeled synthetic Fold-0 perturbations rather than observed distribution drift. All docs use plain GitHub-Flavored Markdown tables for clean diffs and universal readability.

## 7. Clean-Room NEXUS Design System (`N1`, `nexus/web/`)

Under **`ADR-021`–`ADR-023`** (`NEXUS_AGENTIC_PLAN.md` N1), a separate clean-room React 19 + Tailwind v4 frontend (`nexus/web/`) enforces contract-first epistemic and visual rigor before touching real competition bundles:
- **Semantic Palette & Contrast (`nexus/web/src/design/tokens.ts`):** `bg-0` (`#060A12`), `bg-1` (`#0B1220`), `text-1` (`#E6EDF7`, `15.9:1`), `text-2` (`#9AA7BD`, `7.7:1`), `cyan` (`#22D3EE`), `violet-400` (`#A78BFA`), `emerald` (`#10B981`), `amber` (`#F59E0B`), `rose` (`#F43F5E`), with secondary daylight light theme and zero external font CDN requests.
- **Structural Primitives (`Primitives.tsx` & `Charts2D.tsx`):** Every widget enforces `question`, `source`, `n >= 50` footer, and keyboard `Escape`-dismissible **Evidence** provenance dialog; every `StatusChip` pairs icon + accessible text across `Validated`, `Exploratory`, `Rejected`, and `Inconclusive`; `/sim` renders a permanent `SIMULATION` banner (`not the 45-model stack`); 2D-only SVG plots (`<= 90 kB` gzip JS in N1) defer 3D R3F 9 scenes to N4b.
- **Automated Honesty & A11y Gates (`Q10`/`Q11`):** `nexus/tests/security/test_web_honesty.py` statically blocks misleading `"live"`, `"real-time"`, or `"analyzing"` UI copy alongside Vitest component/keyboard checks.
