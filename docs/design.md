# Design — Interfaces, Visualization and Reporting Standards

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v2 · 2026-11-28 · updated to document actual shipped CLI scripts, report schemas, palette standards, and portfolio visual assets
- **Related:** [architecture.md](architecture.md) · [rules.md](rules.md) · [methodology.md](methodology.md) · [testing.md](testing.md)

---

## 1. Scope & Stance

During Kaggle Phases 1–9 (`ADR-0002`), no web UI existed. Under **`ADR-017`**, scope extends into a two-layer **Fraud Intelligence & Research Platform**:
1. Script & notebook research engine (`src/deep_excavation.py`, `notebooks/s6e11_deep_excavation.ipynb`, `reports/deep_eda_report.md`).
2. Local-first **Fraud Intelligence Workbench** (`backend/` FastAPI + SQLite, `frontend/` React + TypeScript + Vite + Tailwind CSS + Plotly/Recharts) featuring 6 interactive workspaces: *Executive Intelligence*, *Data Explorer*, *Fraud Discovery Lab*, *Explainability & Forensics*, *Decision Intelligence*, and *Transaction Sandbox*.
3. Strict design discipline: calm analytical precision, quantitative evidence cards (Hypothesis/Method/N/Effect/CI/Limitations), explicit `[Synthetic Simulation]` labeling, and zero raw competition rows exposed.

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
| `python -m pytest -v tests/test_pipeline.py` | Automated local verification suite (`9` checks) | Console pass/fail |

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

Every engineering update cites executed commands, exact printed metrics (`ROC-AUC`, `PR-AUC`, `LogLoss`, runtime), file paths, ADR links, and explicit open next steps. All docs use plain GitHub-Flavored Markdown tables for clean diffs and universal readability.
