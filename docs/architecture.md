# System Architecture — Credit Card Fraud Detection (`playground-series-s6e11`)

## 1. High-Level Architecture & Data Flow

```text
[playground-series-s6e11/train.csv (699,960x26), test.csv (299,984x25), sample_submission.csv]
                                         │
                                         ▼
           ┌──────────────────────────────────────────────────────────┐
           │ Phase 4-6: Data Profiling & EDA (src/eda*.py)            │
           │ - Integrity, missingness, duplicates, PSI/KS, Adv. AUC   │
           │ - Quantile risk curves, LR vs GBDT residual diagnostics  │
           └─────────────────────────────┬────────────────────────────┘
                                         │
                                         ▼
           ┌──────────────────────────────────────────────────────────┐
           │ Shared Validation Backbone                               │
           │ - StratifiedKFold(n_splits=5, shuffle=True, seed=42)     │
           │ - Deterministic row-aligned fold assignments             │
           └─────────────────────────────┬────────────────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
┌────────────────────────────────────┐        ┌────────────────────────────────────┐
│ Baseline Pipeline (src/baseline.py)│        │ Feature Engineering (src/features.py)│
│ - Raw 24 features -> LightGBM      │        │ - add_row_features() (Groups A, B) │
│ - OOF: 0.945729                    │        │ - fit_transform_fold_features()    │
└────────────────┬───────────────────┘        │   (Groups C, D, E1 freq, E2 WOE TE)│
                 │                            └──────────────────┬─────────────────┘
                 │                                               │
                 │                                               ▼
                 │                            ┌────────────────────────────────────┐
                 │                            │ Level-1 Diverse Model Zoo (Planned) │
                 │                            │ - LightGBM (shallow leaves 3-5)    │
                 │                            │ - XGBoost CUDA (hist + cat)        │
                 │                            │ - CatBoost GPU (oblivious trees)   │
                 │                            │ - Spline-GAM Logistic Regression   │
                 │                            │ - PyTorch Tabular ResNet/MLP       │
                 │                            └──────────────────┬─────────────────┘
                 │                                               │ (oof/*.npy)
                 │                                               ▼
                 │                            ┌────────────────────────────────────┐
                 │                            │ Level-2 Ensemble & Evaluation      │
                 │                            │ - Logit / Rank / Nested Meta-Opt   │
                 │                            │ - ROC-AUC, PR-AUC, F1, CM, LogLoss │
                 │                            └──────────────────┬─────────────────┘
                 ▼                                               ▼
        [submissions/baseline_lgb.csv]                 [submissions/submission.csv]
                                                                 │
                                                                 ▼
                                              ┌────────────────────────────────────┐
                                              │ Kaggle-Ready Notebook (.ipynb)     │
                                              │ - /kaggle/input/ auto-detection    │
                                              │ - Optional orig dataset train hook │
                                              └────────────────────────────────────┘
```

## 2. Technology Stack & Observed Environment
- **Hardware:** Windows host, 24 logical CPU cores, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM).
- **Python Runtime:** Python `3.13.5`
- **Data Processing:** `numpy 2.2.4`, `pandas 2.3.3`, `scipy 1.15.2`, `polars 1.43.0`
- **Model Training:**
  - `lightgbm 4.6.0` (CPU multi-threaded)
  - `xgboost 3.0.5` (`tree_method="hist"`, `device="cuda"`, `enable_categorical=True`)
  - `catboost 1.2.8` (`task_type="GPU"`)
  - `scikit-learn 1.6.1` (`StratifiedKFold`, `LogisticRegression`, `SplineTransformer`, `QuantileTransformer`, metrics)
  - `torch 2.8.0+cpu` (CPU neural architectures with entity embeddings)
  - `optuna 4.5.0` (hyperparameter & ensemble search)
- **Reporting & Notebooks:** `matplotlib 3.10.6`, `seaborn 0.13.2`, `nbformat 5.10.4`, `jupyter`

## 3. Folder Structure
```text
Credit Card Fraud Detection/
├── docs/                           # Governance, architecture, methodology, tasks, memory
├── playground-series-s6e11/        # Read-only competition CSVs (train, test, sample_submission)
├── src/                            # Modular Python scripts
│   ├── eda.py                      # Core profiling, adversarial validation, initial plots
│   ├── eda_deep.py                 # Quantiles, category interactions, linear R^2 & LR probe
│   ├── eda_micro.py                # Per-age spikes, shallow DT rules, LGBM vs LR diff check
│   ├── eda_signal_hunt.py          # Multi-model & shallow depth Fold-0 diagnostic
│   ├── baseline.py                 # 5-fold Stratified LightGBM baseline
│   ├── features.py                 # Row-level & fold-fit feature/TE transformations
│   ├── fe_ablation.py              # 5-fold ablation benchmark across feature groups
│   └── tune_and_prune.py           # Fold-0 shallow depth & selective FE + Spline-GAM probe
├── oof/                            # Out-of-fold & test prediction arrays (.npy)
├── submissions/                    # Schema-validated Kaggle submission CSVs
├── reports/                        # Plots (.png), feature summaries (.csv), metrics (.json)
├── catboost_info/                  # Auto-generated CatBoost logs (should be routed/cleaned)
└── notebooks/                      # (Planned) Self-contained Kaggle-ready .ipynb
```

## 4. Pipeline Subsystems & Component Interactions
1. **Preprocessing & Feature Architecture (`src/features.py`):**
   - *Stateless Stage (`add_row_features`):* Casts booleans to `int8`, builds cutoff flags, ratios, cyclic transforms, and risk-flag interactions.
   - *Stateful Fold-Fit Stage (`fit_transform_fold_features`):* Accepts `(X_tr, y_tr, X_va, X_te)`. Computes group z-scores/ratios, Ridge residuals, and frequency maps strictly on `X_tr`. Computes **inner 5-fold `pd.factorize` + `np.bincount` smoothed centered log-odds (WOE) target encodings** inside `X_tr` to prevent leakage into tree splits.
2. **Training & Evaluation Architecture:**
   - All trainers share `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `train.csv` so all `oof/<model>_oof.npy` vectors (`699,960`) align identically.
   - *(Gap identified in audit)*: Currently `validate_submission()` lives inside `src/baseline.py`, and evaluation only computes `ROC-AUC` and `LogLoss`. Shared `src/utils.py` (validation + comprehensive imbalanced metrics: ROC-AUC, PR-AUC, F1/Precision/Recall, Confusion Matrix) will centralize evaluation before multi-model training.
3. **Prediction & Ensembling Workflow:**
   - Each model averages 5 fold models over `test.csv` (`299,984`) into `oof/<model>_test.npy`.
   - Level-2 ensembler loads OOF vectors, fits blend weights in log-odds/rank space via nested 5-fold CV (preventing meta-overfitting), evaluates all imbalanced metrics, and writes `submissions/submission.csv`.
4. **Integration Points:**
   - Local execution reads `playground-series-s6e11/`.
   - Kaggle Notebook (`Phase 11/14`) will auto-detect `/kaggle/input/playground-series-s6e11/` and optionally mount `/kaggle/input/datasets/uditjain13/credit-card-fraud-detection-2026/credit_card_fraud_2026.csv` strictly inside training folds.

## 5. Scalability Considerations & Architectural Trade-Offs
- **Vectorized TE vs. Pandas Groupby:** Replacing string `.groupby()` with `pd.factorize` + `np.bincount` cut inner-5-fold TE overhead across 700k rows from ~50s to <1s per fold.
- **Shallow Trees vs. Deep Trees:** Ablations proved `num_leaves=3..5` with higher `min_child_samples` beats `num_leaves=31` by `> +0.0016` AUC on raw features, trading more boosting iterations (`~2000–5000`) for substantially lower variance.
- **Selective Features vs. High-Dimensional Feature Bloat:** Collinear ratios diluted `colsample_bytree` in shallow trees (`-0.00037` AUC), favoring compact high-signal encodings + orthogonal non-tree models (`Spline-GAM` + `PyTorch Tabular NN`) over brute-force feature generation.
- **GPU vs. CPU Allocation:** XGBoost and CatBoost run on RTX 4060 GPU; LightGBM, LogisticRegression, and PyTorch run on 24 CPU cores (`torch 2.8.0+cpu`), avoiding single-process GPU memory bottlenecks (`8 GB VRAM`).
