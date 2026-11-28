# Product Requirements Document (PRD) — Credit Card Fraud Detection (`playground-series-s6e11`)

## 1. Project Overview
This project builds a disciplined, leak-free, reproducible tabular machine learning pipeline and Kaggle-ready notebook for **Kaggle Playground Series — Season 6, Episode 11: Predicting Credit Card Fraud** (`playground-series-s6e11`). Given `699,960` labeled historical transactions and `299,984` unlabeled test transactions, the system produces calibrated, high-discrimination fraud probabilities `is_fraud` $\in [0, 1]$ alongside comprehensive imbalanced-classification diagnostics.

## 2. Problem Statement
Credit card fraud detection is a severely imbalanced binary classification problem (`1.6700%` positive fraud rate; `11,689` fraud vs. `688,271` legitimate rows, `58.88:1` ratio) across 24 heterogeneous transactional, behavioral, authentication, and synthetic features. Standard accuracy (`98.33%` for an all-zero predictor) is misleading, and naive deep decision trees overfit noise in the majority negative class while missing smooth log-odds patterns and discrete synthetic modes.

## 3. Business & Technical Objectives
- **Competition Objective:** Maximize **Out-of-Fold (OOF) ROC-AUC** (Kaggle's official evaluation metric) and generate strictly verified probability predictions in `submissions/submission.csv` (`id,is_fraud`).
- **Imbalanced Risk Diagnostics:** Complement ROC-AUC with **PR-AUC (`average_precision_score`)**, **LogLoss**, **Precision**, **Recall**, **F1-score**, **Confusion Matrix**, and **Precision-Recall curves** across decision thresholds so model behavior at low false-positive regimes is transparent.
- **Engineering Objective:** Maintain strict zero-leakage cross-validation, modular code separation (`src/`), deterministic artifacts (`oof/`, `reports/`, `submissions/`), and full documentation (`docs/`).

## 4. Target Users
- **Competition Practitioner / ML Engineer:** Iterates systematically on feature ablations, diverse model families, and ensembling using a locked 5-fold CV harness.
- **Fraud Risk & Code Reviewers:** Audits data integrity, leakage boundaries, imbalanced-class trade-offs, and reproducibility.

## 5. User & Functional Requirements
| ID | Requirement | Priority | Status |
| :--- | :--- | :---: | :--- |
| FR-1 | Automated EDA & shift verification (`train` vs `test` PSI, KS, Adversarial AUC, duplicates, anomalies) | P0 | Implemented (`src/eda*.py`) |
| FR-2 | Reproducible 5-fold Stratified CV baseline (`LightGBM` raw 24 features) + validated baseline CSV | P0 | Implemented (`src/baseline.py`) |
| FR-3 | Leak-free feature engineering & ablation harness (ratios, group stats, residuals, inner-OOF WOE TE) | P0 | Implemented (`src/features.py`, `src/fe_ablation.py`) |
| FR-4 | Imbalanced evaluation suite reporting ROC-AUC, PR-AUC, LogLoss, Precision/Recall/F1, Confusion Matrix | P0 | Planned (`src/evaluate.py` / ensemble) |
| FR-5 | Multi-family Level-1 models (`LightGBM`, `XGBoost CUDA`, `CatBoost GPU`, `PyTorch Tabular NN`, `Spline-GAM LR`) | P1 | Pending approval |
| FR-6 | Nested-CV ensembling & calibration (Logit blending, Rank averaging, Meta-learner) -> `submissions/submission.csv` | P1 | Pending approval |
| FR-7 | Self-contained Kaggle-ready `.ipynb` notebook with optional original dataset hook (`uditjain13/credit-card-fraud-detection-2026`) | P1 | Pending approval |
| FR-8 | Strict submission validator (`columns`, `len==299984`, exact `id` match, no NaN/Inf, `[0,1]` bounds) | P0 | Implemented (`src/baseline.py`; needs centralization) |

## 6. Non-Functional Requirements
- **Zero Data Leakage:** All target encodings, scalers, ridge residuals, quantile transformers, and meta-weights must fit strictly inside training folds.
- **Reproducibility:** Deterministic seeds (`random_state=42` + fold offset) across NumPy, PyTorch, LightGBM, XGBoost, CatBoost, and Scikit-Learn.
- **Performance & Hardware Fit:** Efficient `float32`/`int8` memory handling and vectorized `np.bincount` TE so full 5-fold experiments complete in minutes on 24 CPUs + RTX 4060 (8 GB VRAM).
- **Traceability:** Every modeling run persists OOF/test arrays (`oof/*.npy`) and structured JSON metrics (`reports/*.json`).

## 7. MVP Scope vs. Full Competitive Scope
- **MVP Scope (Completed):** Verified EDA (`adv_auc=0.500631`), working 5-fold Stratified LightGBM baseline (`OOF ROC-AUC=0.945729`), and validated `submissions/baseline_lgb.csv`.
- **Full Scope (Next Phases):** Pruned ultra-shallow GBDT models + orthogonal non-tree models (`Spline-GAM`, `PyTorch Tabular NN`), full imbalanced-metric reporting (`PR-AUC`, F1/Precision/Recall/CM), nested-CV ensemble `submissions/submission.csv`, unit/leakage tests, and final Kaggle `.ipynb`.

## 8. Success Metrics
- **Primary Metric:** Full 5-fold OOF **ROC-AUC** strictly exceeding baseline `0.945729` (current best single-model ablation: `0.947458` with `raw+E2_only`, Fold-0 `selFE+richTE_leaves4` reaching `0.946394`).
- **Secondary Imbalanced Metrics:** OOF **PR-AUC**, **LogLoss** (`< 0.046159`), and Precision/Recall/F1/Confusion Matrix at operational alert thresholds (e.g., top 1%, 2%, and F1-optimal threshold).
- **Submission Gate:** 100% pass rate on all schema/bound assertions.

## 9. Constraints & Assumptions
- **Read-Only Raw Data:** `playground-series-s6e11/` CSVs must never be altered.
- **Local Data Boundary:** Local experiments train exclusively on `playground-series-s6e11/` (`train.csv`, `test.csv`), as unsandboxed external network downloads are not permitted locally; optional `credit_card_fraud_2026.csv` augmentation is deferred cleanly to Kaggle Notebook runtime if mounted.
- **PyTorch CPU Runtime:** Installed PyTorch (`2.8.0+cpu`) runs on 24 CPU cores while XGBoost (`3.0.5`) and CatBoost (`1.2.8`) leverage RTX 4060 CUDA/GPU.
- **Competition Compliance:** Strict adherence to Kaggle S6E11 Rules (max 10 submissions/day, 2 final selections, no hand-labeling test data).

## 10. Future Improvements
- Threshold-calibrated risk-tier post-processing and cost-weighted business evaluation curves.
- Periodic/Piecewise-Linear Embeddings (PLR) and multi-seed bagging for neural and GBDT families.
- Automated `pytest` regression suite for leakage, schema, and deterministic reproduction.
