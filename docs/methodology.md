# Research & Experimentation Methodology

## 1. Scientific Experimentation Principles
1. **Baseline First:** Lock a clean, reproducible benchmark (`baseline_lgb = 0.945729` OOF ROC-AUC) before tuning or feature engineering.
2. **Controlled Single-Variable Ablation:** Change one hypothesis at a time (tree depth, feature group, encoding scheme, model family) against the identical 5-fold StratifiedKFold split (`seed=42`).
3. **Fast Probe -> Full 5-Fold Confirmation:** Screen fast hyperparameter sweeps on Fold 0 (`~15–45s`), then validate top candidates across all 5 folds (`699,960` rows) to eliminate fold-specific variance (`fold std ~0.0032`).
4. **Error-Driven Iteration:** Inspect prediction disagreements (`LGBM` vs. `LogisticRegression`, tail quantile fraud curves, high-leverage slices) to uncover generative structure rather than guessing features blindly.

## 2. Feature Engineering Methodology
- **Domain & Structural Transforms:** Target sharp empirical regimes discovered in EDA (`velocity_score == 0` -> 0.039% fraud; `merchant_risk_score < 13.1` -> 0% fraud; category-relative risk/amount z-scores).
- **Leak-Free Target Encoding:** Encode high-signal discrete modes (`customer_age`, `card_age_months`, `merchant_risk_score`, `velocity_score`, and 2–3 way category pairs) via Bayesian-smoothed centered log-odds (Weight of Evidence) computed strictly via inner 5-fold CV inside each training fold.
- **Pruning Discipline:** Remove feature groups that degrade CV via split dilution (`Group A+B` rejected at `-0.00037`).

## 3. Model Development & Diversity Strategy
To maximize ensemble lift on ROC-AUC, Level-1 models span **genuinely distinct inductive biases**:
- **Axis-Aligned Shallow GBDTs:** Tuned `LightGBM` (`num_leaves=3..5`), `XGBoost CUDA` (`max_depth=3..4`, native categoricals), and `CatBoost GPU` (symmetric oblivious trees with native online categorical combinations).
- **Smooth Additive / Spline Models:** `SplineTransformer` + `OneHotEncoder` + L2-regularized `LogisticRegression` (`Spline_GAM_LR`, already scoring `0.945731` in `11.4s` on Fold 0).
- **Deep Tabular Neural Architecture:** PyTorch Entity-Embedding + ResNet/MLP with `QuantileTransformer` continuous inputs and `BCEWithLogitsLoss`, capturing smooth high-order interactions.

## 4. Imbalanced Classification Evaluation Strategy
While Kaggle scores solely on **ROC-AUC** (threshold-invariant ranking quality), imbalanced fraud detection (`1.6700%` positives) requires multi-metric verification:
- **Primary Ranking Metric:** Full OOF **ROC-AUC** + fold mean/std.
- **Imbalanced Precision-Recall Metrics:** **PR-AUC (`average_precision_score`)** (sensitive to false positives among the 98.33% negatives), **Precision**, **Recall**, and **F1-score** at fixed alert capacities (top 1%, 2%, 5%) and F1-optimal threshold.
- **Calibration & Error Analysis:** **LogLoss**, calibration slope, and **Confusion Matrix** counts (`TP`, `FP`, `TN`, `FN`) on OOF predictions.

## 5. Ensembling Methodology
- Compare **Linear Probability Blend**, **Log-Odds (Logit) Weighted Blend** (preserving log-linear calibration for additive risk signals), **Rank Averaging**, and **Logistic/Ridge Level-2 Stacking**.
- Fit and validate blend weights strictly inside **nested 5-fold CV** so final weights generalize without meta-overfitting.
