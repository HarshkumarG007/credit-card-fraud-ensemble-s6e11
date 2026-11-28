# Exploratory Data Analysis & Shipped Architecture Summary — Kaggle Playground Series S6E11

## 1. Dataset Integrity & Validation Design
- **Train (`train.csv`):** `699,960` rows × `26` columns (`id` `0..699,959`, 24 features, target `is_fraud`).
- **Test (`test.csv`):** `299,984` rows × `25` columns (`id` `699,960..999,943`), matching `sample_submission.csv` IDs exactly (`70:30` split of `999,944` rows).
- **Target (`is_fraud`):** `11,689` positives (`1.6700%` fraud rate), `688,271` negatives (`58.88:1` imbalance ratio).
- **Completeness & Uniqueness:** Zero missing values across train and test; zero exact 24-feature duplicate rows within train, within test, or between train and test.
- **Train vs. Test Shift:**
  - 3-fold LightGBM Adversarial Validation AUC (excluding `id`): **`0.500631`** (no covariate shift).
  - All numeric features have `PSI < 0.0001` and `KS < 0.007`.
  - Fraud rate across `id` deciles is uniform (`1.587%` – `1.734%`), confirming zero temporal or ordering leakage.
- **Canonical Validation Strategy:** **5-Fold Stratified K-Fold** (`random_state=42`, `shuffle=True`) shared identically across all feature views, single-model experiments, seed bags, and nested Level-2 meta-learners (`ROC-AUC`, `PR-AUC`, `Brier`, and `LogLoss`).

## 2. External Dataset Integration (`Credit Card Fraud Detection 2026`)
- The referenced source dataset (`credit_card_fraud_2026.csv`, `20,000` rows, `1.6950%` fraud rate) shares the exact 24-feature schema.
- **Strict Out-of-Dataset Oracles (`src/train_orig_oracle.py`, `src/train_orig_oracle_v2.py`):** Instead of appending original rows directly to competition outer training folds—which degraded 5-fold CV from `0.948062` to `0.947842` (`-0.000220`, `keep_aug=False`) due to calibration shift—we trained leak-free 5-fold models strictly on the `20,000` original rows (`v1` LGBM+CatBoost `0.933442` zero-shot transfer AUC -> `v2` `orig_lgb_stump` `num_leaves=2` achieving `0.942901` orig CV / `0.933789` transfer AUC) plus `7` smoothed original priors fed as meta-features into `View B–E`.

## 3. Core EDA Findings & Discrete-Codebook Discovery

### A. Hybrid Linear Log-Odds + Sharp Non-Linear Regimes
- On Fold 0 with raw features (`src/eda_deep.py` / `src/eda_signal_hunt.py`):
  - `LogisticRegression` achieved **`0.941299` ROC-AUC**.
  - Default `LightGBM` achieved **`0.943451` ROC-AUC**.
  - A simple logit blend (`0.7 * LGBM + 0.3 * LR`) jumped to **`0.944693` ROC-AUC** (`+0.00124`), proving the synthetic data blends a low-order additive log-odds backbone (well suited for shallow trees, splines, and regularized neural nets) with sharp conditional interactions.

### B. Near-Zero Fraud Zones (Where Linear Models Overpredict)
- **`velocity_score == 0.0`** (`48,499` train rows, `6.93%` of data): only `19` frauds (**`0.039%`**, 42x below average). Error inspection showed 8 of the top 10 false-positive discrepancies where `LR >> LGBM` fell in `velocity_score == 0.0`.
- **`merchant_risk_score < 13.1`** (`12,736` train rows): **`0` frauds (`0.000%`)**.

### C. Exponential Risk-Flag Stacking & Interactions
- Count of active binary risk flags (`is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`):
  - `0` flags (`549,155` rows): `0.705%`
  - `1` flag (`137,966` rows): `3.610%`
  - `2` flags (`11,455` rows): `18.175%`
  - `3` flags (`1,268` rows): `51.893%`
  - `4` flags (`112` rows): `83.929%`
  - `5` flags (`4` rows): `100.000%`
- High-risk interactions include `used_vpn & ip_country_mismatch` (`43.71%`), `is_new_merchant & billing_shipping_mismatch` (`30.75%`), `is_foreign_transaction & ip_country_mismatch` (`25.89%`), and `No Authentication & cvv_retry_count >= 2` (`72.57%`).

### D. Discrete Synthetic Modes & Within-Category Shifts
- **`customer_age`** (`18..81`): sharp, train/test-invariant discrete fraud spikes (e.g., `age=30` `0.00%`, `age=32` `0.03%`, `age=36` `3.09%`, `age=65` `3.10%`, `age=70` `6.65%`, `age=77` `4.86%`).
- **`merchant_risk_score`**: climbs monotonically to `(75, 80]` (`16.27%`) before dropping sharply above `80` (`3.93%` in Crypto Exchange, `5.65%` in Gift Cards).
- **Within-category distribution shifts**: `Crypto Exchange` (`mean=73.6`), `Gift Cards` (`64.2`), `Gaming` (`55.0`), and `Electronics` (`49.4`) sit far above the other 8 categories (`~32.1–33.1`), while `Travel` (`median=$554.67`), `Crypto Exchange` (`$297.37`), and `Electronics` (`$295.36`) exceed everyday categories (`$9.55–$26.73`) by >10x.
- **Velocity coupling**: `velocity_score` correlates strongly with `txn_count_last_24h` (`r=+0.621`) and `hours_since_last_txn` (`r=-0.344`) (`R²=0.489`).

### E. Finite Discrete-Codebook Discovery (Residual Forensics)
- OOF residual auditing (`src/probe_error_and_exact_te.py`) showed **`72.58%` of total binary log-loss** occurred in positive rows and spiked `5.15x–8.57x` above global mean log-loss at exact repeated values.
- Across `999,944` combined competition rows, all 9 numeric columns originate from discrete value codebooks (`98.3%–100.0%` repetition rate, `84.8%–100%` overlap with `credit_card_fraud_2026.csv`). Vectorized inner-5-fold smoothed centered log-odds WOE encoding of exact numeric values (`smooth_m=10.0` in `View D` + 6 exact 2-way pairs `m=15.0` in `View E`) lifted GBDTs (`lgb_vd_3seed=0.948878`) and jumped `Spline-GAM` by `+0.001349` (`0.948204`).

## 4. Shipped Pipeline Architecture & Verified Outcomes
1. **Baseline & Shared Validation (`src/baseline.py`, `src/utils.py`):** 5-fold Stratified LightGBM (`num_leaves=31`) -> `0.945729` OOF ROC-AUC (`0.046159` LogLoss).
2. **Leak-Free Multi-View Feature Engine (`src/build_view_b.py` – `src/build_view_e.py`):** Progressed from `View B` (`96` cols) -> gain-pruned `View C` (`125` cols) -> `View D` (`134` cols) -> `View D+` (`151` cols) -> `View E` (`143` cols), verified with `0.00e+00` permutation-invariance checks (`--verify`).
3. **Six-Family Level-1 Zoo:** Trained 45 aligned OOF/test models across `LightGBM` (`L=2..4`, 3-seed bags), `XGBoost CUDA` (`lossguide`, `L=4`, 3-seed bags), `CatBoost GPU` (`depth=3..4`, 3-seed bags), `Spline-GAM LR`, calibrated Kaggle `T4 TabM` (`PLE` / `PLR`), and local PyTorch SwiGLU `EntityGatedResMLP` (`nn_emb_ve = 0.946834`) under an `11.5 GB` RAM concurrency gate.
4. **Anti-Collinearity Ensembling & Risk Diagnostics (`src/ensemble.py`, `src/evaluate_imbalanced.py`):** Greedy `r <= 0.999` dedup (`39/45` kept) + Nested Rank-Logit `LogisticRegression(C=0.10)` reached **`0.949422` OOF ROC-AUC** (`0.526712` PR-AUC = `31.54x` prior, `0.044623` LogLoss, `0.94960` Public LB / `#1,700` Global), paired with non-negative Nelder-Mead (`0.949371`, Spearman `r=0.999283`).
5. **Automated Verification & Kaggle Packaging (`tests/test_pipeline.py`, `notebooks/s6e11_final_pipeline.ipynb`):** 9-test `pytest` suite (`9/9` local pass, `5/5` CI-safe) plus a self-contained dual-path Kaggle GPU/CPU notebook.
