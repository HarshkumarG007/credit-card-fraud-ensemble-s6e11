# Data Card — Predicting Credit Card Fraud (`playground-series-s6e11`)

- **Project:** Kaggle Playground Series S6E11 (`playground-series-s6e11`)
- **Status:** v3 · 2026-11-29 · **100% facts verified directly from local CSVs & executed profiling scripts** (includes NEXUS v2.1 Codebook Point-Mass analysis; zero raw rows ever exposed)
- **Related:** [methodology.md](methodology.md) · [testing.md](testing.md) · [security.md](security.md) · [architecture.md](architecture.md)

---

## 1. Overview & Provenance

- **Competition Dataset:** Synthetic tabular transaction dataset for **Kaggle Playground Series — Season 6, Episode 11 (*Predicting Credit Card Fraud*)**, generated from—but not identical to—*Credit Card Fraud Detection 2026*.
- **External Reference Dataset:** `playground-series-s6e11/External/credit_card_fraud_2026.csv` (`uditjain13/credit-card-fraud-detection-2026`, `20,000` rows, `1.6950%` fraud rate, identical 26-column schema). Used strictly as an out-of-dataset oracle (`ADR-0006`, `keep_orig_train_aug = False`).
- **Privacy:** All records are synthetic financial transactions; zero real cardholder PII exists.

## 2. Verified Dataset Facts at a Glance

| Fact | Verified Value | Source |
|---|---|---|
| Competition | Playground Series S6E11: Predicting Credit Card Fraud | Kaggle overview / data page |
| Train rows & cols | **`699,960` rows × `26` columns** (`id` + `24` features + `is_fraud`) | `train.csv` verified |
| Test rows & cols | **`299,984` rows × `25` columns** (`id` + `24` features, no `is_fraud`) | `test.csv` verified |
| Sample submission | **`299,984` rows × `2` columns** (`id`, `is_fraud`) | `sample_submission.csv` verified |
| Train/Test ID ranges | Train `id` `0..699,959`; Test `id` `699,960..999,943` (disjoint) | Verified (`test_raw_dataset_schema_and_counts`) |
| Positives / Base rate | **`11,689` positives (`1.66995%`)** / `688,271` negatives (`58.88:1`) | Verified via `train["is_fraud"].sum()` |
| Missing values | **`0`** across all train and test cells | Verified (`TRAIN_NA=0`, `TEST_NA=0`) |
| Exact row duplicates | **`0`** within train, within test, or across train & test (all 24 features) | Verified in `eda_summary.json` |
| Train-vs-Test shift | Adversarial AUC = **`0.500631`**; all PSI `< 0.0001`, KS `< 0.007` | Verified in `eda_summary.json` |
| Competition license | CC BY 4.0 + Kaggle rules §2.4 (no external redistribution) | Kaggle data page |
| External CSV license | CC0 Public Domain (`credit_card_fraud_2026.csv`, `20,000 × 26`, `1.695%` fraud) | Kaggle dataset metadata |

## 3. Exact Schema Profile (`26` Train Columns = `id` + `24` Features + `is_fraud`)

Generated directly from `train.csv`, `test.csv`, `reports/eda_numeric_summary.csv`, `reports/eda_summary.json`, and combined train+test profiling:

### Identifiers & Target (`2`)
| # | Column | CSV dtype | Role | Missing | Train Unique | Notes |
|---:|---|---|---|---|---:|---|
| 1 | `id` | `int64` | identifier | `0.00%` | `699,960` | Sequential IDs (`0..699,959` train; `699,960..999,943` test). Decile target rate flat (`1.587%–1.734%`); excluded from features (`L-05`). |
| 26 | `is_fraud` | `float64` | target | `0.00%` (train only) | `2` | Binary `{0.0, 1.0}`; `11,689` frauds (`1.6700%`). Cast to `int32` on load. |

### Categorical Features (`5`, `object` dtype, zero unseen categories in `test`)
| # | Column | CSV dtype | Missing | Unique (Train & Comb) | Most Frequent Category & Fraud Rate Span (Verified) |
|---:|---|---|---:|---:|---|
| 15 | `merchant_category` | `object` | `0.00%` | `12` | Mode `Online Retail` (`22.2%`, min fraud `1.11%`); max `Gift Cards` (`7.30%`), `Crypto Exchange` (`6.55%`), `Gaming` (`5.52%`) |
| 16 | `card_type` | `object` | `0.00%` | `5` | Mode `Visa` (`49.3%`); min `Discover` (`1.46%`) – max `Amex` (`1.90%`) |
| 17 | `auth_method` | `object` | `0.00%` | `5` | Mode `3D Secure` (`30.0%`); min `Biometric` (`0.50%`) – max `No Authentication` (`6.44%`) |
| 18 | `channel` | `object` | `0.00%` | `5` | Mode `Online` (`39.1%`, max `1.74%`); min `Contactless` (`1.55%`) |
| 19 | `device_type` | `object` | `0.00%` | `8` | Mode `Android Phone` (`33.9%`, min `1.61%`); max `POS Terminal` (`1.73%`) |

### Boolean Risk Flags (`6`, `bool` dtype, zero missing)
| # | Column | CSV dtype | Train Share | Univariate AUC | Key Signal (Verified in `eda_numeric_summary.csv` & EDA) |
|---:|---|---|---:|---:|---|
| 20 | `is_foreign_transaction` | `bool` | `1.73%` | `0.55738 (+)` | `12.57%` vs `1.48%` (`r = +0.113`); cast to `int8` |
| 21 | `is_new_merchant` | `bool` | `15.25%` | `0.64224 (+)` | `4.73%` vs `1.12%` (`r = +0.101`) |
| 22 | `used_vpn` | `bool` | `3.38%` | `0.55024 (+)` | `6.55%` vs `1.50%` (`r = +0.071`) |
| 23 | `ip_country_mismatch` | `bool` | `1.62%` | `0.57296 (+)` | `16.50%` vs `1.43%` (`r = +0.148`) |
| 24 | `billing_shipping_mismatch` | `bool` | `1.29%` | `0.54458 (+)` | `13.00%` vs `1.52%` (`r = +0.101`) |
| 25 | `is_ai_generated_scam_attempt` | `bool` | `0.33%` | `0.51356 (+)` | `15.22%` vs `1.62%` (`r = +0.061`) |

### Numeric & Integer Features (`13`, zero missing — **Discrete Codebook Discovery**)
| # | Column | CSV dtype | Range (Train) | Train Unique | Combined Unique (`999,944` rows) | Orig `20k` Overlap | Univariate AUC |
|---:|---|---|---|---:|---:|---:|---:|
| 2 | `amount_usd` | `float64` | `1.00 – 6872.69` | `13,387` | `14,800` | `97.36%` | `0.54485 (+)` |
| 3 | `hours_since_last_txn` | `float64` | `0.01 – 51.98` | `3,633` | `3,755` | `99.56%` | `0.56822 (-)` |
| 4 | `txn_count_last_24h` | `int64` | `0 – 11` | `12` | `12` | `100.00%` | `0.62031 (+)` |
| 5 | `distance_from_home_km` | `float64` | `0.00 – 57.93` | `4,365` | `4,465` | `99.54%` | `0.50387 (+)` |
| 6 | `card_age_months` | `int64` | `25 – 73` | `49` | `50` | `100.00%` | `0.50191 (+)` |
| 7 | `customer_age` | `int64` | `18 – 81` | `64` | `64` | `100.00%` | `0.62472 (+)` |
| 8 | `account_balance_usd` | `float64` | `58.25 – 99701.39` | `43,317` | `49,123` | `84.83%` | `0.50625 (+)` |
| 9 | `cvv_retry_count` | `int64` | `0 – 3` | `4` | `4` | `—` | `0.70808 (+)` |
| 10 | `velocity_score` | `float64` | `0.00 – 72.90` | `666` | `674` | `99.97%` | `0.71079 (+)` |
| 11 | `time_of_day_hour` | `int64` | `0 – 23` | `24` | `24` | `—` | `0.50020 (-)` |
| 12 | `day_of_week` | `int64` | `0 – 6` | `7` | `7` | `—` | `0.50813 (+)` |
| 13 | `merchant_risk_score` | `float64` | `0.00 – 100.00` | `950` | `959` | `99.99%` | `0.74894 (+)` |
| 14 | `prior_disputes` | `int64` | `0 – 4` | `5` | `5` | `—` | `0.53218 (+)` |

## 4. Target Variable & Data Quality Profile

- **Fraud Rate:** `1.669953%` (`11,689` positives, `688,271` negatives). Random-prediction ROC-AUC null standard error $\sigma = \sqrt{(n_1+n_0+1)/(12 n_1 n_0)} = 0.002693$.
- **Exact Duplicate Check:** Zero exact 24-feature duplicates inside `train.csv` (`0`), inside `test.csv` (`0`), or overlapping across both (`0`). Top-8 subset collisions occur frequently (`25.9%` in train, `41.15%` test-in-train) due to discrete codebooks, with zero conflicting label leaks on full 24 features.
- **Train-vs-Test Parity:** Adversarial 3-fold LightGBM AUC = **`0.500631`**; all numeric PSI `< 0.0001`; all categorical test levels are exact subsets of train levels.
- **Synthetic Codebook Discovery (`src/probe_error_and_exact_te.py`, `src/tune_view_d_fold0.py`):** Every continuous-looking column draws from finite discrete value pools (`98.3%–100.0%` collision rate across `999,944` rows and `84.8%–100%` overlap with `credit_card_fraud_2026.csv`), creating sharp point-mass risk spikes (`hours_since_last_txn=3.56`, `merchant_risk_score=72.9`, `customer_age=70`).
- **Synthetic Artifacts / Domain Notes (`eda_summary.json`):** `6.015%` have `card_age_months/12 > customer_age - 18`, `2.274%` have `hours_since_last_txn > 24` alongside `txn_count_last_24h > 0`, and `1.067%` have `amount_usd > account_balance_usd` (`2.477%` fraud rate vs `1.661%`). These appear identically in `test.csv` and are preserved as informative signals.

### Codebook Point-Mass Audit (`NEXUS v2.1 M5`, `reports/family_and_codebook.json`)

Evaluated across `9` numeric/integer features (`amount_usd`, `account_balance_usd`, `merchant_risk_score`, `velocity_score`, `distance_from_home_km`, `hours_since_last_txn`, `txn_count_last_24h`, `cvv_retry_count`, `prior_disputes`) taking up to the top-20 canonical values per feature strictly satisfying **`MIN_PRIVACY_SUPPORT = 50`** across `699,960` train rows and `20,000` original rows (`138` aggregate point-mass records total, Wilson 95% CIs, BH-FDR corrected 2×2 χ² tests where `40/138` have `q < 0.05`):

- **`velocity_score = 0.0` (`Exact Zero Safe-Harbor`):** `48,499` train rows (**`6.9288%`** share vs `5.02%` in `orig`), `19` frauds (**`0.0392%`** fraud rate, Wilson 95% CI `[0.0251%, 0.0612%]`, BH-FDR `q = 5.19e-184`, `99.9049%` pool collision across `666` unique values).
- **`cvv_retry_count` (`4` unique values, `99.9994%` collision):** `0` accounts for `642,088` rows (**`91.7321%`** share, `0.93%` fraud, `Neutral Codebook Point-Mass`), while `2` (`1,905` rows, `0.2722%` share vs `1.27%` in `orig`) surges to **`41.7323%`** fraud rate (`795` frauds, 95% CI `[39.54%, 43.96%]`, FDR `q = 0.0`, **`Canonical Integer Anchor`**).
- **`merchant_risk_score`:** `950` unique train values (`99.8643%` collision, `99.987%` exact overlap with the `940` unique values in `credit_card_fraud_2026.csv`).
- **Privacy & Interpretation:** All point-mass tags (`Exact Zero Safe-Harbor`, `Canonical Integer Anchor`, `Synth Pool Amplified Spike`, `Low-Risk Harbor Spike`, `Neutral Codebook Point-Mass`) are descriptive aggregate statistics—never causal claims—and never surface groups with `n < 50`.

## 5. Leakage & Integrity Audit Summary

All 7 leakage/integrity risks (`id` order, cross-split duplicates, target-derived features, shift, hidden groups, synthetic generator quirks, external data boundary) were tested and mitigated via `L-01..L-07` and permutation invariance assertions (`max |va1 - va2| = 0.00e+00` on Views B, C, D, D+, E).

## 6. Lineage & Cryptographic Hash Log (SHA-256)

Computed directly on raw local input files (and kept read-only):

| File | Rows | Cols | Size (bytes) | SHA-256 | Recorded |
|---|---:|---:|---:|---|---|
| `playground-series-s6e11/train.csv` | `699,960` | `26` | `98,533,176` | `87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5` | `2026-11-28` |
| `playground-series-s6e11/test.csv` | `299,984` | `25` | `41,068,069` | `10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0` | `2026-11-28` |
| `playground-series-s6e11/sample_submission.csv` | `299,984` | `2` | `8,399,564` | `13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa` | `2026-11-28` |
| `playground-series-s6e11/External/credit_card_fraud_2026.csv` | `20,000` | `26` | `2,754,040` | `4e32b1ad4880cae452d1f2e5aa53224d38eb913c185455c00a3759df5eb3da61` | `2026-11-28` |
| Locked CV splits | `699,960` | `—` | deterministic | Generated deterministically via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` in `src/utils.py::get_cv_splits()` (no static `folds.csv` required) | `2026-11-28` |

## 7. Maintenance

Competition raw files are immutable and read-only (`playground-series-s6e11/`). Aggregate codebook point-mass audit metrics added cleanly under `NEXUS v2.1` Milestone 5 (`reports/family_and_codebook.json`); update only if raw inputs change.
