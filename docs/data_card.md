# Data Card — Credit Card Fraud Detection (`playground-series-s6e11`)

## 1. Dataset Origin & Licensing
- **Competition Dataset:** Kaggle Playground Series — Season 6, Episode 11: *Predicting Credit Card Fraud* (`playground-series-s6e11`).
- **Generation:** Synthetically generated tabular dataset inspired by *Credit Card Fraud Detection 2026* (`uditjain13/credit-card-fraud-detection-2026`, CC0 Public Domain, `20,000` rows, ~1.70% fraud rate).
- **Competition Data License:** Attribution 4.0 International (CC BY 4.0) subject to Kaggle Competition Rules Section 2.4 (no unauthorized redistribution to non-participants).
- **Privacy:** Synthetic financial transactions; zero personally identifiable information (PII).

## 2. File Structure & Scale
| File | Rows | Columns | Size | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `playground-series-s6e11/train.csv` | `699,960` | `26` | `98.5 MB` | Labeled training set (`id` `0..699,959`) |
| `playground-series-s6e11/test.csv` | `299,984` | `25` | `41.1 MB` | Unlabeled test set (`id` `699,960..999,943`) |
| `playground-series-s6e11/sample_submission.csv` | `299,984` | `2` | `8.4 MB` | Submission schema template (`0.0167` baseline) |

## 3. Feature Schema & Types (`24` Predictive Features)

### Categorical Features (`5`, `object` dtype, zero unseen categories in `test`)
| Feature | Cardinality | Top / Notable Categories | Fraud Range |
| :--- | :---: | :--- | :--- |
| `merchant_category` | `12` | `Online Retail` (22.2%), `Groceries` (20.4%), `Gift Cards` (1.35%), `Crypto Exchange` (0.76%) | `1.11%` (`Online Retail`) – `7.30%` (`Gift Cards`) |
| `card_type` | `5` | `Visa` (49.3%), `Mastercard` (36.4%), `Amex` (6.5%), `RuPay` (5.3%), `Discover` (2.5%) | `1.46%` (`Discover`) – `1.90%` (`Amex`) |
| `auth_method` | `5` | `3D Secure` (30.0%), `OTP` (25.0%), `PIN` (22.0%), `Biometric` (13.4%), `No Auth` (9.6%) | `0.50%` (`Biometric`) – `6.45%` (`No Auth`) |
| `channel` | `5` | `Online` (39.1%), `POS` (29.5%), `Contactless` (15.1%), `In-App` (12.0%), `ATM` (4.3%) | `1.55%` (`Contactless`) – `1.74%` (`Online`) |
| `device_type` | `8` | `Android Phone` (33.9%), `iPhone` (23.5%), `POS Terminal` (16.2%), `Windows PC` (11.6%) | `1.61%` (`Android`) – `1.73%` (`POS Terminal`) |

### Boolean Risk Flags (`6`, `bool` dtype)
| Feature | Positive Share | Fraud Rate (True vs. False) | Lift |
| :--- | :---: | :---: | :---: |
| `is_new_merchant` | `15.25%` | `4.734%` vs `1.119%` | `2.84x` |
| `used_vpn` | `3.38%` | `6.550%` vs `1.499%` | `3.92x` |
| `is_foreign_transaction` | `1.73%` | `12.572%` vs `1.478%` | `7.53x` |
| `ip_country_mismatch` | `1.62%` | `16.496%` vs `1.426%` | `9.88x` |
| `billing_shipping_mismatch` | `1.29%` | `12.989%` vs `1.522%` | `7.78x` |
| `is_ai_generated_scam_attempt` | `0.33%` | `15.224%` vs `1.625%` | `9.12x` |

### Integer & Continuous Numeric Features (`13`)
| Feature | Dtype | Range | Unique (`train`) | Univariate AUC | Key Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `merchant_risk_score` | `float64` (1 dec) | `0.00 – 100.00` | `950` | `0.74894 (+)` | `0/12,736` frauds `<13.1`; peaks `16.3%` in `(75,80]`, drops to `4%` `>80` |
| `velocity_score` | `float64` (1 dec) | `0.00 – 72.90` | `666` | `0.71079 (+)` | `==0.0` (`6.93%` rows) has `0.039%` fraud (`19/48,499`) |
| `cvv_retry_count` | `int64` | `0 – 3` | `4` | `0.70808 (+)` | `0: 0.93%`, `1: 8.75%`, `2: 41.73%`, `3: 36.00%` |
| `customer_age` | `int64` | `18 – 81` | `64` | `0.62472 (+)` | Discrete synthetic spikes (`age=30: 0%`, `age=70: 6.65%`, `age=77: 4.86%`) |
| `txn_count_last_24h` | `int64` | `0 – 11` | `12` | `0.62031 (+)` | Correlates `r=+0.621` with `velocity_score` |
| `hours_since_last_txn` | `float64` (2 dec) | `0.01 – 51.98` | `3,633` | `0.56822 (-)` | Elevated `<2.1h` (`2.0%–3.2%`), flat `~1.35%` `>4.7h` |
| `amount_usd` | `float64` (2 dec) | `1.00 – 6872.69` | `13,387` | `0.54485 (+)` | Jumps `>43` USD (`2.07%–2.67%`); varies strongly by `merchant_category` |
| `prior_disputes` | `int64` | `0 – 4` | `5` | `0.53218 (+)` | `0: 1.55%`, `1: 2.36%`, `2: 3.00%`, `3: 3.64%` |
| `day_of_week` | `int64` | `0 – 6` | `7` | `0.50813 (+)` | Mild variation (`1.58% – 1.78%`) |
| `account_balance_usd` | `float64` (2 dec) | `58.25 – 99701.39` | `43,317` | `0.50625 (+)` | Only `6.19%` unique ratio (~16 rows per exact value) |
| `distance_from_home_km` | `float64` (2 dec) | `0.00 – 57.93` | `4,365` | `0.50387 (+)` | Weak marginal univariate signal |
| `card_age_months` | `int64` | `25 – 73` | `49` | `0.50191 (+)` | `1.34%–2.04%` (`n>=1000`); dips to `0.18%` for sparse values |
| `time_of_day_hour` | `int64` | `0 – 23` | `24` | `0.50020 (-)` | Uniform `1.44% – 1.83%` across hours |

## 4. Target Variable & Data Quality Notes
- **Target `is_fraud`:** Stored as `float64` (`0.0` / `1.0`) in `train.csv`; `11,689` positives (`1.6700%`), `688,271` negatives (`58.88:1` imbalance).
- **Missing Values & Duplicates:** `0` missing values across all columns; `0` exact duplicate feature rows within train, within test, or between train and test.
- **Train-Test Consistency:** Adversarial AUC = `0.500631`, all numeric `PSI < 0.0001`, all `KS < 0.007`, and `id` decile target rate flat (`1.587%–1.734%`).
- **Known Limitations / Synthetic Artifacts:** `6.01%` of rows have `card_age_months/12 > customer_age - 18` and `2.27%` have `hours_since_last_txn > 24` while `txn_count_last_24h > 0`. These reflect synthetic sampling artifacts rather than real banking invariants and must not be filtered out since test data exhibits identical distributions.
