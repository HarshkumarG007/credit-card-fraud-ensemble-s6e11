# Deep 12-Track Fraud Excavation & Scientific Research Report

**Dataset:** Kaggle Playground Series S6E11 (`699,960` train, `299,984` test, `11,689` positives / `1.6700%` base rate) & Original Reference (`credit_card_fraud_2026.csv`, `20,000` rows, `339` positives / `1.6950%`)  
**Primary Benchmark Ensemble:** `Slot 1` (`F1_Pruned_r0999_RankLogit_C0.10`) — **`0.949422` Nested OOF ROC-AUC**, **`0.94960` Public LB**, **`0.526712` PR-AUC** (`31.54x` lift), **`0.010799` Brier**, **`0.044623` LogLoss**  
**Interactive Surrogate (`[Synthetic Simulation]`):** `0.80 LightGBM (L4-b1024) + 0.20 Spline-GAM` on 24 raw features — **`0.948053` OOF ROC-AUC** (`Spearman r = 0.982247` vs. Slot 1)  
**Statistical Governance:** `15` pre-registered hypotheses adjusted via **Benjamini-Hochberg FDR** (`reports/statistical_tests.json`); **`12` formal discovery records** (`reports/discovery_registry.json` `v2.0-nexus`: `6` Validated, `2` Exploratory, `3` Rejected, `1` Inconclusive)  
**Privacy & Immutability Guarantee:** Aggregate statistics and synthetic centroid profiles only; zero raw competition CSV rows are exposed in reports, notebooks, SQLite tables, or API endpoints.

---

## Executive Summary of Verified Findings

1. **Finite Discrete Codebooks Drive Non-Parametric Risk Spikes (`DISC-01`):** Every continuous-appearing numerical field originates from a finite discrete value pool shared (`84.83%–100.00%`) with `credit_card_fraud_2026.csv`. Repeating exact numeric values collide across `95.09%–100.00%` of the `999,944` competition rows, concentrating `72.58%` of base log-loss in point-mass risk spikes.
2. **Synthetic Generator Shifts Account Balance Tails & Calibrates CVV/Auth Risk Upward (`DISC-03`):** While `train` vs. `test` shows zero covariate shift (`merchant_risk_score` `KS D = 0.00215`, `p = 0.285`; adversarial `AUC = 0.500631`), the competition data diverges sharply from the `20,000`-row original dataset on `distance_from_home_km` (`nWD = 0.7361`), `account_balance_usd` (`nWD = 0.3971`, `KS = 0.1880`), and `amount_usd` (`KS = 0.3831`, `PSI = 0.8784`), while sharpening `hours_since_last_txn <-> velocity_score` correlation (`-0.3546` to `-0.4473`) and amplifying `cvv_retry_count = 2` fraud prevalence from `16.14%` to `41.73%`. This explains why raw row appending degraded 5-fold CV (`-0.000220` AUC) whereas out-of-dataset oracle transfer (`0.933789`) worked.
3. **Protective Safe Harbors vs. Counter-Intuitive Synthetic Artifacts (`DISC-04`, `ST-03..ST-07`):** Transactions with `velocity_score == 0.0` (`n = 48,499`, `19` frauds = `0.0392%`, `OR = 0.0221`, `q = 5.64e-185`) or `merchant_risk_score < 13.1` (`n = 12,736`, `0` frauds = `0.0000%`, `OR = 0.00227`, `q = 1.94e-49`) form extreme low-risk regimes. Conversely, `amount_usd > account_balance_usd` elevates fraud (`2.4766%`, `OR = 1.503`), whereas impossible card tenure `card_age_months/12 > customer_age - 18` shows lower marginal fraud (`0.4180%`, `OR = 0.2357`) because synthetic sampling pairs standard ~47-month cards with low-risk younger cardholders.
4. **Stealth Fraud Defeats Pure Outlier Detection (`DISC-06`, `DISC-07`):** Unsupervised `IsolationForest` (`n = 100,000`) reaches only `0.866583` ROC-AUC (`+0.0828` gap below `Slot 1`): fraud rates in anomaly deciles `1–8` stay below `1.30%`. Instead, `62.25%` of frauds (`Archetype 1`, `n = 7,276`) sit inside dense low-flag modes (`mean flags = 0.987`), alongside a distinct `30.95%` Digital Goods / High-Risk Merchant cohort (`Archetype 2`, `n = 3,618`, `mean $216.87`, `merchant_risk = 60.98`).
5. **Selective Sub-Additive Geo/Category Saturation Around an Additive Log-Odds Core (`DISC-05`):** Binary risk flags stack cleanly (`0 -> 5` flags: `0.705% -> 3.610% -> 18.175% -> 51.893% -> 83.929% -> 100.0%`). Closed-form Haldane-Anscombe 2×2×2 GLM contrasts prove that `6/8` tested pairs behave additively in log-odds (`No Auth x cvv >= 2`: `beta = -0.1146, p = 0.361`; `used_vpn x ip_mismatch`: `beta = -0.0388, p = 0.675`), whereas redundant cross-border and high-ticket-category pairs exhibit strong sub-additive saturation (`is_foreign_transaction x ip_country_mismatch`: `beta = -0.7964, z = -11.801, q = 0.0`; `High-Risk Category x amount > $100`: `beta = -0.5978, z = -8.865`). This additive structural backbone directly explains `Spline-GAM`'s exceptional `0.948204` OOF AUC and why shallow `depth = 3..4` trees outperform deeper interactions.
6. **Six-Family Complementarity Is Structural, Not Cosmetic (`DISC-08`):** `Slot 1` beats `lgb_vd_3seed` on `5/5` folds (`mean Δ = +0.000505, t = 6.013, q = 0.0058`). Crucially, neural tabular architectures (`tabm_ple = 0.942546`, `nn_emb_ve = 0.941869`) outperform GBDTs by **`+156 bps` AUC** inside the `velocity_score == 0.0` regime (`lgb = 0.926920`, `xgb = 0.920860`), `cat_vd_3seed` leads inside `Biometric Auth` (`0.939920`), and `Spline-GAM` rescues `230` LightGBM false negatives while clearing `591` LightGBM false positives.

---

## Tracks 1 & 2 — Dataset Forensics & Distribution Science

- **Structural Completeness:** `699,960` competition train rows, `299,984` test rows, and `20,000` original rows contain **`0` missing cells** and **`0` exact 24-feature duplicates** within train, within test, or across the train/test split.
- **Rejected Non-Signals:** Sequential row index `id` has zero monotonic target drift (`Spearman r = -0.000644, p = 0.5898, FDR q = 0.5898`, decile fraud rate tightly bounded between `1.587%` and `1.734%`; verified leak exclusion `DISC-02`). Intraday `time_of_day_hour` (`0..23`) exhibits negligible seasonal bias (`chi2 = 31.12, dof = 23, p = 0.1199, FDR q = 0.1499, Cramer's V = 0.00341`; `DISC-09`).
- **Precision & Domain Invariants:**
  - `amount_usd` exact `.00` cents (`n = 6,559`, `0.937%` share) carries `2.089%` fraud (`95% Wilson CI [1.770%, 2.464%]`, `OR = 1.264, chi2 p = 0.00783, FDR q = 0.0107`, confirmed as `ST-06`), whereas `.99` prices (`n = 6,634`) sit slightly below prior (`1.462%`).
  - `velocity_score == 0.0` (`n = 48,499`, `6.93%` share): `19` positives (`0.0392%`, `CI [0.0251%, 0.0612%]`, `OR = 0.0215` unadjusted / `0.0221` Woolf, `ST-03`).
  - `merchant_risk_score < 13.1` (`n = 12,736`, `1.82%` share): `0` positives (`0.0000%`, `CI [0.0000%, 0.0302%]`, `ST-04`).
  - `amount_usd > account_balance_usd` (`n = 7,470`, `1.07%` share): `2.4766%` fraud vs. `1.6613%` complement (`OR = 1.503, p = 4.51e-08, ST-07`).

| Feature | Train Unique | Combined Unique (`999,944`) | Collision Rate | Mean (Std) | Skewness | Univariate ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `merchant_risk_score` | `950` | `959` | `99.904%` | `35.22 (12.63)` | `+0.620` | `0.748936 (+)` |
| `velocity_score` | `666` | `674` | `99.933%` | `18.93 (10.86)` | `+0.260` | `0.710793 (+)` |
| `cvv_retry_count` | `4` | `4` | `100.000%` | `0.085 (0.290)` | `+3.319` | `0.708083 (+)` |
| `customer_age` | `64` | `64` | `99.994%` | `51.43 (17.90)` | `-0.141` | `0.624724 (+)` |
| `txn_count_last_24h` | `12` | `12` | `99.999%` | `2.98 (1.50)` | `+0.436` | `0.620310 (+)` |
| `hours_since_last_txn` | `3,633` | `3,755` | `99.624%` | `6.63 (6.29)` | `+1.823` | `0.568222 (-)` |
| `amount_usd` | `13,387` | `14,800` | `98.520%` | `79.89 (205.17)` | `+7.002` | `0.544849 (+)` |
| `account_balance_usd` | `43,317` | `49,123` | `95.087%` | `2065.00 (3400.13)` | `+14.436` | `0.506253 (+)` |

- **Non-Monotone Age Modes (`ST-05`):** Discrete cardholder ages exhibit sharp synthetic risk discontinuities—`customer_age == 70` (`n = 3,622`) experiences `6.65%` fraud vs. `0.00%` at `customer_age == 30` (`n = 1,370`), yielding `OR = 195.76` (`p = 1.28e-22`).
- **Authentication Gap (`ST-09`):** `No Authentication` (`n = 67,060`, `6.445%` fraud) vs. `Biometric` (`n = 93,666`, `0.500%` fraud) produces `OR = 13.71` (`95% CI [12.45, 15.08]`).

![Codebook Collisions and Target Mutual Information](../assets/excavation_02_codebooks_mi.png)

---

## Track 3 — Original (`20k`) vs. Synthetic (`700k`) Reverse Engineering

- **Train vs. Test Stationarity (`ST-01`):** Competition `train` and `test` splits are identically distributed across all numerics (`PSI <= 0.000133`, `merchant_risk_score KS = 0.00215, p = 0.285`, `amount_usd KS = 0.00153, p = 0.706`) and categoricals (`merchant_category TVD = 0.00231`).
- **Marginal Generator Drift (`ST-12`):** Relative to `credit_card_fraud_2026.csv` (`20,000` rows, `1.695%` fraud), the synthetic generator compresses transaction amounts (`$132.42 -> $79.89`, `KS = 0.3831, PSI = 0.8784`), account balances (`$3,316.66 -> $2,065.00`, `KS = 0.1880, nWD = 0.3971`), and distances (`22.14 km -> 13.59 km`, `nWD = 0.7361`), while sampling `84.833%` of `account_balance_usd` values and `97.363%–100.0%` of all other numeric pools directly from original codebooks.
- **Copula Dependence Shift (`Frobenius = 0.22047`):** Core structural relationships stayed intact (`txn_count_last_24h <-> velocity_score`: `+0.6107 -> +0.6134`), while the inverse spacing correlation `hours_since_last_txn <-> velocity_score` amplified from `-0.3546` to `-0.4473` (`max |Δr| = 0.0926`), and synthetic generators slightly coupled `cvv_retry_count` with `ip_country_mismatch` (`+0.0022 -> +0.0300`).
- **Conditional Target Amplification:** Synthetic sampling magnified fraud concentration in explicit risk strata—`cvv_retry_count = 2` (`16.142%` orig vs. `41.732%` synth, `2.585x`), `cvv_retry_count = 1` (`4.653% -> 8.750%`, `1.880x`), `merchant_category = Gift Cards` (`4.376% -> 7.297%`), and `No Authentication` (`4.439% -> 6.445%`), while lowering `Biometric` fraud (`0.776% -> 0.500%`). Directly appending original rows biased tree splits (`-0.000220` 5-fold AUC), confirming why out-of-dataset oracle encoding (`View E` / shallow `orig_lgb_stump`) was required (`DISC-03`).

![Orig vs Synthetic Distribution Shift and Copula Comparison](../assets/excavation_01_orig_vs_synth_shift.png)

---

## Track 4 — Feature Dependence Graph & Mutual Information

Estimated on a `100,000`-row stratified subsample, target Mutual Information (`MI` in bits) aligns closely with non-parametric GBDT split gain while exposing collinear clusters:
- **Top Target MI Signals:** `cvv_retry_count` (`0.01586 bits`), `merchant_risk_score` (`0.01220 bits`), `auth_method` (`0.00826 bits`), `velocity_score` (`0.00753 bits`), `ip_country_mismatch` (`0.00597 bits`), `is_new_merchant` (`0.00521 bits`), and `customer_age` (`0.00458 bits`).
- **Strongest Inter-Feature Edges:**
  1. `txn_count_last_24h <-> velocity_score`: `Spearman r = +0.61337` (`0.38277 bits`)
  2. `hours_since_last_txn <-> velocity_score`: `Spearman r = -0.44728` (`0.24000 bits`)
  3. `amount_usd <-> merchant_category`: `Cramer V = 0.32541` (`0.57261 bits`)
  4. `is_foreign_transaction <-> ip_country_mismatch`: `Spearman r = +0.29201` (`0.02517 bits`)
  5. `merchant_risk_score <-> merchant_category`: `Cramer V = 0.22527` (`0.29001 bits`)

---

## Track 5 — Fraud Archetypes & Anomaly Detection Contrast

- **Unsupervised Outlier Failure on Stealth Fraud (`ST-15`, `DISC-06`):** `IsolationForest` (`n = 100,000` stratified) reaches `0.866583` ROC-AUC (`-0.0828` behind `Slot 1`). Fraud prevalence remains `<= 1.29%` across Deciles `1–8` (`0.18%–1.29%`), jumping to `2.48%` in Decile `9` and `10.62%` only in Decile `10` (multi-flag statistical outliers).
- **Behavioral Archetype Segmentation (`N_fraud = 11,689`):** K-Means sweep across `k = 2..7` peaked at **`k = 4`** (`silhouette = 0.1150`, split-half reproducibility `ARI = 0.4600`); HDBSCAN found `4` dense structural cores (`63.38%` single-mode domestic retail/online core, `5.13%` mixed cross-border, `2.34%` exact dual `ip_mismatch + foreign`, `1.69%` zero-no-auth) plus `27.46%` diffuse multi-flag noise:

| Archetype ID | Behavioral Profile | Frauds (`Share`) | Mean Amount | Merchant Risk | Velocity | Mean Active Flags | Key Trait |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Archetype 0** | Multi-Flag Behavioral Mix | `350 (2.99%)` | `$99.30` | `46.20` | `27.85` | `1.969` | High binary flag stacking (`46.3%` new merchant) |
| **Archetype 1** | Low-Flag / Stealth Behavioral | `7,276 (62.25%)` | `$57.43` | `40.67` | `27.42` | `0.987` | Dominant stealth cohort (`39.5%` No-Auth, `0.1%` high-risk cat) |
| **Archetype 2** | Digital Goods / High-Risk + High-Ticket | `3,618 (30.95%)` | `$216.87` | `60.98` | `27.31` | `0.887` | `60.4%` Gift Cards / Crypto / Gaming; `$216.87` mean ticket |
| **Archetype 3** | Authenticated Anomaly Cohort | `445 (3.81%)` | `$122.31` | `47.08` | `27.58` | `0.989` | `0.0%` No-Auth; relies on elevated CVV (`0.622`) & VPN (`16.9%`) |

![Unsupervised Fraud Archetypes and IsolationForest Contrast](../assets/excavation_03_archetypes_anomaly.png)

---

## Track 6 — Risk Flag Stacking & Exact Log-Odds Interaction Science

Across the 5 binary red flags (`is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`), empirical fraud prevalence escalates near log-linearly:
- **`0` flags** (`n = 549,155`): `0.7047%` (`3,870` frauds)
- **`1` flag** (`n = 137,966`): `3.6103%` (`4,981` frauds)
- **`2` flags** (`n = 11,455`): `18.1755%` (`2,082` frauds)
- **`3` flags** (`n = 1,268`): `51.8927%` (`658` frauds)
- **`4` flags** (`n = 112`): `83.9286%` (`94` frauds)
- **`5` flags** (`n = 4`): `100.0000%` (`4` frauds, wide exact Wilson `CI [51.01%, 100.0%]`)

Exact closed-form **2×2×2 Haldane-Anscombe saturated logit MLE** contrasts (`N = 699,960`) separate genuine redundancy saturation from pure additive log-odds scaling (`DISC-05`):

| Targeted Pair | `n_11` | Observed `P_11` | Additive Log-Odds Expected `P_11` | `beta_interaction` | Wald `z` | `p`-Value | Regime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`is_foreign_transaction x ip_country_mismatch`** (`ST-10`) | `3,531` | `25.885%` | `43.653%` | **`-0.7964`** | `-11.801` | `0.00e+00` | **Sub-Additive Saturation** |
| **`High-Risk Category x amount > $100`** | `4,904` | `6.688%` | `11.544%` | **`-0.5978`** | `-8.865` | `0.00e+00` | **Sub-Additive Saturation** |
| `No Authentication x cvv_retry >= 2` (`ST-11`) | `404` | `72.525%` | `74.695%` | `-0.1146` | `-0.914` | `3.61e-01` | Near-Additive *(Rejected non-additive)* |
| `is_new_merchant x billing_shipping_mismatch` | `1,444` | `30.748%` | `32.367%` | `-0.0744` | `-1.035` | `3.01e-01` | Near-Additive |
| `merchant_risk >= 50 x used_vpn` | `3,048` | `17.717%` | `18.443%` | `-0.0483` | `-0.791` | `4.29e-01` | Near-Additive |
| `used_vpn x ip_country_mismatch` | `588` | `43.707%` | `44.675%` | `-0.0388` | `-0.419` | `6.75e-01` | Near-Additive |
| `velocity_score == 0 x is_new_merchant` | `7,220` | `0.111%` | `0.122%` | `-0.0385` | `-0.085` | `9.32e-01` | Near-Additive |
| `customer_age >= 65 x No Authentication` | `18,699` | `10.070%` | `10.094%` | `-0.0024` | `-0.059` | `9.53e-01` | Near-Additive |

---

## Track 7 — Slot 1 Error & Multi-Resolution Collision Forensics

At `Slot 1`'s F1-optimal probability threshold (`0.268170`), predictions split into **`TP = 5,610`**, **`FN = 6,079`**, **`FP = 4,481`**, and **`TN = 683,790`** (`Precision = 55.59%`, `Recall = 47.99%`, `F1 = 0.5152`):
- **Why Slot 1 Misses `6,079` Frauds (`ST-13`):** Two-sided Mann-Whitney rank-biserial shifts comparing `FN` vs. `TP` prove missed frauds systematically lack explicit trigger alerts: `cvv_retry_count` (`mean 0.2976` vs. `0.8383`, `r_rb = -0.4489`), `merchant_risk_score` (`44.29` vs. `50.71`, `r_rb = -0.2589`, `q = 3.87e-129`), `velocity_score` (`25.31` vs. `29.67`, `r_rb = -0.2318`), `is_new_merchant` (`33.3%` vs. `54.0%`, `r_rb = -0.2075`), and `ip_country_mismatch` (`6.2%` vs. `26.6%`, `r_rb = -0.2037`).
- **Four Distinct False-Negative Failure Modes (`k = 4` FN sub-clustering):**
  - `FN Mode 0` (`39.35%`, `n = 2,392`): Moderate velocity (`18.58`), `0.708` flags, low merchant risk (`39.08`).
  - `FN Mode 1` (`30.88%`, `n = 1,877`): Elevated velocity (`34.99`) with fast repeat (`2.74h`) yet `0.527` flags (`cvv 0.270`, mimicking busy legit shoppers).
  - `FN Mode 3` (`24.25%`, `n = 1,474`): High-ticket (`$248.78`), high-risk merchant (`58.69`) inside Digital Goods (`54.1%`) yet clean security profile (`0.469` flags, `24.2%` No-Auth).
  - `FN Mode 2` (`5.53%`, `n = 336`): Authenticated (`0.0%` No-Auth) medium-ticket misses (`$124.50`).
- **Multi-Resolution Ambiguity Ceiling (`DISC-07`):** When projecting rows onto only the top `4` risk columns (`merchant_risk_score`, `velocity_score`, `cvv_retry_count`, `auth_method`), `53.71%` of rows collide into shared buckets and `5,707` rows (`0.815%`) contain contradictory labels holding `18.44%` of all frauds. At `Top-8 Risk` (`0.273%` conflict rows, `6.62%` positives, `ceiling AUC = 0.999959`), `Top-12 Context` (`0.001%`), and full `All-24 Exact` (`0.000%` conflicts, `699,960` unique buckets), exact deterministic resolution reaches `1.000000` (meaning remaining error stems from statistical generalization across sparse high-dimensional support rather than duplicate training labels).

![Error Forensics and Multi-Resolution Collision Ceiling](../assets/excavation_04_error_conflict.png)

---

## Track 8 — Explainable AI (TreeSHAP, Permutation AUC & ALE)

Computed across `12,000` stratified Fold-0 validation rows (`LightGBM Surrogate` `base_logit = -6.3557`) and full `2,338` Fold-0 positives:
- **Global Mean `|TreeSHAP|` & Direction vs. Permutation AUC Drop:**
  1. `velocity_score`: `0.8263` (`dir +0.949`, `Perm AUC drop = 0.058175`)
  2. `merchant_risk_score`: `0.8135` (`dir +0.949`, `Perm AUC drop = 0.052051`)
  3. `customer_age`: `0.4599` (`dir +0.848`, `Perm AUC drop = 0.016111`)
  4. `is_new_merchant`: `0.3848` (`dir +0.999`, `Perm AUC drop = 0.014480`)
  5. `auth_method`: `0.3633` (`dir +0.246`, `Perm AUC drop = 0.021413`)
  6. `cvv_retry_count`: `0.3601` (`dir +0.999`, `Perm AUC drop = 0.032538`, highest positive-class SHAP impact `1.28865`)
  - *Collinearity Note:* `txn_count_last_24h` shows negative partial SHAP direction (`-0.7586`) despite positive univariate AUC (`0.6203`) because conditioning on `velocity_score` (`r = +0.6134`) isolates high count at fixed velocity.
- **Top Pairwise TreeSHAP Interactions:** `merchant_risk_score x merchant_category` (`0.07807`), `merchant_risk_score x auth_method` (`0.05315`), `velocity_score x merchant_risk_score` (`0.04785`), and `amount_usd x merchant_category` (`0.04230`).

![Global TreeSHAP Drivers and First-Order ALE](../assets/excavation_05_xai_shap_ale.png)

---

## Tracks 9 & 11 — Six-Family Disagreement & Calibration Science

| Model / Family | OOF ROC-AUC | Brier Score | Brier Skill | ECE (15-bin) | Calib Slope | Calib Intercept | LogLoss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Slot1_Ensemble`** (`F1_Pruned_r0999`) | **`0.949422`** | **`0.010799`** | **`0.3424`** | `0.000386` | `0.9991` | `-0.0019` | **`0.044623`** |
| `lgb_vd_3seed` (LightGBM) | `0.948878` | `0.010810` | `0.3417` | **`0.000143`** | `1.0010` | `+0.0071` | `0.044712` |
| `xgb_vd_3seed` (XGBoost) | `0.948753` | `0.010823` | `0.3409` | `0.000249` | `0.9991` | `-0.0134` | `0.044770` |
| `spline_gam_vd` (Spline-GAM LR) | `0.948204` | `0.010887` | `0.3370` | `0.000365` | `0.9903` | `-0.0459` | `0.045052` |
| `cat_vd_3seed` (CatBoost) | `0.947628` | `0.010916` | `0.3352` | `0.000284` | `0.9917` | `-0.0217` | `0.045191` |
| `nn_emb_ve` (EntityGatedResMLP) | `0.946834` | `0.011381` | `0.3069` | `0.004543` | `1.3185` | `+0.8275` | `0.047069` |
| `tabm_ple` (TabM PLE) | `0.946589` | `0.011401` | `0.3057` | `0.004451` | `1.3145` | `+0.8178` | `0.047163` |
| `baseline_lgb` | `0.945729` | `0.011146` | `0.3212` | `0.000552` | `1.0060` | `+0.0292` | `0.046159` |

- **Regime-Specific Family Complementarity:** Although `Slot 1` dominates globally (`5/5` fold wins vs. `lgb_vd_3seed`, `t = 6.013, q = 0.0058`) and across `2+ Risk Flags` (`+10.2 bps`), distinct model families win specific regimes:
  - **`Velocity == 0.0` (`n = 48,499`, `19` frauds):** **`tabm_ple` (`0.942546`)** and **`nn_emb_ve` (`0.941869`)** beat `lgb_vd_3seed` (`0.926920`) and `xgb_vd_3seed` (`0.920860`) by **`+156 bps`** AUC (`Slot 1 = 0.933442`), because rank-preserving continuous MLPs generalize better inside rare zero-velocity leaf regimes.
  - **`Biometric Auth` (`n = 93,666`, `468` frauds):** **`cat_vd_3seed` (`0.939920`)** edges `Slot 1` (`0.938897`).
  - **Individual Case Rescues:** At threshold `0.26817`, `spline_gam_vd` rescues **`230` false negatives** missed by `lgb_vd_3seed` and clears **`591` false positives**; `nn_emb_ve` rescues **`40` FNs**.
- **Subgroup Calibration Stability:** Across all `12` merchant categories, `Slot 1` predicted-to-empirical fraud ratio spans `0.9810–1.0432`; across `0..2` active risk flags, it tracks `0.9903–1.0080` (`0.9349` at `4` flags, `n = 112`). Neural rank-prediction compression (`cal_slope ~ 1.31`) is cleanly neutralized by RankLogit stacking (`cal_slope = 0.9991`).

---

## Tracks 10 & 12 — Operational Dollar ROI & Verified Discovery Registry

Total fraud exposure across `699,960` training transactions equals **`$1,291,687.48`**, with mean fraudulent ticket **`$110.50`** vs. legitimate **`$79.37`** (`+39.2%` higher dollar exposure per case):

| Alert Queue Budget | Threshold | Alerts (`TP / FP`) | Precision | Case Recall | `F1` | Fraud `$` Captured | `$` Capture Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top 0.50%** (`3,500`) | `0.608131` | `2,960 / 540` | `84.57%` | `25.32%` | `0.3898` | `$360,644.29` | `27.920%` |
| **Top 1.00%** (`7,000`) | `0.376220` | `4,637 / 2,363` | `66.24%` | `39.67%` | `0.4962` | `$546,779.97` | **`42.331%`** |
| **F1-Optimal (`1.44%`)** | `0.268170` | `5,610 / 4,481` | `55.59%` | `47.99%` | **`0.5152`** | `$646,033.04` | **`50.015%`** |
| **Top 2.00%** (`13,999`) | `0.189427` | `6,427 / 7,572` | `45.91%` | `54.98%` | `0.5004` | `$741,932.38` | `57.439%` |
| **Top 5.00%** (`34,998`) | `0.061374` | `8,485 / 26,513` | `24.24%` | `72.59%` | `0.3635` | `$964,353.90` | **`74.658%`** |
| **Top 10.00%** (`69,996`) | `0.023327` | `9,758 / 60,238` | `13.94%` | `83.48%` | `0.2389` | `$1,099,337.55` | `85.109%` |

![Calibration Reliability, Dollar ROI Curve, and Regime Ensemble Lift](../assets/excavation_06_cal_roi_complementarity.png)

### Formal Benjamini-Hochberg Statistical Hypothesis Summary (`ST-01..ST-15`)

| Test ID | Hypothesis Tested | Method | Sample Size | Key Statistic & Effect Size | FDR `q`-Value | Outcome |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **ST-01** | Train vs. Test absence of shift (`merchant_risk_score`) | 2-Sample KS + Adv AUC | `699,960 / 299,984` | `KS = 0.00215`, `Adv AUC = 0.500631` | `0.3283` | **Confirmed (Zero Shift)** |
| **ST-02** | Row ID leakage with `is_fraud` | Spearman `r` | `699,960` | `r = -0.000644` | `0.5898` | **Rejected (Zero Signal)** |
| **ST-03** | `velocity_score == 0.0` protective gate | 2×2 Chi2 + Woolf OR | `48,499 vs 651,461` | `chi2 = 843.95`, `OR = 0.0221 [0.014, 0.034]` | `5.64e-185` | **Confirmed** |
| **ST-04** | `merchant_risk_score < 13.1` safe harbor | 2×2 Chi2 + Woolf OR | `12,736 (0 pos)` | `chi2 = 220.31`, `OR = 0.00227 [0.00014, 0.0363]` | `1.94e-49` | **Confirmed** |
| **ST-05** | Discrete synthetic mode (`age == 70` vs `30`) | 2×2 Chi2 Homogeneity | `3,622 vs 1,370` | `chi2 = 95.78`, `OR = 195.76 (6.65% vs 0.00%)` | `2.75e-22` | **Confirmed** |
| **ST-06** | Round-dollar `.00` `amount_usd` risk spike | 2×2 Chi2 | `6,559 vs 693,401` | `OR = 1.264 [1.066, 1.498], V = 0.00295` | `0.0107` | **Confirmed** |
| **ST-07** | `amount_usd > account_balance_usd` artifact | 2×2 Chi2 | `7,470 vs 692,490` | `OR = 1.507 [1.301, 1.746] (2.48% vs 1.66%)` | `7.51e-08` | **Confirmed** |
| **ST-08** | Intraday `time_of_day_hour` (`0..23`) seasonality | 24×2 Chi2 | `699,960 (dof=23)` | `chi2 = 31.12, Cramer V = 0.00341` | `0.1499` | **Rejected (Negligible)** |
| **ST-09** | `No Authentication` vs `Biometric` gap | 2×2 Chi2 + OR | `67,060 vs 93,666` | `chi2 = 4777.51`, `OR = 13.71 [12.45, 15.08]` | `0.00e+00` | **Confirmed** |
| **ST-10** | `is_foreign x ip_country_mismatch` saturation | 2×2×2 Haldane GLM `z` | `699,960 (n11=3,531)` | `beta = -0.7964, z = -11.801 (25.9% vs 43.7%)` | `0.00e+00` | **Confirmed (Sub-Additive)** |
| **ST-11** | `No Auth x cvv_retry >= 2` non-additivity | 2×2×2 Haldane GLM `z` | `699,960 (n11=404)` | `beta = -0.1146, z = -0.914 (72.5% vs 74.7%)` | `0.3867` | **Rejected (Additive)** |
| **ST-12** | Orig `20k` vs Synth `700k` balance/copula drift | KS + Wasserstein | `20,000 vs 699,960` | `bal KS = 0.1880 (nWD = 0.3971), Copula = 0.2205` | `0.00e+00` | **Confirmed** |
| **ST-13** | FN vs TP shifts on `cvv_retry` & `merchant_risk` | Mann-Whitney U | `6,079 vs 5,610` | `cvv r_rb = -0.4489`, `mrs r_rb = -0.2589` | `3.87e-129` | **Confirmed** |
| **ST-14** | `Slot 1` paired fold lift vs best single model | Paired 5-Fold `t`-test | `K = 5` folds | `mean Δ = +0.000505 (+0.000544 overall), 5/5 wins` | `0.0058` | **Confirmed** |
| **ST-15** | `IsolationForest` explains majority of fraud | Unsupervised ROC-AUC | `100,000` sample | `Iso AUC = 0.8666` vs `Slot 1 = 0.9494` | `1.88e-12` | **Partially Confirmed (Tail-Only)** |

### Additional Epistemic Probes Added in Registry `v2.0-nexus` (`DISC-10..DISC-12`)

| Discovery ID | Epistemic State | Finding | Sample & Statistical Boundary |
| :--- | :--- | :--- | :--- |
| **DISC-10** | `Exploratory` | Neural tabular models (`tabm_ple = 0.942546`, `nn_emb_ve = 0.941869`) beat `lgb_vd_3seed` (`0.926920`) by `+156.3 bps` inside `velocity_score == 0.0` | `n = 48,499` (`k = 19` positives — insufficient positive sample for `Validated` gating) |
| **DISC-11** | `Exploratory` | Integer-dollar `.00` amounts elevate fraud (`OR = 1.264 [1.066, 1.498]`, `q = 0.0107`) | `n_00 = 6,559`; tiny effect size `Cramer's V = 0.00295` |
| **DISC-12** | `Inconclusive` | Simultaneous activation of all `5` binary fraud flags (`100.0%` empirical vs `93.46%` Slot 1) | `n = 4` observations (`Wilson 95% CI [51.01%, 100.0%]` spans `48.99 pp`) |

---

## Methodological Limitations & Reproducibility

- **Synthetic vs. Real Generalization:** Finite numeric codebooks (`DISC-01`) and synthetic conditional amplification (`DISC-03`) reflect CTGAN/tabular synthesis properties; real banking card streams exhibit true continuous support and temporal concept drift rather than stationary iid splits.
- **Surrogate vs. Ensemble Scope:** TreeSHAP and live Workbench transaction simulation (`artifacts/surrogate/`) come from a pickle-free local surrogate (`0.948053` OOF ROC-AUC, `Spearman r = 0.982247` vs. `Slot 1`), which preserves global risk mechanics but is `~13.7 bps` below the 6-family `Slot 1` stacker.
- **Reproduce Full Research Run:**
  - Deep 12-track excavation + charts + SQLite + surrogate bundle: `python -u src/deep_excavation.py`
  - Research notebook generation & validation: `python -u src/build_deep_notebook.py` (`notebooks/s6e11_deep_excavation.ipynb`)
  - Workbench backend test suite: `python -m pytest -v tests/test_workbench.py`
