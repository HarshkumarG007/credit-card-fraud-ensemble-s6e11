# Methodology — Research, Experimentation and Model Development

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v3 · 2026-11-29
- **Related:** [task.md](task.md) · [testing.md](testing.md) · [decisions.md](decisions.md) · [architecture.md](architecture.md) · [rules.md](rules.md)

---

## 1. Purpose and Core Principles

1. **One metric, measured out-of-fold:** Overall `roc_auc_score(y, oof)` across all `699,960` competition rows on locked 5 folds is the sole selection criterion (`ADR-0001`).
2. **Controlled single-variable iteration:** Every feature view, hyperparameter change, and seed bag compares against its parent on identical folds.
3. **Evidence over intuition:** Both positive lifts (`View D +0.000477`, `nn_emb_ve +0.006232`) and rejected probes (`raw orig aug -0.000220`, `Group A+B -0.000371`, `Blocks A–E -0.000110..-0.000363`) are logged quantitatively.
4. **Imbalanced diagnostics without distorting selection:** `PR-AUC`, `Brier Score`, `LogLoss`, and Confusion Matrices audit alert-queue utility (`src/evaluate_imbalanced.py`) without altering ranking optimality.

## 2. Metric, Imbalance & Operational Threshold Framing

- **Target base rate:** `1.66995%` (`n1 = 11,689` frauds, `n0 = 688,271` non-frauds, `58.88:1` ratio).
- **Random-ranking standard error:** $\sigma_{\text{null}} = \sqrt{(n_1 + n_0 + 1)/(12 n_1 n_0)} = 0.002693$ (`3σ = 0.008079`).
- **Imbalanced Operational Diagnostics (`reports/final_imbalanced_diagnostics.json`, Slot 1 `F1_Pruned_r0999_RankLogit_C0.10` vs Best Single `lgb_vd_3seed`):**

| Model | ROC-AUC | PR-AUC (Lift vs Prior) | Brier Score | LogLoss | F1-Opt (`thr`) |
|---|---:|---:|---:|---:|---:|
| **`F1_Pruned_r0999_RankLogit_C0.10` (Slot 1)** | **`0.949422`** | **`0.526712`** (`31.54x`) | **`0.010799`** | **`0.044623`** | **`0.5152`** (`0.26817`) |
| `lgb_vd_3seed` (Best Single Model) | `0.948878` | `0.524819` (`31.43x`) | `0.010810` | `0.044712` | `0.5135` (`0.26528`) |

| Slot 1 Alert Tier | Threshold | Alerts (`Rate`) | Precision | Recall | F1 | Lift | `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Top 1.0%** | `0.37622` | `7,000` (`1.000%`) | **`66.24%`** | `39.67%` | `49.62%` | **`39.67x`** | `[[685908, 2363], [7052, 4637]]` |
| **F1-Optimal** | `0.26817` | `10,091` (`1.442%`) | `55.59%` | `47.99%` | **`51.52%`** | `33.29x` | `[[683790, 4481], [6079, 5610]]` |
| **Top 2.0%** | `0.18943` | `13,999` (`2.000%`) | `45.91%` | `54.98%` | `50.04%` | `27.49x` | `[[680699, 7572], [5262, 6427]]` |
| **Top 5.0%** | `0.06137` | `34,998` (`5.000%`) | `24.24%` | **`72.59%`** | `36.35%` | `14.52x` | `[[661758, 26513], [3204, 8485]]` |

## 3. Locked Validation Protocol (`V1–V8`)

- **V1–V2 Splits:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` in `src/utils.py::get_cv_splits()` — identical across all `45` models, baseline, seed bags, and nested meta-learners.
- **V3–V4 Fit-in-Fold:** All target encodings, quantile bins, StandardScalers, TabM/NN rank-logit + `brentq` calibrators, and stacking weights fit strictly inside training indices of each fold (`L-04`).
- **V5 Early Stopping:** Applied uniformly on validation fold (200 rounds across Views C–E GBDTs, 100 on baseline) so model comparisons remain apples-to-apples.
- **V7 Seeds:** Fold seed `42`; 3-seed bagging seeds `{42, 2026, 777}`.

## 4. Empirical Noise Floor (`ε`) & Adoption Threshold (`δ_min`)

Measured directly via sample std (`ddof=1`) across 3-seed (`42, 2026, 777`) runs on identical folds:
- View C seed spreads: `lgb_3seed` `std = 0.000073`, `xgb_3seed` `std = 0.000050`, `cat_3seed` `std = 0.000037`.
- View D/D+ seed spreads (far tighter with codebook features): `cat_vd_3seed` `std = 0.000039`, `xgb_vd_3seed` `std = 0.000012`, `lgb_vd_3seed` `std = 0.000002`.
- **Policy noise floor:** Observed maximum View C seed std $\varepsilon \approx 0.000073$ (minimum floor $\delta_{\min} = \max(\varepsilon_{\text{view}}, 0.000050)$). Key structural leaps far exceeded $\delta_{\min}$ (`View D +0.000477`, `lgb_L4_b1024` vs `baseline` `+0.002333`, `Slot 1` vs best single `+0.000544`), while small pruning tweaks (`+0.000043`) were retained alongside clean nested-CV variance stabilization (`F1 C=0.10`, `r<=0.999`).

## 5. Feature Engineering Progression & Negative Ablations

| Stage / View | Cols | Key Signal / Additions | Verified Outcome & Decision |
|---|---:|---|---|
| **Raw `v0`** | `24` | Unmodified competition features (`id` dropped) | `baseline_lgb = 0.945729`; tuned shallow `lgb_L4_b1024 = 0.948062` |
| **Groups A–B** (Rejected) | `48–67` | Collinear ratios, interactions, cutoffs | **Rejected** (`0.946947`, `-0.000371` vs `leaves=5` split dilution) |
| **Raw + E2** | `38` | Inner-OOF centered log-odds WOE TE (`np.bincount`) | **Adopted** (`0.947458` -> `anchor = 0.947509`, early LB baseline) |
| **View B** | `96` | Out-of-dataset v1 orig logits + 7 priors + bins + 18 2-way TEs | **Adopted** (`lgb_view_b = 0.948115`, `xgb_view_b = 0.948004`) |
| **View C** | `125` | Pruned `74/96` View B + group z-scores/pct-ranks + 2-way cats | **Adopted** (`lgb_vc = 0.948227`, `lgb_3seed = 0.948310`) |
| **Probe Blocks A–E** (Rejected) | `+7..+36` | ID order, 20k orig kNN, tuples, 3/4-way TEs, kinematic ratios | **Rejected** (Fold-0 all `-0.000110` to `-0.000363` vs `lgb_vc`) |
| **View D** | `134` | View C + `EXACT_CODEBOOK_9` inner-OOF log-odds TEs (`m=10.0`) | **Adopted** (`lgb_vd = 0.948790`, `lgb_vd_3seed = 0.948878`, `spline_gam_vd = 0.948204`) |
| **View D+** | `151` | View D + `9` codebook `log1p(cnt)` + `8` discrete TEs (`m=10.0`) | **Adopted** (`lgb_vdp = 0.948822`, `cat_vdp = 0.947438`, `cat_vd_3seed = 0.947628`) |
| **View E** | `143` | View D + `3` v2 stump/GAM logits + `6` exact 2-way codebook TEs (`m=15`) | **Adopted** (`lgb_ve = 0.948763`, `cat_ve_3seed = 0.947545`, `nn_emb_ve = 0.946834`) |

## 6. Model Zoo Progression Across 6 Structural Families (`45` Models)

Verified 5-fold overall OOF ROC-AUC, fold `mean ± std`, and LogLoss (`reports/item9_ensemble_results.json` & individual JSONs):

| Family | Flagship Model | View | Overall OOF AUC | Fold `mean ± std` | LogLoss | Runtime |
|---|---|---|---:|---:|---:|---:|
| **LightGBM** (`CPU 10T`) | `lgb_vd_3seed` (`L=3`, 3 seeds) | View D | **`0.948878`** | `0.948952 ± 0.003376` | `0.044712` | — |
| **LightGBM** (`single`) | `lgb_L3_vd` (`L=3, cs=0.35`) | View D | `0.948823` | `—` | `0.044731` | `478.7s` |
| **LightGBM** (`View E`) | `lgb_ve` (`L=4`) | View E | `0.948763` | `—` | `0.044719` | `449.7s` |
| **XGBoost** (`CUDA`) | `xgb_vd_3seed` (`lossguide L=4`, 3 seeds) | View D | `0.948753` | `0.948841 ± 0.003340` | `0.044770` | — |
| **Spline-GAM** (`LR`) | `spline_gam_vd` (`Spline16+OHE+TE`) | View D | `0.948204` | `0.948245 ± 0.003835` | `0.045052` | `318.3s` |
| **CatBoost** (`GPU`) | `cat_vd_3seed` (`d=4`, 3 seeds) | View D+ | `0.947628` | `0.947701 ± 0.004037` | `0.045191` | — |
| **CatBoost** (`View E`) | `cat_ve_3seed` (`d=4`, 3 seeds) | View E | `0.947545` | `—` | `0.045200` | — |
| **Neural Net** (`CPU PyTorch`) | `nn_emb_ve` (`EntityGatedResMLP` + `brentq`) | View E | `0.946834` | `0.946833 ± 0.004016` | `0.047069` | `645.9s` |
| **TabM** (`Kaggle T4` + `brentq`) | `tabm_ple` (`calibrate_tabm.py`) | Comp+Orig | `0.946589` | `0.946589 ± 0.003809` | `0.047163` | — |
| **TabM** (`Kaggle T4` + `brentq`) | `tabm_plr` (`calibrate_tabm.py`) | Comp+Orig | `0.945051` | `—` | `0.047543` | — |

## 7. Ensembling & Final Selection Protocol (`src/ensemble.py`)

Evaluated across `45` OOF models inside strict nested 5-fold CV:

- **Deduplication Sweep (`rankdata` Spearman threshold):** `r <= 0.999` retains `39/45` models (dropping 6 near-clones: `lgb_L3_vd`, `xgb_lg4_vd`, `xgb_lg4_vdp`, `lgb_vc`, `xgb_lg4_vc`, `cat_d4`) and achieves peak performance (`0.949422`), outperforming `r <= 0.997` (`0.949367` / `26` kept), `r <= 0.995` (`0.949365` / `20` kept), and unpruned `F1` (`0.949379`).
- **Final Comparison (`reports/item9_ensemble_results.json`):**

| Strategy | Pool | Nested OOF AUC | LogLoss | Δ vs Best Single | Submission Export |
|---|---|---:|---:|---:|---|
| **`F1_Pruned_r0999_RankLogit_C0.10`** (**Slot 1**) | `39/45` | **`0.949422`** | **`0.044623`** | **`+0.000544`** | `submissions/submission.csv` |
| `F2_Pruned_r0999_RankLogit_C0.05` | `39/45` | `0.949421` | `0.044624` | `+0.000543` | — |
| `E_Pruned_r0999_RankLogit_C1.0` | `39/45` | `0.949396` | `0.044629` | `+0.000518` | — |
| **`D_Nested_Rank_NM_AUC_ge_0.945`** (**Slot 2**) | `44/45` | **`0.949371`** | `—` | `+0.000493` | `submissions/submission_rank_blend.csv` |
| `G2_Nested_RankLogit_NonNeg_ge_0.945` | `44/45` | `0.949357` | `0.044649` | `+0.000479` | — |
| `I_Nested_Caruana50_RankLogit_NonNeg` | `15/45` | `0.949346` | `0.046370` | `+0.000469` | — |
| `C1_Nested_Logit_SLSQP_LogLoss` | `45` | `0.949264` | `0.044604` | `+0.000387` | — |
| **`H_Nested_CrossFamily_Top1_RankLogit_NonNeg`** (**Safe**) | `6` | **`0.949131`** | `0.044730` | `+0.000253` | `submissions/submission_safe_blend.csv` |
| `A_Equal_Rank_ge_0.945` | `44/45` | `0.948996` | `—` | `+0.000118` | — |

- **Verified Top Weights in Slot 1 (`F1_Pruned_r0999_RankLogit_C0.10`, fold means = `[0.948348, 0.950540, 0.954433, 0.949175, 0.944788]`, `mean=0.949457 ± 0.003501`):**
  - Top positive coefficients: `lgb_L4_b1024 (+0.21232)`, `raw_L3_b1024_cs06 (+0.17903)`, `lgb_ve (+0.15060)`, `spline_gam_vdp (+0.12293)`, `lgb_vd (+0.11832)`, `spline_gam_vd_v2 (+0.10145)`, `lgb_vd_3seed (+0.10104)`, `lgb_vdp (+0.10102)`, `lgb_raw_e2 (+0.08508)`, `xgb_lg6_vc (+0.08475)`, `nn_emb_ve (+0.07758)`, `cat_ve_3seed (+0.05527)`, `xgb_vd_3seed (+0.04812)`.
  - Negative sharpening contrast weights: `lgb_et (-0.16192)`, `cat_view_b (-0.10372)`, `spline_gam_vc (-0.09299)`.
- **Verified Exact Weights in Safe Cross-Family Blend `H` (`submission_safe_blend.csv`, all 6 families):**
  `lgb_vd_3seed (0.36689)` + `xgb_vd_3seed (0.29498)` + `spline_gam_vd (0.18656)` + `nn_emb_ve (0.06543)` + `cat_vd_3seed (0.04994)` + `tabm_ple (0.03621)`.

## 8. Final Selection & Public Leaderboard Alignment Log

| File | Experiment / Candidate | Nested OOF AUC | Public LB Observed | Role |
|---|---|---:|---|---|
| `submissions/baseline_lgb.csv` | `baseline_lgb` (`leaves=31`) | `0.945729` | — | Initial anchor |
| `submissions/submission.csv` | `F1_Pruned_r0999_RankLogit_C0.10` | **`0.949422`** | **`0.94958`** (`Latest`; View D+ peak **`0.94960` / `#1,700`**) | **Recommended Slot 1 (Final A)** |
| `submissions/submission_rank_blend.csv` | `D_Nested_Rank_NM_AUC_ge_0.945` | **`0.949371`** | Spearman `0.999283` vs Slot 1 | **Recommended Slot 2 (Final B)** |
| `submissions/submission_safe_blend.csv` | `H_Nested_CrossFamily_Top1_RankLogit_NonNeg` | `0.949131` | Spearman `0.998305` vs Slot 1 | 6-family convex reserve |

## 9. Reproducibility Checklist — Verified Complete

- [x] Seeds locked (`42` CV, `{42, 2026, 777}` bagged models).
- [x] Raw CSV + external SHA-256 hashes recorded ([data_card.md](data_card.md) §6).
- [x] Zero-leakage permutation checks passed (`max |va1 - va2| = 0.00e+00`, label-shuffle `std < 0.35`).
- [x] Package versions & hardware constraints documented (`architecture.md`, `requirements.txt`).
- [x] Slot 1 deterministic reconstruction verified in `src/evaluate_imbalanced.py` (`0.949422`, `22.68s`).
- [x] End-to-end Kaggle `.ipynb` packaged & validated (`nbformat.validate`, `ast.parse`).

---

## 10. NEXUS v2.1 Research Methodology

### 10a. Experiment Autopsy Methodology

The Experiment Autopsy Lab provides a systematic, normalized record of every training experiment conducted during the NEXUS research cycle.

- **Corpus:** `64` normalized experiment records extracted from `reports/*.json` (`24` `5fold_oof`, `35` `fold0_probe`, `5` `cross_domain_transfer`) paired with `20` high-loss residual audit subgroups (`reports/error_and_exact_te_probe.json`).
- **Decision Taxonomy:**
  - `Adopted` (`10`) — verified positive structural improvement retained downstream.
  - `Rejected` (`31`) — negative or null lift vs baseline reference (e.g., `aug_orig_20k_append` `-0.000220`, `+GroupB_risk_interactions` `-0.000371`, Fold-0 Blocks A–E).
  - `Failed alternative` (`2`) — alternative architecture underperformed threshold (e.g., `sparse_ohe_lr` `0.937965`).
  - `Superseded` (`18`) / `Baseline` (`3`) — earlier progression anchors and baseline checkpoints.
- **Key Statistical Evidence Fields:** `metric_delta` (signed, 6 decimal places), `baseline_auc`, `candidate_auc`, `candidate_logloss`, `linked_test_id` / `linked_discovery_id`, and `decision_cause`.
- **Comparison Separation Rule:** `5fold_oof` evidence (`n = 699,960`) is NEVER compared silently against `fold0_probe` exploratory screens (`n ≈ 139,992`) or `cross_domain_transfer` (`n = 20,000`). `GET /api/experiments/compare` emits an explicit `scope_mismatch_warning` whenever mixed `eval_scope` values are compared side by side.

---

### 10b. Counterfactual Recourse Methodology

The Counterfactual Recourse engine (`backend/recourse_solver.py`) searches minimal, domain-valid, security-monotonic paths that move a synthetic transaction below the target risk threshold.

- **Algorithm:** Vectorized depth-bounded beam search (`max_changes` `1..5`, default `3`) evaluating domain-valid discrete candidate edits via `SurrogateEngine.score_probabilities_batch()`.
- **Hard Immutable Features (`HARD_IMMUTABLE_FEATURES`, never modified in recourse):** `customer_age`, `card_age_months`, `prior_disputes`, `is_ai_generated_scam_attempt` — plus arbitrary user-selected locks via `locked_features` and toggleable `allow_amount_reduction`.
- **Authentication-Strength Safeguard:** Enforced via monotonic `AUTH_SECURITY_RANK` (`No Authentication < PIN < OTP < 3D Secure < Biometric`); recourse only steps authentication UP or preserves it (never downgrades security), and CVV remediation lowers `cvv_retry_count > 0` to `0` (`"Accurate single-attempt CVV entry"`).
- **Scoring Engine:** Every candidate recourse is re-scored through `SurrogateEngine` (`0.80 LightGBM + 0.20 Spline-GAM`, `0.948053` OOF ROC-AUC, Spearman `r = 0.982247` vs Slot 1 across `699,960` OOF rows).
- **Conservative Discordance Bound (`0.1656`):** Empirical local surrogate threshold where `P(Slot1 >= 0.26817) <= 5%` within a local `±0.015` band around the target (`0.1815` for `<= 10%`), protecting against false-clear discordance near F1-optimal `0.26817`. This bound is local to the evaluated score region, not a universal guarantee on unseen inputs.
- **Policy Validation (`src/research/validate_counterfactuals.py`, `n_cohort = 120` high-risk profiles):** `100.0%` feasibility (`CI [96.9%, 100.0%]`) across all 4 benchmark policies with `0` immutable violations and `0` security downgrades; at target `0.1656`, mean edits = `1.058`, mean inter-fold std = `0.00979`, unanimous 5/5-fold agreement = `90.83%`, conservative margin safe (`final_prob + 1.96*fold_std < target` and local Slot-1 discordance `<= 5%`) = `85.0%`.
- **Non-Causal Disclaimer:** Recourse represents a surrogate-simulation sensitivity path through the model's learned manifold, not a proven real-world causal intervention or banking approval guarantee.

---

### 10c. Bivariate ALE Methodology

Bivariate Accumulated Local Effects (ALE) surfaces quantify second-order feature interactions as learned by `SurrogateEngine` (`src/research/compute_robustness_ale.py`).

- **Method:** Centered Apley & Zhu 2nd-order Bivariate ALE computed over `8×8` quantile grids (`qx × qy`, deduplicated unique quantile edges) in log-odds space on `20,000` deterministic Fold-0 held-out validation samples (`df_ale`). Zero-count off-manifold rectangles borrow nearest populated cell differences prior to double accumulation.
- **Pairs Evaluated (`4`):** `mrs_x_vel` (`merchant_risk_score × velocity_score`, `interaction_std_logit = 0.04039`), `amt_x_mrs` (`amount_usd × merchant_risk_score`, `0.02672`), `vel_x_hrs` (`velocity_score × hours_since_last_txn`, `0.02299`), and `dist_x_vel` (`distance_from_home_km × velocity_score`, `0.00784`).
- **Centering:** Row/column weighted marginal drifts and grand mean are subtracted so surfaces isolate pure second-order non-additive log-odds interactions.
- **Sample Support:** Every cell records `cell_count`; grid cells with `cell_count < 10` (`has_support = False`, summarized in `sparse_cells_lt10`) are flagged visually as low-support regions.
- **Causal Disclaimer:** Interaction strength is strictly a property of the surrogate's prediction surface and is NOT interpreted as causal evidence of a real-world mechanism.

---

### 10d. Distribution-Shift Stress Simulator Methodology

The Distribution-Shift Stress Simulator (`src/research/compute_robustness_ale.py`) evaluates surrogate calibration and discrimination under 5 synthetic covariate, adversarial-evasion, and regime-mix perturbations across `50,000` Fold-0 held-out samples (`seed = 42`) for `Surrogate_Blend`, `LightGBM_Surrogate`, and `Spline_GAM_LR`.

- **Scenarios Simulated (`5` scenarios × `5` severity steps × `3` families = `75` points):**
  1. `mrs_inflation`: Covariate Shift — Merchant Risk Score Inflation (`+0..+20 MRS pts`; `Surrogate_Blend` ROC-AUC `0.951196 -> 0.940933`, PR-AUC `0.525542 -> 0.478114`, ECE-15 `0.000931 -> 0.025459`).
  2. `velocity_burst`: Behavioral Stress — Velocity & 24h Burst Amplification (`1.00x..2.50x`; ROC-AUC `0.951196 -> 0.944332`, PR-AUC `0.525542 -> 0.481618`, ECE-15 `0.000931 -> 0.025381`).
  3. `ticket_inflation`: Monetary Stress — Transaction Ticket Heavy-Tail Inflation (`1.0x..4.0x`; ROC-AUC `0.951196 -> 0.948455`, PR-AUC `0.525542 -> 0.507038`, ECE-15 `0.000931 -> 0.002332`).
  4. `flag_evasion`: Adversarial Evasion — Fraudsters Bypassing VPN / IP-Mismatch Triggers (`0%..100%` random masking of `used_vpn` and `ip_country_mismatch` flags on true fraud cases; ROC-AUC `0.951196 -> 0.940881`, `Δ = -0.010315`; PR-AUC `0.525542 -> 0.439337`, `Δ = -0.086205`; ECE-15 `0.000931 -> 0.001478`, `Δ = +0.000547`).
  5. `regime_mix_shift`: Prior Mix Shift — Surge in `velocity_score == 0` Traffic (`~7.0% -> 65.0% Vel=0`; ROC-AUC `0.951196 -> 0.981742`, PR-AUC `0.525542 -> 0.544965`, ECE-15 `0.000931 -> 0.000571`).
- **Metrics Tracked:** PSI shift, base rate, ROC-AUC, PR-AUC, LogLoss, Brier Score, ECE-15 (15 quantile bins), mean prediction, and deltas vs severity 0 baseline.
- **Explicit Epistemic Notice:** Stress curves measure synthetic sensitivity under artificial Fold-0 perturbations—never observed production distribution drift.

---

### 10e. Codebook Point-Mass Methodology

Codebook Point-Mass analysis (`src/research/compute_family_and_codebook.py`) audits finite canonical value pools across 9 numeric/integer features (`amount_usd`, `account_balance_usd`, `merchant_risk_score`, `velocity_score`, `distance_from_home_km`, `hours_since_last_txn`, `txn_count_last_24h`, `cvv_retry_count`, `prior_disputes`) over `699,960` train rows and `20,000` original rows.

- **Candidate Pool & Privacy Gate:** Top-20 most frequent exact values per feature, filtered strictly by `MIN_PRIVACY_SUPPORT = 50` (yielding `138` published aggregate point-mass records; no cell with `n < 50` is ever exposed).
- **Multiple Testing Correction & Intervals:** Uncorrected 2×2 χ² test vs pool complement per point mass adjusted globally across all `138` tests via Benjamini-Hochberg FDR (`40/138` retain `q < 0.05`); Wilson 95% confidence intervals computed on every fraud rate alongside `synth_to_orig_share_ratio`.
- **Point-Mass Tag Taxonomy (`_classify_point_mass_tag`):**
  - `Exact Zero Safe-Harbor` (observed `2`): e.g. `velocity_score = 0.0` (`48,499` rows, `6.9288%` share, `0.0392%` fraud rate, CI `[0.0251%, 0.0612%]`, `q = 5.19e-184`, `5.02%` in orig).
  - `Canonical Integer Anchor` (observed `13`): e.g. `cvv_retry_count = 2` (`1,905` rows, `0.2722%` share, `41.7323%` fraud rate, `q = 0.0`, vs `16.14%` in orig).
  - `Synth Pool Amplified Spike` (observed `7`): synthetic share `>= 1.5×` orig share with `q < 0.01`.
  - `Low-Risk Harbor Spike` (observed `7`): fraud rate `<= 0.5×` baseline (`1.67%`) with `q < 0.01`.
  - `High-Risk Spike` / `.99 Retail Pricing Anchor`: rule-defined tags (`fraud >= 2× base` at `q < 0.01`; `.99` decimal at `q < 0.05`).
  - `Neutral Codebook Point-Mass` (observed `109`): e.g. `cvv_retry_count = 0` (`642,088` rows, `91.7321%` share, `0.93%` fraud rate).

---

### 10f. Six-Family Rescue Matrix Methodology

The Six-Family Rescue Matrix (`src/research/compute_family_and_codebook.py`) quantifies full `699,960`-row directional complementarity across `7` competitors (`Slot1_Ensemble` + `6` base families: `LightGBM`, `XGBoost`, `CatBoost`, `Spline-GAM`, `TabM-PLE`, `Neural-Emb`).

- **Queue Regimes Evaluated:** `top_1_44_pct` (F1-Optimal Queue: `10,091` alerts at `0.014417` rate) and `top_1_00_pct` (High-Precision Queue: `7,000` alerts at `0.010000` rate).
- **Per-Cell & Family Metrics (`98` cells + `12` coverage rows):** `unique_solo_rescues` (TPs caught ONLY by that single base family out of 6), `rescued_vs_lgb`, `cleared_fp_vs_lgb`, `both_tp`, `anchor_fn_rescued`, `challenger_fn_rescued`, `anchor_fp_cleared`, `jaccard_alert_overlap_pct`, `spearman_r`, `residual_error_corr`, and `rank_blend_50_50_auc_delta_bps`.
- **Key Empirical Findings (`top_1_44_pct`):** `Neural-Emb` (`nn_emb_ve`) captures **`113` unique solo TPs**, rescues `287` TPs missed by `LightGBM`, and clears `921` LightGBM FPs (`TabM-PLE` rescues `293` / clears `957`, `Spline-GAM` rescues `222` / clears `699`). Consensus (`caught_by_all_six`) captures `4,818` TPs, while the 6-family union (`caught_by_any_six`) covers **`6,181` TPs (`52.88%` of `11,689` frauds)** vs single-family recall (`46.46%–47.79%`).
