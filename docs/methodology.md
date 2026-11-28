# Methodology — Research, Experimentation and Model Development

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v2 · 2026-11-28 · updated with verified noise floor, full multi-view progression, exact ensemble weights, and imbalanced diagnostics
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
