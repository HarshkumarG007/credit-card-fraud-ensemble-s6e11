# Project Context & Persistent Memory Log (`playground-series-s6e11`)

## 1. Project Overview
Competitive tabular ML pipeline for **Kaggle Playground Series — Season 6, Episode 11: Predicting Credit Card Fraud** (`699,960` train rows, `299,984` test rows, `24` features, `1.6700%` fraud rate, evaluated on `ROC-AUC`).

## 2. Current Development Phase & Status
- **Active Phase:** Phases 1–9 + GitHub Portfolio Package Complete — Locked 45-model View E + `nn_emb_ve` stack (`0.949422` Slot 1 / `0.949371` Slot 2 / `0.949131` Safe Blend), full imbalanced risk diagnostics (`PR-AUC=0.526712`), root cleanup, refactored `baseline.py`, `tests/test_pipeline.py` (`9/9` passing locally; `5/5` CI-safe), Kaggle-ready [notebooks/s6e11_final_pipeline.ipynb](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/notebooks/s6e11_final_pipeline.ipynb), [README.md](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/README.md), [.gitignore](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/.gitignore), [ci.yml](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/.github/workflows/ci.yml), and `assets/*.png`.
- **Best Individual 5-Fold Model:** **`lgb_vd_3seed`** (`lgb_L3_vd`, seeds `42,2026,777`, `OOF ROC-AUC = 0.948878`, `LogLoss = 0.044712`), followed by `lgb_L3_vd` (`0.948823`), `lgb_vdp` (`0.948822`), `lgb_vd` (`0.948790`), `lgb_ve` (`0.948763`, tied best single-seed LightGBM `LogLoss=0.044719`), and `xgb_vd_3seed` (`0.948753`).
- **Best Strict Nested-CV Ensemble (Slot 1):** **`F1_Pruned_r0999_RankLogit_C0.10`** (`39/45` dedup models at `r <= 0.999`, **`0.949422`**, `LogLoss = 0.044623`, `+0.000544` over `lgb_vd_3seed`, `+0.000043` over unpruned `F1=0.949379`, **`+0.000028`** over Item 8 `0.949394` [Public LB `0.94941`, `#1,713`]), exported to [submissions/submission.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission.csv).
- **Best Strictly Non-Negative Nested-CV Blend (Slot 2, `>= 0.9450` filter, `nn` excluded):** **`D_Nested_Rank_NM_AUC_ge_0.945`** (`0.949371`, `+0.000493` over `lgb_vd_3seed`, Slot 1 vs Slot 2 Spearman `r = 0.999283`), exported to [submissions/submission_rank_blend.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission_rank_blend.csv); top calibrated probability non-negative blend is `G2` (`0.949357`, `LogLoss=0.044649`) and Nested Caruana-50 is `0.949346` (`15/45` active models including `nn_emb_ve=+0.06800`).
- **Cross-Family Top-1 Non-Negative Blend (Strategy H):** **`H_Nested_CrossFamily_Top1_RankLogit_NonNeg`** (`0.949131`, `LogLoss = 0.044730`, all 6 families active: `lgb_vd_3seed=+0.36689`, `xgb_vd_3seed=+0.29498`, `spline_gam_vd=+0.18656`, `nn_emb_ve=+0.06543`, `cat_vd_3seed=+0.04994`, `tabm_ple=+0.03621`), exported to [submissions/submission_safe_blend.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission_safe_blend.csv).
- **View E & Neural Embedding Entity-Gated MLP (`src/train_orig_oracle_v2.py`, `src/build_view_e.py`, `src/train_nn_emb_ve.py`):** Shallow `orig_lgb_stump` (`num_leaves=2`) reached `0.942901` orig 5-fold AUC and **`0.933789` transfer AUC** (`+0.000347` vs `0.933442` v1 blend), while adding View E's 6 exact 2-way codebook TEs (`m=15`) lifted `cat_ve` (`0.947423` -> `cat_ve_3seed=0.947545`). Local `nn_emb_ve` (CPU `torch 2.8.0`, 10 threads, SwiGLU gated residual MLP + linear skip + rare-tail `min_freq=5` codebook embeddings, early stopped at epoch 2 on all 5 folds) jumped from `0.940602` (`nn`) to **`0.946834`** (`rank-logit + brentq` calibrated, `mean=0.01670`) and earned `+0.07758` meta-weight in `F1_Pruned_r0999`. Audited [oof/oof_spline_gam_vd.npy](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/oof/oof_spline_gam_vd.npy) as completely intact at `0.948204` (`0.045052` LogLoss).
- **Residual Audit & Exact Codebook Discovery (`src/probe_error_and_exact_te.py`, `src/build_view_d.py`):** Positives account for `72.58%` of OOF log-loss with errors spiking (`5–8.6x` global avg) on specific discrete lookup values; View D (`134` cols, `m=10`, zero `_r2`/sparse orig_ex bloat) passed `0.00e+00` val-permutation invariance and lifted all 4 model families (`lgb_vd=0.948790`, `xgb_lg4_vd=0.948701`, `spline_gam_vd=0.948204` [`+0.001349` vs View C], `cat_vd=0.947354`).
- **Original Dataset Integration (`playground-series-s6e11/External/credit_card_fraud_2026.csv`):** 5-fold LGBM+CatBoost oracle achieved `0.933442` zero-shot transfer AUC (`orig_pred_logit` + 7 priors added to View B). Outer-train-fold raw row appending scored `0.947842` vs. `0.948062` (`-0.000220`, `keep_aug=False`), so raw row-appending was cleanly rejected.

## 3. Completed Milestones
- **EDA & Shift Verification (`src/eda.py`, `eda_deep.py`, `eda_micro.py`, `eda_signal_hunt.py`):** Verified zero missing values, zero duplicates, identical train/test distributions (`Adv AUC=0.500631`, all `PSI < 0.0001`), flat `id` decile target rate, zero/near-zero fraud zones (`merchant_risk_score < 13.1` -> 0/12,736; `velocity_score == 0` -> 19/48,499), discrete `customer_age` spikes, and `LR` (`0.941299`) + `LGBM` (`0.943451`) logit-blend synergy (`0.944693`).
- **Baseline (`src/baseline.py`):** 5-fold Stratified LightGBM (`num_leaves=31`) -> OOF `ROC-AUC = 0.945729`, `LogLoss = 0.046159`, validated `submissions/baseline_lgb.csv`.
- **Feature Engineering & Ablation (`src/features.py`, `src/fe_ablation.py`):** Confirmed `num_leaves=5` beats `7`, `11`, and `31`; confirmed collinear ratios (`Group A+B`) dilute shallow trees while vectorized inner-OOF WOE target encodings (`Group E2`) improve 5-fold CV to `0.947458`.
- **Governance Documentation (`docs/`):** Audited workspace and authored complete 12-file documentation suite.

## 4. Pending Tasks
- Refactor `validate_submission()` and imbalanced evaluation metrics (`PR-AUC`, Precision, Recall, F1, Confusion Matrix) into shared `src/utils.py` / `src/evaluate.py`.
- Train full 5-fold diverse model suite (`LightGBM` shallow, `XGBoost CUDA`, `CatBoost GPU`, `Spline-GAM LR`, `PyTorch Tabular NN`).
- Perform nested-CV ensembling -> `submissions/submission.csv`, run automated tests, and package Kaggle-ready `.ipynb`.

## 5. Key Technical Decisions & Benchmarks
| Run / Experiment | Cols | Full 5-Fold OOF ROC-AUC | Key Insight |
| :--- | :---: | :---: | :--- |
| `baseline_lgb` (`leaves=31, lr=0.05`) | 24 | `0.945729` | Official baseline; `LogLoss=0.046159`, `25.7s` |
| `raw_leaves11` (`lr=0.04, reg`) | 24 | `0.946906` | Regularized shallower leaves help immediately |
| `raw_leaves7` (`lr=0.04, reg`) | 24 | `0.947181` | Monotonic gain from lower depth |
| `raw_leaves5` (`lr=0.04, reg`) | 24 | `0.947318` | `+0.001589` over baseline with zero new cols |
| `+GroupA_ratios_cutoffs` | 48 | `0.947161` | Collinear ratios diluted tree splits (`-0.00016`) |
| `+GroupB_risk_interactions` | 67 | `0.946947` | Further tree dilution (`-0.00037`) |
| `+GroupC..E2` (all combined) | 105 | `0.947445` | Inner-OOF TE offset ratio bloat |
| `raw+E2_only` (inner-OOF WOE TE) | 38 | `0.947458` | Best early ablation (`mean=0.947598`) |
| `anchor_lgb_raw_e2` (`leaves=5, lr=0.04`) | 38 | `0.947509` | Official LB anchor (`LogLoss=0.045448`, `88.4s`) |
| `raw_e2_tight_prior_L5_b255` | 38 | `0.947431` | Tightened inner-fold prior check (`92.9s`) |
| `raw_L4_b512_cs05` (`lr=0.03`) | 24 | `0.947893` | Step 4A winner: raw + `b512` beat all TE sets (`191.0s`) |
| `raw_e2_L4_b512_cs05` | 38 | `0.947808` | TE slightly hurt long-horizon boosting (`180.7s`) |
| `sel_rich_te_L4_b512_cs05` | 57 | `0.947745` | Rich TE premature split saturation (`137.1s`) |
| `targeted_2way_L4_b512_cs05` | 56 | `0.947486` | Pairwise TEs added variance (`198.6s`) |
| `raw_L2_b1024_cs05` (`stumps`) | 24 | `0.947163` | Proves 2-way+ interactions add `+0.00090` (`423.6s`) |
| `raw_L3_b512_cs05` | 24 | `0.947864` | `LogLoss=0.045186` (`255.4s`) |
| `raw_L3_b1024_cs06` | 24 | `0.947981` | Cached `oof_raw_L3_b1024_cs06.npy` (`263.8s`) |
| `raw_L3_b1024_cs045` | 24 | `0.948018` | Lower colsample helps (`LogLoss=0.045136`, `266.3s`) |
| `raw_L4_b1024_cs045` | 24 | `0.948062` | **Item 4 Winner** (`LogLoss=0.045125`, `225.1s`) |
| `raw_L5_b1024_cs045` | 24 | `0.947894` | Peaks at `leaves=4`, degrades by `leaves=5` (`191.8s`) |
| `lgb_L4_b1024` (Item 5 cached) | 24 | `0.948062` | `LogLoss=0.045125`, `336.5s`, `submissions/lgb_item4.csv` |
| `cat_d3` (CatBoost GPU) | 24 | `0.946426` | `border_count=254`, `LogLoss=0.045623`, `708.4s` |
| `cat_d4` (CatBoost GPU) | 24 | `0.946404` | `border_count=254`, `LogLoss=0.045673`, `527.4s` |
| `xgb_d2` (XGBoost CUDA) | 24 | `0.945933` | `max_depth=2, max_bin=1024`, `LogLoss=0.045746`, `104.8s` |
| `lgb_et` (LGBM ExtraTrees) | 24 | `0.945842` | Randomized splits, `LogLoss=0.045889`, `496.4s` |
| `xgb_d3` (XGBoost CUDA) | 24 | `0.945667` | `max_depth=3, max_bin=1024`, `LogLoss=0.045844`, `73.4s` |
| `spline_gam` (Spline-GAM LR) | 316 | `0.945336` | `SplineTransformer(16)+OHE`, `LogLoss=0.046030`, `22.7s` |
| `nn` (PyTorch Tabular ResNet) | 24->emb | `0.940602` | `QuantileTransformer+Embeddings`, `LogLoss=0.048052`, `548.4s` |
| `A_Equal_Rank_ge_0.945` | 9 models | `0.947611` | Excluded `nn` (`<0.9450`) -> `+0.000045` vs unweighted 10 |
| `C1_Nested_Logit_SLSQP_LogLoss` | 10 models | `0.948198` | Convex logit weights (`LogLoss=0.045077`) |
| `C2_Nested_Logit_NM_AUC` | 10 models | `0.948246` | Non-negative logit AUC optimization |
| `D_Nested_Rank_NM_AUC_ge_0.945` | 9 models | `0.948298` | Strictly `>=0.9450` rank blend -> `submission_rank_blend.csv` |
| `B_Nested_Logit_LogisticReg` (10 models) | 10 models | `0.948325` | `LogLoss=0.045023` |
| `E_Nested_RankLogit_LogisticReg` (10 models) | 10 models | `0.948397` | Item 5 Winner (`LogLoss=0.045062`) |
| `orig_aug_L4_b1024` (20k orig in `X_tr`) | 25 | `0.947842` | Rejected (`-0.000220` vs `0.948062`) |
| `lgb_view_b` (View B + `orig_pred_logit`) | 96 | **`0.948115`** | **New #1 Single Model** (`LogLoss=0.045022`, `362.6s`) |
| `xgb_view_b` (View B CUDA, `depth=3`) | 96 | `0.948004` | `+0.002337` over View A `xgb_d3` (`LogLoss=0.045057`, `170.7s`) |
| `spline_gam_view_b` (View B Spline+OHE+TE) | 391 | `0.947032` | `+0.001696` over View A `spline_gam` (`480.6s`) |
| `cat_view_b` (View B CatBoost GPU, `d=4`) | 96 | `0.946479` | `+0.000053` over `cat_d3` (`662.7s`) |
| `A_Equal_Rank_ge_0.945` (13 models) | 13 models | `0.948118` | Even unweighted rank average beats best single |
| `D_Nested_Rank_NM_AUC_ge_0.945` (13 models) | 13 models | `0.948685` | Non-negative rank optimization |
| `G2_Nested_RankLogit_NonNeg_ge_0.945` | 13 models | `0.948710` | **Best Non-Neg Blend** (`LogLoss=0.044925`) -> `submission_rank_blend.csv` |
| `B_Nested_Logit_LogisticReg_C1.0` (14 models) | 14 models | `0.948784` | Raw logit LR (`LogLoss=0.044825`) |
| `E_Nested_RankLogit_LR_C1.0` (14 models) | 14 models | `0.948849` | `LogLoss=0.044877` |
| `F1_Nested_RankLogit_LR_C0.10` (14 models) | 14 models | `0.948868` | Item 6 Winner (`LogLoss=0.044875`; Public LB `0.94865`) |
| `lgb_vc` (View C LGBM CPU, `leaves=4`) | 125 | `0.948227` | `+0.000112` over `lgb_view_b` (`LogLoss=0.044979`, `390.4s`) |
| `xgb_lg4_vc` (View C CUDA Lossguide, `leaves=4`) | 125 | `0.948204` | `+0.000200` over `xgb_view_b` (`LogLoss=0.045012`, `500.7s`) |
| `xgb_lg6_vc` (View C CUDA Lossguide, `leaves=6`) | 125 | `0.948132` | `LogLoss=0.045024`, `500.9s` |
| `spline_gam_vc` (View C Spline+OHE+Z+TE) | 431 | `0.946855` | `LogLoss=0.045552`, `267.2s` (`view_b` `0.947032` stayed higher) |
| `cat_vc` (View C CatBoost GPU, `d=4`) | 125 | `0.946766` | `+0.000287` over `cat_view_b` (`LogLoss=0.045598`, `715.4s`) |
| **`lgb_3seed`** (`lgb_vc`, seeds `42,2026,777`) | 125 | **`0.948310`** | **New #1 Single Model** (`+0.000083` vs `s42`, `LogLoss=0.044944`) |
| `xgb_3seed` (`xgb_lg4_vc`, seeds `42,2026,777`) | 125 | `0.948215` | `+0.000011` vs `s42` (`LogLoss=0.044987`) |
| `cat_3seed` (`cat_vc`, seeds `42,2026,777`) | 125 | `0.946852` | `+0.000087` vs `s42` (`LogLoss=0.045543`) |
| `tabm_ple` (`calibrate_tabm.py`, rank+`brentq`) | Kaggle T4 | `0.946589` | `mean=0.01670`, `LogLoss=0.047163`; strong `F1` weight (`+0.05469`) |
| `tabm_plr` (`calibrate_tabm.py`, rank+`brentq`) | Kaggle T4 | `0.945051` | `mean=0.01670`, `LogLoss=0.047543`; clears `>=0.9450` filter |
| `H_Nested_CrossFamily_Top1_RankLogit_NonNeg` | 5 families | `0.948457` | Cross-family non-neg (`submission_safe_blend.csv`) |
| `G2_Nested_RankLogit_NonNeg_ge_0.945` (23 models) | 23 models | `0.948762` | **Slot 2 Best Non-Neg** (`LogLoss=0.044897`, `nn` excluded) |
| **`F1_Nested_RankLogit_LR_C0.10` (24 models)** | 24 models | **`0.948917`** | **Slot 1 Winner** (`+0.000607` vs `lgb_3seed`, `LogLoss=0.044849`) |
| Fold-0 `Base_ViewC_lgb_vc` (`probe`) | 125 | `0.946768` | Fold-0 anchor (`LogLoss=0.045804`, `4561` iters) |
| Fold-0 `+Block_A_ID_RowOrder` | +21 | `0.946658` | `-0.000110` vs Base (`id` / neighbor diffs are noise) |
| Fold-0 `+Block_B_Orig_kNN_Exact` | +14 | `0.946428` | `-0.000340` (`orig_knn_log_ratio_25` 9.0% gain diluted splits) |
| Fold-0 `+Block_C_PseudoFingerprints` | +36 | `0.946616` | `-0.000152` vs Base (synthetic rows lack cardholder sequence) |
| Fold-0 `+Block_D_3Way_4Way_TE` | +15 | `0.946405` | `-0.000363` vs Base (high-order TE overfitting on shallow trees) |
| Fold-0 `+Block_E_Kinematic_Ratios` | +7 | `0.946560` | `-0.000208` vs Base (ratio dilution) |
| Fold-0 `Exact_Num_As_Cat_TE_Freq` (`m=20`) | +30 | `0.947543` | **`+0.000775`** vs `lgb_vc` (`98.3%–100%` discrete codebook hits) |
| Fold-0 `VD_m10_only` (9 exact raw TEs) | +9 | `0.947597` | **`+0.000829`** vs `lgb_vc` (beats `m=5,20,50,m5+50,orig_ex`) |
| Fold-0 `Cat_VD_TE_d4` (vs FloatStr `-0.00114`) | 134 | `0.946026` | **`+0.001076`** vs `cat_vc` (float-string `cat_features` overfit) |
| **`lgb_vd`** (View D LGBM CPU, `leaves=4`) | 134 | **`0.948790`** | **New #1 Single Model** (`+0.000563` vs `lgb_vc`, `LL=0.044719`, `392.7s`) |
| `xgb_lg4_vd` (View D CUDA Lossguide, `leaves=4`) | 134 | `0.948701` | `+0.000497` vs `xgb_lg4_vc` (`LogLoss=0.044794`, `340.1s`) |
| `spline_gam_vd` (View D Spline+OHE+ExactTE) | 440 | `0.948204` | **`+0.001349`** vs `spline_gam_vc` (`LogLoss=0.045052`, `318.3s`) |
| `cat_vd` (View D CatBoost GPU, `d=4`) | 134 | `0.947354` | `+0.000588` vs `cat_vc` (`LogLoss=0.045274`, `735.0s`) |
| `H_Nested_CrossFamily_Top1_RankLogit_NonNeg` (28) | 5 families | `0.949124` | All 5 families active (`submission_safe_blend.csv`, `LL=0.044724`) |
| `G2_Nested_RankLogit_NonNeg_ge_0.945` (27) | 27 models | `0.949295` | Top probability non-neg (`LogLoss=0.044677`) |
| `D_Nested_Rank_NM_AUC_ge_0.945` (27) | 27 models | `0.949325` | **Slot 2 Best Non-Neg** (`submission_rank_blend.csv`) |
| **`E_Nested_RankLogit_LR_C1.0` / `F1` (28 models)** | 28 models | `0.949394` | Item 8 Winner (`LogLoss=0.044646`; Public LB `0.94941`, `#1,713`) |
| `sparse_ohe_lr` (`Exact24` 62k sparse OHE, `C=0.3`) | 62k sparse | `0.937965` | `< 0.9450` (`LogLoss=0.048070`); `logit` in `lgb_vd` hurt (`-0.000327`) |
| Fold-0 `lgb_vd+density_ratio_9` (`comp/orig`) | 143 | `0.947539` | `-0.000058` vs `lgb_vd` (rejected) |
| Fold-0 `Block1_Freq_DiscTE` (`View D+` candidate) | 151 | `0.947622` | `+0.000025` vs `lgb_vd` (promoted to View D+; `Block2` `-0.000276` rejected) |
| `xgb_lg4_vdp` (View D+ CUDA Lossguide, `L=4`) | 151 | `0.948615` | `LogLoss=0.044823` (`370.5s`) |
| `lgb_vdp` (View D+ LGBM CPU, `leaves=4`) | 151 | `0.948822` | `+0.000032` over `lgb_vd` (`LogLoss=0.044736`, `477.5s`) |
| `lgb_L3_vd` (View D LGBM CPU, `leaves=3`) | 134 | `0.948823` | `+0.000033` over `lgb_vd` (`LogLoss=0.044731`, `478.7s`) |
| `cat_vdp` (View D+ CatBoost GPU, `depth=4`) | 151 | `0.947438` | `+0.000084` over `cat_vd` (`LogLoss=0.045244`, `774.8s`) |
| `cat_d3_vd` (View D CatBoost GPU, `depth=3`) | 134 | `0.947385` | `+0.000031` over `cat_vd` (`LogLoss=0.045223`, `651.6s`) |
| `spline_gam_vd_v2` (`knots=24, C=0.5, prod=True`) | 514 | `0.948122` | `LogLoss=0.045031` (`333.4s`) |
| `spline_gam_vdp` (View D+ `knots=24, C=0.5, prod`) | 531 | `0.948118` | `LogLoss=0.045025` (`412.2s`) |
| **`lgb_vd_3seed`** (`lgb_L3_vd`, `42,2026,777`) | 134 | **`0.948878`** | **New #1 Single Model** (`+0.000055` vs `s42`, `LogLoss=0.044712`) |
| `xgb_vd_3seed` (`xgb_lg4_vd`, `42,2026,777`) | 134 | `0.948753` | `+0.000052` vs `s42` (`LogLoss=0.044770`) |
| `cat_vd_3seed` (`cat_vdp`, `42,2026,777`) | 151 | `0.947628` | `+0.000190` vs `s42` (`LogLoss=0.045191`) |
| `G2_Nested_RankLogit_NonNeg_ge_0.945` (37) | 37 models | `0.949328` | Top probability non-neg (`LogLoss=0.044664`) |
| `D_Nested_Rank_NM_AUC_ge_0.945` (37) | 37 models | `0.949356` | **Slot 2 Best Non-Neg** (`submission_rank_blend.csv`) |
| **`E_Pruned_r0999_RankLogit_C1.0` (32/38)** | 32 models | **`0.949416`** | **Item 9 Slot 1 Winner** (`+0.000538` vs `lgb_vd_3seed`, `LL=0.044625`) |
| `orig_lgb_stump` (20k orig `leaves=2`) | 24 | `0.942901` (orig) | **`0.933789` transfer AUC** (`+0.000347` vs v1 blend; `38.7s`) |
| `orig_cat_d2` (20k orig `depth=2` GPU) | 24 | `0.941181` (orig) | `0.932100` transfer AUC (`LogLoss=0.050484`, `196.2s`) |
| `orig_spline_gam` (`Spline12+OHE+LR`) | 295 | `0.935130` (orig) | `0.923348` transfer AUC (`19.6s`); v2 equal blend `0.943281` / `0.932912` |
| `lgb_ve` (View E LGBM CPU, `leaves=4`) | 143 | `0.948763` | Tied best single-seed LGBM `LogLoss=0.044719` (`449.7s`); #1 `G2` weight |
| `lgb_stump_ve` (View E LGBM stumps `L=2`) | 143 | `0.948496` | Pure depth-1 additive stumps (`LogLoss=0.044921`, `531.8s`) |
| `xgb_lg4_ve` (View E CUDA Lossguide, `L=4`) | 143 | `0.948539` | `LogLoss=0.044802` (`349.1s`) |
| `spline_gam_ve` (View E Spline+OHE+TE2) | 466 | `0.948118` | `LogLoss=0.045059` (`403.5s`) |
| `cat_ve` (View E CatBoost GPU, `d=4`) | 143 | `0.947423` | Beat `cat_vd` (`0.947354`) & `cat_d3_vd` (`0.947385`, `839.6s`) |
| `cat_ve_3seed` (`cat_ve`, `42,2026,777`) | 143 | `0.947545` | `+0.000122` vs `s42`, `LogLoss=0.045200` (`lgb`/`xgb` kept View D bags) |
| **`nn_emb_ve`** (`EntityGatedResMLP`, CPU) | 143+emb | **`0.946834`** | `+0.006232` vs `nn` (`raw=0.946582 -> cal=0.946834`, `LL=0.047069`, `645.9s`) |
| `I_Nested_Caruana50_RankLogit_NonNeg` | 15/45 active | `0.949346` | Greedy Caruana-50 (`ge945=True`; `nn_emb_ve=+0.06800`, `lgb_ve=+0.17600`) |
| `H_Nested_CrossFamily_Top1_RankLogit_NonNeg` (45) | 6 families | `0.949131` | `+0.000045` lift from `nn_emb_ve=+0.06543` (`submission_safe_blend.csv`) |
| `D_Nested_Rank_NM_AUC_ge_0.945` (44/45) | 44 models | `0.949371` | **Slot 2 Best Non-Neg** (`submission_rank_blend.csv`) |
| **`F1_Pruned_r0999_RankLogit_C0.10` (39/45)** | 39 models | **`0.949422`** | **View E Slot 1 Winner** (`r<=0.999 > 0.997=0.949360 > 0.995=0.949365`, `LL=0.044623`) |

## 6. Known Issues, Technical Debt & Bugs Resolved
- **Resolved — Stale Baseline Metrics & Root Cleanup:** Removed stray root `catboost_info/` and stale `oof/baseline_lgb_metrics.json` (`0.945720`), confirming `oof/baseline_lgb_oof.npy` matches `reports/baseline_metrics.json` (`0.945729`).
- **Resolved — Duplicated Submission Validator:** Refactored `src/baseline.py` to import `validate_submission()`, `DATA_DIR`, `OOF_DIR`, `REP_DIR`, `SUB_DIR`, `SEED`, and `N_SPLITS` from shared `src/utils.py`.
- **Resolved — Imbalanced Risk Diagnostics (`src/evaluate_imbalanced.py`):** Evaluated `F1_Pruned_r0999_RankLogit_C0.10` (`ROC-AUC=0.949422`, `PR-AUC=0.526712` [`31.54x` prior], `Brier=0.010799`, `LogLoss=0.044623`, `F1-opt=0.5152` at `thr=0.26817`, Top-1% `P=0.6624 / R=0.3967`, Top-5% `R=0.7259`) vs `lgb_vd_3seed` (`ROC-AUC=0.948878`, `PR-AUC=0.524819`, `Brier=0.010810`, `LogLoss=0.044712`) -> [reports/final_imbalanced_diagnostics.json](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/final_imbalanced_diagnostics.json).
- **Resolved Bug — `bool` Percentile TypeError:** Fixed `np.percentile` / `np.round` failing on boolean columns in `src/eda.py` by casting to `np.float64`.
- **Resolved Bottleneck — Inner-CV TE Speed:** Vectorized `_smoothed_woe_te` with `pd.factorize` + `np.bincount` in `src/features.py`.

## 7. Important Lessons Learned
1. **Shallow Trees Match the Generative Structure:** Lowering `num_leaves` from `31 -> 11 -> 7 -> 5 -> 3` dramatically reduced variance across 688k negatives because the underlying fraud signal is predominantly low-order additive log-odds + targeted 2–3 way interactions.
2. **Brute-Force Feature Engineering Can Hurt Shallow GBDTs:** Adding 40+ correlated ratios weakened `colsample_bytree` efficiency; compact inner-OOF WOE target encodings (`E2`) delivered cleaner lift.
3. **High Value of Non-Tree Orthogonal Diversity:** Raw `LogisticRegression` (`0.941299`) logit-blended with raw `LightGBM` (`0.943451`) immediately jumped to `0.944693` on Fold 0, validating `Spline-GAM` + `PyTorch Tabular NN` as high-priority ensemble members.

## 8. Next Recommended Task
- **Final 2 Kaggle Private LB Submission Slots (All Phases 1–9 Complete, `pytest 9/9` Passed):**
  1. **Primary Slot 1:** [submissions/submission.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission.csv) (`F1_Pruned_r0999_RankLogit_C0.10`, `0.949422` nested OOF ROC-AUC, `0.044623` LogLoss, `PR-AUC=0.526712`).
  2. **Secondary Safe Slot 2:** [submissions/submission_rank_blend.csv](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/submissions/submission_rank_blend.csv) (`D_Nested_Rank_NM_AUC_ge_0.945`, `0.949371` strictly non-negative rank blend, Spearman `r=0.999283` vs Slot 1).
