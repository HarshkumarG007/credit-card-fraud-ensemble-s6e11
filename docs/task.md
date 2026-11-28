# Task Breakdown & Development Roadmap — Credit Card Fraud Detection (`playground-series-s6e11`)

> **Governance Rule:** Tasks are executed sequentially by approved phase. Completed items reflect verified files and observed command outputs; upcoming items require explicit user authorization before execution.

---

## Phase 1: Project Understanding & Documentation Audit (Current Stage)
- [x] Inspect workspace directory, hardware (`24 CPUs`, `RTX 4060 CUDA`), and installed Python packages
- [x] Inspect Kaggle S6E11 competition rules, metric (`ROC-AUC`), and original dataset (`uditjain13/credit-card-fraud-detection-2026`)
- [x] Audit existing source files (`src/*.py`), artifacts (`oof/`, `reports/`, `submissions/`), and documentation gaps
- [x] Create/complete all 12 governance and engineering docs inside `docs/` (`PRD.md`, `architecture.md`, `rules.md`, `design.md`, `task.md`, `memory.md`, `data_card.md`, `decisions.md`, `deployment.md`, `methodology.md`, `security.md`, `testing.md`)
- [ ] **GATE:** User review and approval of project audit, assumptions, and roadmap before resuming implementation

## Phase 2: Data Understanding & Exploratory Data Analysis
- [x] Run schema, missingness, duplicate, ID alignment, PSI/KS, and Adversarial Validation (`src/eda.py`: `Adv AUC=0.500631`)
- [x] Analyze non-linear quantile fraud curves, category distributions, and linear R² dependencies (`src/eda_deep.py`)
- [x] Diagnose `customer_age` discrete spikes, zero-fraud cutoffs (`velocity==0`, `merchant_risk<13.1`), and LGBM vs. LR discrepancies (`src/eda_micro.py`)
- [x] Benchmark shallow tree depths and multi-model signal on Fold 0 (`src/eda_signal_hunt.py`)
- [x] Summarize EDA and modeling plan (`reports/eda_and_modeling_plan.md`)

## Phase 3: Baseline Model & Submission Pipeline
- [x] Implement 5-fold Stratified LightGBM baseline (`src/baseline.py`)
- [x] Verify baseline OOF `ROC-AUC = 0.945729` and `LogLoss = 0.046159`
- [x] Generate and validate `submissions/baseline_lgb.csv` (`299,984` rows)
- [ ] Clean up stale `oof/baseline_lgb_metrics.json` mismatch and move `validate_submission()` + full imbalanced metrics into shared `src/utils.py`

## Phase 4: Data Preprocessing & Feature Engineering
- [x] Implement leak-free `add_row_features()` and vectorized `bincount` inner-OOF WOE TE in `src/features.py`
- [x] Run 5-fold feature ablation across groups A–E (`src/fe_ablation.py`: `raw_leaves5=0.947318`, `raw+E2_only=0.947458`)
- [x] Complete Fold-0 pruning & `Spline_GAM_LR` probe (`src/tune_and_prune.py`: `selFE+richTE_leaves4=0.946394`, `Spline_GAM_LR=0.945731`)
- [x] Audit `raw+E2_only` inner-OOF log-odds TE for zero leakage & smoothing stability (`src/audit_te_leakage.py`)
- [x] Generate & validate 5-fold Kaggle LB anchor submission (`src/train_anchor_lgb.py`: `0.947509` OOF ROC-AUC -> `submissions/anchor_lgb_raw_e2.csv`)
- [x] Test additive upgrades on 5-fold CV (`max_bin=512/1024`, `num_leaves=2..5`, `colsample_bytree=0.4..0.6`, explicit 2-way interactions) via `src/item4_ablation.py`
- [x] Validate pruned feature sets (`raw` vs `raw_e2` vs `sel_rich_te` vs `targeted_2way`) on full 5-fold CV and lock canonical GBDT representation (`raw` 24 cols + `max_bin=1024`, `num_leaves=4`, `0.948062` OOF ROC-AUC)

## Phase 5: Diverse Model Development (Level-1 Zoo)
- [x] Train tuned shallow **LightGBM** variants (`lgb_L4_b1024=0.948062`, `lgb_et=0.945842`, cached `raw_L3_b1024_cs06=0.947981` & `lgb_raw_e2=0.947509`) via `src/train_lgb_zoo.py`
- [x] Train **XGBoost (CUDA GPU)** (`xgb_d2=0.945933`, `xgb_d3=0.945667`) via `src/train_xgb.py`
- [x] Train **CatBoost (GPU)** (`cat_d3=0.946426`, `cat_d4=0.946404`, `border_count=254`) via `src/train_catboost.py`
- [x] Train **Spline-GAM Logistic Regression** (`spline_gam=0.945336`) via `src/train_spline_gam.py`
- [x] Train **PyTorch Tabular Neural Network** (`nn=0.940602`) via `src/train_nn.py`

## Phase 6: Model Evaluation & Imbalanced Classification Diagnostics
- [x] Align evaluation strictly to S6E11 **ROC-AUC** (+ LogLoss calibration check) across all 10 OOF models

## Phase 7: Ensembling, Calibration & Final Submission
- [x] Compare Equal Rank Avg (`>=0.945`: `0.947611`), Nested Rank-Logit LogisticReg (`0.948397`), Nested Logit LogisticReg (`0.948325`), Nested Logit SLSQP (`0.948198`), Nested Logit NM (`0.948246`), and Nested Rank NM (`>=0.945`: `0.948298`) via `src/ensemble.py`
- [x] Verify lift over best single Level-1 model (`+0.000335` over `0.948062`, `+0.002668` over `0.945729` baseline) and exclude `<0.9450` models from `submission_rank_blend.csv`
- [x] Export and strictly validate `submissions/submission.csv` and `submissions/submission_rank_blend.csv`

## Phase 7B (Item 6): Original Dataset Oracle + View B Multi-Model Wave
- [x] Run 5-fold LGBM+CatBoost oracle on `credit_card_fraud_2026.csv` (`orig_pred_logit`, transfer AUC `0.933442`) + reject raw train-fold aug (`0.947842` vs `0.948062`, `-0.000220`) via `src/train_orig_oracle.py`
- [x] Build & zero-leakage-audit View B (`src/build_view_b.py`: `96` cols, `18` 2-way TEs, `max diff=0.0e+00`)
- [x] Train `lgb_view_b` (`0.948115`), `xgb_view_b` (`0.948004`), `spline_gam_view_b` (`0.947032`), and `cat_view_b` (`0.946479`) under 1 GPU + 10-thread CPU & 11.5 GB RAM gate
- [x] Re-run wide nested-CV `src/ensemble.py` (Strategies A..G across 14 View A+B models): `F1_Nested_RankLogit_LR_C0.10` = `0.948868` -> `submissions/submission.csv`; `G2_Nested_RankLogit_NonNeg_ge_0.945` = `0.948710` -> `submissions/submission_rank_blend.csv`

## Phase 7C (Item 7 + Kaggle TabM): View C, Lossguide XGBoost, 3-Seed Bagging & TabM Ensemble
- [x] Audit View B importances (`src/audit_view_b_importance.py`: `74/96` cols kept, `99.528%` gain) & verify leak-free 125-col View C (`src/build_view_c.py --verify`: `max diff=0.00e+00`)
- [x] Train View C Zoo (`src/run_item7_zoo.py`): `lgb_vc` (`0.948227`), `xgb_lg4_vc` (`0.948204`), `xgb_lg6_vc` (`0.948132`), `spline_gam_vc` (`0.946855`), `cat_vc` (`0.946766`)
- [x] Run 3-seed logit-space bagging (`src/train_multiseed_top.py`, seeds `42,2026,777`): `lgb_3seed` (`0.948310`), `xgb_3seed` (`0.948215`), `cat_3seed` (`0.946852`)
- [x] Calibrate Kaggle T4 `TabM` PLE & PLR (`src/calibrate_tabm.py`: `tabm_ple=0.946589`, `tabm_plr=0.945051`, `mean=0.01670`)
- [x] Re-run 24-model nested-CV `src/ensemble.py` (with Strategy H & high-corr `>0.9985` audit): `F1` = `0.948917` -> `submissions/submission.csv`; `G2` = `0.948762` -> `submissions/submission_rank_blend.csv`; `H` = `0.948457` -> `submissions/submission_safe_blend.csv`
- [x] Evaluate Fold-0 Breakthrough Signal Probe Blocks A–E (`src/probe_breakthrough_signals.py`): all 5 blocks negative (`-0.000110` to `-0.000363` vs `0.946768`); rejected before 5-fold promotion
- [x] Run residual error & exact-value codebook TE probe (`src/probe_error_and_exact_te.py`: `+0.000775` Fold 0 jump, `0.947543`)

## Phase 7D (Item 8): View D Exact Discrete-Numeric Codebook TEs
- [x] Tune View D Fold-0 (`src/tune_view_d_fold0.py`): `VD_m10_only` wins (`0.947597`, `+0.000829`), `orig_ex` dropped (`-0.000223`), `Cat_VD_TE_d4` wins (`0.946026`, `+0.001076`), float-string `cat_features` rejected (`-0.001142`)
- [x] Build & zero-leakage-verify View D (`src/build_view_d.py --verify`: `134` cols, `max diff=0.00e+00`)
- [x] Train 5-fold View D Zoo (`src/run_item8_view_d.py`): `lgb_vd` (`0.948790`), `xgb_lg4_vd` (`0.948701`), `spline_gam_vd` (`0.948204`), `cat_vd` (`0.947354`)
- [x] Re-run 28-model nested-CV `src/ensemble.py`: `E_Nested_RankLogit_LR_C1.0` = `0.949394` -> `submissions/submission.csv`; `D` = `0.949325` -> `submissions/submission_rank_blend.csv`; `H` = `0.949124` -> `submissions/submission_safe_blend.csv`

## Phase 7E (Item 9): View D+, Structural Probe, Additive Sweep & 3-Seed View D/D+ Bagging
- [x] Run structural breakthrough & View D+ Fold-0 probes (`src/probe_structural_breakthrough.py`, `src/probe_view_d_plus.py`): `lgb_L3_vd=0.947782`, `Block1=0.947622`, `Spline k=24,prod=0.946679`; `sparse_ohe_lr` (`0.937965`), `density_ratio_9` (`-0.000058`), `Block2` (`-0.000276`) rejected
- [x] Build & verify leak-free View D+ (`src/build_view_d_plus.py --verify`: `151` cols, `max diff=0.00e+00`)
- [x] Train 7 View D/D+ models (`src/run_item9_vd_plus.py`): `lgb_L3_vd=0.948823`, `lgb_vdp=0.948822`, `xgb_lg4_vdp=0.948615`, `cat_vdp=0.947438`, `cat_d3_vd=0.947385`, `spline_gam_vd_v2=0.948122`, `spline_gam_vdp=0.948118`
- [x] Run 3-seed View D/D+ bagging (`src/train_multiseed_vd.py`): `lgb_vd_3seed=0.948878`, `xgb_vd_3seed=0.948753`, `cat_vd_3seed=0.947628`
- [x] Re-run 38-model nested-CV `src/ensemble.py` with `r <= 0.9990` clone pruning: `E_Pruned_r0999_RankLogit_C1.0` = `0.949416` -> `submissions/submission.csv`; `D` = `0.949356` -> `submissions/submission_rank_blend.csv`; `H` = `0.949086` -> `submissions/submission_safe_blend.csv`

## Phase 7F (Item 9 — View E Wave): Oracle v2, View E (`143` cols), `nn_emb_ve`, Pruning Sweep & Caruana-50
- [x] Train upgraded 20k original-dataset oracles (`src/train_orig_oracle_v2.py`): `orig_lgb_stump` (`0.942901` orig / `0.933789` transfer), `orig_cat_d2` (`0.941181` / `0.932100`), `orig_spline_gam` (`0.935130` / `0.923348`)
- [x] Build & verify leak-free View E (`src/build_view_e.py --verify`: `143` cols, 3 v2 logits + 6 exact 2-way codebook TEs `m=15`, `max diff=0.00e+00`)
- [x] Train 6 View E models (`src/run_item9_view_e.py`, `src/train_nn_emb_ve.py`): `lgb_ve` (`0.948763`), `xgb_lg4_ve` (`0.948539`), `lgb_stump_ve` (`0.948496`), `spline_gam_ve` (`0.948118`), `cat_ve` (`0.947423`), and CPU `nn_emb_ve` (`0.946834` rank+`brentq` calibrated, `mean=0.01670`)
- [x] Run View E 3-seed bagging check (`src/train_multiseed_ve.py`): `cat_ve_3seed` = `0.947545` (`+0.000122`); skipped `lgb`/`xgb` View E re-bagging in favor of superior View D bags (`lgb_vd_3seed=0.948878`, `xgb_vd_3seed=0.948753`)
- [x] Audit [oof/oof_spline_gam_vd.npy](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/oof/oof_spline_gam_vd.npy) (`0.948204` intact) & benchmark `r <= 0.999 / 0.997 / 0.995` pruning + Nested Caruana-50 (`0.949346`) across 45 models (`src/ensemble.py`): Slot 1 `F1_Pruned_r0999_RankLogit_C0.10` = `0.949422` -> `submissions/submission.csv`; Slot 2 `D` = `0.949371` (`r=0.999283`) -> `submissions/submission_rank_blend.csv`; `H` = `0.949131` -> `submissions/submission_safe_blend.csv`

## Phase 8: Testing, Security & Code Quality Verification
- [x] Compute full imbalanced diagnostics (`src/evaluate_imbalanced.py` -> [reports/final_imbalanced_diagnostics.json](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/final_imbalanced_diagnostics.json)): Slot 1 `ROC-AUC=0.949422`, `PR-AUC=0.526712` (`31.54x` prior), `Brier=0.010799`, `LogLoss=0.044623`, `F1-opt=0.5152` vs `lgb_vd_3seed` (`PR-AUC=0.524819`)
- [x] Add automated verification tests (`tests/test_pipeline.py`) covering raw data schema, all 3 submission files, Slot 1/2 concordance (`r=0.999283 > 0.990`), zero train/val leakage on View D/E (`max diff=0.00e+00`) + CI-safe synthetic WOE TE invariance, notebook syntax, and imbalanced metric sanity (`pytest`: `9/9` passed locally; `5/5` CI-safe)
- [x] Generate GitHub portfolio assets ([README.md](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/README.md), [.gitignore](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/.gitignore), [requirements.txt](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/requirements.txt), [ci.yml](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/.github/workflows/ci.yml), `assets/cv_lb_progression.png`, `assets/operational_pr_tradeoff.png`)
- [x] Remove stray root artifacts (`catboost_info/`, stale `oof/baseline_lgb_metrics.json`), deduplicate `validate_submission()` in `src/baseline.py` -> `src/utils.py`, and verify code quality rules (`docs/rules.md`)

## Phase 9: Kaggle-Ready Notebook & Deployment Packaging
- [x] Generate self-contained Kaggle-ready Jupyter Notebook ([notebooks/s6e11_final_pipeline.ipynb](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/notebooks/s6e11_final_pipeline.ipynb))
- [x] Add dual-path loader supporting `/kaggle/input/playground-series-s6e11/`, optional original dataset `/kaggle/input/datasets/uditjain13/credit-card-fraud-detection-2026/credit_card_fraud_2026.csv` (orig CV folds only), and local fallback
- [x] Validate notebook JSON structure (`nbformat.validate`), cell syntax (`ast.parse` on all 6 code cells), and `pytest` check
- [x] Final audit & update of [docs/task.md](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/docs/task.md), [docs/decisions.md](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/docs/decisions.md), and [docs/memory.md](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/docs/memory.md)
