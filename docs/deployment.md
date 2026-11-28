# Deployment & Submission Strategy — Credit Card Fraud Detection (`playground-series-s6e11`)

## 1. Deployment Context
As a Kaggle Playground prediction workflow, "deployment" covers two target environments:
1. **Local Batch Scoring Pipeline:** Deterministic end-to-end execution of `src/` scripts producing validated `submissions/submission.csv` for Kaggle upload.
2. **Kaggle Notebook Runtime:** Self-contained `.ipynb` execution inside Kaggle Kernels (CPU or T4/P100 GPU) with automatic path detection and optional original dataset integration.

## 2. Environment Configuration
- **Python Version:** `3.13.5` (local) / Python `3.10+` (Kaggle Notebook compatibility).
- **Core Runtime Dependencies:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `torch`, `optuna`, `matplotlib`, `seaborn`.
- **Hardware Adaptation:**
  - *XGBoost:* Auto-select `device="cuda"` when NVIDIA CUDA GPU is available, else fallback cleanly to `device="cpu"` (`tree_method="hist"`).
  - *CatBoost:* Auto-select `task_type="GPU"` when CUDA GPU is present, else `task_type="CPU"`.
  - *PyTorch:* Auto-select `cuda` if `torch.cuda.is_available()`, else multi-threaded CPU (`torch.set_num_threads(...)`).

## 3. Release & Submission Procedures
Before releasing any submission file (`submissions/*.csv`) or finalizing the Kaggle Notebook:
1. **Run Validation Gate (`validate_submission`):**
   - Exact header `id,is_fraud`
   - Exact row count `299,984`
   - Exact `id` alignment with `sample_submission.csv` (`699,960..999,943`)
   - Zero `NaN` / `±inf` values; all probabilities in `[0.0, 1.0]`
   - Sanity check predicted mean fraud rate (`~0.016–0.018` expected for calibrated ensembles, or note rank-averaged uniform scale if rank-blended).
2. **Verify CV Improvement Gate:** Final submission OOF ROC-AUC must exceed both `baseline_lgb` (`0.945729`) and every individual Level-1 base model.
3. **Verify Notebook Portability:** Confirm `notebooks/s6e11_credit_card_fraud_solution.ipynb` passes `nbformat` validation, runs cleanly without local-only absolute paths, and handles missing optional external data gracefully.
4. **Kaggle Final Selection Guidance:** Remember Kaggle S6E11 allows max 10 submissions/day and 2 Final Submissions; select one top CV-calibrated logit ensemble and one rank-averaged / conservative fallback if scores diverge.
