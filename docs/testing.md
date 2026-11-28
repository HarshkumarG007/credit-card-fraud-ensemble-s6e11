# Testing & Validation Strategy

## 1. Testing Scope & Objectives
Every pipeline stage must pass automated verification before metrics are recorded or submissions are accepted. Testing covers four layers: **Data Validation**, **Leakage Prevention**, **Model & Metric Integrity**, and **Submission Gate Validation**.

## 2. Verification Layers

### A. Data Integrity Tests
- Verify `train.csv` shape `(699960, 26)` and `test.csv` shape `(299984, 25)` and `sample_submission.csv` shape `(299984, 2)`.
- Assert zero missing values (`NaN`), zero duplicate feature vectors, non-overlapping `id` sets, and `test['id'].equals(sample_submission['id'])`.
- Confirm categorical value sets in `test` contain zero unseen categories relative to `train`.

### B. Zero-Leakage Unit & Property Tests (Planned `tests/test_pipeline.py`)
- **Fold Isolation Test:** Verify `fit_transform_fold_features(X_tr, y_tr, X_va, X_te)` produces identical `X_va` outputs whether `X_te` is passed or omitted (`X_te=None`), proving zero test-set contamination in statistics/encodings.
- **Target Permutation / Label Leakage Smoke Test:** Verify that permuting `y_tr` inside `_smoothed_woe_te` collapses validation feature correlation/AUC near `0.50` (proving inner-OOF TE does not memorize `y_va` or leak row labels).
- **CV Alignment Check:** Assert every OOF `.npy` array has shape `(699960,)`, finite values in `[0, 1]`, and matches the exact row order of `train.csv`.

### C. Imbalanced Model Evaluation Tests
- Confirm evaluator computes and logs:
  - `ROC-AUC` (must strictly exceed random `0.50` and baseline `0.945729` for final pipeline)
  - `PR-AUC` (`average_precision_score`, baseline reference `> 0.0167` random prior)
  - `LogLoss`
  - `Precision`, `Recall`, `F1-score`, and `Confusion Matrix` (`[[TN, FP], [FN, TP]]`) at F1-optimal and top-K% alert thresholds.
- Verify nested-CV ensemble AUC strictly outperforms or equals every constituent Level-1 model.

### D. Submission Schema Validation Gate
Every submission generator calls `validate_submission(sub_df, sample_sub, path)`:
1. Columns strictly equal `["id", "is_fraud"]`
2. Row count equals `299,984`
3. Exact element-wise ID match with `sample_submission.csv`
4. Zero `NaN`, `null`, or infinite values
5. All probabilities strictly in `[0.0, 1.0]`

### E. Notebook Verification (Phase 9)
- Validate `.ipynb` JSON structure with `nbformat.validate()`.
- Syntax-check (`ast.parse`) all Python code cells and verify path resolution logic for both `/kaggle/input/...` and local `playground-series-s6e11/`.
