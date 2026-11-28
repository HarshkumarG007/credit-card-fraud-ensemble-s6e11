# Development Rules & AI Assistant Guidelines

## 1. AI Assistant Responsibilities & Workflow Discipline
1. **Inspect Before Modifying:** Always read relevant `docs/`, source scripts, and metric artifacts before editing code or making claims.
2. **Follow Sequential Task Governance:** Execute only the currently approved phase/task in `docs/task.md`; never silently jump ahead without user approval.
3. **Zero Unverified Claims:** Report only file paths, symbol names, code behavior, and metrics directly observed in read files or executed command outputs.
4. **Keep Documentation Synchronized:** Update `docs/task.md`, `docs/memory.md`, and `docs/decisions.md` after every meaningful code change, experiment, or architectural decision.

## 2. Machine Learning & Zero-Leakage Rules (Mandatory)
- **Strict Fold Isolation:** Never fit target encoders, scalers, quantile transformers, ridge residual models, or feature selectors on combined train+val or test data.
- **Inner-CV Target Encoding:** All target encodings on training folds MUST be computed out-of-fold (inner `StratifiedKFold`) with Bayesian smoothing (`smooth_m >= 20`).
- **Nested Meta-Validation:** Ensemble weights and Level-2 stackers must be validated via nested 5-fold OOF CV before computing final test weights.
- **Imbalanced Metric Discipline:** Never evaluate solely via accuracy. Report **ROC-AUC** (primary competition metric) alongside **PR-AUC**, **LogLoss**, **Precision**, **Recall**, **F1-score**, and **Confusion Matrix** at relevant operating thresholds.

## 3. Coding Standards & Naming Conventions
- **Language & Style:** Python 3.13+, PEP 8 formatting, explicit type hints on all public functions, concise docstrings on modules/functions, and brief comments explaining *why* (not *what*).
- **Naming Conventions:**
  - Scripts: `snake_case.py` inside `src/` (e.g., `train_gbdt.py`, `evaluate.py`)
  - Artifacts: `<model_name>_oof.npy`, `<model_name>_test.npy` in `oof/`; `<model_name>_metrics.json` in `reports/`; `<name>.csv` in `submissions/`
  - Features: `<base>_<transform>` (e.g., `amount_z_mc`, `te_am_cvv`, `is_velocity_zero`)
- **No Duplicate Logic:** Shared utilities (e.g., `validate_submission()`, `compute_metrics()`, CV split indices) must live in a single canonical module (`src/utils.py`), not copied across trainers.
- **No Unnecessary Complexity:** Prefer compact, CV-proven features and standard scikit-learn/GBDT/PyTorch primitives over bespoke wrappers or speculative hyperparameters.

## 4. Project Organization & Dependency Management
- Treat `playground-series-s6e11/` strictly as **read-only**.
- Do not introduce external package dependencies without user approval; reuse the verified stack (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `torch`, `optuna`, `matplotlib`, `seaborn`, `nbformat`).
- Route temporary tool directories (e.g., CatBoost `train_dir`) into `reports/catboost_info` or `allow_writing_files=False` so the project root stays clean.

## 5. Error Handling, Logging & Testing Requirements
- **Submission Validation Gate:** Every submission export must pass assertions on exact columns `["id", "is_fraud"]`, exact length `299,984`, exact `id` match to `sample_submission.csv`, zero `NaN`/`Inf`, and bounds `[0.0, 1.0]`.
- **Logging Standards:** Run long-running Python scripts unbuffered (`python -u`) and log fold index, validation metrics, best iteration, and elapsed seconds per fold; persist structured JSON summaries in `reports/`.
- **Testing & Modification Rules:**
  - Preserve existing passing scripts (`src/baseline.py`, `src/eda*.py`) unless fixing verified bugs or refactoring duplicated helpers cleanly.
  - Run verification checks after every code edit (schema tests, leakage tests, or smoke runs) before marking any task `[x]` in `docs/task.md`.
- **Git & Version Control Hygiene:** Never commit raw competition CSVs (`playground-series-s6e11/*.csv`), large binary `.npy` prediction arrays, or transient cache artifacts (`__pycache__/`, `catboost_info/`). Keep code, `docs/`, lightweight `reports/*.json`, and `.ipynb` cleanly tracked.
