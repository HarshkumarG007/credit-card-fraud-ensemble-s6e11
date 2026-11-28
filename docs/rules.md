# Rules — Development Rules and AI Guidelines

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v2 · 2026-11-28 · enforces Kaggle compliance, strict zero-leakage validation, hardware concurrency bounds, and verified code standards across Phases 1–9
- **Related:** [task.md](task.md) · [methodology.md](methodology.md) · [testing.md](testing.md) · [security.md](security.md) · [design.md](design.md) · [memory.md](memory.md)

---

## 1. Precedence and Authority

1. Kaggle's official competition rules (`security.md` & `PRD.md §10`) take absolute priority.
2. Explicit user directives in the active conversation (e.g., hardware guardrails, read-only input lock, privacy redaction, `.npy`/`.csv` preservation).
3. This document (`docs/rules.md`).
4. Supporting project docs (`architecture.md`, `methodology.md`, etc.) — if docs conflict with verified working code, fix the docs.

## 2. AI Assistant Responsibilities & Mandatory Guardrails

- **Honesty & Verification:** Never claim a file exists, a test passes, or a metric holds unless directly observed in tool output or read files after the final edit. Report exact scope (`5/5` CI-safe vs `9/9` local).
- **Read-Only Raw Data:** `playground-series-s6e11/` is **strictly read-only** — never write, alter, or delete files inside it.
- **Artifact Preservation:** Preserve existing `oof/*.npy` (`92` `.npy` files) and `submissions/*.csv` (`6` CSVs) intact when performing hygiene, diagnostics, tests, or documentation updates.
- **Zero-Leakage Discipline:** All target encodings, quantile bins, StandardScalers, rank-logit/Brent calibrators, and Level-2 meta-weights fit strictly inside training folds (`max |va1 - va2| = 0.00e+00`).
- **Concurrency & Memory Guardrails:** Maximum `1` GPU worker (`gpu_ram_part=0.75`) + `10`-thread CPU worker (`OMP/MKL/NUMEXPR_NUM_THREADS=10`, `n_jobs=10`), `RAM < 11.5 GiB` via `float32`/`int8` casting and explicit `gc.collect()` between folds/models.
- **Privacy Redaction (`ADR-016`):** Never expose the participant's personal Kaggle handle in code, screenshots, docs, or commit logs.
- **Sandbox & Git Policy:** Run tests and scripts inside the standard sandbox; bypass sandbox **only** when explicitly needed for remote `git push`, never force-push or rewrite shared history, and never commit raw competition CSVs or `.npy` arrays.

## 3. Coding Standards & Project Hygiene

- **Runtime:** Python `3.13.5` (`.ipynb` compatible with Python `3.10+` on Kaggle). Type hints and concise docstrings on public functions; comments explain *why*, not *what*.
- **No Duplicate Utilities:** `DATA_DIR`, `OOF_DIR`, `SUB_DIR`, `REP_DIR`, `SEED`, `N_SPLITS`, `load_raw_data()`, `load_original_data()`, `get_cv_splits()`, and `validate_submission()` reside cleanly in [src/utils.py](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/src/utils.py) (deduplicated from `src/baseline.py` in Phase 8).
- **Safe Serialization:** Store prediction arrays strictly as `.npy` / `.npz` and experiment logs as `.json` / `.csv`.
- **Clean Root Discipline:** Route CatBoost training metadata to `reports/catboost_info/` and ignore stray `catboost_info/` via `.gitignore`.
- **CI Isolation Rules:** Keep GPU-heavy imports (`catboost`, `xgboost`, `torch`) either cleanly isolated from CI-safe modules or lazy-imported (`tune_view_d_fold0.py`, deferred inside `@pytest.mark.requires_kaggle_data` in `tests/test_pipeline.py`) so CI runs cleanly with lightweight dependencies only.

## 4. Experiment & Documentation Sync Discipline

- Single metric for model/blend promotion: nested/out-of-fold **ROC-AUC** (`ADR-0001`), backed by multi-fold improvements cleanly above noise floor ($\varepsilon = 0.000073$, $\delta_{\min} = 0.000073$).
- Record failed ablations (`Group A+B`, `Blocks A–E`, `keep_orig_train_aug=True`, aggressive pruning `r <= 0.995`) alongside winners in [docs/memory.md](memory.md) and [docs/decisions.md](decisions.md).
- Resolved status lines across all 12 `docs/*.md` files with zero open `TBD` tags as of project completion (`2026-11-28`).

## 5. Dependency Governance

Approved stack pinned via minimum bounds in `requirements.txt` (`numpy>=2.2.0`, `pandas>=2.2.0`, `scipy>=1.14.0`, `scikit-learn>=1.6.0`, `lightgbm>=4.6.0`, `xgboost>=3.0.0`, `catboost>=1.2.8`, `torch>=2.6.0`, `matplotlib>=3.10.0`, `seaborn>=0.13.0`, `nbformat>=5.10.0`, `pytest>=8.0.0`, `psutil>=6.0.0`) — all standard OSI-approved permissive open-source licenses permitting competition and commercial use (`rules §3.6(c)`).
