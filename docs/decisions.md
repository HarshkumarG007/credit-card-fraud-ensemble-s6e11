# Decisions — Architecture Decision Records (ADRs)

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v3 · 2026-11-29 · unifies governance ADRs (`ADR-0001..0010`) with all implemented technical/modeling ADRs (`ADR-001..018`); all active decisions verified by executed code
- **Related:** [memory.md](memory.md) · [methodology.md](methodology.md) · [PRD.md](PRD.md) · [task.md](task.md)

---

## Governance ADRs (`ADR-0001` – `ADR-0010`, Resolved)

| ID | Title | Final Status | Mapping to Shipped Implementation |
|---|---|---|---|
| **ADR-0001** | Select models by out-of-fold ROC-AUC | **Accepted** | Locked across all 45 models and all blend iterations (`ROC-AUC` primary; `PR-AUC`/`LogLoss` diagnostic only — see `ADR-006`). |
| **ADR-0002** | Milestone-driven execution tailored to CSV deliverable | **Accepted** | Executed Phases 1–9 cleanly (`baseline` -> `Views B..E` -> `Phases 8–9` tests/packaging). |
| **ADR-0003** | Gradient-boosted trees as primary model family + orthogonal diversity | **Accepted** | Ultra-shallow GBDTs (`LGB L=2..4`, `XGB CUDA`, `CatBoost GPU`) primary, paired with `Spline-GAM`, `TabM`, and `EntityGatedResMLP` (`ADR-003`, `ADR-005`). |
| **ADR-0004** | Stratified 5-fold validation (`seed=42`) | **Accepted** | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` locked in `src/utils.py::get_cv_splits()` (`Adv AUC = 0.500631`, zero duplicates). |
| **ADR-0005** | Two finals: best nested-OOF candidate + strictly non-negative alternative | **Accepted** | Recommended Slot 1 `submissions/submission.csv` (`0.949422`) + Slot 2 `submissions/submission_rank_blend.csv` (`0.949371`, `r=0.999283`). |
| **ADR-0006** | External original dataset usage (`credit_card_fraud_2026.csv`) | **Superseded / Resolved -> Oracle-Only Accepted** | Direct outer-train row appending rejected (`-0.000220`, `ADR-009`); `20,000`-row CC0 dataset (`credit_card_fraud_2026.csv`) approved strictly as out-of-dataset 5-fold oracle features (`v1` & `v2` logits + priors). |
| **ADR-0007** | Minimal data exposure to AI assistant | **Accepted** | Agent operated solely on schemas, aggregate stats, OOF metrics, and synthetic test fixtures; zero raw rows dumped or committed. |
| **ADR-0008** | Class imbalance: measure first, no resampling by default | **Accepted** | Zero SMOTE/resampling; `1.6700%` fraud prior preserved natively, complemented by `src/evaluate_imbalanced.py`. |
| **ADR-0009** | Ensembling: start simple, promote stackers on real nested-CV lift | **Accepted / Upgraded** | Nested-CV Rank-Logit LR (`C=0.10`) on `r <= 0.999` deduped pool (`39/45`) lifted CV by `+0.000544` over best single model (`0.949422` vs `0.948878`). |
| **ADR-0010** | Evidence-tagged documentation (`TBD` eliminated at completion) | **Accepted** | All 12 docs updated strictly from observed tool/script outputs (`TBD` placeholders fully resolved). |

---

## Detailed Competition Engineering ADRs (`ADR-001` – `ADR-016`)

## ADR-001: Stratified 5-Fold Cross-Validation (`seed=42`)
- **Status:** Accepted (satisfies `ADR-0004`)
- **Context:** Train (`699,960`) and test (`299,984`) exhibit zero covariate shift (`Adv AUC = 0.500631`, all `PSI < 0.0001`), flat fraud rate across `id` deciles (`1.587%–1.734%`), zero exact duplicates, and zero entity/time grouping.
- **Decision:** Lock `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` in `src/utils.py::get_cv_splits()` across every feature ablation, Level-1 model, seed bag, and nested meta-learner.

## ADR-002: Offline-First Local Training + Dual-Path Kaggle Notebook Hook
- **Status:** Accepted
- **Context:** Ensure deterministic local training with zero runtime downloads, while enabling seamless Kaggle Kernel execution on T4/P100 GPUs.
- **Decision:** Local training uses `playground-series-s6e11/` read-only; [notebooks/s6e11_final_pipeline.ipynb](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/notebooks/s6e11_final_pipeline.ipynb) auto-detects `/kaggle/input/playground-series-s6e11/` and optional `/kaggle/input/datasets/uditjain13/credit-card-fraud-detection-2026/credit_card_fraud_2026.csv` with local fallback.

## ADR-003: Ultra-Shallow Trees (`num_leaves=2..5`) Over Deep GBDTs
- **Status:** Accepted
- **Context:** Baseline LightGBM (`num_leaves=31`, `0.945729`) overfit `688,271` negative rows; 5-fold sweeps showed monotonic improvement down to `num_leaves=5` (`0.947318`), `leaves=4, max_bin=1024` (`0.948062`), and `leaves=3` on View D (`lgb_L3_vd = 0.948823`).
- **Decision:** Standardize shallow capacity (`L=3..4` for LightGBM, `lossguide max_leaves=4` for XGBoost CUDA, `depth=3..4` for CatBoost GPU) with strong leaf/L2 regularization (`n_estimators` up to `10,000`, early stopping `200`).

## ADR-004: Reject Collinear Ratio Bloat; Use Vectorized Inner-OOF WOE Target Encoding
- **Status:** Accepted
- **Context:** Adding 43 engineered ratios (`Group A+B`) dropped 5-fold LightGBM from `0.947318` to `0.946947` (`-0.000371`), whereas compact inner-5-fold centered log-odds WOE TE (`raw+E2_only`) lifted CV to `0.947458` -> `0.947509` (`anchor`).
- **Decision:** Prune redundant collinear transforms and compute Bayesian-smoothed centered log-odds TEs strictly via inner 5-fold CV (`pd.factorize`/`np.unique` + `np.bincount`, zero validation permutation leakage).

## ADR-005: Multi-Family Orthogonal Ensembling in Rank-Logit Space
- **Status:** Accepted
- **Context:** Fold-0 raw `LogisticRegression` (`0.941299`) + `LightGBM` (`0.943451`) logit-blended to `0.944693` (`+0.00124`).
- **Decision:** Combine 6 genuinely distinct inductive biases (`LightGBM`, `XGBoost CUDA`, `CatBoost GPU`, `Spline-GAM LR`, `TabM PLE/PLR`, `PyTorch EntityGatedResMLP`) stacked in logit / rank space strictly inside nested 5-fold CV (`src/ensemble.py`).

## ADR-006: ROC-AUC Strictly Primary + Non-Selecting Imbalanced Risk Diagnostics
- **Status:** Accepted
- **Context:** Kaggle S6E11 evaluates solely on `ROC-AUC`, yet operational deployment requires imbalanced clarity at low false-positive alert budgets.
- **Decision:** Use OOF `ROC-AUC` exclusively for model selection (`ADR-0001`), while computing `PR-AUC`, `Brier Score`, `LogLoss`, Top-1%/2%/5%, and F1-optimal Confusion Matrices via `src/evaluate_imbalanced.py` (`reports/final_imbalanced_diagnostics.json`).

## ADR-007: Raw 24 Features + High Split Resolution (`max_bin=1024`) Wins Early GBDT Baseline
- **Status:** Accepted (baseline before discrete-codebook Views B–E)
- **Context:** Raising `max_bin` from `255` to `1024` with `num_leaves=4` and `colsample_bytree=0.45` pushed raw 24-feature LightGBM to **`0.948062`** (`lgb_L4_b1024`), temporarily beating `raw_e2` (`0.947808`) because continuous interval binning had not yet resolved exact discrete codebooks.

## ADR-008: Item 5 Multi-Family Nested-CV Ensemble Selection (`0.948397`)
- **Status:** Accepted (superseded in OOF by Items 6–9)
- **Context:** Initial 10-model 5-family ensemble proved `+0.000335` nested-CV gain over `lgb_L4_b1024` (`0.948397` via `E_Nested_RankLogit_LogisticReg`).

## ADR-009: Out-of-Dataset Original Oracle Meta-Features Over Raw Row Appending (`View B`)
- **Status:** Accepted
- **Context:** Directly appending `20,000` `credit_card_fraud_2026.csv` rows to outer training folds hurt CV (`0.947842` vs `0.948062`, `-0.000220`). Instead, 5-fold LGBM+CatBoost original-data models reached `0.933442` zero-shot transfer AUC and anchored a 96-column `View B` (`lgb_view_b=0.948115`, `xgb_view_b=0.948004`), lifting the 14-model stack to `0.948868` (`Public LB 0.94865`).
- **Decision:** Set `keep_orig_train_aug = False`; retain original data strictly as out-of-dataset meta-logits and smoothed priors.

## ADR-010: View C Pruning (`74 -> 125` cols), Lossguide XGBoost, 3-Seed Bagging & TabM `rank_logit + brentq` Calibration
- **Status:** Accepted
- **Context:** `src/audit_view_b_importance.py` pruned zero-signal View B columns (`74/96` retained `99.528%` gain) and built `View C` (`125` cols, `0.00e+00` permutation diff), paired with `XGBoost` `grow_policy="lossguide", max_leaves=4` (`0.948204`), logit 3-seed bagging (`42, 2026, 777` -> `lgb_3seed = 0.948310`), and per-fold `rank_logit + brentq` calibration of Kaggle T4 `TabM` predictions (`tabm_ple = 0.946589`, `tabm_plr = 0.945051`, `mean=0.016700`). Lifted 24-model CV to `0.948917`.

## ADR-011: Reject Fold-0 Signal Probe Blocks A–E (`src/probe_breakthrough_signals.py`)
- **Status:** Accepted
- **Context:** Five speculative blocks (`id`/row-order diffs, original kNN/exact distance, pseudo-cardholder tuples, 3/4-way TEs, kinematic ratios) all degraded Fold-0 LightGBM vs `lgb_vc` (`0.946768` -> `0.946405..0.946658`).
- **Decision:** Reject Blocks A–E cleanly without 5-fold promotion.

## ADR-012: View D Exact Discrete-Numeric Codebook Inner-OOF TEs (`134` cols -> `0.949394` CV / `0.94941` LB `#1,713`)
- **Status:** Accepted
- **Context:** Residual forensics (`src/probe_error_and_exact_te.py`) showed `72.58%` of binary log-loss came from positives, spiking `5.15x–8.57x` at exact repeated discrete numeric values across codebooks (`12..49,123` uniques, `98.3%–100%` collision rate). Strict inner-OOF log-odds TEs on `EXACT_CODEBOOK_9` (`smooth_m = 10.0`, no `_r2` duplicates, no sparse orig TEs, no float-string `cat_features` overfit) lifted Fold-0 LightGBM by `+0.000829`, 5-fold `lgb_vd` to `0.948790`, `xgb_lg4_vd` to `0.948701`, and `spline_gam_vd` by `+0.001349` to **`0.948204`**.
- **Consequences:** Single-stage View D engineering jumped nested-CV AUC by `+0.000477` (`0.948917 -> 0.949394`, Public LB `0.94941`).

## ADR-013: View D+ (`151` cols), Shallow Additive Winners (`lgb_vd_3seed=0.948878`) & `r <= 0.999` Clone Pruning (`0.949416` CV / `0.94960` LB `#1,700`)
- **Status:** Accepted
- **Context:** Rejected `sparse_ohe_lr` (`0.937965`), `density_ratio_9` (`-0.000058`), and 30 `codebook x flag` TEs (`-0.000276`); promoted Block 1 (`+9` codebook `log1p(cnt)` + `8` discrete TEs -> `View D+`, `151` cols, `0.00e+00` permutation diff) and 3-seed bagging (`lgb_vd_3seed = 0.948878`, `xgb_vd_3seed = 0.948753`, `cat_vd_3seed = 0.947628`). Greedy clone pruning at Spearman `r <= 0.999` eliminated multicollinearity (`0.949317 -> 0.949416`), achieving peak observed **Public LB `0.94960` (Rank `#1,700`)**.

## ADR-014: View E (`143` cols), Upgraded Stump/D2/GAM Oracles, Local `nn_emb_ve` (`0.946834`), Collinearity Sweep & Final Ensemble (`0.949422`)
- **Status:** Accepted
- **Context:** `orig_lgb_stump` (`num_leaves=2`) reached `0.942901` orig CV / `0.933789` transfer AUC (`+0.000347` vs v1); `View E` (`143` cols = View D + 3 v2 logits + 6 exact 2-way codebook TEs `m=15`, `0.00e+00` diff) lifted `cat_ve_3seed` (`0.947545`) and matched top LGB LogLoss (`lgb_ve=0.948763`, `LL=0.044719`). CPU PyTorch `EntityGatedResMLP` (`nn_emb_ve`, SwiGLU + rare-tail `min_freq=5` codebook embeddings + linear skip, early stopped epoch 2, `645.9s`, `rank_logit + brentq`) surged `+0.006232` over `nn` (`0.940602 -> 0.946834`, `+0.07758` weight in Slot 1, boosting cross-family `H` to `0.949131`). Collinearity sweep across all 45 models confirmed `r <= 0.999` (`39/45` kept, dropping 6 clones `> 0.999`) with `C=0.10` Rank-Logit LR (`F1_Pruned_r0999_RankLogit_C0.10`) wins at **`0.949422` OOF ROC-AUC** (`0.044623` LogLoss, Public LB `0.94958`), paired with non-negative Slot 2 `D_Nested_Rank_NM_AUC_ge_0.945` (`0.949371`, `r=0.999283`). Verified `oof/oof_spline_gam_vd.npy` intact at `0.948204`.

## ADR-015: Phase 8–9 Workspace Hygiene, Imbalanced Risk Diagnostics, Pytest Suite & Kaggle Notebook Packaging
- **Status:** Accepted
- **Context & Decision:** Removed stray root `catboost_info/` and stale `oof/baseline_lgb_metrics.json`; refactored `validate_submission()` cleanly into `src/utils.py` imported by `src/baseline.py`; generated `reports/final_imbalanced_diagnostics.json` (`PR-AUC=0.526712` [`31.54x`], `Brier=0.010799`, `F1-opt=0.5152` at `thr=0.26817`); verified 9-test `pytest` suite (`9/9` locally) and Kaggle-ready [notebooks/s6e11_final_pipeline.ipynb](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/notebooks/s6e11_final_pipeline.ipynb).

## ADR-016: CI Decoupling (`3a864bc`) & Public Asset Privacy Redaction (`assets/kaggle_leaderboard.png`)
- **Status:** Accepted
- **Context:** GitHub Actions CI run `#1` failed at pytest collection with `ModuleNotFoundError: No module named 'catboost'` because `tests/test_pipeline.py` imported `build_view_d` -> `tune_view_d_fold0.py` -> top-level `CatBoostClassifier`. Additionally, the participant requested complete removal of their personal Kaggle handle from public portfolio files and screenshots.
- **Decision:** Move `CatBoostClassifier` to a lazy import inside `eval_fold0_catboost()` in `src/tune_view_d_fold0.py`; defer `build_view_d`/`build_view_e` imports inside `@pytest.mark.requires_kaggle_data` test body in `tests/test_pipeline.py`; add `pythonpath = ["src"]` to `pyproject.toml`; narrow CI `py_compile` to CI-safe modules; and mask personal Kaggle handle cleanly in `assets/kaggle_leaderboard.png` and all repo docs.
- **Consequences:** Local `pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py` passed `5/5` cleanly and commit `3a864bc` was pushed to `origin/main` to run lightweight CI without GPU libraries.

## ADR-017: Fraud Intelligence & Research Platform Expansion (Stage A 12-Track Excavation + Stage B Local-First Workbench)
- **Status:** Accepted (participant-confirmed 2026-11-29)
- **Context:** With the 45-model Kaggle submission stack (`0.949422` OOF / `0.94960` LB) complete and locked, the participant approved expanding the project into an applied ML research and interactive Fraud Intelligence Workbench covering two strictly separated layers:
  - **Stage A (Maximum Depth):** Exhaustive 12-track scientific investigation (`src/deep_excavation.py`, `reports/deep_excavation.json`, `reports/statistical_tests.json`, `reports/discovery_registry.json`, `reports/deep_eda_report.md`, `notebooks/s6e11_deep_excavation.ipynb`, `assets/excavation_*.png`), where every claimed discovery records Hypothesis, Methodology, Sample Size, Statistical Evidence (FDR-corrected), Effect Size, Validation Result, Limitations, and Reproducibility.
  - **Stage B (Local-First Full-Stack Workbench):** FastAPI analytics & inference API + **SQLite** aggregate/registry store + React + TypeScript + Vite + Tailwind CSS + Plotly/Recharts UI.
- **Architectural Boundaries & Safeguards:**
  1. Existing `playground-series-s6e11/`, `oof/*.npy` (`92` files), and `submissions/*.csv` remain **100% immutable** (`ADR-001..016` competition deliverables intact).
  2. Raw competition CSV rows never enter SQLite, FastAPI responses, or frontend state; the backend serves solely **pre-computed aggregate research artifacts**, **synthetic centroid profiles** (`[Synthetic Simulation]` labeled), and an **isolated surrogate model bundle** (`artifacts/surrogate/`) trained on raw/deterministic features with independently reported 5-fold CV & calibration metrics.
  3. Built and verified **local-first** before public cloud exposure while `2026-11-30 23:59 UTC` competition restrictions apply (`security.md §6`).
- **Consequences:** Supersedes the earlier "no frontend/backend UI" non-goal in `PRD.md §3` & `design.md §1` specifically for the analytical workbench layer while preserving zero-leakage and competition compliance.

## ADR-018: NEXUS v2.1 Research Intelligence Platform (`nexus-v2.1` Branch, Milestones 1–5)
- **Status:** Accepted (2026-11-29)
- **Context:** `v2.0.0-nexus` is frozen on `nexus-workbench` at `c2d506e` (`b9775292ffaa0949af87bb9363e79da25bd6a3fa`) ahead of the `2026-11-30 23:59 UTC` competition deadline. To evolve NEXUS from static research reporting to interactive failure autopsy, constrained recourse simulation, robustness stress-testing, and production telemetry without risking the frozen release candidate, development proceeded on the isolated branch `nexus-v2.1` (`a2c7324` → `7cb9639`).
- **Decisions:**
  1. **Unified DuckDB / Parquet Layer (`M1`–`M5`, `build_nexus_v21_olap.py`):** Expand `8` v2.0.0 Parquet cubes into **`22`** unified read-only DuckDB/Parquet tables (`8` → `14` M1 → `16` M2 → `18` M3 → `22` M5), retiring runtime SQLite (`workbench.db`) and monolithic `deep_excavation.json` reads completely.
  2. **Experiment Autopsy Lab (`Env 07`, `/api/experiments`, `/api/experiments/compare`):** Normalize `64` experiment records and `20` residual log-loss subgroups (`Hypothesis → Delta → Evidence → Decision`). Explicitly warn via `scope_mismatch_warning` whenever `5fold_oof` (`699,960` rows) and `fold0_probe` (`~140k` rows) runs are compared side by side.
  3. **Constrained Counterfactual Recourse & M2 Concordance (`backend/recourse_solver.py`, `/api/counterfactual`, `/api/counterfactual/validation`):** Vectorized depth-bounded beam search over domain-valid candidate edits scored by `SurrogateEngine` (`0.948053` OOF). Enforces hard-immutable `HARD_IMMUTABLE_FEATURES` (`customer_age`, `card_age_months`, `prior_disputes`, `is_ai_generated_scam_attempt`), optional `locked_features`, monotonic authentication step-up (`AUTH_SECURITY_RANK`: never downgrades `auth_method`), `is_surrogate_simulation: true`, explicit non-causal `epistemic_warning`, and empirical 5% local discordance target `0.1656` (local to evaluated region, not universal).
  4. **Bivariate ALE & Synthetic Distribution-Shift Stress (`M3`, `/api/research/robustness-ale`) + Production Serving (`M4`, `/api/metrics`, `/api/score/sweep`):** Publish centered 2nd-order Apley-Zhu ALE surfaces (`4` pairs, `8×8` quantile grids, `< 10` sparse cell flags) and `5` Fold-0 stress scenarios explicitly labeled non-causal / synthetic, paired with Prometheus 0.0.4 telemetry (`/api/metrics`), optional RESP2 Redis shared rate limiting (`NEXUS_REDIS_URL`, graceful fallback unless `NEXUS_REDIS_FAIL_CLOSED=1`), and max-100 vectorized batch sweeps.
  5. **Spatial Experience (`M5`, `/api/research/codebook`, `/api/research/family-rescue`, `CameraPresetControls.tsx`):** Surface `138` BH-FDR codebook point-masses (`MIN_PRIVACY_SUPPORT=50`), `7×7` 6-family directional rescue/conflict cubes (`98` cells across `2` regimes), and ARIA/keyboard-accessible 3D camera presets across all 4 Three.js canvases.
- **Consequences:** All `v2.0.0-nexus` artifacts, `main` (`a379233`), `92` OOF arrays, and `6` competition submissions remain untouched; `nexus-v2.1` passes `28/28` pytest (`5/5` ML CI + `11/11` workbench CI), `tsc && vite build`, Vitest, and Playwright E2E cleanly. Phase 11 publication stays gated until after deadline + explicit user authorization.

---

## Clean-Room NEXUS Research Product ADRs (`N0`–`N6`: `ADR-019` – `ADR-023`)

> Note: `NEXUS_AGENTIC_PLAN.md` §12 provisionally referenced `ADR-016..020`. Because `ADR-016..018` are already assigned above, clean-room `nexus/` decisions continue sequentially at `ADR-019`–`ADR-023`.

## ADR-019: Repository Visibility & Competition Endgame Priority (N0-5)
- **Status:** Accepted / Participant Hold Until `2026-11-30 23:59 UTC`
- **Decision:** Keep all experimental branches non-public ahead of the competition deadline (`2026-11-30 23:59 UTC`); prioritize final submission verification (`submission.csv`, `submission_rank_blend.csv`) ahead of post-deadline N2 execution (`2026-12-01` recommended).

## ADR-020: Minimal Exposure & Protected-Path Guardrail (`N1-5`)
- **Status:** Accepted
- **Decision:** Only offline Stage N2+ Research scripts (`A1`) may read `playground-series-s6e11/**`, `oof/**`, and `reports/**` strictly read-only. Backend (`nexus/api/`), Frontend (`nexus/web/`), Mock (`nexus/mock/`), and Contracts (`nexus/contracts/`) remain completely decoupled from raw competition files and never import competition `src/**` or legacy `backend/**`. Enforced automatically via [nexus/tests/guard/test_protected_paths.py](../nexus/tests/guard/test_protected_paths.py).

## ADR-021: Clean-Room Scope & Phased Sequencing (`N0`–`N6`)
- **Status:** Accepted
- **Decision:** Build the clean-room read-only product strictly under `nexus/**`, `docs/nexus/**`, and `.github/workflows/nexus.yml`. Phases `N0` (autopsy) and `N1` (frozen Draft 2020-12 contracts, OpenAPI 3.1, design system + 2D mock prototype, guard/CI) run pre-freeze on mock data only; `N2`–`N6` execute post-freeze. MVP vertical slice locks to `T01`, `T07`, `T10`, `T12` plus transparent surrogate `/sim`.

## ADR-022: Two-Layer Architecture with Fail-Closed Structural Export Gate
- **Status:** Accepted
- **Decision:** Unlike legacy `v2.1` OLAP serving (where `163/435` `olap_segment_cubes` rows leaked `< 50` cell counts), clean-room `nexus/` places a hard structural gate ([nexus/research/export_gate.py](../nexus/research/export_gate.py)) between staging aggregates and servable bundles: Draft 2020-12 JSON Schema validation on `manifest.json` + all 20 table schemas, `K_MIN = 50` on all `cell` tables, `FORBIDDEN_KEYS = {"id", "row_id", "transaction_id", "index"}` (with bundle `discoveries.json` storing `discovery_id` and API mapping to `id`), SHA-256 hash checks, `6`-decimal precision caps, size limits, and causal-word lint.

## ADR-023: Clean-Room Dependency & OSI Licence Pinning (`N1-6`)
- **Status:** Accepted
- **Decision:** Pin Python dependencies (`Python 3.13.5`, `duckdb==2.0.1`, `fastapi==0.118.0`, `pydantic==2.12.0`, `jsonschema==4.25.1`, etc., all `MIT`/`BSD-3-Clause`/`Apache-2.0`) separately in [nexus/requirements.txt](../nexus/requirements.txt) without modifying root `requirements.txt`. Pin clean-room React `19` frontend toolchain (`react@19.3.1`, `react-dom@19.3.1`, `framer-motion@12.43.0`, `lucide-react@0.475.0`, `tailwindcss@4.3.5`, `vite@7.3.8`, `typescript@5.9.3`, `vitest@3.2.7`, `jsdom@26.1.0`, `@testing-library/react@16.3.3` — compatible with `@react-three/fiber` `9` / `@react-three/drei` `10` for N4b, 2D-only in N1) in [nexus/web/package.json](../nexus/web/package.json) verified single-React copy (`npm ls react`).
- **Licences:** All clean-room Python and Node packages verified OSI-approved (`MIT`, `BSD-3-Clause`, `Apache-2.0`, `ISC`); zero commercial template code copied.

## ADR-024: Pure ASGI Middleware for Body-Size Cap & Security Hardening (Wave-4)
- **Status:** Accepted
- **Context:** Wave-4 adversarial analysis (SEC-03) showed that `BaseHTTPMiddleware` (Starlette's default) cannot reliably cap chunked/streaming request bodies — it buffers the entire body before the middleware callback fires, and outer `ServerErrorMiddleware` bypasses middleware headers on unhandled `500` responses.
- **Decision:** Replace `BaseHTTPMiddleware` with a pure ASGI callable class `NexusSecurityMiddleware(app)` that wraps `scope["receive"]` with `capped_receive()` — counting streamed bytes chunk-by-chunk and raising `_PayloadTooLargeError` during body consumption so `413 PAYLOAD_TOO_LARGE` triggers before handler execution even when `Content-Length` is omitted or spoofed. Catch unhandled `Exception` inside `NexusSecurityMiddleware.__call__` (and omit Starlette's outer `@app.exception_handler(Exception)`) so `500 INTERNAL_ERROR` retains full security, CSP, cache, and CORS headers. Register `app.add_middleware(NexusSecurityMiddleware, ...)` *before* `app.add_middleware(CORSMiddleware, ...)` (Starlette LIFO executes `CORSMiddleware` outermost across `200/304/400/413/422/429/500`).
- **Consequences:** (1) Streaming cap enforces `max_request_bytes` cleanly on chunked requests; (2) CORS preflights short-circuit in outer `CORSMiddleware` (exempting allowed preflights from quota; disallowed-origin preflights return plain-text `400` without app headers); (3) ETag `304` short-circuit runs post-routing strictly on `200 GET/HEAD` so it never masks `404`/`422`/`500`; (4) Unhandled `500` errors carry full security and CORS headers.
- **Rejected alternatives:** `BaseHTTPMiddleware` with `max_body_size` (nonexistent in Starlette); `@app.exception_handler(Exception)` alone (mounts on outer `ServerErrorMiddleware`, stripping security/CORS headers).

## ADR-025: Strict JSON Parsing with NaN/Infinity & Duplicate-Key Rejection (Wave-4)
- **Status:** Accepted
- **Context:** Python's `json.loads()` accepts non-standard `NaN`/`Infinity`/`-Infinity` tokens and silently drops duplicate object keys (last-value wins). This allowed `NaN` schema-comparison bypasses in bundle gates and last-key-wins overwrites in HTTP POST payloads.
- **Decision:** Introduce `load_json_strict(text)` using `json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys)` across `export_gate.py`, `bundle_loader.py`, and HTTP POST validation (`_require_strict_json` on `/simulate` and `/report/export` -> `422 INVALID_JSON`). Replace `str(float)` precision checks with `Decimal(str(val))`.
- **Consequences:** Bundles and POST payloads containing `NaN`/`Infinity` or duplicate JSON object keys fail closed cleanly, and `Decimal`-based precision checking catches scientific-notation bypasses such as `1.234567e-05` (**11** decimal places `0.00001234567`, 7 significant digits) that previously slipped past exponential string checks.

## ADR-026: Epistemic Separation of Wave-4 SEC- Findings from DISC- Discoveries
- **Status:** Accepted
- **Context:** Wave-4 produced 12 infrastructure/AppSec findings (`SEC-01..SEC-12`) distinct from the 12 scientific fraud-pattern discoveries (`DISC-01..DISC-12`) in the epistemic registry.
- **Decision:** `SEC-` findings live exclusively in `docs/nexus/qa_security_audit.md` and never enter the `DISC-` registry or servable `discoveries.json` bundle. Enforced via `test_sec_ids_never_leak_into_bundle_content()` in `nexus/tests/security/test_web_honesty.py`.

## ADR-027: Zero-Dependency Lazy WebGL2 Spatial Engine for N4b & Bundle Budget Compliance
- **Status:** Accepted
- **Context:** Clean-room `N4b` requires 25% Visual Direction `01` spatial intelligence (landing topology, feature interaction constellation, and `10×10` risk terrain behind `2D: WebGL Safe` fallbacks) without regressing initial bundle size (`> 500 kB`) or breaking React `19.3.1` single-copy deduping / headless SwiftShader stability.
- **Decision:** Implement a self-contained lazy WebGL2 shader engine (`nexus/web/src/spatial/SpatialCanvases.tsx` + `SpatialFrame.tsx`, loaded via `React.lazy()` and isolated into a `9.18 kB` async chunk) paired with `mock-bundle` vendor splitting in `nexus/web/vite.config.ts` (`max JS chunk = 268.66 kB`, `0` warnings), automatic `WebGLErrorBoundary` + `detectWebGL2Support()` 2D SVG fallback, `2D: WebGL Safe` header toggle (`data-webgl-safe`), `Motion: reduced` frame-freeze synchronization, pointer orbit, and ARIA keyboard camera presets (`Isometric`, `Overhead`, `Side`, `Reset View`).
- **Consequences:** Delivers GPU-accelerated spatial 3D inspection cleanly in headless Chromium SwiftShader and desktop browsers with zero extra runtime npm dependencies, zero React-19 reconciler conflicts, and verified Playwright fallback parity across both 3D WebGL2 and `2D: WebGL Safe` SVG modes.
