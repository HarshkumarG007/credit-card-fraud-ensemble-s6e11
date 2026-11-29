# PRD — Product Requirements Document

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`) / **NEXUS // FRAUD INTELLIGENCE**
- **Status:** v4 · 2026-11-29 · Competition ML pipeline (`Phases 1–9`) + Stage A + Stage B NEXUS `v2.0.0-nexus` FROZEN (`nexus-workbench` `c2d506e`) + **NEXUS v2.1 Complete (`nexus-v2.1` `7cb9639`, M1–M5)**; Phase 11 publication pending post-deadline approval
- **Owner:** HarshkumarG007 (solo participant) · documentation maintained cleanly in `docs/`
- **Related:** [task.md](task.md) · [methodology.md](methodology.md) · [decisions.md](decisions.md) · [rules.md](rules.md) · [security.md](security.md)

---

## 1. Project overview

This project implements a validated, leak-free, reproducible tabular machine learning pipeline and Kaggle-ready notebook for **Kaggle Playground Series — Season 6, Episode 11: *Predicting Credit Card Fraud*** (`playground-series-s6e11`). The competition dataset is synthetic and inspired by *Credit Card Fraud Detection 2026* (`credit_card_fraud_2026.csv`); its feature distributions closely resemble—but are not identical to—the original source.

While real-world fraud operations select alert thresholds evaluated by Precision, Recall, F1, and alert capacity, **S6E11 scores raw predicted probabilities strictly on ROC-AUC**, where only global ranking order matters. Accordingly, all model and blend selection uses out-of-fold ROC-AUC on locked Stratified 5-Fold splits (`seed=42`), complemented by non-selecting imbalanced risk diagnostics (`PR-AUC`, `Brier Score`, `LogLoss`, and Precision/Recall/Confusion Matrices across operational alert tiers).

## 2. Problem statement

Given `699,960` labeled training rows (`24` features + target `is_fraud`) and `299,984` unlabeled test rows, predict calibrated fraud probabilities `is_fraud` ∈ [0, 1] for every test `id`. Public leaderboard scores reflect a portion of `test.csv`; the **private** leaderboard determines final standings after the `2026-11-30 23:59 UTC` deadline.

### Competition snapshot

| Item | Value | Source |
|---|---|---|
| Host / sponsor | Kaggle (host) · Google LLC (sponsor) | Kaggle overview page |
| Competition type | Playground prediction competition · Tabular, Binary ROC-AUC | Kaggle overview page |
| Submission format | CSV header `id,is_fraud`; one probability per test `id` (`299,984` rows) | Verified via `sample_submission.csv` |
| Deadline | `2026-11-30 23:59 UTC` (`2026-12-01 05:29 IST`) | Competition rules / local timezone |
| Limits | `10` submissions/day · `2` final submissions judged · team max `3` (competing solo) | Competition rules |
| Competition data | `train.csv` (`699,960 × 26`), `test.csv` (`299,984 × 25`), `sample_submission.csv` (`299,984 × 2`) · CC BY 4.0 | Verified locally |
| Target distribution | `11,689` positives (`1.6700%`), `688,271` negatives (`58.88:1` imbalance) | Verified via `train.csv` |
| External original data | `credit_card_fraud_2026.csv` (`20,000 × 26`, `1.6950%` fraud, CC0 Public Domain) | Verified in `playground-series-s6e11/External/` |

## 3. Objectives (business and technical)

**Portfolio & competition objectives**

- **B1.** Achieve competitive ranking on the Private LB via strict leak-free validation (observed Public LB peak: **`0.94960` / Rank `#1,700` Global**; latest submission **`0.94958`**).
- **B2.** Deliver a clean, reproducible, audited fraud-detection engineering repository (`HarshkumarG007/credit-card-fraud-ensemble-s6e11`) with CI verification, imbalanced risk diagnostics, and a self-contained Kaggle notebook.

**Technical objectives**

- **T1.** Maximize strict nested-CV OOF **ROC-AUC** on locked 5 folds (`StratifiedKFold(5, shuffle=True, random_state=42)` — ADR-0001 / ADR-001). **Outcome:** Progressed from `0.945729` baseline → **`0.949422` Slot 1** (`+0.003693`).
- **T2.** Never generate an unvalidated submission; enforce strict zero-leakage permutation invariance (`max |va1 - va2| = 0.00e+00`) and full schema assertions (`validate_submission()`).
- **T3.** Complete the end-to-end MUST path first (`M0`→`M1`→`M2`→`M6` + packaging), then iterate high-ROI multi-view features and 6-family model diversity (`LightGBM`, `XGBoost CUDA`, `CatBoost GPU`, `Spline-GAM LR`, `TabM PLE/PLR`, `PyTorch EntityGatedResMLP`).

**Non-goals (superseded in part by `ADR-017`)**

- Never optimize competition models by thresholded F1/accuracy or apply SMOTE/resampling (raw augmentation rejected at `-0.000220` CV).
- **Platform Extension (`ADR-017`, `ADR-018`):** Beyond the locked competition pipeline and frozen `v2.0.0-nexus` RC (`c2d506e`), NEXUS delivers:
  - **`v2.0.0-nexus` (`nexus-workbench`):** `8` Parquet/DuckDB cubes + SQLite metadata, `12`-record epistemic registry (`DISC-01..12`), `7` environments (`Env 00..06`), pickle-free surrogate + TreeSHAP, Docker `ReadonlyRootfs=true`, and global `/api/*` auth (`18/18` pytest).
  - **`nexus-v2.1` (`7cb9639`, Milestones 1–5):** Unifies **`22`** DuckDB/Parquet tables (retiring runtime SQLite/monolithic JSONs) and adds Env 07 **Experiment Autopsy Lab** (`64` normalized runs), **Constrained Counterfactual Recourse Solver** (`POST /api/counterfactual`) + `699,960`-row M2 discordance validation (`0.1656` 5% boundary), **Bivariate ALE & Distribution-Shift Stress Simulator** (`/api/research/robustness-ale`), optional Redis shared rate limiting & Prometheus `/api/metrics` + max-100 batch `/api/score/sweep`, **Codebook Point-Mass Inspector** (`138` BH-FDR records, `MIN_PRIVACY_SUPPORT=50`), **Six-Family Rescue Matrix** (`98` cells across `2` regimes), and **Accessible 3D Camera Presets** (`CameraPresetControls.tsx`).

## 4. Target users

| User | Need | Outcome delivered |
|---|---|---|
| Participant (HarshkumarG007) | Trustworthy CV signal, hardware-safe runs (`< 11.5 GB` RAM), ready-to-mark final slots | 45-model library + 3 verified submission CSVs |
| AI Assistant | Unambiguous contracts, zero-leakage rules, evidence-first docs | 12 synced governance docs (`TBD` tags resolved) |
| External Reviewers / Recruiters | Clear case study, reproducible tests, Kaggle portability | `README.md`, `tests/test_pipeline.py`, `notebooks/s6e11_final_pipeline.ipynb` |

## 5. User requirements — Verified Satisfied

- **UR-1.** Fast, comparable CV signal per hypothesis: every feature view and model family scored on identical 5 folds (`reports/*.json`).
- **UR-2.** Zero wasted quota from malformed CSVs: centralized `validate_submission()` in `src/utils.py`.
- **UR-3.** Persistent context continuity across sessions (`docs/memory.md`, `docs/decisions.md`).
- **UR-4.** Strict competition compliance (`docs/security.md`): original dataset used strictly as CC0 public out-of-dataset oracle (`ADR-0006` / `ADR-009`), raw competition CSVs excluded via `.gitignore`, public assets handle-redacted.
- **UR-5.** Reproducible final scoring (`src/ensemble.py`, `src/evaluate_imbalanced.py`, `notebooks/s6e11_final_pipeline.ipynb`).

## 6. Functional requirements

| ID | Requirement | Priority | Status & Evidence |
|---|---|---|---|
| FR-1 | Load and validate schema, IDs, target, shift, duplicates | Must | **Done** (`src/eda.py`, `tests/test_pipeline.py`: `D-01..D-06` pass) |
| FR-2 | Deterministic locked 5-fold CV splits | Must | **Done** (`src/utils.py::get_cv_splits()`, `seed=42`, `L-01..L-02` pass) |
| FR-3 | Train Level-1 models and persist aligned OOF/test arrays | Must | **Done** (`45` model pairs + `baseline_lgb` saved in `oof/*.npy`) |
| FR-4 | Generate schema-validated submissions (`id,is_fraud`) | Must | **Done** (`src/utils.py::validate_submission()`, `S-01..S-07` pass) |
| FR-5 | Experiment & submission tracking logs | Should | **Done** (`reports/*.json`, `docs/memory.md`, `docs/methodology.md`) |
| FR-6 | Leak-free multi-view feature engineering (`View B`–`View E`) | Should | **Done** (`src/build_view_*.py --verify` -> `0.00e+00` permutation diff) |
| FR-7 | Multi-family diversity on identical folds (`>= 2` families) | Should | **Done** (`6` distinct families: LightGBM, XGBoost, CatBoost, Spline-GAM, TabM, PyTorch NN) |
| FR-8 | Artifact-only nested-CV ensembling & calibration | Should | **Done** (`src/ensemble.py`, `src/calibrate_tabm.py`) |
| FR-9 | Final selection support & two diverse finalists | Must | **Done** (Slot 1 `submission.csv` `0.949422` + Slot 2 `submission_rank_blend.csv` `0.949371`) |
| FR-10 | End-to-end imbalanced risk audit, pytest verification, Kaggle packaging | Must | **Done** (`src/evaluate_imbalanced.py`, `tests/test_pipeline.py`, `notebooks/s6e11_final_pipeline.ipynb`) |

## 7. Non-functional requirements

| ID | Requirement | Target & Verified Reality |
|---|---|---|
| NFR-1 | Zero label/test leakage | All inner-OOF TEs and calibrators fit strictly per fold (`max \|va1 - va2\| = 0.00e+00`). |
| NFR-2 | Reproducibility | Fixed seeds (`42, 2026, 777`), locked splits, deterministic meta-reconstruction in `src/evaluate_imbalanced.py` (`ROC-AUC = 0.949422`). |
| NFR-3 | Hardware & runtime fit | Windows host (`24` logical CPUs, `15.73 GiB` RAM, `NVIDIA GeForce RTX 4060 Laptop GPU` `8188 MiB`). Guardrail: `1` GPU worker + `10` CPU threads, `< 11.5 GiB` RAM via `float32`/`int8` + `gc.collect()`. |
| NFR-4 | Competition compliance | Read-only `playground-series-s6e11/`, zero raw CSV commits, public handle redacted (`assets/kaggle_leaderboard.png`). |
| NFR-5 | Maintainability | Shared `src/utils.py`, automated `pytest` gate (`9/9` locally; `5/5` CI-safe). |

## 8. Scope and milestones achieved

All competition `Must`/`Should`/`Could` scope, Stage A 12-track excavation, frozen Stage B `v2.0.0-nexus` RC (`c2d506e`), and **NEXUS v2.1 Milestones 1–5 (`7cb9639` on `nexus-v2.1`)** are implemented and verified. Only post-deadline Private LB retrospective (`M6-6`) and authorized **Phase 11 publication** of `v2.0.0-nexus` remain pending after `2026-11-30 23:59 UTC`.

## 9. Success metrics & verified attainment

| Metric | Target | Verified Attainment |
|---|---|---|
| Submission validity | 100% pass `validate_submission()` | **100%** across all `6` CSVs in `submissions/` |
| Primary CV ROC-AUC | Beat baseline (`0.945729`) cleanly | **`0.949422`** (`F1_Pruned_r0999_RankLogit_C0.10`, `+0.003693` lift) |
| Best Single Model AUC | Beat baseline cleanly | **`0.948878`** (`lgb_vd_3seed`, `mean=0.948952 ± 0.003376`) |
| Imbalanced PR-AUC | Report alongside AUC | **`0.526712`** (`31.54x` prior `0.016700`, `Brier=0.010799`, `LogLoss=0.044623`) |
| Public LB Alignment | Close CV–LB parity | **`0.94960` Best (`#1,700`)** / **`0.94958` Latest** (tight positive transfer from `0.949416` / `0.949422`) |
| Final Slots Ready | Choice A (best OOF) + Choice B (non-neg hedge) | `submission.csv` (`0.949422`) & `submission_rank_blend.csv` (`0.949371`, `r=0.999283`) |
| NEXUS v2.1 Verification | All pytest, CI-safe, UI & E2E gates green | **`28/28` pytest** (`5/5` ML CI + `11/11` workbench CI), `tsc && vite build` (`2,969` modules), Vitest `1/1`, Playwright Desktop + Mobile PASS |

## 10. Constraints and verified assumptions

| ID | Constraint / Assumption | Verification Outcome |
|---|---|---|
| C1 | Deadline `2026-11-30 23:59 UTC` (`2026-12-01 05:29 IST`) | Artifacts locked and validated well ahead of deadline |
| C2 | `10` subs/day max, `2` final slots judged | Participant uploads & marks two recommended finals on Kaggle UI |
| C3 | Solo account, no private code/data sharing | Enforced; public GitHub repo contains zero competition/external CSVs |
| C4–C6 | CC BY 4.0 comp data; CC0 external dataset; OSI licenses | Verified in [data_card.md](data_card.md) and [security.md](security.md) |
| A1–A4 | Schema parity, disjoint IDs, flat `id` target rate (`1.587%–1.734%`), zero shift | All confirmed in `src/eda.py` (`Adv AUC=0.500631`) |

## 11. Risks & final status

| ID | Risk | Final Status |
|---|---|---|
| R1 | Label leakage | **Mitigated & Tested** — `max \|va1 - va2\| = 0.00e+00`; permutation null `std < 0.35` |
| R2 | CV–LB shake-up | **Mitigated** — `Adv AUC = 0.500631`, Public LB `0.94958–0.94960`, Slot 2 non-negative hedge (`0.949371`) + Safe blend (`0.949131`) |
| R3 | Deadline slip | **Closed** — All modeling, testing, and packaging complete |
| R4 | Hardware/RAM overflow | **Closed** — Strict `1 GPU + 10 CPU threads`, `float32`, `gc.collect()` within `< 11.5 GiB` |
| R5–R7 | Rule breach, blend overfit, invalid CSV | **Closed** — Pruned `r<=0.999` + `C=0.10` nested CV + automated pytest submission gate |

## 12. Maintenance

Updated across Phases 1–9 (`3a864bc`), frozen `v2.0.0-nexus` RC (`c2d506e` on `nexus-workbench`), and **NEXUS v2.1 Milestones 1–5** (`7cb9639` on `nexus-v2.1`). Competition Private LB scoring (`task.md M6-6`) and authorized Phase 11 publication (`docs/phase11_publication_checklist.md`) execute after `2026-11-30 23:59 UTC`.
