# NEXUS // FRAUD INTELLIGENCE v2.1
## Research Intelligence Platform Release Notes

**Branch:** `nexus-v2.1` · **Code Complete Commit:** `7cb9639` (+ synchronized `docs/`) · **Date:** `2026-11-29`

---

## 1. Overview

**NEXUS v2.1** is the next-generation Research Intelligence Platform built on the independent `nexus-v2.1` branch, extending the frozen `v2.0.0-nexus` (`c2d506e`) competition release candidate without altering it. Developed across **five verified milestones** (`a2c7324` → `7cb9639`), v2.1 transitions NEXUS from static research reporting to interactive experiment autopsies, policy-constrained counterfactual sensitivity simulation, formal robustness/interactions analysis, scalable multi-worker serving, and accessible 3D spatial exploration.

`v2.0.0-nexus` (`c2d506e` on `nexus-workbench`, annotated tag `b9775292ffaa0949af87bb9363e79da25bd6a3fa`) remains **100% frozen** alongside `main` (`a379233`), `92` aligned OOF/test arrays (`oof/*.npy`), and `6` competition submissions (`submissions/*.csv`).

---

## 2. What's New by Milestone

### M1 — Research Intelligence (`a2c7324`)

- **DuckDB / Parquet Unification (`src/research/build_nexus_v21_olap.py`):** Expanded Parquet/DuckDB storage from `8` core cubes to **`14`** unified analytical tables (migrating ensembles, archetypes, error subgroups, track sections, and analytical scalars out of runtime SQLite and monolithic `deep_excavation.json`).
- **Experiment Autopsy Lab (`Env 07`, `ExperimentAutopsyView.tsx`):** Normalizes `64` experiment runs (`24` `5fold_oof`, `35` `fold0_probe`, `5` `cross_domain_transfer`) and `20` residual log-loss subgroups into a structured `Hypothesis → Delta → Evidence → Decision` ledger, surfacing both promoted wins and rejected negative ablations (`aug_orig_20k_append -0.000220`, `+GroupB_risk_interactions -0.000371`, `sparse_ohe_lr 0.937965`).
- **Constrained Counterfactual Recourse Solver (`backend/recourse_solver.py`):** Vectorized beam search over domain-valid discrete edits scored through `SurrogateEngine` (`0.80 LightGBM + 0.20 Spline-GAM`, `0.948053` OOF ROC-AUC). Enforces `HARD_IMMUTABLE_FEATURES` (`customer_age`, `card_age_months`, `prior_disputes`, `is_ai_generated_scam_attempt`), caller-supplied `locked_features`, and monotonic authentication step-up (`AUTH_SECURITY_RANK`, never downgrading `auth_method`).

### M2 — Scientific Validation (`168abd9`)

- **Full-OOF Discordance & Recourse Validation (`src/research/validate_counterfactuals.py`):** Quantifies `699,960`-row Surrogate-vs-Slot-1 approximation residuals (`spearman_rho = 0.982247`, `pearson_r = 0.987695`, `mae = 0.002988`), deriving empirical local safety targets: **`0.1656`** keeps `P(Slot1 >= 0.26817) <= 5%` within its local `±0.015` probability band (`0.1815` for `<= 10%`).
- **120-Profile Cohort Benchmarks:** Across `4` policy regimes, achieves `100.0%` feasibility (`CI [96.9%, 100.0%]`) with **`0` immutable violations** and **`0` security downgrades**; under conservative target `0.1656`, mean edits = `1.058`, unanimous 5/5-fold agreement = `90.83%`, and `conservative_margin_safe` = `85.0%`.
- **Epistemic Guard:** Local safety bounds apply to the evaluated score region only and carry an explicit non-causal warning (`NOT a causal real-world intervention guarantee`).

### M3 — Research Visualization (`efc4dc1`)

- **Second-Order Bivariate ALE Surfaces (`Env 04`):** Centered Apley-Zhu 2nd-order log-odds interaction surfaces over `8×8` quantile grids across `4` pairs (`mrs_x_vel`, `amt_x_mrs`, `vel_x_hrs`, `dist_x_vel`) on `20,000` Fold-0 held-out samples, flagging sparse off-manifold cells (`cell_count < 10`, `has_support = False`). Strictly non-causal.
- **Distribution-Shift Stress Simulator (`Env 03`):** Evaluates `5` synthetic perturbations across `50,000` Fold-0 rows (`seed=42`, `3` surrogate families): `mrs_inflation` (`+0..+20 MRS pts`), `velocity_burst` (`1.00x..2.50x`), `ticket_inflation` (`1.0x..4.0x`), `flag_evasion` (`0%..100%` VPN/IP flag masking on fraud cases: `Surrogate_Blend` ROC-AUC `0.951196 → 0.940881`, `Δ -0.010315`; PR-AUC `0.525542 → 0.439337`, `Δ -0.086205`; ECE-15 `0.000931 → 0.001478`), and `regime_mix_shift` (`Vel=0` proportion surge to `65%`). Labeled explicitly as synthetic stress, not observed real-world shift.
- **Side-by-Side Experiment Comparison (`GET /api/experiments/compare`):** Emits an automatic `scope_mismatch_warning` whenever Fold-0 probes (`fold0_probe`) and 5-fold OOF runs (`5fold_oof`) are compared side by side.

### M4 — Production Intelligence (`0c4295c`)

- **Optional Shared Redis Sliding-Window Limiter (`backend/rate_limit.py`):** Activated via `NEXUS_REDIS_URL` using stdlib RESP2 TCP/TLS sorted sets for shared multi-worker rate limiting (`redis-shared`), with deterministic failover (`NEXUS_REDIS_FAIL_CLOSED=0` -> in-memory fallback, `1` -> fail-closed `429`).
- **Prometheus Telemetry (`GET /api/metrics`, `backend/telemetry.py`):** Exposes bounded-cardinality route counters, duration histograms, rate-limit decisions, auth rejections, and surrogate sweep totals (zero transaction-level labels; protected when `NEXUS_API_KEY` is active).
- **Vectorized Batch Sweep (`POST /api/score/sweep`):** Scores up to **100** synthetic scenarios per call (`11` scenarios in Env 06 UI sweep) with per-fold uncertainty (`fold_min_prob`, `fold_max_prob`, `fold_std`) and `is_surrogate_simulation: true`.
- **Multi-Worker Uvicorn Verified:** Tested live across 2 concurrent Uvicorn workers with Docker Compose `NEXUS_WORKERS` & optional `redis` `--profile scaled`.

### M5 — Spatial Experience (`7cb9639`)

- **Codebook Point-Mass Inspector (`Env 03`):** Audits `9` numeric/integer features × top-20 canonical values (`138` point-mass records, `MIN_PRIVACY_SUPPORT = 50`, Wilson 95% CIs, BH-FDR 2×2 χ² tests where `40/138` retain `q < 0.05`). Confirms `velocity_score = 0.0` (`48,499` rows, `6.9288%` share, `0.0392%` fraud, `q = 5.19e-184`) as `Exact Zero Safe-Harbor`, `cvv_retry_count = 0` (`642,088` rows, `91.7321%`, `0.93%` fraud) as `Neutral Codebook Point-Mass`, and `cvv_retry_count = 2` (`1,905` rows, `0.2722%`, `41.7323%` fraud vs `16.14%` orig) as `Canonical Integer Anchor`. Note: peak RSS reached `~11.9 GiB` during full-OOF script execution (`compute_family_and_codebook.py`), slightly above the `11.5 GiB` pipeline ceiling—monitor / insert intermediate `gc.collect()` calls if re-running offline.
- **Six-Family Rescue/Conflict Matrix (`Env 05`):** Computes full `699,960`-row `7×7` pairwise rescue, FP-clearing, Spearman correlation, residual correlation, and 50/50 rank-blend AUC delta (`98` cells × `12` coverage summaries across `top_1_44_pct` and `top_1_00_pct`). At F1-optimal queue (`10,091` alerts), `Neural-Emb` delivers **`113` unique solo TPs**, `287` rescues vs LightGBM, and `921` cleared LGB FPs; all 6 families in union capture **`6,181` TPs (`52.88%` recall)** vs `46.46%–47.79%` individually.
- **Accessible 3D Camera Presets (`CameraPresetControls.tsx`):** Unified `role="toolbar"`, `aria-pressed`, `aria-live="polite"`, keyboard shortcuts (`[1–4]`, `R`, `+`/`-`, Arrow keys), `reduced` instant-snap and `safe-2d` fallback across all 4 Three.js canvases.
- **Docker Smoke CI Job:** Added `docker-smoke` verification in `.github/workflows/ci.yml`.

---

## 3. Scientific Integrity Principles Enforced

1. **Non-Causal ALE & Counterfactual Interpretation:** Both Bivariate ALE surfaces and counterfactual paths describe surrogate prediction geometry over synthetic inputs—never real-world causal guarantees.
2. **Hard Immutability & Security Monotonicity:** Demographic/account history and scam-flag features remain locked; `auth_method` never steps downward.
3. **Empirical Discordance Bound:** Threshold `0.1656` is empirically calibrated to `P(Slot1 >= 0.26817) <= 5%` inside its local band on `699,960` OOF rows, not claimed as a universal safety proof.
4. **Synthetic Stress Boundary:** Stress simulator curves measure artificial Fold-0 perturbations—never observed production shift.
5. **Privacy Floor (`MIN_PRIVACY_SUPPORT = 50`):** Zero raw CSV rows exposed; codebook aggregates suppress `< 50`-transaction groups.
6. **Surrogate Simulation Labeling:** Single, sweep, and counterfactual inference responses enforce `"is_surrogate_simulation": true` and `[Synthetic Simulation]` framing.
7. **Epistemic Conservatism:** `DISC-10/11` remain `Exploratory`, `DISC-02/03/09` remain `Rejected`, and `DISC-12` remains `Inconclusive`.

---

## 4. Verification Summary (`nexus-v2.1` @ `7cb9639`)

| Gate | Command | Verified Result |
|---|---|---|
| Full Python Suite | `python -m pytest -v tests/test_pipeline.py tests/test_workbench.py` | **28/28 passed** (`20.83s`) |
| CI-Safe ML Gate | `python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py` | **5/5 passed** (`4.28s`) |
| CI-Safe Workbench Gate | `python -m pytest -v -m "not requires_workbench_artifacts" tests/test_workbench.py` | **11/11 passed** (`5.92s`) |
| TypeScript & Vite Build | `npm --prefix frontend run build` | **Clean** — `2,969` modules, `CameraPresetControls` lazy-split |
| React UI Unit Suite | `npm --prefix frontend test` | **1/1 passed** |
| Playwright Chromium E2E | `python tests/e2e_nexus_playwright.py` | **PASS** — desktop `1440×900` & mobile `390×844` (`0` errors) |

---

## 5. New & Extended API Surface (v2.1)

| Method | Path | Milestone | Purpose |
|---|---|---|---|
| `GET` | `/api/experiments` | M1 | Query 64 normalized experiment autopsy records & 20 residual audit subgroups |
| `POST` | `/api/counterfactual` | M1–M2 | Policy-constrained counterfactual beam search with 5-fold uncertainty |
| `GET` | `/api/counterfactual/validation` | M2 | `699,960`-row Surrogate-vs-Slot-1 fidelity, `0.1656` bound & 120-profile benchmarks |
| `GET` | `/api/experiments/compare` | M3 | Side-by-side comparison (`2–6` runs) with `scope_mismatch_warning` |
| `GET` | `/api/research/robustness-ale` | M3 | `4` Bivariate ALE surfaces + `5` synthetic stress scenarios |
| `GET` | `/api/metrics` | M4 | Prometheus `0.0.4` telemetry exposition (auth-protected when key set) |
| `POST` | `/api/score/sweep` | M4 | Vectorized batch surrogate sensitivity sweep (max `100` scenarios) |
| `GET` | `/api/research/codebook` | M5 | `9` feature summaries + `138` BH-FDR point-mass spikes (`MIN_PRIVACY_SUPPORT=50`) |
| `GET` | `/api/research/family-rescue` | M5 | `98`-cell `7×7` directional rescue/conflict matrix + `12` coverage summaries |

---

## 6. Breaking Changes

**None.** All `v2.0.0-nexus` API routes and contracts remain backwards-compatible, while `v2.0.0-nexus` itself stays frozen on `nexus-workbench` (`c2d506e`).

---

## 7. Phase 11 — v2.0.0 Publication (PENDING)

Phase 11 remains gated until after the Kaggle deadline (`2026-11-30 23:59 UTC` / `2026-12-01 05:29 IST`) and explicit user authorization. See [phase11_publication_checklist.md](phase11_publication_checklist.md) for exact verification commands covering `v2.0.0-nexus` (`c2d506e`) and `artifacts/nexus-workbench-release.zip` (`2,838,610` bytes, SHA-256 `239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b`).

---

## 8. Platform Evolution Footprint

| Dimension | `v2.0.0-nexus` (`c2d506e`) | `nexus-v2.1` (`7cb9639`) | Delta |
|---|---|---|---|
| Parquet cubes & DuckDB tables | `8` cubes (+ SQLite `workbench.db`) | **`22`** unified Parquet/DuckDB tables | **`+14`** |
| Runtime monolithic JSON / SQLite reads | `workbench.db` + `deep_excavation.json` | **0** (100% read-only DuckDB) | Retired |
| Automated pytest assertions | `18/18` (`5` ML CI + `5` WB CI) | **`28/28`** (`5` ML CI + `11` WB CI) | **`+10`** |
| Frontend spatial environments | `Env 00–06` (`7`) | **`Env 00–07`** (`8`) | **`+1`** |
| Three.js canvases with ARIA camera presets | `0` | **`4`** (all scenes) | **`+4`** |
| Discovery registry records | `12` (`DISC-01..12`) | `12` (`DISC-01..12`) | Unchanged |
