# Phase 00 — Repository Autopsy & Technical Debt Report

- **Project:** Kaggle Playground Series S6E11 (*Predicting Credit Card Fraud*) -> Target Platform: **NEXUS // FRAUD INTELLIGENCE**
- **Audit Scope:** `src/`, `backend/`, `frontend/`, `tests/`, `reports/`, `notebooks/`, `docs/`, `.github/workflows/ci.yml`, `requirements.txt`, `pyproject.toml`, `.gitignore`
- **Audit Date:** `2026-11-29`
- **Status:** v2 · 2026-11-29 · ARCHIVED (all bugs and gaps resolved; NEXUS v2.0.0 and v2.1 complete)
- **Baseline Git State:** `HEAD` at `741791f` (with verified Stage A + Stage B additions tracked cleanly in working tree prior to NEXUS Phase 02)

---

## 1. Executive Audit Verdict

The underlying tabular ML pipeline and Stage A/B foundation are **scientifically sound, strictly leakage-free, and reproducibly verified (`13/13` pytest, `tsc && vite build`, `1/1` Vitest, `0` privacy leaks)**—making it a rock-solid engine underneath NEXUS.  
However, line-by-line inspection against the **NEXUS // FRAUD INTELLIGENCE** specification (`ADR-017` upgrade) uncovered **2 silent functional bugs**, **4 architectural/stack gaps**, and **6 visual/UX gaps** that must be systematically resolved across Phases 02–06.

---

## 2. Verified Baseline Assets & Protected Competition Artifacts

| Layer | Verified Inventory & Status | Source Evidence |
|---|---|---|
| **Competition Data Vault** | `699,960` train, `299,984` test, `20,000` orig (`0` missing, `0` 24-col dups); strictly read-only & `.gitignore`d | [data_card.md](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/docs/data_card.md), `test_raw_dataset_schema_and_counts` |
| **Frozen Level-1 & Sub Vault** | `92` `.npy` arrays (`oof/`), `6` verified submission CSVs (`submissions/`); **100% immutable** | [ensemble.py](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/src/ensemble.py), [audit_stage_ab](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/docs/testing.md) |
| **Slot 1 Benchmark Model** | `F1_Pruned_r0999_RankLogit_C0.10`: `0.949422` OOF ROC-AUC, `0.94960` peak Public LB, `0.526712` PR-AUC, `0.010799` Brier | [final_imbalanced_diagnostics.json](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/final_imbalanced_diagnostics.json) |
| **Stage A 12-Track Engine** | `src/research/*.py` + [deep_excavation.py](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/src/deep_excavation.py) (`536.73s`, `<= 0.40 GiB` RSS); exact closed-form Haldane-Anscombe GLMs; `6` PNG charts (`excavation_01..06.png`) | [deep_eda_report.md](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/deep_eda_report.md), [statistical_tests.json](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/reports/statistical_tests.json) |
| **Surrogate Bundle (No Pickle)** | `0.80 LightGBM + 0.20 Spline-GAM` (`0.948053` OOF ROC-AUC, `Spearman r = 0.982247` vs Slot 1); Cox-de Boor B-spline exact parity `< 1e-10` | [surrogate_scorer.py](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/backend/surrogate_scorer.py), [test_workbench.py](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/tests/test_workbench.py) |
| **Security & Handle Hygiene** | `0` occurrences of redacted handle across `src/`, `backend/`, `frontend/src/`, `docs/`, `reports/`, `tests/`, `notebooks/`, `README.md` | Verified automated scan |

---

## 3. Critical Technical Debt & Functional Bugs Found

### Bug #1 — Silent Schema Mismatch on `POST /api/simulate-threshold` (Severity: High)
- **Root Cause:** [DecisionView.tsx](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/frontend/src/views/DecisionView.tsx#L43-L46) dispatches `{ alert_rate_pct, avg_investigation_cost_usd, recovery_rate }`, while [ThresholdSimulationRequest](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/backend/schemas.py#L87-L90) expects `{ alert_rate_pct, avg_fraud_loss_usd, manual_review_cost_usd }`.
- **Impact:** Because Pydantic v2 silently ignores unknown extra keys by default (`extra="ignore"`), [main.py](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/backend/main.py#L174-L176) computed `tp * 165.0` and `alerts * 4.5` while ignoring both UI cost and recovery sliders. Moreover, it bypassed actual dataset `fraud_dollars_captured`!
- **Why Tests Missed It:** [test_workbench.py](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/tests/test_workbench.py#L90-L92) tested the backend schema keys directly while [App.test.tsx](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/frontend/src/App.test.tsx) mocked `api.simulateThreshold`.
- **Fix for Phase 03:** Unify contract (`alert_rate_pct`, `manual_review_cost_usd`, `recovery_rate`, `extra="forbid"`) using true dataset `fraud_dollars_captured * recovery_rate` (plus optional custom override) and add full contract round-trip tests.

### Bug #2 — Category Literal Drift in `backend/schemas.py` (Severity: Medium)
- **Root Cause:** [schemas.py](file:///c:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/backend/schemas.py#L25-L34) defines `DeviceTypeLiteral = ["Android Phone", "iPhone", "POS Terminal", "Windows PC", "MacBook", "iPad / Tablet", "ATM Terminal", "Linux Desktop"]`, whereas the actual dataset/surrogate `cat_levels["device_type"]` is `["ATM Machine", "Android Phone", "Mac", "POS Terminal", "Smart Watch", "Tablet", "Windows PC", "iPhone"]`.
- **Impact:** Meanwhile, `merchant_category` and `device_type` fell back to unconstrained `str`, weakening API boundary validation.
- **Fix for Phase 03:** Synchronize all `Literal[...]` enums strictly against `surrogate_meta.json` `cat_levels` and bind `DeviceTypeLiteral` & `MerchantCategoryLiteral` onto `TransactionSimulationInput`.

### Gap #3 — Backend Storage & Missing Compute/Export Layer vs. NEXUS Target
- **Current Environment Audit:** `polars` (`True`), `pyarrow` (`True`), `fastapi` (`True`), `shap` (`True`); **`duckdb` (`False`)**, **`playwright` (`False`)**.
- **Gap:** Current storage uses SQLite + monolithic `deep_excavation.json`. There is no Parquet/DuckDB analytical cube layer, no `/api/research/query` slice endpoint, no Model Registry comparison API for pairwise disagreement coordinates, and no `/api/export/{discovery_id,report}` endpoint (JSON/Markdown/CSV).

### Gap #4 — Frontend Visual Experience & Interactive Discovery Gaps vs. NEXUS Target
- **Current Bundle Size:** Single `653.40 kB` JS bundle (`vite build` chunk-size warning); zero route/scene lazy-loading (`React.lazy`).
- **Missing NEXUS Capabilities:**
  1. **No 3D Intelligence Core or WebGL/GLSL Shaders:** `three`, `@react-three/fiber`, `@react-three/drei`, `framer-motion`, `gsap` are not installed.
  2. **No Discovery Investigation Pages / Epistemic Classification:** `discovery_registry.json` currently uses string variants (`"Confirmed..."`, `"Rejected..."`) instead of clean machine-readable states (`Validated`, `Exploratory`, `Rejected`, `Inconclusive`) alongside drill-down investigation views, Bookmarking, Side-by-Side Comparison, and Research Report Export.
  3. **No Secondary Light Mode or Accessibility Reduced-Motion Switch:** Current UI is fixed dark-only without `@prefers-reduced-motion` / manual GPU fallback toggle.
  4. **No Plotly Scientific Charting Layer or Live Playwright E2E Suite:** Live Chrome DevTools verification failed due to missing `DevToolsActivePort`; headless Playwright tests will verify real DOM + WebGL fallback + responsiveness without relying on an open desktop Chrome debug flag.

---

## 4. Environment Inventory & Dependency Readiness

| Component | Current Status | Action Required for Phase 02–05 |
|---|---|---|
| Python Analytics (`numpy`, `pandas`, `polars`, `pyarrow`, `scipy`, `shap`, `lightgbm`, `fastapi`) | **Installed & Verified** | Keep pinned in `requirements.txt` |
| Analytical Query Engine (`duckdb`) | **Not Installed** (`False`) | Install `duckdb>=1.1.0` cleanly |
| E2E Browser Testing (`playwright`) | **Not Installed** (`False`) | Install `playwright` (optional Chromium binary or headless browser check) |
| Frontend 3D + Animation + Plotly (`three`, `@react-three/fiber`, `@react-three/drei`, `framer-motion`, `gsap`, `plotly.js`) | **Not Installed** | Add cleanly to `frontend/package.json` with lazy-loaded 3D chunks |
| Container Packaging (`Dockerfile`, `docker-compose.yml`) | **Not Present** | Add reproducible multi-service local Docker setup in Phase 06 |

---

## 5. Phase 00 Exit Gate Status

- [x] Inspected governance specs (`decisions.md`, `PRD.md`, `design.md`, `security.md`, `rules.md`, `testing.md`, `task.md`, `memory.md`), backend (`main.py`, `db.py`, `schemas.py`, `surrogate_scorer.py`), tests, CI, and dependencies.
- [x] Verified competition vault immutability (`92` OOFs, `6` submissions, `0` handle leaks).
- [x] Logged concrete bugs (`simulate-threshold` mismatch, `DeviceTypeLiteral` drift) and stack gaps before writing NEXUS application code.

---

## 6. Resolution Status — All Issues Closed

All bugs and architectural gaps identified in this audit have been resolved. This section maps each finding to its verified fix.

### Bug #1 — `POST /api/simulate-threshold` Schema Mismatch → **FIXED (Phase 03)**

- **Resolution:** `ThresholdSimulationRequest` schema unified to `alert_rate_pct`, `manual_review_cost_usd`, `recovery_rate` with `extra="forbid"`. Cost math now uses actual `fraud_dollars_captured * recovery_rate` from dataset rather than hardcoded constants. `extra="forbid"` ensures unknown keys raise a `422` immediately.
- **Verification:** `test_workbench.py` — full contract round-trip test passes; 422-rejection test for forbidden extra keys passes.

### Bug #2 — `DeviceTypeLiteral` Drift in `backend/schemas.py` → **FIXED (Phase 03)**

- **Resolution:** All `Literal[...]` enums in `schemas.py` synchronized strictly against `surrogate_meta.json` `cat_levels`. `DeviceTypeLiteral` and `MerchantCategoryLiteral` are now bound directly onto `TransactionSimulationInput`. Any value outside the canonical set raises a `422`.
- **Verification:** `test_workbench.py` — 422 rejection tests for all out-of-literal device type and merchant category values pass.

### Gap #3 — DuckDB Analytical Layer Missing → **RESOLVED (v2.0.0 → v2.1)**

- **Resolution:** DuckDB installed and integrated as the unified read-only analytical query engine (`read_only=True`). All OLAP, Autopsy, ALE/Stress, Codebook, and Rescue routes serve exclusively via DuckDB over Parquet cubes — zero raw competition CSV access or monolithic JSON runtime reads from `backend/`.
  - `v2.0.0` (`c2d506e`): `8` Parquet/DuckDB cubes + `workbench.db` SQLite metadata + `reports/deep_excavation.json`.
  - `v2.1` (`7cb9639`): `22` Parquet/DuckDB analytical tables (`8` -> `14` M1 unified -> `16` M2 -> `18` M3 -> `22` M5), retiring runtime SQLite & monolithic JSON reads cleanly.
- **Verification:** `test_workbench.py` — DuckDB read-only query, schema, and aggregate-only enforcement verified across `19` workbench tests.

### Gap #4 — Frontend Visual / UX Gaps → **FULLY RESOLVED (Phases 04–06, v2.0.0 → v2.1 M1–M5)**

- **Resolution:**
  - **3D Canvases:** Three.js, `@react-three/fiber`, and `@react-three/drei` installed; lazy-loaded 3D scenes for Env 01–06 Command Center (spatial intelligence panels). Accessible camera preset controls added in v2.1.
  - **Charting:** Plotly (scientific/statistical charts) and Recharts (dashboard KPIs) installed and integrated.
  - **Animation:** Framer Motion and GSAP installed; all motion gated behind `@prefers-reduced-motion` / `Reduced Motion` accessibility toggle.
  - **Code Splitting:** Lazy `React.lazy` route and scene splitting eliminates original 653 kB monolithic bundle warning.
  - **Discovery System:** Full Discovery Investigation, Side-by-Side Comparison, and Export pages implemented with machine-readable `Validated / Exploratory / Rejected / Inconclusive` epistemic states.
  - **Themes:** Dual Dark / Light themes implemented; default Dark, with persistent toggle.
  - **Accessibility:** `Reduced Motion`, `2D: WebGL Safe` mode, and mobile responsiveness (390×844) verified in Playwright E2E.
- **Verification:** `npm --prefix frontend run build && npm --prefix frontend test` and `python tests/e2e_nexus_playwright.py` — 0 console errors, 0 page errors, 0 HTTP errors across desktop (1440×900) and mobile (390×844).

---

> [!NOTE]
> This document is preserved as an architectural audit record. For current state, see [architecture.md](architecture.md), [testing.md](testing.md), and [v21_release_notes.md](v21_release_notes.md).
