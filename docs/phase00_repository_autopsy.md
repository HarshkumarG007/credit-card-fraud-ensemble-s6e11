# Phase 00 — Repository Autopsy & Technical Debt Report

- **Project:** Kaggle Playground Series S6E11 (*Predicting Credit Card Fraud*) -> Target Platform: **NEXUS // FRAUD INTELLIGENCE**
- **Audit Scope:** `src/`, `backend/`, `frontend/`, `tests/`, `reports/`, `notebooks/`, `docs/`, `.github/workflows/ci.yml`, `requirements.txt`, `pyproject.toml`, `.gitignore`
- **Audit Date:** `2026-11-29`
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
