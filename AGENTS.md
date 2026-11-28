# AGENTS.md — NEXUS Engineering Constitution

Persistent engineering constitution and architectural governance rules for **NEXUS // FRAUD INTELLIGENCE** (`credit-card-fraud-ensemble-s6e11`). All automated coding agents and contributors operating in this repository MUST adhere to these standards.

---

## 1. Three-Layer Architecture Boundary (Strict Separation of Concerns)

The repository houses three coordinated layers that MUST remain strictly decoupled:

| Layer | Paths | Authority & Responsibilities | Forbidden Coupling |
|---|---|---|---|
| **NEXUS RESEARCH** (Scientific Truth) | `src/`, `src/research/`, `reports/`, `notebooks/` | Locked Stratified 5-Fold CV (`seed=42`), leak-free feature engineering (`Views B–E`), 45-model training & stacking (`0.949422`), 12-track excavation, BH-FDR hypothesis testing, 4-tier epistemic registry (`DISC-01..12`) | MUST NOT alter `playground-series-s6e11/` or import web framework code |
| **NEXUS INTELLIGENCE** (Analytical Serving) | `backend/`, `artifacts/` | Read-only DuckDB (`workbench.duckdb`, `read_only=True`) over `8` Parquet OLAP cubes (`artifacts/parquet/`), read-only SQLite metadata (`?mode=ro`), Pydantic v2 `extra="forbid"` schemas, pickle-free `SurrogateEngine`, HTTP security headers, rate-limit & auth gates | MUST NOT open competition CSVs (`train.csv`, `test.csv`), expose raw rows, deserialize `.pkl`/`.joblib`, or embed UI logic |
| **NEXUS EXPERIENCE** (Spatial UI) | `frontend/` | Visual Direction `01` (`65%` enterprise intelligence / `25%` WebGL spatial intelligence / `10%` restrained motion), separated `Env 00` Landing vs `Env 01..06` Command Center, lazy Three.js/R3F scenes, exact 2D `Plotly`/`Recharts`, Dark/Light themes, `2D: WebGL Safe` & `Reduced Motion` accessibility | MUST NOT fabricate metrics, hardcode unverified statistics pretending to come from APIs, fetch external font CDNs at runtime, or add decorative animations/purple-gradient AI boilerplate |

---

## 2. Core Engineering & Scientific Integrity Rules

1. **Immutability Guardrail:** Never modify, overwrite, or delete `playground-series-s6e11/` competition CSVs, `oof/*.npy` (`92` aligned arrays), or `submissions/*.csv` (`6` CSVs).
2. **Zero-Leakage Standard:** Target encodings, quantile bins, scalers, calibrators, and stacking weights MUST fit strictly inside training folds (`max |va1 - va2| = 0.00e+00` permutation invariance).
3. **Epistemic Honesty:** Never promote `Exploratory` (`DISC-10`, `DISC-11`) or `Inconclusive` (`DISC-12`) findings to `Validated` without independent replication and statistical power. Keep `Rejected` null results (`DISC-02`, `DISC-03`, `DISC-09`) documented openly.
4. **Discovery Provenance Standard:** Every discovery record MUST specify `hypothesis`, `methodology`, `sample_size`, `statistical_evidence`, `effect_size`, multiple-testing `FDR q-value` (where tested), `validation_result`, `epistemic_status`, `limitations`, and `reproducibility`.
5. **Synthetic Simulation Boundary:** Any live `/api/score` inference in NEXUS is produced by the isolated `0.80 LightGBM + 0.20 Spline-GAM` surrogate (`0.948053` OOF ROC-AUC) over user-supplied synthetic inputs and MUST carry `"is_surrogate_simulation": true` and `[Synthetic Simulation]` labeling.

---

## 3. Resource, Privacy & Security Constraints

- **Hardware Ceiling:** Enforce `< 11.5 GiB` RAM (via `float32`/`int8` downcasting + `gc.collect()`) and `<= 10` CPU threads (`n_jobs=10`, `OMP_NUM_THREADS=10`, `MKL_NUM_THREADS=10`, `NUMEXPR_NUM_THREADS=10`), max `1` GPU worker.
- **Privacy & Handle Redaction:** Never include personal Kaggle handles, local credentials, `kaggle.json`, or raw competition CSV rows in code, tests, docs, JSONs, DBs, or image assets.
- **Local-First & Auth Policy:** Bind services strictly to `127.0.0.1` cleanly with CORS restricted to localhost origins unless `NEXUS_API_KEY` authentication, rate limiting, and TLS reverse-proxy protection are explicitly enabled for deployment.

---

## 4. Branching, Hygiene & Mandatory Verification Cadence

- **Branch Policy:** Preserve `main` (`a379233`) cleanly until release review. Perform NEXUS engineering and hardening work on `nexus-workbench`. Do NOT force-push, rebase shared history, merge to `main`, or push to remote without explicit user approval.
- **Before Reporting Any Completion:** Run ALL applicable verification commands AFTER your final edit and report exact outputs honestly:
  1. `python -m pytest -v tests/test_pipeline.py tests/test_workbench.py` (full local ML + API + DuckDB/B-Spline suite)
  2. `python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py` (CI-safe ML gate)
  3. `python -m pytest -v -m "not requires_workbench_artifacts" tests/test_workbench.py` (CI-safe workbench schema/security/registry gate)
  4. `npm --prefix frontend run build && npm --prefix frontend test` (TypeScript, Vite chunks, Vitest)
  5. `python tests/e2e_nexus_playwright.py` (live Uvicorn + DuckDB + Vite preview Chromium E2E across desktop `1440×900` & mobile `390×844` with `0` console/page/HTTP errors)
