# Security — Data, Dependency and Competition-Rule Safeguards

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v2 · 2026-11-28 · verifies Kaggle competition rule compliance, secret hygiene, privacy redaction, and `.gitignore` coverage
- **Related:** [rules.md](rules.md) · [decisions.md](decisions.md) · [data_card.md](data_card.md) · [deployment.md](deployment.md) · [testing.md](testing.md)

---

## 1. Scope & Threat Model

Offline batch ML pipeline processing synthetic financial tabular records. Key safeguards focus on:
1. **Competition Rule Compliance (`rules §2.4, §2.6, §3.4–3.6`):** No raw CSV publication outside Kaggle, CC0 public external dataset compliance, no test-set manual labeling/probing, OSI-compatible codebase.
2. **Privacy & Handle Redaction (`ADR-016`):** Ensure personal Kaggle handles and machine usernames never appear in committed files, notebooks, docs, or `assets/` images.
3. **Credential Hygiene:** Never read, store, commit, or print Kaggle API keys (`kaggle.json`), tokens, or `.env` secrets.
4. **Artifact & Serialization Integrity:** Strict schema/bound gates on submissions; `.npy`/`.json` storage only (zero untrusted pickle deserialization).

## 2. Competition Data Protection & AI Exposure (`ADR-0007`)

- **Synthetic Data, Strict Boundaries:** Even though `train.csv` and `test.csv` are synthetic (zero PII), they remain governed by Kaggle Rules §2.4 (CC BY 4.0 + no unauthorized external redistribution).
- **Read-Only Local Vault:** Competition files live exclusively inside `playground-series-s6e11/` (gitignored, never edited, never pushed to GitHub).
- **Minimal AI Exposure Enforced:** Throughout development, only column names, aggregate statistics (`eda_summary.json`, `eda_numeric_summary.csv`), synthetic unit fixtures, and OOF metrics were inspected — zero raw CSV rows pasted or committed.

## 3. Repository Exclusion Hygiene (Verified [`.gitignore`](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/.gitignore))

Tracked GitHub repository (`HarshkumarG007/credit-card-fraud-ensemble-s6e11`) excludes all sensitive and bulky runtime artifacts:
- Raw/external CSVs: `playground-series-s6e11/`, `external/`
- Predictions & submissions: `oof/`, `submissions/`
- Caches & temporary tool dirs: `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `catboost_info/`, `reports/catboost_info/`, `*.tmp`, `*.log`, `.DS_Store`, `Thumbs.db`

## 4. Dependency & Serialization Security

- All 13 runtime/test dependencies in `requirements.txt` are installed from PyPI using OSI-approved licenses (`BSD-3-Clause`, `MIT`, `Apache-2.0`, `PSF`).
- External `credit_card_fraud_2026.csv` (`20,000` rows, CC0 Public Domain) is validated purely read-only by schema in `src/utils.py::load_original_data()` and never appended into outer training folds (`ADR-0006` / `ADR-009`).
- Intermediate model outputs serialize solely via `.npy`, `.npz`, `.json`, and `.csv`; zero untrusted `.pkl` or `.joblib` binaries loaded.

## 5. Pre-Submission & Public Repo Security Checklist — Verified

- [x] Zero raw competition CSVs (`playground-series-s6e11/`), `.npy` arrays, or submissions tracked in git (`git status` / `.gitignore` verified).
- [x] Zero Kaggle API keys, tokens, `.env` secrets, or personal absolute paths in tracked source scripts or `notebooks/s6e11_final_pipeline.ipynb`.
- [x] Personal Kaggle handle redacted in [assets/kaggle_leaderboard.png](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/assets/kaggle_leaderboard.png) and scrubbed from all docs (`Select-String` verified clean).
- [x] `playground-series-s6e11/` intact and strictly unmodified (SHA-256 verified in `data_card.md §6`).
- [x] All dependencies OSI-approved and competition-compliant; GitHub Actions CI executes without GPU/cloud secret exposure.

## 6. Stage B Workbench API, SQLite & Frontend Safeguards (`ADR-017`)

- **Strict Aggregate-Only Backend:** `backend/` (`FastAPI` + `SQLite`) never opens or queries `playground-series-s6e11/*.csv` at request time. It reads only pre-computed JSON aggregates (`reports/deep_excavation.json`, `statistical_tests.json`, `discovery_registry.json`), SQLite aggregate tables, and the isolated surrogate booster bundle (`artifacts/surrogate/`).
- **Strict Pydantic Input Validation & Bounds:** All `POST /api/score` and `/api/simulate-threshold` inputs enforce explicit types, numeric min/max domain bounds, allowed categorical literals, and zero `eval`/`exec`/`shell=True` execution.
- **SQLite Hygiene:** Parameterized queries exclusively (`sqlite3` / SQLAlchemy bound parameters); no string-interpolated SQL.
- **Surrogate & Synthetic Simulation Disclaimers:** Every live `/api/score` response and UI Transaction Sandbox payload includes explicit `"is_surrogate_simulation": true` metadata noting that predictions come from an experimental local surrogate (`LightGBM + Spline-GAM`, independently calibrated & benchmarked) over user-supplied synthetic inputs—not real customer records or live banking production probabilities.
- **Local-First Deployment Boundary:** Serve locally on `127.0.0.1` (`localhost`) during competition window (until after `2026-11-30 23:59 UTC`), restricting CORS origins to localhost development ports. Public cloud deployment occurs only after competition close and final disclosure review.
