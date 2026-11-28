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

## 6. Stage B Workbench API, DuckDB/SQLite & Container Safeguards (`ADR-017`)

- **Strict Aggregate-Only Backend:** `backend/` (`FastAPI`, read-only `DuckDB` `workbench.duckdb` over `8` Parquet OLAP cubes, and SQLite `?mode=ro`) never opens or queries `playground-series-s6e11/*.csv` at request time.
- **Strict Pydantic Input Validation & Bounds:** All `POST /api/score` and `/api/simulate-threshold` inputs enforce explicit `ConfigDict(extra="forbid")`, numeric domain bounds, synchronized categorical Literals (`DeviceTypeLiteral`, `MerchantCategoryLiteral`), and zero `eval`/`exec`/`shell=True` execution.
- **Parameterized Queries Exclusively:** Both SQLite and DuckDB OLAP queries use bound parameters (`?`) exclusively; zero string-interpolated user values reach SQL execution.
- **Defense-in-Depth Middleware, Global `/api/*` Auth & Bounded Rate Limiting:** HTTP middleware enforces `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Cache-Control: no-store` on `/api/score`, `/api/simulate-threshold`, and authenticated `/api/*` routes, bounded `OrderedDict` LRU sliding-window throttling (`NEXUS_RATE_LIMIT_PER_MIN`, default `300/min` -> `429`; `NEXUS_RATE_LIMIT_MAX_CLIENTS`, default `10,000` with deterministic expired-bucket eviction), trusted-proxy `X-Forwarded-For` CIDR validation (`NEXUS_TRUSTED_PROXIES`), configurable non-wildcard CORS (`NEXUS_CORS_ORIGINS`), and global `X-NEXUS-API-Key` enforcement on ALL `/api/*` endpoints except `/api/health` and CORS preflight `OPTIONS` (`NEXUS_API_KEY` env var using constant-time `hmac.compare_digest` -> `401`).
- **Hardened Local Containers:** `docker-compose.yml` publishes ports strictly to `127.0.0.1`, mounts `./backend/data`, `./artifacts`, and `./reports` read-only (`:ro`), sets `read_only: true` + `no-new-privileges:true` + non-root `nexus` user (`Dockerfile.backend`).
- **Surrogate & Synthetic Simulation Disclaimers:** Every live `/api/score` response and Sandbox prediction carries `"is_surrogate_simulation": true` (`[Synthetic Simulation]`, pickle-free LightGBM + Spline-GAM). Public non-localhost deployment remains restricted until after competition close (`2026-11-30 23:59 UTC`) AND enabling `NEXUS_API_KEY` + TLS reverse proxy.
