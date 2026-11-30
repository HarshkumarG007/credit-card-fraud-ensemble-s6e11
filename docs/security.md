# Security — Data, Dependency and Competition-Rule Safeguards

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`)
- **Status:** v3 · 2026-11-29 · verifies competition rule compliance, secret hygiene, privacy redaction, `.gitignore` coverage, `v2.0.0-nexus` API/container hardening, and `nexus-v2.1` recourse/privacy/Redis/telemetry safeguards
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

- **Strict Aggregate-Only Backend:** `backend/` (`FastAPI`, read-only `DuckDB` `workbench.duckdb`, `read_only=True`) serves strictly pre-aggregated Parquet cubes (`8` cubes + read-only SQLite metadata in frozen `v2.0.0-nexus`; unified **`22`** Parquet/DuckDB cubes with zero runtime SQLite reads in `nexus-v2.1`) and never opens or queries `playground-series-s6e11/*.csv` at request time.
- **Strict Pydantic Input Validation & Bounds:** All `POST /api/score`, `/api/score/sweep` (max `100` items), `/api/counterfactual`, and `/api/simulate-threshold` inputs enforce explicit `ConfigDict(extra="forbid")`, numeric domain bounds, synchronized categorical Literals (`DeviceTypeLiteral`, `MerchantCategoryLiteral`), and zero `eval`/`exec`/`shell=True` execution.
- **Parameterized Queries Exclusively:** All DuckDB OLAP queries (and offline SQLite fallback in `build_nexus_v21_olap.py`) use bound parameters (`?`) exclusively; zero string-interpolated user values reach SQL execution.
- **Defense-in-Depth Middleware, Global `/api/*` Auth & Bounded Rate Limiting:** HTTP middleware enforces `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Cache-Control: no-store` on `/api/score`, `/api/score/sweep`, `/api/counterfactual*`, `/api/simulate-threshold`, and authenticated `/api/*` routes, bounded `OrderedDict` LRU sliding-window throttling (`NEXUS_RATE_LIMIT_PER_MIN`, default `300/min` -> `429`; `NEXUS_RATE_LIMIT_MAX_CLIENTS`, default `10,000` with deterministic expired-bucket eviction), trusted-proxy `X-Forwarded-For` CIDR validation (`NEXUS_TRUSTED_PROXIES`), configurable non-wildcard CORS (`NEXUS_CORS_ORIGINS`), and global `X-NEXUS-API-Key` enforcement on ALL `/api/*` endpoints except `/api/health` and CORS preflight `OPTIONS` (`NEXUS_API_KEY` env var using constant-time `hmac.compare_digest` -> `401`).
- **Hardened Local Containers:** `docker-compose.yml` publishes ports strictly to `127.0.0.1`, mounts `./backend/data`, `./artifacts`, and `./reports` read-only (`:ro`), sets `read_only: true` + `no-new-privileges:true` + non-root `nexus` user (`Dockerfile.backend`).
- **Surrogate & Synthetic Simulation Disclaimers:** Every live `/api/score`, `/api/score/sweep`, and `/api/counterfactual` response carries `"is_surrogate_simulation": true` (`[Synthetic Simulation]`, pickle-free LightGBM + Spline-GAM). Public non-localhost deployment remains restricted until after competition close (`2026-11-30 23:59 UTC`) AND enabling `NEXUS_API_KEY` + TLS reverse proxy.

## 7. NEXUS v2.1 Security, Privacy & Production Safeguards (`nexus-v2.1` Branch)

- **Counterfactual Recourse Safeguards (`backend/recourse_solver.py`):** Server-side enforcement prevents modifying `HARD_IMMUTABLE_FEATURES` (`customer_age`, `card_age_months`, `prior_disputes`, `is_ai_generated_scam_attempt`) or any caller-specified `locked_features`, validates feature names strictly against `TRANSACTION_FEATURE_NAMES`, and enforces monotonic authentication security (`AUTH_SECURITY_RANK`: `No Authentication < PIN < OTP < 3D Secure < Biometric`) so recourse never proposes downgrading authentication controls or evading scam-attempt indicators. Verified `0` immutable violations and `0` security downgrades across `120` cohort benchmarks (`reports/counterfactual_validation.json`).
- **Codebook Privacy Support Gate (`MIN_PRIVACY_SUPPORT = 50`):** `src/research/compute_family_and_codebook.py` and `GET /api/research/codebook` enforce `train_count >= 50` across all `138` published canonical point-mass records (`test_milestone5_codebook_and_family_rescue_endpoints` asserts `>= 50` on every record); sparse ALE cells (`cell_count < 10`) are flagged `has_support = False`.
- **Prometheus Telemetry Cardinality & Auth (`GET /api/metrics`):** Route labels are extracted from FastAPI's matched route template (`request.scope.get("route").path`) with unmatched requests mapped to `"unmatched"`/`"rate_limited"`/`"auth_rejected"`, preventing label-cardinality DoS from arbitrary URL paths and keeping zero transaction payloads out of metrics. Protected identically by `NEXUS_API_KEY` (`401`).
- **Optional Shared Redis Sliding-Window Limiter (`NEXUS_REDIS_URL`):** Enables shared cross-worker rate-limit counters (`redis://` / `rediss://`) via stdlib RESP2 TCP/TLS sockets (`backend/rate_limit.py`). Unreachable Redis defaults safely to `InMemorySlidingWindowRateLimiter` (`NEXUS_REDIS_FAIL_CLOSED=0`) or fails closed (`429`) when `NEXUS_REDIS_FAIL_CLOSED=1`.
- **Frozen Release Isolation:** `v2.0.0-nexus` (`c2d506e`) and its archive `artifacts/nexus-workbench-release.zip` remain untouched on `nexus-workbench`; zero v2.1 changes merge or push without explicit user authorization after competition close.

## 8. Clean-Room NEXUS Safeguards (`nexus/`, `N0`–`N3`, `ADR-019`–`ADR-023`)

- **Fail-Closed Export Gate & Startup Integrity Verification ([export_gate.py](../nexus/research/export_gate.py), [bundle_loader.py](../nexus/api/app/bundle_loader.py)):** Clean-room tables pass Draft 2020-12 JSON Schema verification, SHA-256 digest matching, `K_MIN = 50` cell counts, `FORBIDDEN_KEYS` blocking (`"id"`, `"row_id"`, `"transaction_id"`, `"index"` inside bundle tables; DTO projection only on API `/discoveries*`), `6`-decimal caps, and causal-word checks (`Q10`). `BundleStore` refuses strict startup on missing/tampered bundles (`BundleIntegrityError`) and serves structured HTTP `503` (`BUNDLE_UNAVAILABLE`) otherwise.
- **API Hardening & Crawl Enforcement ([security.py](../nexus/api/app/security.py), [test_api_security.py](../nexus/tests/security/test_api_security.py)):** Bounded `OrderedDict` LRU per-IP throttling (`429`), request size limit (`32,768` bytes -> `413`), strict header hardening (`nosniff`, `DENY`, `no-referrer`), bundle metadata + `ETag` headers (`X-Bundle-Version`, `X-Bundle-Hash`), AST competition-path isolation (`nexus/api/` never imports `src`/`backend` or opens competition CSVs), and `20`-route GET crawl verifying zero row IDs or `< 50` cells.


## Multi-Team Security Hardening (`2026-11-30`)

Clean-room `nexus/` controls hardened and regression-tested under four-team White-Box / Black-Box / Grey-Box / Red-Hat audit (`docs/nexus/qa_security_audit.md`):

- **Export Gate (`nexus/research/export_gate.py`, `GATE_VERSION = 1.2.0`):** Rejects non-finite constants (`NaN`/`Infinity`) and duplicate keys via `load_json_strict()`; rejects path traversal & symlinks via `is_symlink()` + `.resolve(strict=True).is_relative_to(root_resolved)`; enforces iterative `MAX_JSON_DEPTH = 64` and `Decimal`-exact 6-decimal precision (closing scientific-notation tail leaks like `1.234567e-05`); enforces `gate.passed is True`, `discoveries` `minItems: 1`, `manifest.discoveries` parity, `score_hist` (`0` or `>= 50`), global C0 control-char & XSS/URI-scheme rejection (`<tag>`, `javascript:`, `vbscript:`, `data:text/html|image/svg+xml|application/xhtml+xml`, `&#x3c;`), type-safe `simulator` `1e-7` bin continuity, `corr_matrix` unit-diagonal `1e-7` symmetry, and `models` vs `model_graph` AUC parity.
- **API Middleware & Validation (`nexus/api/`):** Pure ASGI `NexusSecurityMiddleware` caps chunked/streamed bodies without `Content-Length`, rejects conflicting/negative/vertical-tab `Content-Length`, syncs bounded LRU rate-limiting with `threading.Lock()`, honors `X-Forwarded-For` across comma-joined multi-headers only from allowlisted proxy CIDRs (`resolve_client_ip()`), wraps inside `CORSMiddleware` and catches inner unhandled `500` errors so `400/413/429/304/500` carry CORS/CSP/cache headers, enforces post-routing `304`, disables external-CDN `/docs`/`/redoc`, unifies `{"error": ...}` envelopes, catches huge-int `OverflowError` (`422`), rejects duplicate POST JSON keys (`422 INVALID_JSON`), sanitizes `503` host paths, escapes `LIKE` wildcards, guards closed store across `query_dicts()`/`get_table()`, and enforces ASCII bounds on `cursor` (`<= 10_000`) and path IDs.
- **Legacy Note:** Frozen legacy findings (`olap_segment_cubes` `163/435` small cells / `15` singletons in `workbench.duckdb`, DuckDB/NaN/bool validation gaps, unauth `/docs` + default `/api/metrics` & `/api/export/report`, XFF/CORS legacy checks, CSV `+` formula cells) remain isolated off-limits on `nexus/dev` (`test_protected_paths.py`) and documented in `docs/nexus/qa_security_audit.md` for post-freeze deprecation.
