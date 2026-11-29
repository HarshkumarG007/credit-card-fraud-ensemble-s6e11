# Deployment — Reproducible Delivery of the Submission

- **Project:** Kaggle Playground Series S6E11, *Predicting Credit Card Fraud* (`playground-series-s6e11`) / **NEXUS // FRAUD INTELLIGENCE**
- **Status:** v4 · 2026-11-29 · documents reproducible ML/Kaggle batch execution, frozen `v2.0.0-nexus` Docker stack, `nexus-v2.1` serving/Redis/Prometheus verification, and gated Phase 11 publication procedure (`ADR-017`, `ADR-018`)
- **Related:** [architecture.md](architecture.md) · [testing.md](testing.md) · [task.md](task.md) · [security.md](security.md) · [methodology.md](methodology.md) · [nexus_design_system.md](nexus_design_system.md)

---

## 1. Two Coordinated Deployment Targets (`ADR-017`)

1. **Reproducible Local Batch ML & Research Pipeline (`src/`):** Deterministic execution over read-only competition CSVs (`playground-series-s6e11/`) producing `92` aligned OOF/test arrays (`oof/*.npy`), `6` schema-validated submissions (`submissions/*.csv`), unified **`22`** Parquet OLAP cubes (`artifacts/parquet/` in v2.1; `8` base cubes in frozen `v2.0.0-nexus`), read-only `backend/data/workbench.duckdb`, and the pickle-free surrogate bundle (`artifacts/surrogate/`).
2. **Self-Contained Kaggle Notebook (`notebooks/s6e11_final_pipeline.ipynb`):** Dual-path execution supporting `/kaggle/input/playground-series-s6e11/` + optional CC0 oracle `credit_card_fraud_2026.csv`.
3. **Local-First NEXUS Platform (`backend/` + `frontend/` + Docker Compose):** FastAPI analytical & surrogate API bound strictly to `127.0.0.1:8000` paired with a multi-stage Nginx + React/Vite SPA on `127.0.0.1:4173` ([docker-compose.yml](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/docker-compose.yml)), mounting `./backend/data`, `./artifacts`, and `./reports` read-only (`:ro`) with HTTP security headers, configurable rate limiting (in-memory LRU or optional shared Redis via `NEXUS_REDIS_URL` & `--profile scaled`), Prometheus telemetry (`GET /api/metrics`), and `NEXUS_API_KEY` protection required before any non-localhost deployment.

## 2. Environments (Verified Reality)

| Environment | Use | Verified Configuration |
|---|---|---|
| **Local host (primary)** | All full-scale experiments, stacking, testing | Windows, `24` logical CPUs (`15.73 GiB` RAM), `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188 MiB` VRAM), Python `3.13.5` |
| **Package pin** | Reproducible Python dependencies | [requirements.txt](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/requirements.txt) (`numpy>=2.2.0` .. `psutil>=6.0.0`) |
| **Kaggle Notebook** | Equal-access cloud GPU/CPU reproduction | T4/P100 GPU or CPU multi-core via `notebooks/s6e11_final_pipeline.ipynb` (`TabM PLE/PLR` trained on Kaggle T4) |
| **Frozen Release (`nexus-workbench`)** | Competition RC `v2.0.0-nexus` (`c2d506e`) | `8` Parquet/DuckDB cubes + SQLite, `7` UI environments (`Env 00..06`), `18/18` pytest |
| **v2.1 Development (`nexus-v2.1`)** | Complete M1–M5 Research Platform (`7cb9639`) | `22` Parquet/DuckDB tables, `8` UI environments (`Env 00..07`), Redis/Prometheus/Batch Sweep, `28/28` pytest |
| **GitHub Actions CI** | Data-independent automated verification | `ubuntu-latest`, Python `3.13` (`verify` `5/5` + `workbench-verify` `11/11`), Node `22` (`frontend-verify`), `docker-smoke` |

## 3. Runtime Guardrails & Determinism Config

- **Seeds:** Locked `StratifiedKFold(5, shuffle=True, random_state=42)` in `src/utils.py`; 3-seed bagging seeds `{42, 2026, 777}`.
- **Concurrency Limits Enforced:** Max `1` GPU worker (`gpu_ram_part=0.75`) + `10` CPU threads (`OMP_NUM_THREADS=10`, `MKL_NUM_THREADS=10`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=10`), `RAM < 11.5 GiB` via `float32`/`int8` downcasting and `gc.collect()`.
- **No Secrets:** Paths are strictly relative to project root (`DATA_DIR = Path("playground-series-s6e11")`); no API tokens or credentials reside inside the repository.
- **v2.1 Multi-Worker & Telemetry Controls:** Set `NEXUS_WORKERS` (default `2` in `docker-compose.yml`), `NEXUS_REDIS_URL` (`redis://...` or `rediss://...`, optionally with `docker compose --profile scaled up`) for shared cross-worker sliding-window limiting, and `NEXUS_REDIS_FAIL_CLOSED` (`0` memory fallback default, `1` strict fail-closed `429`). Prometheus metrics serve at `GET /api/metrics`.

## 4. Actual End-to-End Reproduction Recipe

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Place read-only competition CSVs under playground-series-s6e11/
#    (and optional credit_card_fraud_2026.csv under playground-series-s6e11/External/)

# 3. Baseline & canonical split check
python -u src/baseline.py                         # OOF ROC-AUC 0.945729 (25.7s)

# 4. Out-of-dataset 20k original-data oracles (v1 & v2)
python -u src/train_orig_oracle.py                # v1 blend transfer AUC 0.933442
python -u src/train_orig_oracle_v2.py             # orig_lgb_stump transfer AUC 0.933789

# 5. Zero-leakage View checks & Level-1 model training waves (Views B..E)
python -u src/build_view_b.py --verify
python -u src/build_view_c.py --verify
python -u src/build_view_d.py --verify            # max|va1-va2|=0.00e+00 (134 cols)
python -u src/build_view_d_plus.py --verify       # max|va1-va2|=0.00e+00 (151 cols)
python -u src/build_view_e.py --verify            # max|va1-va2|=0.00e+00 (143 cols)

# Train Level-1 waves (single GPU / 10-thread sequential execution):
python -u src/train_lgb_zoo.py
python -u src/train_xgb.py
python -u src/train_catboost.py
python -u src/train_spline_gam.py
python -u src/train_nn.py
python -u src/run_item6_zoo.py                    # (or per-view trainers in src/)
python -u src/run_item7_zoo.py
python -u src/train_multiseed_top.py
python -u src/calibrate_tabm.py
python -u src/run_item8_view_d.py
python -u src/run_item9_vd_plus.py
python -u src/train_multiseed_vd.py
python -u src/run_item9_view_e.py
python -u src/train_multiseed_ve.py
python -u src/train_nn_emb_ve.py                  # EntityGatedResMLP CPU 10T (0.946834, 645.9s)

# 6. 45-model dedup sweep, Nested-CV Ensembling & Validated CSV Export
python -u src/ensemble.py                         # Slot 1: 0.949422, Slot 2: 0.949371, Safe: 0.949131

# 7. Imbalanced Risk Diagnostics & Full Verification Suite
python -u src/evaluate_imbalanced.py              # reports/final_imbalanced_diagnostics.json
python -m pytest -v tests/test_pipeline.py        # 9/9 local checks
python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py  # 5/5 CI-safe checks
```

### Verified Final Submission Artifacts (`submissions/*.csv`)

| Candidate Slot | Pipeline Strategy | Nested OOF AUC | Size (bytes) | SHA-256 | File |
|---|---|---:|---:|---|---|
| **Final A (Slot 1)** | `F1_Pruned_r0999_RankLogit_C0.10` (`39/45`) | **`0.949422`** | `8,885,494` | `8ee0bd6e6cd80d6b4869d20d84c91c6f1e4e847756d7f6ecf18f653e90ffcd2e` | `submissions/submission.csv` |
| **Final B (Slot 2)** | `D_Nested_Rank_NM_AUC_ge_0.945` (`44/45`, non-neg) | **`0.949371`** | `8,178,641` | `6aa717a3c5f336608c4b97d3036c1c30e53fd3fe77ef93eaec099afc8f4fb867` | `submissions/submission_rank_blend.csv` |
| **Reserve Hedge** | `H_Nested_CrossFamily_Top1_RankLogit_NonNeg` (`6` families) | `0.949131` | `8,884,088` | `c9f16b169caadfbd02b2f9181fc8166fab687dc938327f2b7362ccf6c5b0beaa` | `submissions/submission_safe_blend.csv` |

Legacy verified milestone submissions also retained in `submissions/`: `baseline_lgb.csv`, `anchor_lgb_raw_e2.csv`, and `lgb_item4.csv`.

## 5. Submission Procedure & Daily Budget

1. **Pre-upload gate:** Every CSV passes `src/utils.py::validate_submission()` (header `id,is_fraud`, `299,984` rows, exact `id` match with `sample_submission.csv`, zero `NaN`/`Inf`, values in `[0.0, 1.0]`, non-constant variance).
2. **Kaggle quota management:** Max `10` uploads/day UTC. Observed uploads verified via Public LB screenshot and milestones (`0.94865` -> `0.94941` `#1,713` -> **`0.94960` `#1,700`**, latest `0.94958`). Participant executes uploads via Kaggle UI/CLI; assistant never reads credentials or uploads directly.

## 6. Final-Day Selection Checklist (Deadline `2026-11-30 23:59 UTC` / `2026-12-01 05:29 IST`)

- [x] Pipeline & 45-model OOF pool locked without late hacks.
- [x] Final Slot 1 (`submissions/submission.csv`) & Final Slot 2 (`submissions/submission_rank_blend.csv`) chosen via OOF ROC-AUC + non-negative diversity (`ADR-0005` / `ADR-014`).
- [x] All submission CSVs verified cleanly (`test_submissions_schema_alignment_and_bounds` + `test_slot1_vs_slot2_concordance` `r = 0.999283`).
- [x] Deterministic Slot 1 reconstruction verified (`src/evaluate_imbalanced.py`).
- [x] Participant verifies the 2 Final Submission checkboxes on Kaggle UI (`submission.csv` + `submission_rank_blend.csv`) at least 1 hour before deadline (`2026-11-30 23:59 UTC`).
- [ ] Post-deadline Private LB score & rank logged (`task.md M6-6`).

## 7. Container Build, Runtime Verification & Rollback Procedure (`docker-compose.yml`)

```bash
# 1. Start local-first containerized NEXUS stack (bound strictly to 127.0.0.1)
docker compose up --build -d
docker compose ps

# 2. Verify backend health & Nginx proxy
curl http://127.0.0.1:4173/api/health

# 3. Clean stop / rollback to baseline commit if needed
docker compose down
git checkout main   # only to inspect untouched a379233 Stage A+B baseline
```

- **Multi-Worker & Reverse-Proxy Hardening Notice:** Default in-memory throttling (`InMemorySlidingWindowRateLimiter`, `"single-process-in-memory-bounded"`) is per-worker. For multi-worker deployments (`NEXUS_WORKERS > 1`), enable `NEXUS_REDIS_URL` (`"redis-shared"`) or external gateway rate limiting, set `NEXUS_API_KEY` (protecting `/api/metrics` and all data/inference routes), narrow `NEXUS_CORS_ORIGINS` & `NEXUS_TRUSTED_PROXIES`, and terminate TLS externally.
- **CI Container Smoke Job (`.github/workflows/ci.yml` `docker-smoke`):** Validates `docker compose config --quiet` (both default and `--profile scaled`), builds `Dockerfile.backend` + `Dockerfile.frontend`, and verifies Nginx -> FastAPI `/api/health` readiness across a dedicated Docker bridge network with `--read-only` rootfs.

## 8. NEXUS v2.1 Verification Commands (`nexus-v2.1` Branch)

```bash
# 1. Full local verification suite (ML + API + DuckDB + Counterfactual + Rescue/Codebook)
python -m pytest -v tests/test_pipeline.py tests/test_workbench.py                # 28/28 passed

# 2. CI-safe gates (no competition CSVs or heavyweight GPU libs)
python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py        # 5/5 passed
python -m pytest -v -m "not requires_workbench_artifacts" tests/test_workbench.py  # 11/11 passed

# 3. Frontend strict TypeScript build, Vite chunking & Vitest
npm --prefix frontend run build && npm --prefix frontend test                      # tsc/vite clean (2,969 modules) + 1/1 Vitest

# 4. Headless Chromium desktop (1440x900) & mobile (390x844) E2E
python tests/e2e_nexus_playwright.py                                               # 0 console/page/HTTP errors
```

## 9. Phase 11 Publication Procedure (**PENDING** — Awaiting `2026-11-30 23:59 UTC`)

Do NOT execute until after competition closure AND explicit user authorization (see [phase11_publication_checklist.md](phase11_publication_checklist.md)):

```bash
# 1. Verify frozen tag, commit, and release archive integrity (expected: 2,838,610 bytes)
git show v2.0.0-nexus --quiet                                                      # commit c2d506e
sha256sum artifacts/nexus-workbench-release.zip                                    # 239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b

# 2. Push the frozen v2.0.0 tag & create GitHub Release attaching artifacts/nexus-workbench-release.zip
git push origin v2.0.0-nexus
```
