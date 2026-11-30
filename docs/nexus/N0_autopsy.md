# NEXUS N0 — Repository Autopsy

> **Phase:** N0 — Repository Autopsy and Scope Lock
> **Date:** 2026-11-30 · **Agent:** A1 Research (read-only)
> **Branch:** `nexus/dev` branched cleanly from `nexus-v2.2` (which records M6 ML Integrity + Claimed vs. Reality Audit atop `nexus-v2.1` `d65fbba`)
> **Constraint C1:** N0–N1 create only `docs/**`, `.github/workflows/nexus.yml`, and `nexus/**`. No competition CSVs, `oof/*.npy`, `submissions/*.csv`, root `requirements.txt`, `pyproject.toml`, or `tests/test_pipeline.py` are modified.

---

## 1. Repository Inventory

### Verified Top-Level Counts (Measured Live)

```text
credit-card-fraud-ensemble-s6e11/
├── src/                    # 67 Python scripts (54 top-level src/*.py + 13 src/research/*.py)
├── backend/                # Existing NEXUS v2.1 FastAPI service (legacy reference only)
├── frontend/               # Existing NEXUS v2.1 React 18 SPA (legacy reference only)
├── tests/                  # 3 Python test files (test_pipeline.py, test_workbench.py, e2e_nexus_playwright.py)
├── oof/                    # 92 top-level .npy + 126 recursive .npy + 2 .npz
│   ├── raw_kaggle/         # TabM OOF/pred arrays
│   ├── raw_local/          # NN embedding OOF/pred arrays
│   └── seeds/              # Multi-seed CatBoost/LGB arrays (s2026, s777)
├── submissions/            # 6 CSV files (Slot 1, Slot 2, Reserve, + 3 anchors)
├── reports/                # 63 JSON files (74 files total including CSV/MD/PNG)
├── artifacts/              # 22 Parquet cubes (0.33 MB), surrogate/, workbench.duckdb, release ZIP
├── playground-series-s6e11/# PROTECTED: raw train.csv, test.csv, sample_submission.csv, External/
├── docs/                   # 17 markdown docs + docs/nexus/
├── .github/workflows/      # ci.yml (existing) + nexus.yml (clean-room CI)
├── AGENTS.md               # Engineering constitution
└── nexus/                  # Clean-room N0–N6 implementation (contracts, mock, gate, tests, web)
```

### Submission Inventory (Endgame Verified)

| File                                    | Size (bytes) | SHA-256                                                            | Role                                   |
| --------------------------------------- | -----------: | ------------------------------------------------------------------ | -------------------------------------- |
| `submissions/submission.csv`            |  `8,885,494` | `8ee0bd6e6cd80d6b4869d20d84c91c6f1e4e847756d7f6ecf18f653e90ffcd2e` | **Slot 1 Final A** (`0.949422` OOF)    |
| `submissions/submission_rank_blend.csv` |  `8,178,641` | `6aa717a3c5f336608c4b97d3036c1c30e53fd3fe77ef93eaec099afc8f4fb867` | **Slot 2 Final B** (`0.949371` OOF)    |
| `submissions/submission_safe_blend.csv` |  `8,884,088` | `c9f16b169caadfbd02b2f9181fc8166fab687dc938327f2b7362ccf6c5b0beaa` | Safe cross-family reserve (`0.949131`) |
| `submissions/lgb_item4.csv`             |  `8,864,254` | `23470395d981f8d41fc1b76159ab7441347da362ebda0abfd96c7f719424bc66` | Raw Item 4 anchor                      |
| `submissions/anchor_lgb_raw_e2.csv`     |  `8,859,081` | `1909e89efb0311925d20c2f730a29d8715137113f464c912fa2a29ba711d085c` | Early WOE anchor                       |
| `submissions/baseline_lgb.csv`          |  `8,845,844` | `ed6aa56cbef99babfc610a135ea31f26d7e25663df74c015bdeef57c825772cc` | Phase 1 baseline (`0.945729`)          |

### Git Branches

| Branch / Tag                       | Commit                    | Status                                         |
| ---------------------------------- | ------------------------- | ---------------------------------------------- |
| `main`                             | `a379233`                 | Frozen                                         |
| `origin/main`                      | `3a864bc`                 | Remote CI baseline; never force-pushed         |
| `nexus-workbench` / `v2.0.0-nexus` | `c2d506e`                 | Frozen release archive                         |
| `nexus-v2.1`                       | `d65fbba`                 | Previous milestone (v2.1 M1–M5 + README)       |
| `nexus-v2.2`                       | M6 + Audit baseline       | M6 nested-stack integrity + verification audit |
| `nexus/dev`                        | Clean-room N0–N3          | Active clean-room NEXUS branch                 |

### Verified Competition CI Gate (Fresh Run 2026-11-30)

```text
python -m pytest -v -m "not requires_kaggle_data" tests/test_pipeline.py
=> 9 passed, 4 deselected in 10.20s (exit 0)
```

---

## 2. Protected-Asset Map (Constraint C2)

| Protected Path                                                 | Contents                                                                                                        | Clean-Room NEXUS Access Rule                                                                        |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `playground-series-s6e11/`                                     | `train.csv` (`699,960 × 26`), `test.csv` (`299,984 × 25`), `sample_submission.csv`, `External/` (`20,000 × 26`) | Read-only in N2+ Stage A1 tracks only (`C1`/`C9`); never read in N0–N1, API, or Web                 |
| `oof/` (`92` top-level / `126` recursive `.npy`)               | Level-1 OOF & test prediction arrays across `45` models                                                         | Read-only in N2+ T07/T08/T12; never mutated                                                         |
| `submissions/*.csv` (`6` CSVs)                                 | Competition predictions                                                                                         | Read-only / never served                                                                            |
| `reports/*.json` (`63` JSONs)                                  | Metrics, excavation, M6 manifests, audit reports                                                                | Read-only inputs to T09, T10, T12                                                                   |
| `src/**`, `backend/**`                                         | Existing pipeline & v2.1 workbench                                                                              | Never imported by `nexus/**` (enforced via AST test in `nexus/tests/guard/test_protected_paths.py`) |
| `requirements.txt`, `pyproject.toml`, `tests/test_pipeline.py` | Competition Python environment & tests                                                                          | Unmodified in working tree (verified by guard test)                                                 |

---

## 3. Track-to-Input Map (T01–T12)

| Track         | Question Summary                             | Inputs (Read-Only)                                                  | Availability & Readiness                          |
| ------------- | -------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------- |
| **T01** (MVP) | Finite numeric codebooks & orig overlap      | CSVs + `reports/family_and_codebook.json`                           | Available (`N2-4` Wave 1 after freeze)            |
| **T02**       | Distribution shift vs external `20k`         | CSVs + retrained adversarial LGB                                    | Available (`Adv AUC=0.500631` baseline logged)    |
| **T03**       | Feature signal & TreeSHAP (`lgb_vd` seed 42) | CSVs + canonical folds                                              | Available (`N2-5` Wave 2)                         |
| **T04**       | 66 pre-registered feature-pair interactions  | `train.csv` + `folds 0–2 / 3–4` split                               | Available (`N2-5` Wave 2)                         |
| **T05**       | Fraud clusters & 3D PCA terrain (`n >= 50`)  | `train.csv` fraud subset                                            | Available (`N2-6` Wave 3)                         |
| **T06**       | Hard-miss segments (`Slot 1` error tree)     | `train.csv` labels + Slot 1 blend OOF                               | Derived staging vector needed — see §4            |
| **T07** (MVP) | 45-model Spearman & Jaccard diversity        | `oof/*.npy` (`92` aligned) + labels                                 | Ready (`N2-4` Wave 1)                             |
| **T08**       | Subgroup calibration + TabM uncalibrated/cal | `oof/*.npy` + `oof/raw_kaggle/` + labels                            | Ready (`N2-5` Wave 2)                             |
| **T09**       | Why nested stack beats best single model     | `reports/item9_ensemble_results.json`, `nested_stack_manifest.json` | Ready (`N2-4` Wave 1)                             |
| **T10** (MVP) | Rejected experiments & leakage audits        | `docs/memory.md`, `docs/decisions.md`, `reports/*.json`             | Ready (`N2-4` Wave 1)                             |
| **T11**       | Alert tiers & 1,000-bin score histograms     | Slot 1 blend OOF + labels                                           | Derived staging vector needed — see §4            |
| **T12** (MVP) | Candidate bootstrap CIs & Hanley-McNeil SEs  | Blend OOFs (`Slot 1`, `Slot 2`, `Safe H`) + reports                 | Derived staging vector / fallback needed — see §4 |

---

## 4. Blend-Level OOF Vector Availability (N0-3)

- **Finding:** `oof/` stores the `92` Level-1 model OOF/test arrays (`45` models + baseline), NOT pre-saved `slot1_oof.npy` or `slot2_oof.npy` files (`Get-ChildItem oof\*.npy` match count for `*slot*`/`*blend*`/`*meta*` = `0`).
- **Existing Reproducible Logic:** Both `reports/nested_stack_manifest.json` (which records outer-fold weights/manifest for Slot 1 `0.949422`) and `src/evaluate_imbalanced.py::reconstruct_slot1_oof()` already reconstruct the exact 699,960-row Slot 1 OOF vector deterministically from `oof/*.npy` (`0.0` repeat diff).
- **Clean-Room Derivation Plan (after freeze, N2):** A1 will implement a standalone read-only reconstructor in `nexus/research/common/derive_blend_oof.py` reading `oof/*.npy` + `reports/nested_stack_manifest.json` (without importing `src/`) to materialize git-ignored `nexus/artifacts/staging/slot1_oof.npy` and verify its ROC-AUC matches `0.949422`.
- **Documented Fallback:** `oof/oof_lgb_vd_3seed.npy` (`0.948878` OOF ROC-AUC) serves as the verified single-model fallback if blend reconstruction is skipped.

---

## 5. Environment Measurement (N0-4)

| Tool / Metric                                         | Measured Version / Value                                    | Source                            |
| ----------------------------------------------------- | ----------------------------------------------------------- | --------------------------------- |
| Python                                                | `3.13.5`                                                    | `python --version`                |
| Node.js / npm                                         | `v22.17.0` / `11.4.2`                                       | `node --version`, `npm --version` |
| FastAPI / Uvicorn / Pydantic / httpx                  | `0.118.0` / `0.37.0` / `2.12.0` / `0.28.1`                  | `importlib.metadata`              |
| NumPy / Pandas / SciPy / sklearn / LightGBM           | `2.2.4` / `2.3.3` / `1.15.2` / `1.6.1` / `4.6.0`            | `importlib.metadata`              |
| DuckDB / PyYAML / jsonschema / psutil / pytest / ruff | `2.0.1` / `6.0.3` / `4.25.1` / `7.0.0` / `9.1.1` / `0.16.1` | `importlib.metadata`              |
| Host RAM                                              | `3.97 GB` free / `15.73 GiB` (`16.89 GB`) total             | `psutil.virtual_memory()`         |
| Disk (`C:`)                                           | `198.3 GB` free / `1021.8 GB` total                         | `psutil.disk_usage('C:\\')`       |
| GPU                                                   | `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188 MiB`)           | Verified hardware spec            |

DuckDB `2.0.1` wheel compatibility on Python `3.13.5` is confirmed; pinned clean-room dependencies live in [nexus/requirements.txt](../../nexus/requirements.txt).

---

## 6. Decisions Recorded (N0-5 & N1-6)

Because `docs/decisions.md` already uses `ADR-016`–`ADR-018` for pre-clean-room milestones, the clean-room `nexus/` decisions continue cleanly at **`ADR-019` through `ADR-023`** in [docs/decisions.md](../decisions.md).

---

## 7. Scope Lock (N0-6)

- **Vertical Slice (N4 MVP):** `/` → `/command` → `/lab/discoveries` → `D001` investigation → `/sim` (`SIMULATION` labeled) over the real gated bundle (after freeze).
- **MVP Track Wave 1 (N2-4):** `T01` (codebooks), `T07` (model diversity), `T10` (rejected hypotheses & audits), `T12` (candidate uncertainty).
- **Pre-Freeze Boundary:** N0 and N1 operate strictly read-only on repo metadata and synthetic mock tables until after `2026-11-30 17:59 UTC` freeze (`2026-11-30 23:59 UTC` deadline).
