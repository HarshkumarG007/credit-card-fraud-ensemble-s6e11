# Phase 01 — NEXUS // FRAUD INTELLIGENCE Product & Visual Design System

- **Identity:** **NEXUS // FRAUD INTELLIGENCE** — *"See the patterns. Understand the risk. Reveal the unseen."*
- **Status:** Phase 01–06 Implemented & Verified (`v2.0` · `2026-11-29`) · Governed by `ADR-017`
- **Design Ethos:** An advanced financial intelligence command center and scientific research laboratory (Visual Direction `01`: `65%` analytical clarity / `25%` WebGL spatial intelligence / `10%` restrained motion). Every visual surface encodes computed mathematical evidence; zero decorative "sci-fi filler" metrics, zero uncalibrated black-box claims, air-gapped local-first execution (`0` external requests), and hardware-budgeted rendering across ordinary laptops.

---

## 1. Visual DNA & Dual-Theme Token Specification

### Core Signal Palette (Semantic Only)
| Role | Token | Dark Mode (Primary) | Light Mode (Secondary) | Analytical Meaning |
|---|---|---|---|---|
| **01 Electric Cyan** | `--nx-cyan` | `#00e5ff` (`#06b6d4` muted) | `#0284c7` | Primary intelligence signals, Slot 1 benchmarks, active focus |
| **02 Neural Violet** | `--nx-violet` | `#8b5cf6` (`#a78bfa` text) | `#6d28d9` | AI ensemble structure, neural families (`TabM`, `ResMLP`), SHAP interactions |
| **03 Signal Emerald** | `--nx-emerald` | `#10b981` | `#059669` | Validated discoveries, calibrated reliability, protective safe harbors |
| **04 Amber Alert** | `--nx-amber` | `#f59e0b` | `#d97706` | Warnings, generative distribution shift, elevated watch tier, `[Synthetic Simulation]` |
| **Risk Coral (Threshold Alert)** | `--nx-coral` | `#f43f5e` | `#e11d48` | Fraud concentration hotspots, Rejected hypotheses, FN failure shifts |

### Surface Hierarchy & Typography
- **Dark-First Command Surfaces:** Obsidian base `#050811`, navy command panel `rgba(11, 17, 32, 0.78)` with subtle `1px solid rgba(148, 163, 184, 0.14)` hairline border, frosted glass `backdrop-filter: blur(12px)`, and faint `24px` blueprint reticle grid (`opacity: 0.04`).
- **Crisp Research Light Mode (Secondary Toggle):** Porcelain canvas `#f8fafc`, elevated card `#ffffff`, crisp hairline `#e2e8f0`, high-contrast slate typography `#0f172a` preserving identical semantic signal hierarchy for printable / daytime scientific reading.
- **Typography Scale:** UI Sans `Inter` (tight tracking `-0.02em` on display titles), Numeric / Telemetry Monospace `JetBrains Mono` (`font-variant-numeric: tabular-nums` enforced on every AUC, `beta`, `q`-value, dollar figure, and log-odds logit).

---

## 2. Information Architecture: Spatial Environments (`01..06`)

Instead of generic flat admin tabs, NEXUS organizes the journey into specialized environments triggered from a smooth persistent Command Dock + Command Palette (`Ctrl/Cmd + K`):

| Env | Name | Core Purpose | Primary Modality |
|---|---|---|---|
| **00** | **Cinematic Entry / Intelligence Core** | First-impression portal ("Beyond the visible signal. Explore 699,960 transactions...") + live system telemetry + 3-way launch (`ENTER INTELLIGENCE CENTER`, `RESEARCH ENGINE`, `LIVE SIMULATION`) | **3D R3F Core + GLSL Pulse Shader** (auto-degrades cleanly in WebGL-off / Reduced Motion) |
| **01** | **Command Center (`Overview`)** | 45-model library summary, Slot 1 (`0.949422` / LB `0.94960`) vs Best Single, Interactive 3D Six-Family Disagreement Constellation, Discovery Pulse ticker | **Hybrid:** Interactive 3D Family Constellation + Recharts bar rankings |
| **02** | **Intelligence Discovery Engine** | **Intellectual Centerpiece:** Browse/filter findings by `Validated` / `Exploratory` / `Rejected` / `Inconclusive`; open **dedicated Investigation View** per `DISC-xx`; **Bookmark**, **Side-by-Side Compare**, and **Export** (`Markdown` / `JSON` / `CSV`) | **2D Precision Evidence Views** (Plotly / Recharts custom per-discovery evidence charts) + Comparison Drawer |
| **03** | **Dataset & Generator Forensics Lab** | Reverse-engineer Orig (`20k`) vs Synth (`700k`), Finite Discrete Codebooks (`98.5–100%` repetition), Interactive **3D Feature-Copula & MI Relationship Graph**, DuckDB OLAP Multi-Dimensional Slice Query Panel | **Interactive 3D Copula Network** + Plotly divergence distributions & quantile escalation |
| **04** | **Archetype & Failure Manifold Lab** | **Rotatable & Zoomable 3D Fraud Archetype Landscape** (`K=4` `A0..A3` + Stealth FN density clouds, privacy-safe binned spatial projection), Haldane-Anscombe Saturation Contrasts, Error Forensics & Resolution Ambiguity Ceiling | **3D Archetype Landscape** + 2D Haldane-Anscombe contrast plots & TreeSHAP/ALE curves |
| **05** | **Ensemble Intelligence & Calibration Studio** | Six-Family Regime Dominance Matrix (`TabM PLE +156 bps` on `vel==0`), 15-bin Quantile Reliability Calibration, Operational Queue & Financial ROI Optimizer (Bug #1 fixed) | **2D Exact Scientific Plots** (Plotly multi-trace & Recharts dual-axis) |
| **06** | **Live Simulation & Inference Sandbox** | 24-feature scenario builder + 1-click Archetype Centroid loaders + `[Synthetic Simulation]` LightGBM + Spline-GAM scoring (`0.948053`) + live bidirectional TreeSHAP waterfall + Compare vs Benchmark | **2D Interactive Control Console** + Live TreeSHAP Waterfall |

---

## 3. 3D vs. 2D Visualization Charter & GPU/Performance Budget

> **Non-Negotiable Rule:** Never distort quantitative comparisons in 3D perspective. Calibration reliability lines, SHAP bar charts, Haldane-Anscombe effect comparisons, quantile fraud curves, and ROI surfaces stay strictly **2D** (`Plotly` / `Recharts`). Reserve `Three.js` + `@react-three/fiber` + `@react-three/drei` strictly for high-value spatial structure:

1. **Intelligence Core (`Env 00`):** 24 outer orbital nodes representing raw features orbiting 6 family inner cores (`LGB`, `XGB`, `CatBoost`, `Spline-GAM`, `TabM`, `PyTorch ResMLP`) sized by `Slot 1` stacker weight and connected by Spearman `r` filaments. Subtle custom GLSL volumetric fresnel core shader (`<= 600` vertices, instanced particles `<= 1,500`).
2. **Interactive 3D Feature-Copula Dependence Graph (`Env 03`):** Nodes positioned in spherical force layout by Target Mutual Information (`r_radial`) and domain cluster (`Monetary`, `Velocity`, `Identity/Geo`, `Security`); edge thickness encodes `|Spearman r|` or `|Orig-vs-Synth Copula Δr|`. Clicking any node pins its divergence + quantile summary.
3. **3D Fraud Archetype & Stealth Density Landscape (`Env 04`):** Rotatable/zoomable terrain + spatial points rendered from pre-computed `3D` PCA / binned manifold coordinates (`x, y, fraud_density_z`), contrasting high-flag outlier peaks vs dense low-flag stealth basins (zero raw rows).
4. **3D Six-Family Disagreement Space (`Env 01 / 05`):** Spatial MDS/SVD embedding of the 45 Level-1 models from the real pairwise Spearman/residual correlation matrices—visually clustering GBDT clones vs orthogonal neural & GAM families!

### Hardware Performance, Fallback & Accessibility Gates
- **Lazy Code-Splitting:** Every 3D canvas (`React.lazy` + `Suspense`) loads on demand only when active; non-3D views achieve ultra-fast first paint.
- **Framerate Cap & GPU Budget:** `dpr={[1, 1.5]}`, instanced meshes instead of per-particle draw calls, `frameloop="demand"` or subtle throttled orbit (`pause` when tab hidden via `document.visibilityState`).
- **Graceful WebGL Fallback & Reduced Motion Toggle:** Auto-detects `WebGL2RenderingContext` availability and OS `(prefers-reduced-motion: reduce)`, PLUS an instant header toggle **`Motion & 3D: Full / Reduced / 2D Safe`** rendering crisp interactive SVG topology diagrams when WebGL/3D is disabled!
- **Framer Motion + GSAP Discipline:** GSAP runs exclusively on the controlled cinematic entry sequence (auto-skipped if Reduced Motion active); Framer Motion handles crisp `180ms–260ms` layout transitions (`AnimatePresence`, `layoutId` dock indicator).

---

## 4. Target Upgraded Backend Architecture (`Phase 03`)

```text
[Read-Only Raw Vault + External 20k]
        │ (offline only - never queried at request time)
        ▼
[Stage A 12-Track Research Engine (Python + Polars + PyArrow)]
        │ exports aggregates, OLAP cubes, 3D coords, discoveries, model registry
        ├──► artifacts/parquet/*.parquet   (columnar aggregate cubes & 45-model registry)
        ├──► backend/data/workbench.duckdb (DuckDB analytical SQL read-only store)
        ├──► backend/data/workbench.db     (SQLite compatibility metadata)
        └──► reports/*.json                (versioned schemas + epistemic tags)
                │
                ▼
[FastAPI Services (backend/main.py)]
  ├── Research API   (/api/overview, /api/eda, /api/archetypes, /api/forensics-xai, /api/research/cube)
  ├── Discovery API  (/api/discoveries?status=&track=, /api/discoveries/{id}, /api/discoveries/compare)
  ├── Export API     (/api/export/report?format=md|json|csv&ids=...)  <- feeds Discovery bookmarks & report export!
  ├── Simulation API (/api/thresholds, POST /api/simulate-threshold)  <- Bug #1 fixed (recovery_rate + cost)
  └── Inference API  (POST /api/score [Synthetic Simulation], Bug #2 synced Literal categories)
```

---

## 5. Discovery Engine Epistemic Governance Matrix (`Phase 02–03`)

Upgrade existing `DISC-01`..`DISC-09` + new explicit `Exploratory` / `Inconclusive` probes into clean machine-readable states:
- **`Validated` (`6+` records):** BH FDR `q < 0.01`, non-trivial effect size, and replication across independent folds/datasets (e.g., Discrete Codebooks `DISC-01`, Protective Gates `DISC-04`, Geo Saturation `DISC-05 / ST-10`, Six-Family Lift `DISC-08`).
- **`Exploratory` (`2` records):** Reproducible structural signal needing real-stream validation outside CTGAN assumptions—e.g., *Surrogate Neural Advantage in Zero-Velocity Sub-Regime (`TabM +156 bps`, `n_pos=19`)* and *Round-Dollar `.00` Spike (`OR=1.264, Cramer's V=0.00295`, tiny practical effect despite significance)*.
- **`Rejected` (`3` records):** Formally tested & disproved hypotheses—e.g., *Row ID Target Leakage (`r=-0.000644, q=0.59`)*, *Intraday Hour Seasonality (`Cramer's V=0.00341`)*, *Appending 20k Raw Original Rows Improves CV (`-0.000220`)*, and *Global Outlier-Only Fraud Hypothesis (`IsoForest 0.8666` vs Supervised `0.9494`)* / *No Auth x CVV>=2 Non-Additivity (`ST-11 p=0.361`)*.
- **`Inconclusive` (`1` record):** High-flag extreme cells (`active_flags == 5`, `n = 4`, `100.0%` rate but massive Wilson `95% CI [51.0%, 100.0%]` + sparse cell instability).

---

## 6. Phased Execution Exit Criteria (`Phases 02 -> 06`)

1. **Phase 02 — Deep Research & Parquet/DuckDB Export Upgrade:** Export multi-dimensional aggregate cubes (`parquet`), compute 3D coordinate embeddings (MDS model diversity matrix, 3D Copula force layout, 3D Archetype density surface), formalize `Validated / Exploratory / Rejected / Inconclusive` discovery statuses, build DuckDB store (`workbench.duckdb`), verify reproducible build (`< 11.5 GB` RAM).
2. **Phase 03 — Backend Intelligence Upgrade:** Fix Bug #1 (`simulate-threshold` cost + `recovery_rate` using true fraud dollars) & Bug #2 (`DeviceTypeLiteral` exact vocab), integrate DuckDB analytical slice endpoint, Discovery Detail/Compare endpoints, Export API (`md`/`json`/`csv`), expand `tests/test_workbench.py`.
3. **Phase 04 — NEXUS Frontend:** Build complete dual-theme (Dark-First + Light Mode) NEXUS UI with lazy-loaded 3D Intelligence Core (`GLSL`), 3D Feature Graph, 3D Archetype Terrain, 3D Model Diversity Cloud, Framer Motion + GSAP animations, Discovery Investigation & Comparison/Export Engine, Plotly + Recharts charts, WebGL/Reduced-Motion fallbacks, and mobile responsiveness.
4. **Phase 05 — Integration & Beast-Mode Quality:** Full `pytest` suite, Vite production chunk-split build, Vitest UI tests, headless Playwright E2E walkthrough + WebGL fallback + a11y reduced-motion verification, security/handle-leak audit.
5. **Phase 06 — Portfolio Release:** Multi-stage Docker / `docker-compose.yml`, updated `README.md` / architecture Mermaid / docs sync, live demo verification.
