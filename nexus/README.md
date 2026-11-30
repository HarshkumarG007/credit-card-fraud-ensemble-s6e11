# NEXUS // Clean-Room Research Workbench (`nexus/`)

Clean-room scientific research, aggregate verification gate, DuckDB/FastAPI analytical server, and WebGL2 + 2D-safe portal for the **Kaggle S6E11 Credit Card Fraud Detection** benchmark.

> Zero raw competition rows ever enter `nexus/artifacts/bundle/`, API responses, or browser state. Every tabular cell enforces `K_MIN = 50`, `<= 6` decimal rounding, SHA-256 manifest verification, strict JSON parsing, and non-causal association qualifiers.

---

## Directory Layout

| Path | Role |
|---|---|
| `nexus/contracts/` | Frozen Draft 2020-12 JSON schemas (`manifest`, `discovery`, `20` tables) & OpenAPI `3.1.0` (`22` routes) |
| `nexus/research/` | Read-only 12-track research engine (`build_bundle.py`, `common/`, `tracks/`) + fail-closed `export_gate.py` (`GATE_VERSION = 1.2.0`) |
| `nexus/artifacts/bundle/` | Verified `1.0.0` aggregate bundle (`20` tables + `manifest.json`, `is_mock: false`) |
| `nexus/mock/` | Deterministic zero-data synthetic bundle generator matching all `20` table schemas (`is_mock: true`) |
| `nexus/api/` | FastAPI + in-memory DuckDB read-only analytical server with pure ASGI body/rate/security middleware |
| `nexus/web/` | React `19` + TypeScript + Tailwind + zero-dependency lazy WebGL2 spatial engine + `2D: WebGL Safe` fallbacks |
| `nexus/notebooks/` | Self-contained clean-room bundle walkthrough notebook (`nexus_research_walkthrough.ipynb`) |
| `nexus/tests/` | `57` pytest tests covering guards, contracts, export gate, API fuzzing, real-bundle parity, and N2 math |

---

## Quickstart (Local)

### 1. Generate or Verify the Bundle

```bash
python -u nexus/research/build_bundle.py
python nexus/research/export_gate.py nexus/artifacts/bundle --strict-schemas
```

### 2. Serve API + Frontend (`?mode=api`)

```bash
# Terminal 1: FastAPI + DuckDB on 127.0.0.1:8001 pointing at verified N2 bundle
NEXUS_BUNDLE_DIR=nexus/artifacts/bundle NEXUS_STRICT_STARTUP=true \
  python -m uvicorn nexus.api.app.main:app --host 127.0.0.1 --port 8001

# Terminal 2: Vite SPA preview on 127.0.0.1:4174 -> http://127.0.0.1:4174/?mode=api
npm --prefix nexus/web run build
npm --prefix nexus/web run preview -- --host 127.0.0.1 --port 4174 --strictPort
```

### 3. Containerized Local Stack (Read-Only Non-Root)

```bash
docker compose -f nexus/docker-compose.yml config --quiet
docker compose -f nexus/docker-compose.yml up --build
# Open http://127.0.0.1:4174/?mode=api
```

---

## Verification Gate Suite

```bash
python nexus/research/export_gate.py nexus/mock/bundle --strict-schemas
python nexus/research/export_gate.py nexus/artifacts/bundle --strict-schemas
ruff check nexus/
python -m pytest nexus/tests/ -v
npm --prefix nexus/web run check:react
npm --prefix nexus/web run build
npm --prefix nexus/web test
python -u nexus/web/e2e/n1_smoke.py
python -u nexus/web/e2e/n4_fullstack_mock.py
python -u nexus/web/e2e/n4b_real_bundle.py
```
