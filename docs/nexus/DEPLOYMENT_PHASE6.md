# NEXUS v2.2 — Phase 6 Free Public Deployment Guide (`Cloudflare Edge` + `Render Free`)

> **Governance Boundary:** Live remote deployment (`git push`, Render provisioning, Cloudflare publish) requires explicit operator credentials and approval. All repository artifacts, Render Blueprints, deterministic artifact packagers, Cloudflare security headers, and cold-start retry handlers are verified locally under `nexus-v2.2-upgrade`.

---

## 1. Architecture Summary (`100%` Free Tier, Zero Competition Raw Rows)

| Tier | Service / Path | Backing Runtime / Contents | Measured Linux `--memory=512m` Footprint |
|---|---|---|---|
| **Static Edge (Primary Portal)** | [nexus/web/](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/nexus/web/package.json) -> Cloudflare (`cf` / Workers Static Assets or Pages) | Vite + React 19 SPA (`MOCK_BUNDLE` purged), [\_headers](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/nexus/web/public/_headers), [\_redirects](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/nexus/web/public/_redirects) | Static edge CDN |
| **Static Edge (Workbench Portal)** | [frontend/](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/frontend/package.json) -> Cloudflare | Lazy `Env 00..08` + Three.js + Plotly SPA, [\_headers](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/frontend/public/_headers), [\_redirects](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/frontend/public/_redirects) | Static edge CDN |
| **Clean-Room API (`Render Free`)** | [nexus/Dockerfile.api](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/nexus/Dockerfile.api) | Tracked `207 KiB` bundle + `registry/` + `ADDITIVE_BINNED_GAM`, dynamic `$PORT`, `NEXUS_WORKERS=1` | `147.97 MiB` RSS / `89.83 MiB` cgroup peak |
| **Workbench API (`Render Free`)** | [Dockerfile.backend](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/Dockerfile.backend) | `22` Parquet cubes + `workbench.duckdb` + pickle-free `SURROGATE_LGBM_GAM` (`0.948053`), dynamic `$PORT`, `NEXUS_WORKERS=1` | `296.03 MiB` RSS / `220.25 MiB` cgroup peak |

---

## 2. Deterministic Workbench Release Tarball (for Remote Render Builds)

Because raw Parquet/DuckDB/surrogate runtime weights (`~22 MiB`) are `.gitignore`d cleanly from Git history:

```bash
python -m nexus.research.build_release_bundle
# Emits deterministic artifacts/release/nexus-workbench-artifacts.tar.gz + .sha256
```

1. Attach `nexus-workbench-artifacts.tar.gz` to the tagged GitHub Release (`>= v2.2`).
2. Set `NEXUS_ARTIFACTS_TAR_URL` (`https://github.com/<owner>/<repo>/releases/download/<tag>/nexus-workbench-artifacts.tar.gz`) and the exact 64-hex `NEXUS_ARTIFACTS_TAR_SHA256` inside Render service build variables declared in [render.yaml](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/render.yaml).
3. [Dockerfile.backend](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/Dockerfile.backend) verifies exact SHA-256 parity before extracting and asserts `verify_runtime_artifacts(force_hash=True)["integrity"] == "VERIFIED"` during build.

*(The **Clean-Room API** needs no release tarball: all verified `nexus/artifacts/bundle/*.json` and `nexus/registry/` files live directly in Git.)*

---

## 3. Cold-Start Wake Resilience & CORS Lock-Down

- Render Free sleeps idle services (~25–45s wakeup). Both [nexus/web/src/api/wakeRetry.ts](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/nexus/web/src/api/wakeRetry.ts) and [frontend/src/api/wakeRetry.ts](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/frontend/src/api/wakeRetry.ts) retry transient `502`/`504` gateway wake responses (or remote `VITE_API_BASE_URL` network errors during `GET` bootstrap) cleanly while rendering *"Backend waking from free-tier sleep, retrying automatically..."* in the UI.
- Explicitly unavailable modes (`503 MODEL_MODE_UNAVAILABLE` for `FULL_ENSEMBLE`) **never** retry and **never** fall back to simulated outputs.
- Set `NEXUS_CORS_ORIGINS` strictly to exact deployed `https://<edge-domain>` origins (wildcard `*` is forbidden at startup).

---

## 4. Operator Rollout Checklist

1. Review & merge `nexus-v2.2-upgrade` cleanly when approved.
2. Deploy [render.yaml](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/render.yaml) on Render (`free` tier) and verify `GET https://<api>/api/v2/health` + `GET https://<api>/api/v2/governance/verification`.
3. Build static portals with production origins:
   ```bash
   VITE_API_BASE_URL=https://nexus-cleanroom-api.onrender.com VITE_DEFAULT_DATA_MODE=api VITE_ALLOW_DEMO_MODE=false npm --prefix nexus/web run build
   VITE_API_BASE_URL=https://nexus-workbench-api.onrender.com npm --prefix frontend run build
   ```
4. Publish via Cloudflare CLI (`cf` / Workers Static Assets or Pages, see [.github/workflows/nexus-deploy.yml](file:///C:/Users/Lenovo/Downloads/Credit%20Card%20Fraud%20Detection/.github/workflows/nexus-deploy.yml)).
5. Update `NEXUS_CORS_ORIGINS` on Render to the final Cloudflare `https://...` hostnames and verify end-to-end `/api/v2/provenance`, `/api/v2/governance/verification`, and `POST /api/v2/score` (`SURROGATE_LGBM_GAM` 200 vs `FULL_ENSEMBLE` 503).
