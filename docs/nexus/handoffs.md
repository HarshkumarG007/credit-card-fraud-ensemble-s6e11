# NEXUS Cross-Agent Contract Handoffs

> **Governed by:** `NEXUS_AGENTIC_PLAN.md` §4 Rule 3 & Appendix A Rule 6 (`ADR-020`, `ADR-022`).
> Any contract gap requiring attention from `A0` goes here rather than editing `nexus/contracts/` directly from `A2`/`A3`.

---

## Handoff Log

| ID | From -> To | Subject | Resolution Status |
|---|---|---|---|
| **HO-001** | `A1` -> `A0 / A2` | **`discoveries.json` identifier key vs. `FORBIDDEN_KEYS` (`"id"`):** Appendix C blocks `"id"` anywhere inside exported bundle tables (`nexus/research/export_gate.py`). | **Resolved in N1:** Bundle `discoveries.json` uses `discovery_id` (`^D[0-9]{3}$`, enforced by `nexus/contracts/tables/discoveries.schema.json`). `A2` (`nexus/api`) will project `discovery_id -> id` cleanly when serving `/api/v1/discoveries` to satisfy `nexus/contracts/discovery.schema.json`. |
| **HO-002** | `A1` -> `A0 / A2` | **Model graph & table identifier key (`model_id` vs `id`):** Same `FORBIDDEN_KEYS` constraint applies to `models.json` and `model_graph.json`. | **Resolved in N1:** `openapi.yaml` (`/models`, `/models/{model_id}`, `/models/graph`) aligned directly to `model_id` (`^M[0-9]{2}$`) so zero translation is needed. |
| **HO-003** | `A1` -> `A0` | **Staging blend OOF derivation (`N0-3`):** Top-level `oof/` holds 92 Level-1 arrays; `slot1_oof.npy` is not saved as a static file. | **Code Ready (`Execution Post-Freeze`):** Standalone clean-room reconstructor implemented in `nexus/research/common/derive_blend_oof.py` and verified zero-val-leakage on synthetic 5-fold data (`nexus/tests/research/test_common_stats.py`); execution against `oof/*.npy` + `reports/nested_stack_manifest.json` (`0.949422`) waits for post-freeze N2. |
| **HO-004** | `A3` -> `A0 / A4` | **Clean-room React 19 toolchain:** React `19.3.1` pinned in `nexus/web/package.json` (`npm ls react` deduped single copy). | **Resolved in N1 (`ADR-023`):** Compatible with `@react-three/fiber` v9 / `@react-three/drei` v10 for `N4-7` onward; N1 remains strictly 2D SVG/Tailwind (`~88 kB` gzip). |
