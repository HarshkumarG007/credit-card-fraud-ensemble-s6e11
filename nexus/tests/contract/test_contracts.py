"""
nexus/tests/contract/test_contracts.py — N1-1
=============================================
Validates all JSON Schemas (Draft 2020-12), OpenAPI 3.1 contract consistency,
and verifies every mock bundle artifact conforms strictly to its schema.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from nexus.research.export_gate import K_MIN, check_bundle

CONTRACTS = ROOT / "nexus" / "contracts"
TABLES_DIR = CONTRACTS / "tables"
MOCK_BUNDLE = ROOT / "nexus" / "mock" / "bundle"


EXPECTED_TABLES = {
    "uncertainty",
    "models",
    "model_graph",
    "corr_matrix",
    "ensemble",
    "features",
    "codebooks",
    "shift",
    "interactions",
    "archetypes",
    "terrain",
    "hard_segments",
    "calibration",
    "score_hist",
    "operating",
    "validity",
    "rejected",
    "simulator",
    "shap_summary",
    "discoveries",
}


class TestSchemasDraft202012:
    def test_all_schemas_valid_draft_2020_12(self):
        schema_files = [
            CONTRACTS / "bundle_manifest.schema.json",
            CONTRACTS / "discovery.schema.json",
            *sorted(TABLES_DIR.glob("*.schema.json")),
        ]
        assert len(schema_files) == 2 + len(EXPECTED_TABLES)
        for sp in schema_files:
            raw = json.loads(sp.read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator.check_schema(raw)

    def test_every_expected_table_has_schema_and_kmin(self):
        present = {p.name.replace(".schema.json", "") for p in TABLES_DIR.glob("*.schema.json")}
        assert present == EXPECTED_TABLES

        # Cell-table schemas must enforce integer n >= 50 in their item contract
        meta_tables = {"model_graph", "corr_matrix", "ensemble", "score_hist", "discoveries"}
        for name in sorted(EXPECTED_TABLES - meta_tables):
            raw = json.loads((TABLES_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))
            row_props = raw["properties"]["rows"]["items"]["properties"]
            assert row_props["n"]["type"] == "integer", f"{name}: n must be integer"
            assert row_props["n"]["minimum"] >= K_MIN, f"{name}: n minimum must be >= {K_MIN}"

        # Meta discoveries table enforces n >= 50 per discovery record
        disc = json.loads((TABLES_DIR / "discoveries.schema.json").read_text(encoding="utf-8"))
        assert disc["properties"]["records"]["items"]["properties"]["n"]["minimum"] >= K_MIN


class TestOpenAPIContract:
    def test_openapi_valid_and_complete(self):
        spec = yaml.safe_load((CONTRACTS / "openapi.yaml").read_text(encoding="utf-8"))
        assert spec["openapi"].startswith("3.1")
        paths = spec["paths"]
        assert len(paths) == 22

        # Static routes must appear and match simulation invariants
        assert "/simulate" in paths
        sim_schema = paths["/simulate"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
        assert sim_schema["properties"]["label"]["enum"] == ["SIMULATION"]
        assert "surrogate_oof_auc" in sim_schema["required"]

        # Header refs exist cleanly in components.headers
        assert {"X-Bundle-Version", "X-Bundle-Hash", "ETag"} <= set(spec["components"]["headers"].keys())


class TestMockBundlePassesGateAndContracts:
    def test_mock_bundle_passes_strict_export_gate(self):
        violations = check_bundle(MOCK_BUNDLE, require_table_schemas=True)
        assert violations == [], f"Mock bundle violations: {violations}"

    def test_mock_discoveries_project_to_api_discovery_schema(self):
        api_schema = json.loads((CONTRACTS / "discovery.schema.json").read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(api_schema, format_checker=jsonschema.FormatChecker())
        bundle_disc = json.loads((MOCK_BUNDLE / "discoveries.json").read_text(encoding="utf-8"))
        assert len(bundle_disc["records"]) == 4
        statuses = {r["status"] for r in bundle_disc["records"]}
        assert statuses == {"Validated", "Exploratory", "Rejected", "Inconclusive"}
        for rec in bundle_disc["records"]:
            api_item = dict(rec)
            api_item["id"] = api_item.pop("discovery_id")
            validator.validate(api_item)
