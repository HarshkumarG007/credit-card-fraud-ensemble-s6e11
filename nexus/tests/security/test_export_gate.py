"""
nexus/tests/security/test_export_gate.py — N2-2 / N1-2
======================================================
Security and contract tests for the export gate.
Every violation fixture must FAIL closed; clean fixtures and mock bundle must PASS.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from nexus.research.export_gate import K_MIN, check_bundle


def _make_minimal_bundle(tmp: Path, row_n: int = K_MIN + 10) -> Path:
    """Create a minimal passing bundle in *tmp*."""
    table_data = {"rows": [{"n": row_n, "metric": 0.123456}]}
    table_text = json.dumps(table_data)
    table_path = tmp / "sample.json"
    table_path.write_text(table_text, encoding="utf-8")
    sha = hashlib.sha256(table_text.encode()).hexdigest()
    manifest = {
        "bundle_version": "1.0.0",
        "generated_at": "2026-12-01T00:00:00+00:00",
        "git_commit": "abc1234",
        "input_hashes": {
            "train_csv":    "a" * 64,
            "test_csv":     "b" * 64,
            "external_csv": "c" * 64,
        },
        "tables": [{
            "name": "sample",
            "path": "sample.json",
            "kind": "cell",
            "rows": 1,
            "sha256": sha,
            "k_min": K_MIN,
        }],
        "discoveries": [],
        "gate": {"passed": True, "version": "1.1.0", "checks": ["all"]},
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp


class TestExportGateClean:
    def test_minimal_bundle_passes(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        errors = check_bundle(bundle)
        assert errors == [], f"Clean bundle should pass. Got: {errors}"

    def test_strict_schema_fails_when_contract_missing(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        errors = check_bundle(bundle, require_table_schemas=True)
        assert any("missing contract schema" in e for e in errors)


class TestExportGateViolations:
    def test_missing_manifest(self, tmp_path: Path):
        errors = check_bundle(tmp_path)
        assert any("manifest.json missing" in e for e in errors)

    def test_forbidden_key_id(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        tpath = tmp_path / "sample.json"
        data = json.loads(tpath.read_text(encoding="utf-8"))
        data["rows"][0]["id"] = "row-001"
        text = json.dumps(data)
        tpath.write_text(text, encoding="utf-8")
        mpath = tmp_path / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"][0]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("forbidden key" in e and "'id'" in e for e in errors)

    def test_n_below_kmin(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path, row_n=K_MIN - 1)
        errors = check_bundle(bundle)
        assert any(f"K_MIN={K_MIN}" in e for e in errors)

    def test_unlisted_file(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        (tmp_path / "secret_rows.json").write_text("{}", encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("not listed" in e for e in errors)

    def test_hash_mismatch(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        (tmp_path / "sample.json").write_text('{"rows":[{"n":999,"tampered":true}]}', encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("hash mismatch" in e for e in errors)

    def test_causal_language_rejected(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        tpath = tmp_path / "sample.json"
        data = {"rows": [{"n": K_MIN + 1, "note": "High amount causes fraud"}]}
        text = json.dumps(data)
        tpath.write_text(text, encoding="utf-8")
        mpath = tmp_path / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"][0]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("causal language" in e for e in errors)

    def test_precision_limit_rejected(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        tpath = tmp_path / "sample.json"
        data = {"rows": [{"n": K_MIN + 1, "metric": 0.123456789}]}
        text = json.dumps(data)
        tpath.write_text(text, encoding="utf-8")
        mpath = tmp_path / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"][0]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("decimal places" in e or "precision" in e for e in errors)
