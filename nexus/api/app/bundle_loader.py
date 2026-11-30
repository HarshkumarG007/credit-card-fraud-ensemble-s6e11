"""
nexus/api/app/bundle_loader.py — Fail-Closed Bundle Loader & In-Memory DuckDB Views (N3-1)
===========================================================================================
Verifies manifest.json + SHA-256 digests + export gate invariants at startup,
then registers immutable DuckDB tables/views for sub-millisecond parameterized SQL.
Refuses to load on any missing, extra, unverified, or tampered artifact.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.research.export_gate import check_bundle


class BundleIntegrityError(RuntimeError):
    """Raised whenever the bundle is missing, invalid, or fails SHA-256 verification."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BundleStore:
    """Thread-safe verified bundle container backed by in-memory DuckDB relations."""

    def __init__(self, bundle_dir: Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.loaded_at = time.monotonic()
        self.lock = threading.RLock()
        self.manifest: dict[str, Any] = {}
        self.manifest_hash: str = ""
        self.bundle_version: str = ""
        self.gate_version: str = ""
        self.tables: dict[str, Any] = {}
        self._conn = duckdb.connect(":memory:")
        self._load_and_verify()

    def _load_and_verify(self) -> None:
        if not self.bundle_dir.is_dir():
            raise BundleIntegrityError(f"Bundle directory does not exist: {self.bundle_dir}")

        manifest_path = self.bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            raise BundleIntegrityError("manifest.json missing from bundle directory")

        violations = check_bundle(self.bundle_dir, require_table_schemas=True)
        if violations:
            preview = "; ".join(violations[:5])
            raise BundleIntegrityError(f"Bundle failed integrity gate ({len(violations)} error(s)): {preview}")

        manifest_bytes = manifest_path.read_bytes()
        self.manifest_hash = _sha256_bytes(manifest_bytes)
        self.manifest = json.loads(manifest_bytes.decode("utf-8"))
        self.bundle_version = str(self.manifest["bundle_version"])
        self.gate_version = str(self.manifest["gate"]["version"])

        if not self.manifest.get("gate", {}).get("passed", False):
            raise BundleIntegrityError("Manifest gate.passed must be true")

        # Load verified JSON tables and register DuckDB analytical tables
        for meta in self.manifest["tables"]:
            name = meta["name"]
            payload = json.loads((self.bundle_dir / meta["path"]).read_text(encoding="utf-8"))
            self.tables[name] = payload

        self._register_duckdb_relations()

    def _register_duckdb_relations(self) -> None:
        df_tables = {
            "uncertainty_tbl": self.tables["uncertainty"]["rows"],
            "models_tbl": self.tables["models"]["rows"],
            "features_tbl": self.tables["features"]["rows"],
            "codebooks_tbl": self.tables["codebooks"]["rows"],
            "shift_tbl": self.tables["shift"]["rows"],
            "interactions_tbl": self.tables["interactions"]["rows"],
            "archetypes_tbl": self.tables["archetypes"]["rows"],
            "terrain_tbl": self.tables["terrain"]["rows"],
            "hard_segments_tbl": self.tables["hard_segments"]["rows"],
            "calibration_tbl": self.tables["calibration"]["rows"],
            "score_hist_tbl": self.tables["score_hist"]["rows"],
            "operating_tbl": self.tables["operating"]["rows"],
            "validity_tbl": self.tables["validity"]["rows"],
            "rejected_tbl": self.tables["rejected"]["rows"],
            "simulator_tbl": self.tables["simulator"]["rows"],
            "shap_summary_tbl": self.tables["shap_summary"]["rows"],
        }
        # Normalize discovery rows into tabular form alongside raw structured JSON
        disc_rows = [
            {
                "id": r["discovery_id"],
                "track": r["track"],
                "status": r["status"],
                "title": r["title"],
                "question": r["question"],
                "n": r["n"],
            }
            for r in self.tables["discoveries"]["records"]
        ]
        df_tables["discoveries_index_tbl"] = disc_rows

        with self.lock:
            for sql_name, records in df_tables.items():
                df = pd.DataFrame(records)
                self._conn.register(f"_tmp_{sql_name}", df)
                self._conn.execute(f"CREATE OR REPLACE TABLE {sql_name} AS SELECT * FROM _tmp_{sql_name}")
                self._conn.unregister(f"_tmp_{sql_name}")

    def query_dicts(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute parameterized read-only SQL over DuckDB analytical tables."""
        with self.lock:
            cur = self._conn.execute(sql, params)
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def close(self) -> None:
        with self.lock:
            self._conn.close()
