"""
nexus/api/app/bundle_loader.py — Fail-Closed Bundle Loader & In-Memory DuckDB Views (N3-1)
===========================================================================================
Verifies manifest.json + SHA-256 digests + export gate invariants at startup,
then registers immutable DuckDB tables/views for sub-millisecond parameterized SQL.
Refuses to load on any missing, extra, unverified, or tampered artifact.
"""
from __future__ import annotations

import hashlib
import logging
import sys
import threading
import time
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.research.export_gate import check_bundle, load_json_strict

logger = logging.getLogger("nexus.api.bundle")

REQUIRED_TABLES: tuple[str, ...] = (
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
)


class BundleIntegrityError(RuntimeError):
    """Raised whenever the bundle is missing, invalid, or fails SHA-256 verification."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BundleStore:
    """Thread-safe verified bundle container backed by in-memory DuckDB relations."""

    def __init__(self, bundle_dir: Path, *, require_real_data: bool = False) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.require_real_data = bool(require_real_data)
        self.loaded_at = time.monotonic()
        self.lock = threading.RLock()
        self._closed = False
        self.manifest: dict[str, Any] = {}
        self.manifest_hash: str = ""
        self.bundle_version: str = ""
        self.gate_version: str = ""
        self.is_mock: bool = False
        self.tables: dict[str, Any] = {}
        self.simulator_bins: dict[str, list[dict[str, Any]]] = {}
        self.score_hist_cdf: tuple[list[float], list[float], float] = ([], [], 0.0)
        self.discoveries_by_id: dict[str, dict[str, Any]] = {}
        self._query_cache: OrderedDict[tuple[str, tuple[Any, ...]], list[dict[str, Any]]] = OrderedDict()
        self._query_cache_max = 128
        self._conn = duckdb.connect(":memory:")
        self._load_and_verify()

    def _load_and_verify(self) -> None:
        if not self.bundle_dir.is_dir():
            logger.warning("Missing bundle directory: %s", self.bundle_dir)
            raise BundleIntegrityError("Bundle directory does not exist.")

        root_resolved = self.bundle_dir.resolve()
        manifest_path = self.bundle_dir / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise BundleIntegrityError("manifest.json missing from bundle directory")
        if not manifest_path.resolve().is_relative_to(root_resolved):
            raise BundleIntegrityError("manifest.json resolves outside bundle directory")

        violations = check_bundle(self.bundle_dir, require_table_schemas=True)
        if violations:
            preview = "; ".join(violations[:5])
            raise BundleIntegrityError(f"Bundle failed integrity gate ({len(violations)} error(s)): {preview}")

        manifest_bytes = manifest_path.read_bytes()
        self.manifest_hash = _sha256_bytes(manifest_bytes)
        self.manifest = load_json_strict(manifest_bytes.decode("utf-8"))
        self.bundle_version = str(self.manifest["bundle_version"])
        self.gate_version = str(self.manifest["gate"]["version"])
        self.is_mock = bool(self.manifest.get("is_mock", False))

        if self.require_real_data and self.is_mock:
            raise BundleIntegrityError(
                "Mock bundle rejected when NEXUS_REQUIRE_REAL_DATA is enabled."
            )

        if not self.manifest.get("gate", {}).get("passed", False):
            raise BundleIntegrityError("Manifest gate.passed must be true")

        # Load verified JSON tables and register DuckDB analytical tables
        for meta in self.manifest["tables"]:
            name = meta["name"]
            rel = meta["path"]
            tpath = self.bundle_dir / rel
            if tpath.is_symlink() or not tpath.resolve(strict=True).is_relative_to(root_resolved):
                raise BundleIntegrityError(f"Unsafe table path in manifest: {rel}")
            raw_bytes = tpath.read_bytes()
            if _sha256_bytes(raw_bytes) != meta["sha256"]:
                raise BundleIntegrityError(f"SHA-256 mismatch loading {rel}")
            self.tables[name] = load_json_strict(raw_bytes.decode("utf-8"))

        missing = [name for name in REQUIRED_TABLES if name not in self.tables]
        if missing:
            raise BundleIntegrityError(f"Bundle missing required table(s): {', '.join(missing)}")

        self._precompute_lookups()
        self._register_duckdb_relations()

    def _precompute_lookups(self) -> None:
        bins_by_feat: dict[str, list[dict[str, Any]]] = {}
        for r in self.tables["simulator"]["rows"]:
            bins_by_feat.setdefault(str(r["feature"]), []).append(r)
        for rows in bins_by_feat.values():
            rows.sort(key=lambda x: int(x["bin_index"]))
        self.simulator_bins = bins_by_feat

        counts_by_high: dict[float, float] = {}
        for r in self.tables["score_hist"]["rows"]:
            bh = float(r["bin_high"])
            counts_by_high[bh] = counts_by_high.get(bh, 0.0) + float(r["count"])
        highs = sorted(counts_by_high.keys())
        cum: list[float] = []
        running = 0.0
        for h in highs:
            running += counts_by_high[h]
            cum.append(running)
        self.score_hist_cdf = (highs, cum, running)

        self.discoveries_by_id = {
            str(r["discovery_id"]): dict(r)
            for r in self.tables["discoveries"]["records"]
        }

    def score_percentile(self, score: float) -> float:
        highs, cum, total = self.score_hist_cdf
        if total <= 0 or not highs:
            return 50.0
        idx = bisect_right(highs, score) - 1
        below = cum[idx] if idx >= 0 else 0.0
        return round((below / total) * 100.0, 2)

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

        with self.lock:
            for sql_name, records in df_tables.items():
                if not records:
                    raise BundleIntegrityError(f"Empty required relation rows in {sql_name}")
                df = pd.DataFrame(records)
                self._conn.register(f"_tmp_{sql_name}", df)
                self._conn.execute(f"CREATE OR REPLACE TABLE {sql_name} AS SELECT * FROM _tmp_{sql_name}")
                self._conn.unregister(f"_tmp_{sql_name}")

            if disc_rows:
                df_disc = pd.DataFrame(disc_rows)
            else:
                df_disc = pd.DataFrame({
                    "id": pd.Series(dtype="string"),
                    "track": pd.Series(dtype="string"),
                    "status": pd.Series(dtype="string"),
                    "title": pd.Series(dtype="string"),
                    "question": pd.Series(dtype="string"),
                    "n": pd.Series(dtype="int64"),
                })
            self._conn.register("_tmp_discoveries_index_tbl", df_disc)
            self._conn.execute(
                "CREATE OR REPLACE TABLE discoveries_index_tbl AS SELECT * FROM _tmp_discoveries_index_tbl"
            )
            self._conn.unregister("_tmp_discoveries_index_tbl")

    def get_table(self, name: str) -> dict[str, Any]:
        """Return a loaded verified bundle table while respecting closed-store state."""
        with self.lock:
            if self._closed:
                raise BundleIntegrityError("Bundle store is closed.")
            return self.tables[name]

    def query_dicts(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute parameterized read-only SQL over DuckDB analytical tables with bounded LRU caching."""
        param_key = tuple(params)
        cache_key = (sql, param_key)
        with self.lock:
            if self._closed:
                raise BundleIntegrityError("Bundle store is closed.")
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return [dict(row) for row in cached]
            cur = self._conn.cursor()
            try:
                cur.execute(sql, params)
                cols = [desc[0] for desc in cur.description]
                rows = [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
            finally:
                cur.close()
            self._query_cache[cache_key] = [dict(row) for row in rows]
            if len(self._query_cache) > self._query_cache_max:
                self._query_cache.popitem(last=False)
            return rows

    @property
    def query_cache_size(self) -> int:
        with self.lock:
            return len(self._query_cache)

    def close(self) -> None:
        with self.lock:
            if not self._closed:
                self._closed = True
                self._conn.close()
