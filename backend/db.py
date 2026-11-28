"""Read-only SQLite + aggregate JSON data access layer (zero raw competition CSV reads)."""

from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
REP_DIR = ROOT_DIR / "reports"
DB_PATH = Path(__file__).resolve().parent / "data" / "workbench.db"


def _get_conn() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Missing SQLite workbench DB at {DB_PATH}. Run src/deep_excavation.py first.")
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@lru_cache(maxsize=1)
def load_deep_excavation_json() -> Dict[str, Any]:
    path = REP_DIR / "deep_excavation.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_statistical_tests_json() -> Dict[str, Any]:
    return json.loads((REP_DIR / "statistical_tests.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_discovery_registry_json() -> Dict[str, Any]:
    return json.loads((REP_DIR / "discovery_registry.json").read_text(encoding="utf-8"))


def query_models() -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute("SELECT model, family, oof_auc, oof_logloss FROM models ORDER BY oof_auc DESC").fetchall()
        return [dict(r) for r in rows]


def query_ensembles() -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT strategy, nested_oof_auc, nested_logloss, delta_vs_best_single, weights_json FROM ensembles ORDER BY nested_oof_auc DESC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["weights"] = json.loads(d.pop("weights_json"))
            out.append(d)
        return out


def query_discoveries(track_filter: str | None = None, status_filter: str | None = None) -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        sql = "SELECT * FROM discoveries WHERE 1=1"
        params: list[Any] = []
        if track_filter:
            sql += " AND LOWER(track) LIKE ?"
            params.append(f"%{track_filter.lower()}%")
        if status_filter:
            sql += " AND LOWER(validation_result) LIKE ?"
            params.append(f"%{status_filter.lower()}%")
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def query_statistical_tests() -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM statistical_tests ORDER BY id").fetchall()
        return [dict(r) for r in rows]


def query_archetypes() -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM fraud_archetypes ORDER BY cluster_id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["means"] = json.loads(d.pop("means_json"))
            d["synthetic_centroid"] = json.loads(d.pop("synthetic_centroid_json"))
            out.append(d)
        return out


def query_operating_points() -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM operating_points ORDER BY alert_rate_pct ASC").fetchall()
        return [dict(r) for r in rows]


def query_overview_kpis() -> Dict[str, Any]:
    with _get_conn() as conn:
        row = conn.execute("SELECT value_json FROM metadata WHERE key = ?", ("overview_kpis",)).fetchone()
        return json.loads(row["value_json"]) if row else {}
