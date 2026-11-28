"""Read-only DuckDB + Parquet OLAP & SQLite analytical query layer (zero raw competition CSV reads)."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb

ROOT_DIR = Path(__file__).resolve().parent.parent
REP_DIR = ROOT_DIR / "reports"
PARQUET_DIR = ROOT_DIR / "artifacts" / "parquet"
DB_PATH = Path(__file__).resolve().parent / "data" / "workbench.db"
DUCKDB_PATH = Path(__file__).resolve().parent / "data" / "workbench.duckdb"


def _get_conn() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Missing SQLite workbench DB at {DB_PATH}. Run src/deep_excavation.py first.")
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _get_duckdb() -> duckdb.DuckDBPyConnection:
    if not DUCKDB_PATH.exists():
        raise FileNotFoundError(f"Missing DuckDB OLAP store at {DUCKDB_PATH}. Run src/research/nexus_olap.py first.")
    return duckdb.connect(str(DUCKDB_PATH), read_only=True)


@lru_cache(maxsize=1)
def load_deep_excavation_json() -> Dict[str, Any]:
    return json.loads((REP_DIR / "deep_excavation.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_statistical_tests_json() -> Dict[str, Any]:
    return json.loads((REP_DIR / "statistical_tests.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_discovery_registry_json() -> Dict[str, Any]:
    return json.loads((REP_DIR / "discovery_registry.json").read_text(encoding="utf-8"))


def query_models() -> List[Dict[str, Any]]:
    if DUCKDB_PATH.exists():
        with _get_duckdb() as dcon:
            cur = dcon.execute(
                "SELECT model, family, oof_auc, oof_logloss, slot1_weight, in_slot1, coord_x, coord_y, coord_z "
                "FROM models_registry ORDER BY oof_auc DESC"
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
    with _get_conn() as conn:
        rows = conn.execute("SELECT model, family, oof_auc, oof_logloss FROM models ORDER BY oof_auc DESC").fetchall()
        return [dict(r) for r in rows]


def query_ensembles() -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT strategy, nested_oof_auc, nested_logloss, delta_vs_best_single, weights_json "
            "FROM ensembles ORDER BY nested_oof_auc DESC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["weights"] = json.loads(d.pop("weights_json"))
            out.append(d)
        return out


def query_discoveries(
    track_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    epistemic_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        sql = "SELECT * FROM discoveries WHERE 1=1"
        params: list[Any] = []
        if track_filter:
            sql += " AND LOWER(track) LIKE ?"
            params.append(f"%{track_filter.lower()}%")
        if status_filter:
            sql += " AND (LOWER(validation_result) LIKE ? OR LOWER(epistemic_status) LIKE ?)"
            params.extend([f"%{status_filter.lower()}%", f"%{status_filter.lower()}%"])
        if epistemic_filter:
            sql += " AND LOWER(epistemic_status) = ?"
            params.append(epistemic_filter.lower())
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def query_discovery_by_id(discovery_id: str) -> Optional[Dict[str, Any]]:
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM discoveries WHERE UPPER(id) = ?", (discovery_id.upper(),)).fetchone()
        return dict(row) if row else None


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


def query_spatial_ecosystem() -> Dict[str, Any]:
    """Return computed 3D coordinates for Model Diversity MDS, Feature Copula Graph & Archetype Landscape."""
    with _get_duckdb() as dcon:
        m_cur = dcon.execute(
            "SELECT model, family, oof_auc, oof_logloss, slot1_weight, in_slot1, coord_x, coord_y, coord_z "
            "FROM models_registry ORDER BY oof_auc DESC"
        )
        m_cols = [c[0] for c in m_cur.description]
        models_3d = [dict(zip(m_cols, r)) for r in m_cur.fetchall()]

        f_cur = dcon.execute("SELECT * FROM feature_copula_3d ORDER BY mi_bits DESC")
        f_cols = [c[0] for c in f_cur.description]
        feature_nodes = [dict(zip(f_cols, r)) for r in f_cur.fetchall()]

        e_cur = dcon.execute("SELECT * FROM copula_edges ORDER BY strength DESC")
        e_cols = [c[0] for c in e_cur.description]
        feature_edges = [dict(zip(e_cols, r)) for r in e_cur.fetchall()]

        a_cur = dcon.execute("SELECT * FROM archetype_manifold_3d")
        a_cols = [c[0] for c in a_cur.description]
        archetype_3d = [dict(zip(a_cols, r)) for r in a_cur.fetchall()]

    return {
        "models_3d": models_3d,
        "feature_nodes_3d": feature_nodes,
        "feature_edges_3d": feature_edges,
        "archetype_manifold_3d": archetype_3d,
    }


def query_olap_cube(
    merchant_category: Optional[str] = None,
    auth_method: Optional[str] = None,
    active_flags_bucket: Optional[str] = None,
    is_velocity_zero: Optional[bool] = None,
    limit: int = 25,
) -> Dict[str, Any]:
    """Run parameterized DuckDB OLAP aggregation over pre-computed Parquet cubes (zero raw rows)."""
    where_clauses = ["1=1"]
    params: list[Any] = []
    if merchant_category:
        where_clauses.append("merchant_category = ?")
        params.append(merchant_category)
    if auth_method:
        where_clauses.append("auth_method = ?")
        params.append(auth_method)
    if active_flags_bucket:
        where_clauses.append("active_flags_bucket = ?")
        params.append(active_flags_bucket)
    if is_velocity_zero is not None:
        where_clauses.append("is_velocity_zero = ?")
        params.append(bool(is_velocity_zero))

    where_sql = " AND ".join(where_clauses)
    with _get_duckdb() as dcon:
        summary_row = dcon.execute(
            f"""
            SELECT
                COALESCE(SUM(row_count), 0) AS total_rows,
                COALESCE(SUM(fraud_count), 0) AS total_frauds,
                ROUND(100.0 * COALESCE(SUM(fraud_count), 0) / NULLIF(SUM(row_count), 0), 4) AS empirical_fraud_pct,
                ROUND(COALESCE(SUM(total_amount_usd), 0), 2) AS total_volume_usd,
                ROUND(COALESCE(SUM(fraud_dollars), 0), 2) AS fraud_exposure_usd,
                ROUND(
                    SUM(mean_slot1_pred_pct * row_count) / NULLIF(SUM(row_count), 0),
                    4
                ) AS slot1_mean_pred_pct
            FROM olap_segment_cubes
            WHERE {where_sql}
            """,
            params,
        ).fetchone()

        seg_cur = dcon.execute(
            f"""
            SELECT
                merchant_category, auth_method, active_flags_bucket, is_velocity_zero,
                row_count, fraud_count, fraud_rate_pct, wilson_ci_low_pct, wilson_ci_high_pct,
                fraud_dollars, mean_slot1_pred_pct, pred_vs_emp_ratio
            FROM olap_segment_cubes
            WHERE {where_sql}
            ORDER BY fraud_dollars DESC, row_count DESC
            LIMIT ?
            """,
            [*params, int(limit)],
        )
        s_cols = [c[0] for c in seg_cur.description]
        segments = [dict(zip(s_cols, r)) for r in seg_cur.fetchall()]

    return {
        "engine": "DuckDB Read-Only OLAP over Parquet",
        "filters": {
            "merchant_category": merchant_category,
            "auth_method": auth_method,
            "active_flags_bucket": active_flags_bucket,
            "is_velocity_zero": is_velocity_zero,
        },
        "summary": {
            "total_rows": int(summary_row[0] or 0),
            "total_frauds": int(summary_row[1] or 0),
            "empirical_fraud_pct": float(summary_row[2] or 0.0),
            "total_volume_usd": float(summary_row[3] or 0.0),
            "fraud_exposure_usd": float(summary_row[4] or 0.0),
            "slot1_mean_pred_pct": float(summary_row[5] or 0.0),
        },
        "segments": segments,
    }


def build_discovery_export(discovery_ids: Optional[List[str]], fmt: str) -> tuple[str, str]:
    """Build verified research brief export in Markdown, JSON, or CSV format."""
    all_disc = query_discoveries()
    if discovery_ids:
        wanted = {d.strip().upper() for d in discovery_ids if d.strip()}
        selected = [d for d in all_disc if d["id"].upper() in wanted]
    else:
        selected = all_disc

    tests = query_statistical_tests()
    if fmt == "json":
        payload = json.dumps(
            {
                "platform": "NEXUS // FRAUD INTELLIGENCE",
                "exported_count": len(selected),
                "discoveries": selected,
                "fdr_statistical_tests_count": len(tests),
            },
            indent=2,
        )
        return payload, "application/json"

    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "epistemic_status", "track", "title", "sample_size", "effect_size", "statistical_evidence", "limitations"])
        for d in selected:
            writer.writerow([
                d["id"],
                d.get("epistemic_status", "Validated"),
                d["track"],
                d["title"],
                d["sample_size"],
                d["effect_size"],
                d["statistical_evidence"],
                d["limitations"],
            ])
        return buf.getvalue(), "text/csv"

    # Default: publication-ready Markdown brief
    lines = [
        "# NEXUS // Fraud Intelligence Discovery Brief",
        "",
        f"**Included Discoveries:** {len(selected)} | **Benchmark:** Slot 1 `0.949422` OOF ROC-AUC (`0.94960` Public LB) | **Privacy:** Aggregate Evidence Only",
        "",
    ]
    for d in selected:
        lines.extend([
            f"## {d['id']} [{d.get('epistemic_status', 'Validated')}] — {d['title']}",
            f"- **Research Track:** {d['track']}",
            f"- **Hypothesis:** {d['hypothesis']}",
            f"- **Methodology:** {d['methodology']} (`{d['sample_size']}`)",
            f"- **Statistical Evidence:** {d['statistical_evidence']}",
            f"- **Effect Size:** {d['effect_size']}",
            f"- **Validation Result:** {d['validation_result']}",
            f"- **Limitations:** {d['limitations']}",
            f"- **Reproducibility:** `{d['reproducibility']}`",
            "",
        ])
    return "\n".join(lines), "text/markdown"
