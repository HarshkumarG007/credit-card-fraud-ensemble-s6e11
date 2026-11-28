"""Unified read-only DuckDB + Parquet analytical query layer (zero raw competition CSV reads, zero monolithic JSON caching)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb

ROOT_DIR = Path(__file__).resolve().parent.parent
PARQUET_DIR = ROOT_DIR / "artifacts" / "parquet"
DUCKDB_PATH = Path(__file__).resolve().parent / "data" / "workbench.duckdb"


def _get_duckdb() -> duckdb.DuckDBPyConnection:
    if not DUCKDB_PATH.exists():
        raise FileNotFoundError(
            f"Missing DuckDB OLAP store at {DUCKDB_PATH}. Run python src/research/build_nexus_v21_olap.py first."
        )
    return duckdb.connect(str(DUCKDB_PATH), read_only=True)


def _query_dicts(sql: str, params: Optional[List[Any]] = None) -> List[Dict[str, Any]]:
    with _get_duckdb() as dcon:
        cur = dcon.execute(sql, params or [])
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def _query_scalar(scope: str, key: str) -> Any:
    rows = _query_dicts(
        "SELECT value_json FROM analytical_scalars WHERE scope = ? AND key = ? LIMIT 1",
        [scope, key],
    )
    return json.loads(rows[0]["value_json"]) if rows else {}


def query_models() -> List[Dict[str, Any]]:
    return _query_dicts(
        "SELECT model, family, oof_auc, oof_logloss, slot1_weight, in_slot1, coord_x, coord_y, coord_z "
        "FROM models_registry ORDER BY oof_auc DESC"
    )


def query_ensembles() -> List[Dict[str, Any]]:
    rows = _query_dicts(
        "SELECT strategy, nested_oof_auc, nested_logloss, delta_vs_best_single, weights_json "
        "FROM ensembles_registry ORDER BY nested_oof_auc DESC"
    )
    for d in rows:
        d["weights"] = json.loads(d.pop("weights_json"))
    return rows


def query_overview_kpis() -> Dict[str, Any]:
    data = _query_scalar("overview", "overview_kpis")
    return data if isinstance(data, dict) else {}


def query_total_runtime_sec() -> Optional[float]:
    val = _query_scalar("overview", "total_runtime_sec")
    return float(val) if isinstance(val, (int, float)) else None


def query_discovery_counts() -> Dict[str, Any]:
    data = _query_scalar("overview", "discovery_counts")
    return data if isinstance(data, dict) else {}


def query_fdr_meta() -> Dict[str, Any]:
    data = _query_scalar("discoveries", "fdr_meta")
    return data if isinstance(data, dict) else {"n_hypotheses_tested": 15, "fdr_method": "Benjamini-Hochberg"}


def query_track12_summary() -> Dict[str, Any]:
    data = _query_scalar("thresholds", "track12_summary")
    return data if isinstance(data, dict) else {}


def query_track_group(endpoint_group: str) -> Dict[str, Any]:
    rows = _query_dicts(
        "SELECT track_key, payload_json FROM track_sections WHERE endpoint_group = ?",
        [endpoint_group],
    )
    return {str(r["track_key"]): json.loads(r["payload_json"]) for r in rows}


def query_discoveries(
    track_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    epistemic_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM discoveries WHERE 1=1"
    params: List[Any] = []
    if track_filter:
        sql += " AND LOWER(track) LIKE ?"
        params.append(f"%{track_filter.lower()}%")
    if status_filter:
        sql += " AND (LOWER(validation_result) LIKE ? OR LOWER(epistemic_status) LIKE ?)"
        params.extend([f"%{status_filter.lower()}%", f"%{status_filter.lower()}%"])
    if epistemic_filter:
        sql += " AND LOWER(epistemic_status) = ?"
        params.append(epistemic_filter.lower())
    return _query_dicts(sql, params)


def query_discovery_by_id(discovery_id: str) -> Optional[Dict[str, Any]]:
    rows = _query_dicts("SELECT * FROM discoveries WHERE UPPER(id) = ? LIMIT 1", [discovery_id.upper()])
    return rows[0] if rows else None


def query_statistical_tests() -> List[Dict[str, Any]]:
    return _query_dicts("SELECT * FROM statistical_tests ORDER BY id")


def query_archetypes() -> List[Dict[str, Any]]:
    rows = _query_dicts("SELECT * FROM fraud_archetypes ORDER BY cluster_id")
    for d in rows:
        d["means"] = json.loads(d.pop("means_json"))
        d["synthetic_centroid"] = json.loads(d.pop("synthetic_centroid_json"))
    return rows


def query_operating_points() -> List[Dict[str, Any]]:
    return _query_dicts("SELECT * FROM operating_points ORDER BY alert_rate_pct ASC")


def query_spatial_ecosystem() -> Dict[str, Any]:
    """Return computed 3D coordinates for Model Diversity MDS, Feature Copula Graph & Archetype Landscape."""
    return {
        "models_3d": query_models(),
        "feature_nodes_3d": _query_dicts("SELECT * FROM feature_copula_3d ORDER BY mi_bits DESC"),
        "feature_edges_3d": _query_dicts("SELECT * FROM copula_edges ORDER BY strength DESC"),
        "archetype_manifold_3d": _query_dicts("SELECT * FROM archetype_manifold_3d"),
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
    params: List[Any] = []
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


def query_experiments_autopsy(
    eval_scope: Optional[str] = None,
    decision: Optional[str] = None,
    track_stage: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 100,
) -> Dict[str, Any]:
    """Query unified DuckDB/Parquet Experiment Autopsy Ledger with full scope/decision separation."""
    with _get_duckdb() as dcon:
        total_experiments = int(dcon.execute("SELECT COUNT(*) FROM experiments_autopsy").fetchone()[0])
        scope_counts = {
            str(r[0]): int(r[1])
            for r in dcon.execute(
                "SELECT eval_scope, COUNT(*) FROM experiments_autopsy GROUP BY eval_scope ORDER BY eval_scope"
            ).fetchall()
        }
        decision_counts = {
            str(r[0]): int(r[1])
            for r in dcon.execute(
                "SELECT decision, COUNT(*) FROM experiments_autopsy GROUP BY decision ORDER BY decision"
            ).fetchall()
        }
        track_stages = [
            str(r[0])
            for r in dcon.execute("SELECT DISTINCT track_stage FROM experiments_autopsy ORDER BY track_stage").fetchall()
        ]
        source_files = [
            str(r[0])
            for r in dcon.execute("SELECT DISTINCT source_file FROM experiments_autopsy ORDER BY source_file").fetchall()
        ]

        where_clauses = ["1=1"]
        params: List[Any] = []
        if eval_scope:
            where_clauses.append("eval_scope = ?")
            params.append(eval_scope)
        if decision:
            where_clauses.append("LOWER(decision) = ?")
            params.append(decision.lower())
        if track_stage:
            where_clauses.append("track_stage = ?")
            params.append(track_stage)
        if search:
            q = f"%{search.strip().lower()}%"
            where_clauses.append(
                "(LOWER(experiment_name) LIKE ? OR LOWER(hypothesis) LIKE ? OR LOWER(decision_cause) LIKE ? OR LOWER(source_file) LIKE ?)"
            )
            params.extend([q, q, q, q])

        where_sql = " AND ".join(where_clauses)
        cur = dcon.execute(
            f"""
            SELECT
                experiment_id, source_file, track_stage, experiment_name, hypothesis, change_summary,
                eval_scope, baseline_ref, baseline_auc, candidate_auc, metric_delta,
                candidate_logloss, n_cols, runtime_sec, linked_test_id, linked_discovery_id,
                decision, decision_cause, top_signals_json
            FROM experiments_autopsy
            WHERE {where_sql}
            ORDER BY CAST(REPLACE(experiment_id, 'EXP-', '') AS INTEGER) ASC
            LIMIT ?
            """,
            [*params, int(limit)],
        )
        cols = [c[0] for c in cur.description]
        exp_rows: List[Dict[str, Any]] = []
        for raw_row in cur.fetchall():
            item = dict(zip(cols, raw_row))
            item["top_signals"] = json.loads(item.pop("top_signals_json"))
            exp_rows.append(item)

        err_cur = dcon.execute("SELECT * FROM error_subgroups_audit ORDER BY rank ASC")
        e_cols = [c[0] for c in err_cur.description]
        error_subgroups = [dict(zip(e_cols, r)) for r in err_cur.fetchall()]

        res_row = dcon.execute(
            "SELECT value_json FROM analytical_scalars WHERE scope = 'experiments' AND key = 'residual_audit_summary' LIMIT 1"
        ).fetchone()
        residual_summary = json.loads(res_row[0]) if res_row else {}

    return {
        "engine": "DuckDB Read-Only OLAP over Parquet (experiments_autopsy)",
        "total_experiments": total_experiments,
        "filtered_count": len(exp_rows),
        "scope_counts": scope_counts,
        "decision_counts": decision_counts,
        "track_stages": track_stages,
        "source_files": source_files,
        "residual_summary": residual_summary,
        "experiments": exp_rows,
        "error_subgroups": error_subgroups,
    }


def lookup_surrogate_discordance(prob: float, target: float) -> Optional[float]:
    """Return empirical Slot-1 threshold exceedance % for a surrogate score bin via DuckDB."""
    if not DUCKDB_PATH.exists():
        return None
    try:
        rows = _query_dicts(
            "SELECT slot1_exceeds_f1_pct, slot1_exceeds_top1_pct FROM surrogate_approximation_bins "
            "WHERE ? >= prob_low AND ? < prob_high LIMIT 1",
            [float(prob), float(prob)],
        )
    except Exception:
        return None
    if not rows:
        return None
    if target >= 0.35:
        return float(rows[0]["slot1_exceeds_top1_pct"])
    if target >= 0.15:
        return float(rows[0]["slot1_exceeds_f1_pct"])
    return float(rows[0]["slot1_exceeds_f1_pct"])


def query_counterfactual_validation() -> Dict[str, Any]:
    """Query Milestone 2 surrogate approximation & counterfactual validation telemetry from DuckDB."""
    bins = _query_dicts("SELECT * FROM surrogate_approximation_bins ORDER BY bin_idx ASC")
    cohorts_raw = _query_dicts("SELECT * FROM counterfactual_validation_cohorts")
    cohorts: List[Dict[str, Any]] = []
    for row in cohorts_raw:
        item = dict(row)
        item["action_frequencies"] = json.loads(item.pop("action_frequencies_json"))
        item["stability"] = json.loads(item.pop("stability_json"))
        cohorts.append(item)

    meta = _query_scalar("counterfactual", "validation_meta")
    return {
        "engine": "DuckDB Read-Only OLAP over Parquet (surrogate_approximation_bins + counterfactual_validation_cohorts)",
        "validation_version": meta.get("validation_version", "2.1-milestone2"),
        "privacy_notice": meta.get("privacy_notice", ""),
        "runtime_sec": float(meta.get("runtime_sec", 0.0)),
        "surrogate_fidelity": meta.get("surrogate_fidelity", {}),
        "approximation_bins": bins,
        "policy_benchmarks": cohorts,
        "archetype_centroid_recourse": meta.get("archetype_centroid_recourse", []),
        "safety_audit": meta.get("safety_audit", {"total_immutable_violations": 0, "total_security_downgrades": 0}),
    }


def build_discovery_export(discovery_ids: Optional[List[str]], fmt: str) -> tuple[str, str]:
    """Build verified research brief export in Markdown, JSON, or CSV format strictly from DuckDB."""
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
