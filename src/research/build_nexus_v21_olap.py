"""NEXUS v2.1 Full DuckDB & Parquet Unification Builder (Research Compute -> OLAP Storage)."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import duckdb
import pandas as pd

from research.experiment_autopsy import (
    build_error_subgroups_audit,
    build_experiments_autopsy_rows,
)
from utils import REP_DIR

ROOT_DIR = _SRC_DIR.parent
PARQUET_DIR = ROOT_DIR / "artifacts" / "parquet"
DUCKDB_PATH = ROOT_DIR / "backend" / "data" / "workbench.duckdb"
SQLITE_PATH = ROOT_DIR / "backend" / "data" / "workbench.db"

CORE_EXISTING_TABLES = (
    "models_registry",
    "feature_copula_3d",
    "copula_edges",
    "archetype_manifold_3d",
    "olap_segment_cubes",
    "discoveries",
    "statistical_tests",
    "operating_points",
)


def _load_overview_kpis(deep: Dict[str, Any], rep_dir: Path) -> Dict[str, Any]:
    if SQLITE_PATH.exists():
        with sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True) as conn:
            row = conn.execute("SELECT value_json FROM metadata WHERE key = ?", ("overview_kpis",)).fetchone()
            if row and row[0]:
                return json.loads(row[0])
    imb = json.loads((rep_dir / "final_imbalanced_diagnostics.json").read_text(encoding="utf-8"))
    return {
        "slot1": imb["slot1_ensemble"],
        "best_single": imb["best_single_model"],
        "surrogate": deep["surrogate_bundle_meta"],
    }


def _load_ensembles_df(rep_dir: Path) -> pd.DataFrame:
    if SQLITE_PATH.exists():
        with sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                "SELECT strategy, nested_oof_auc, nested_logloss, delta_vs_best_single, weights_json FROM ensembles ORDER BY nested_oof_auc DESC"
            ).fetchall()
            if rows:
                return pd.DataFrame(
                    [
                        {
                            "strategy": r[0],
                            "nested_oof_auc": float(r[1]),
                            "nested_logloss": float(r[2]) if r[2] is not None else None,
                            "delta_vs_best_single": float(r[3]) if r[3] is not None else None,
                            "weights_json": str(r[4]),
                        }
                        for r in rows
                    ]
                )
    ens_res = json.loads((rep_dir / "item9_ensemble_results.json").read_text(encoding="utf-8"))
    best_single = float(ens_res["best_single_model"]["oof_auc"])
    return pd.DataFrame(
        [
            {
                "strategy": s["strategy"],
                "nested_oof_auc": float(s["nested_oof_auc"]),
                "nested_logloss": float(s["nested_logloss"]) if s.get("nested_logloss") is not None else None,
                "delta_vs_best_single": float(s["nested_oof_auc"]) - best_single,
                "weights_json": json.dumps(s.get("mean_weights", {})),
            }
            for s in ens_res["ensemble_strategies"]
        ]
    )


def _load_archetypes_df(deep: Dict[str, Any]) -> pd.DataFrame:
    if SQLITE_PATH.exists():
        with sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True) as conn:
            cur = conn.execute("SELECT * FROM fraud_archetypes ORDER BY cluster_id")
            rows = cur.fetchall()
            if rows:
                cols = [d[0] for d in cur.description]
                return pd.DataFrame(rows, columns=cols)

    archs = deep["track5_fraud_archetypes"]["archetypes"]
    return pd.DataFrame(
        [
            {
                "cluster_id": int(a["cluster_id"]),
                "descriptor": str(a["descriptor"]),
                "count": int(a["count"]),
                "share_pct": float(a.get("share_pct", a.get("share_of_fraud_pct", 0.0))),
                "means_json": json.dumps(a.get("means", {})),
                "synthetic_centroid_json": json.dumps(a.get("synthetic_centroid", {})),
            }
            for a in archs
        ]
    )


def build_v21_unified_parquet_and_duckdb(
    rep_dir: Path = REP_DIR,
    parquet_dir: Path = PARQUET_DIR,
    duckdb_path: Path = DUCKDB_PATH,
) -> Dict[str, int]:
    """Materialize all v2.1 relational & track Parquet cubes and rebuild unified read-only DuckDB database."""
    parquet_dir.mkdir(parents=True, exist_ok=True)
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    for tbl in CORE_EXISTING_TABLES:
        p = parquet_dir / f"{tbl}.parquet"
        if not p.exists():
            raise FileNotFoundError(
                f"Missing base Parquet cube {p}. Run python src/research/nexus_olap.py first."
            )

    deep = json.loads((rep_dir / "deep_excavation.json").read_text(encoding="utf-8"))
    reg = json.loads((rep_dir / "discovery_registry.json").read_text(encoding="utf-8"))
    stats_tests = json.loads((rep_dir / "statistical_tests.json").read_text(encoding="utf-8"))

    # Keep discoveries, statistical_tests, and operating_points Parquet files aligned with verified reports
    pd.DataFrame(reg["discoveries"]).to_parquet(parquet_dir / "discoveries.parquet", index=False)
    pd.DataFrame(stats_tests["tests"]).to_parquet(parquet_dir / "statistical_tests.parquet", index=False)
    pd.DataFrame(deep["track12_operational_intelligence"]["operating_curve"]).to_parquet(
        parquet_dir / "operating_points.parquet", index=False
    )

    # 1. Normalized Experiment Autopsy Ledger + Residual Subgroup Audit
    exp_rows = build_experiments_autopsy_rows(rep_dir)
    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_parquet(parquet_dir / "experiments_autopsy.parquet", index=False)

    err_summary, err_buckets = build_error_subgroups_audit(rep_dir)
    err_df = pd.DataFrame(err_buckets)
    err_df.to_parquet(parquet_dir / "error_subgroups_audit.parquet", index=False)

    # 2. Ensembles Registry + Fraud Archetypes migrated out of SQLite/JSON into Parquet
    ens_df = _load_ensembles_df(rep_dir)
    ens_df.to_parquet(parquet_dir / "ensembles_registry.parquet", index=False)

    arch_df = _load_archetypes_df(deep)
    arch_df.to_parquet(parquet_dir / "fraud_archetypes.parquet", index=False)

    # 3. Analytical Scalars (lightweight DuckDB metadata replacing monolithic JSON metadata lookups)
    overview_kpis = _load_overview_kpis(deep, rep_dir)
    t12 = deep["track12_operational_intelligence"]
    scalar_rows: List[Dict[str, str]] = [
        {"scope": "overview", "key": "overview_kpis", "value_json": json.dumps(overview_kpis)},
        {"scope": "overview", "key": "total_runtime_sec", "value_json": json.dumps(deep.get("total_runtime_sec"))},
        {
            "scope": "overview",
            "key": "discovery_counts",
            "value_json": json.dumps(
                {
                    "total": reg["total_records"],
                    "confirmed": reg["confirmed_count"],
                    "rejected_or_nuanced": reg["rejected_or_nuanced_count"],
                    "epistemic": reg.get("epistemic_counts", {}),
                }
            ),
        },
        {
            "scope": "discoveries",
            "key": "fdr_meta",
            "value_json": json.dumps(
                {
                    "n_hypotheses_tested": stats_tests.get("n_hypotheses_tested", len(stats_tests["tests"])),
                    "fdr_method": stats_tests.get("fdr_method", "Benjamini-Hochberg"),
                }
            ),
        },
        {
            "scope": "thresholds",
            "key": "track12_summary",
            "value_json": json.dumps(
                {
                    "total_fraud_dollars": t12["total_fraud_dollars"],
                    "mean_fraud_ticket": t12["mean_fraud_ticket"],
                    "mean_legit_ticket": t12["mean_legit_ticket"],
                }
            ),
        },
        {"scope": "experiments", "key": "residual_audit_summary", "value_json": json.dumps(err_summary)},
    ]
    pd.DataFrame(scalar_rows).to_parquet(parquet_dir / "analytical_scalars.parquet", index=False)

    # 4. Track Sections (granular per-track Parquet storage eliminating monolithic deep_excavation.json loads)
    track_groups = {
        "eda": [
            "track1_dataset_forensics",
            "track2_distribution_science",
            "track3_orig_vs_synth",
            "track4_feature_relationships",
            "track6_feature_interactions",
        ],
        "archetypes": ["track5_fraud_archetypes"],
        "forensics_xai": [
            "track7_error_forensics",
            "track8_xai",
            "track9_model_disagreement",
            "track11_calibration_science",
        ],
    }
    section_rows: List[Dict[str, str]] = []
    for endpoint_group, keys in track_groups.items():
        for k in keys:
            section_rows.append(
                {
                    "endpoint_group": endpoint_group,
                    "track_key": k,
                    "payload_json": json.dumps(deep[k]),
                }
            )
    pd.DataFrame(section_rows).to_parquet(parquet_dir / "track_sections.parquet", index=False)

    all_tables = list(CORE_EXISTING_TABLES) + [
        "experiments_autopsy",
        "error_subgroups_audit",
        "ensembles_registry",
        "fraud_archetypes",
        "analytical_scalars",
        "track_sections",
    ]

    # Milestone 2 Counterfactual & Surrogate Approximation Error Validation Cubes (when validated report exists)
    cf_val_path = rep_dir / "counterfactual_validation.json"
    if cf_val_path.exists():
        cf_val = json.loads(cf_val_path.read_text(encoding="utf-8"))
        bins_df = pd.DataFrame(cf_val["surrogate_vs_slot1"]["approximation_bins"])
        bins_df.to_parquet(parquet_dir / "surrogate_approximation_bins.parquet", index=False)

        cohorts_df = pd.DataFrame(
            [
                {
                    "policy_name": p["policy_name"],
                    "target_probability": float(p["target_probability"]),
                    "max_changes": int(p["max_changes"]),
                    "allow_amount_reduction": bool(p["allow_amount_reduction"]),
                    "n_cohort": int(p["n_cohort"]),
                    "n_feasible": int(p["n_feasible"]),
                    "feasibility_pct": float(p["feasibility_pct"]),
                    "feasibility_ci_low_pct": float(p["feasibility_ci_low_pct"]),
                    "feasibility_ci_high_pct": float(p["feasibility_ci_high_pct"]),
                    "mean_edits": float(p["mean_edits"]) if p.get("mean_edits") is not None else None,
                    "median_edits": float(p["median_edits"]) if p.get("median_edits") is not None else None,
                    "mean_cost": float(p["mean_cost"]) if p.get("mean_cost") is not None else None,
                    "mean_prob_drop": float(p["mean_prob_drop"]) if p.get("mean_prob_drop") is not None else None,
                    "mean_interfold_std": float(p["mean_interfold_std"]) if p.get("mean_interfold_std") is not None else None,
                    "unanimous_5of5_folds_pct": float(p["unanimous_5of5_folds_pct"]),
                    "conservative_margin_safe_pct": float(p["conservative_margin_safe_pct"]),
                    "immutable_violations": int(p["immutable_violations"]),
                    "security_downgrades": int(p["security_downgrades"]),
                    "action_frequencies_json": json.dumps(p.get("action_frequencies", [])),
                    "stability_json": json.dumps(p.get("stability", {})),
                }
                for p in cf_val["policy_benchmarks"]
            ]
        )
        cohorts_df.to_parquet(parquet_dir / "counterfactual_validation_cohorts.parquet", index=False)

        scalar_rows.append(
            {
                "scope": "counterfactual",
                "key": "validation_meta",
                "value_json": json.dumps(
                    {
                        "validation_version": cf_val["validation_version"],
                        "privacy_notice": cf_val["privacy_notice"],
                        "runtime_sec": cf_val["runtime_sec"],
                        "surrogate_fidelity": {
                            k: v
                            for k, v in cf_val["surrogate_vs_slot1"].items()
                            if k not in {"approximation_bins"}
                        },
                        "archetype_centroid_recourse": cf_val["archetype_centroid_recourse"],
                        "safety_audit": cf_val["safety_audit"],
                    }
                ),
            }
        )
        pd.DataFrame(scalar_rows).to_parquet(parquet_dir / "analytical_scalars.parquet", index=False)
        all_tables.extend(["surrogate_approximation_bins", "counterfactual_validation_cohorts"])

    # Milestone 3 Bivariate ALE Surfaces & Distribution-Shift Stress Cubes
    rob_path = rep_dir / "robustness_and_ale.json"
    if rob_path.exists():
        rob = json.loads(rob_path.read_text(encoding="utf-8"))
        pd.DataFrame(rob["ale_cells"]).to_parquet(parquet_dir / "bivariate_ale_surfaces.parquet", index=False)
        pd.DataFrame(rob["stress_curves"]).to_parquet(parquet_dir / "distribution_shift_stress.parquet", index=False)
        scalar_rows.append(
            {
                "scope": "robustness",
                "key": "meta",
                "value_json": json.dumps(
                    {
                        "version": rob["version"],
                        "privacy_notice": rob["privacy_notice"],
                        "evaluation_sample_n": rob["evaluation_sample_n"],
                        "ale_sample_n": rob["ale_sample_n"],
                        "runtime_sec": rob["runtime_sec"],
                        "ale_pair_summaries": rob["ale_pair_summaries"],
                    }
                ),
            }
        )
        pd.DataFrame(scalar_rows).to_parquet(parquet_dir / "analytical_scalars.parquet", index=False)
        all_tables.extend(["bivariate_ale_surfaces", "distribution_shift_stress"])

    # Milestone 5 Codebook Point-Mass Inspector & Six-Family Rescue/Conflict Cubes
    m5_path = rep_dir / "family_and_codebook.json"
    if m5_path.exists():
        m5 = json.loads(m5_path.read_text(encoding="utf-8"))
        cb = m5["codebook"]
        fr = m5["family_rescue"]
        pd.DataFrame(cb["feature_summaries"]).to_parquet(
            parquet_dir / "codebook_feature_summaries.parquet", index=False
        )
        pd.DataFrame(cb["point_masses"]).to_parquet(
            parquet_dir / "codebook_point_masses.parquet", index=False
        )
        pd.DataFrame(fr["matrix_cells"]).to_parquet(
            parquet_dir / "six_family_rescue_matrix.parquet", index=False
        )
        pd.DataFrame(fr["coverage_summary"]).to_parquet(
            parquet_dir / "family_coverage_summary.parquet", index=False
        )
        scalar_rows.append(
            {
                "scope": "spatial_experience",
                "key": "meta",
                "value_json": json.dumps(
                    {
                        "version": m5["version"],
                        "privacy_notice": m5["privacy_notice"],
                        "runtime_sec": m5["runtime_sec"],
                        "base_rate_pct": cb["base_rate_pct"],
                        "n_train": cb["n_train"],
                        "n_orig": cb["n_orig"],
                        "min_privacy_support": cb["min_privacy_support"],
                        "fdr_method": cb["fdr_method"],
                        "total_positives": fr["total_positives"],
                        "regimes": fr["regimes"],
                    }
                ),
            }
        )
        pd.DataFrame(scalar_rows).to_parquet(parquet_dir / "analytical_scalars.parquet", index=False)
        all_tables.extend(
            [
                "codebook_feature_summaries",
                "codebook_point_masses",
                "six_family_rescue_matrix",
                "family_coverage_summary",
            ]
        )

    if duckdb_path.exists():
        duckdb_path.unlink()
    dcon = duckdb.connect(str(duckdb_path))
    counts: Dict[str, int] = {}
    try:
        for tbl in all_tables:
            pq = (parquet_dir / f"{tbl}.parquet").as_posix()
            dcon.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_parquet('{pq}')")
            cnt = int(dcon.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            counts[tbl] = cnt
    finally:
        dcon.close()

    return counts


def main() -> None:
    t0 = time.time()
    counts = build_v21_unified_parquet_and_duckdb()
    print(f"[NEXUS v2.1 Unified DuckDB+Parquet Built in {time.time() - t0:.2f}s] Tables ({len(counts)}): {counts}")


if __name__ == "__main__":
    main()
