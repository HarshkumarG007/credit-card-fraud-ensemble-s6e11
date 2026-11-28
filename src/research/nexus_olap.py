"""Phase 02 NEXUS Research Compute Engine: Polars/Parquet OLAP Cubes, DuckDB Store, 3D Spatial Embeddings & 4-Tier Epistemic Registry."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import duckdb
import numpy as np
import polars as pl
from scipy.stats import rankdata

from evaluate_imbalanced import reconstruct_slot1_oof
from research.stats_helpers import wilson_ci
from utils import BIN_FLAGS, OOF_DIR, REP_DIR, free_mem, get_cv_splits, load_raw_data

ROOT_DIR = _SRC_DIR.parent

PARQUET_DIR = ROOT_DIR / "artifacts" / "parquet"
DUCKDB_PATH = ROOT_DIR / "backend" / "data" / "workbench.duckdb"

FEATURE_DOMAIN_MAP = {
    "amount_usd": "Monetary",
    "account_balance_usd": "Monetary",
    "prior_disputes": "Security & Auth",
    "cvv_retry_count": "Security & Auth",
    "auth_method": "Security & Auth",
    "is_ai_generated_scam_attempt": "Security & Auth",
    "velocity_score": "Velocity",
    "txn_count_last_24h": "Velocity",
    "hours_since_last_txn": "Velocity",
    "merchant_risk_score": "Merchant & Context",
    "merchant_category": "Merchant & Context",
    "is_new_merchant": "Merchant & Context",
    "channel": "Merchant & Context",
    "device_type": "Merchant & Context",
    "card_type": "Merchant & Context",
    "card_age_months": "Customer Profile",
    "customer_age": "Customer Profile",
    "distance_from_home_km": "Identity & Geo",
    "is_foreign_transaction": "Identity & Geo",
    "used_vpn": "Identity & Geo",
    "ip_country_mismatch": "Identity & Geo",
    "billing_shipping_mismatch": "Identity & Geo",
    "time_of_day_hour": "Temporal",
    "day_of_week": "Temporal",
}


def _family_of(name: str) -> str:
    if name.startswith("lgb") or name.startswith("raw_L"):
        return "LightGBM"
    if name.startswith("xgb"):
        return "XGBoost CUDA"
    if name.startswith("cat"):
        return "CatBoost GPU"
    if name.startswith("spline"):
        return "Spline-GAM LR"
    if name.startswith("tabm"):
        return "TabM (Kaggle T4)"
    return "PyTorch Neural Net"


def _resolve_oof_path(model_name: str) -> Path | None:
    candidates = [
        OOF_DIR / f"oof_{model_name}.npy",
        OOF_DIR / f"{model_name}_oof.npy",
    ]
    if model_name == "raw_L4_b1024":
        candidates.append(OOF_DIR / "oof_lgb_L4_b1024.npy")
    for p in candidates:
        if p.exists():
            return p
    return None


def _classical_mds_3d(dist_sq: np.ndarray) -> np.ndarray:
    """Deterministic double-centered classical MDS projection into exact 3D space."""
    n = dist_sq.shape[0]
    j_mat = np.eye(n) - np.ones((n, n)) / float(n)
    b_mat = -0.5 * (j_mat @ dist_sq @ j_mat)
    eigvals, eigvecs = np.linalg.eigh(b_mat)
    idx = np.argsort(eigvals)[::-1][:3]
    vals = np.maximum(eigvals[idx], 1e-6)
    coords = eigvecs[:, idx] * np.sqrt(vals)
    # Normalize stably into [-5, 5] for consistent Three.js camera framing
    scale = max(float(np.max(np.abs(coords))), 1e-6)
    return (coords / scale) * 5.0


def build_models_3d_registry(ens_res: Dict[str, Any], y: np.ndarray) -> pl.DataFrame:
    """Compute exact 3D classical MDS coordinates across all 45 Level-1 models from pairwise Spearman distances."""
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    samp_idx = np.sort(
        np.r_[
            rng.choice(pos_idx, size=min(4000, len(pos_idx)), replace=False),
            rng.choice(neg_idx, size=36000, replace=False),
        ]
    )

    slot1_strat = next(
        s for s in ens_res["ensemble_strategies"] if s["strategy"] == "F1_Pruned_r0999_RankLogit_C0.10"
    )
    slot1_weights: Dict[str, float] = slot1_strat.get("mean_weights", {})

    indiv = ens_res["individual_models"]
    rank_cols = []
    valid_indices = []
    for i, row in enumerate(indiv):
        p = _resolve_oof_path(row["model"])
        if p is None:
            continue
        arr = np.load(p, mmap_mode="r")[samp_idx].astype(np.float64)
        r = rankdata(arr)
        r = (r - r.mean()) / max(float(r.std()), 1e-9)
        rank_cols.append(r)
        valid_indices.append(i)

    mat = np.column_stack(rank_cols)
    corr = np.clip((mat.T @ mat) / float(len(samp_idx)), -1.0, 1.0)
    dist_sq = np.maximum(1.0 - corr, 0.0)
    coords_valid = _classical_mds_3d(dist_sq)
    coord_map = {indiv[vi]["model"]: coords_valid[k] for k, vi in enumerate(valid_indices)}

    rows = []
    for row in indiv:
        m = row["model"]
        cx, cy, cz = coord_map.get(m, (0.0, 0.0, 0.0))
        w = float(slot1_weights.get(m, 0.0))
        rows.append(
            {
                "model": m,
                "family": _family_of(m),
                "oof_auc": float(row["oof_auc"]),
                "oof_logloss": float(row["oof_logloss"]),
                "slot1_weight": w,
                "in_slot1": abs(w) > 1e-6,
                "coord_x": round(float(cx), 4),
                "coord_y": round(float(cy), 4),
                "coord_z": round(float(cz), 4),
            }
        )
    return pl.DataFrame(rows)


def build_feature_copula_3d(deep: Dict[str, Any]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build deterministic 3D feature topology from Track 2/3/4/8 signals + edge weights."""
    mi_map = {r["feature"]: float(r["mi_bits"]) for r in deep["track4_feature_relationships"]["target_mutual_information"]}
    shap_map = {r["feature"]: float(r["mean_abs_shap"]) for r in deep["track8_xai"]["global_mean_abs_shap"]}
    perm_map = {r["feature"]: float(r["mean_auc_drop"]) for r in deep["track8_xai"]["permutation_auc_importance"]}
    div_map = {r["feature"]: r for r in deep["track3_orig_vs_synth"]["per_feature_divergence"]}
    num_map = {r["feature"]: r for r in deep["track2_distribution_science"]["numeric_distributions"]}

    features = list(FEATURE_DOMAIN_MAP.keys())
    n = len(features)
    idx_of = {f: i for i, f in enumerate(features)}
    sim = np.eye(n, dtype=np.float64) * 0.25

    edges_src = deep["track4_feature_relationships"]["strong_feature_edges"]
    dist_map = {(e["feature_a"], e["feature_b"]): e["abs_delta_r"] for e in deep["track3_orig_vs_synth"]["top_distorted_pairs"]}

    edge_rows = []
    for e in edges_src:
        a, b = e["source"], e["target"]
        if a in idx_of and b in idx_of:
            ia, ib = idx_of[a], idx_of[b]
            w = max(float(e["strength"]), 0.05)
            sim[ia, ib] = w
            sim[ib, ia] = w
        delta_orig_synth = dist_map.get((a, b), dist_map.get((b, a), 0.0))
        edge_rows.append(
            {
                "source": a,
                "target": b,
                "strength": float(e["strength"]),
                "signed_r": float(e["signed_r"]),
                "metric": str(e["metric"]),
                "pairwise_mi_bits": float(e["pairwise_mi_bits"]),
                "orig_synth_delta_r": float(delta_orig_synth),
            }
        )

    # Position domains smoothly around azimuth + MI elevation so graph reads spatially cleanly
    domains = list(dict.fromkeys(FEATURE_DOMAIN_MAP.values()))
    dom_angle = {d: 2.0 * math.pi * k / len(domains) for k, d in enumerate(domains)}
    dom_counts: Dict[str, int] = {d: 0 for d in domains}
    max_mi = max(mi_map.values()) if mi_map else 0.02

    node_rows = []
    for f in features:
        dom = FEATURE_DOMAIN_MAP[f]
        k = dom_counts[dom]
        dom_counts[dom] += 1
        mi = mi_map.get(f, 0.0)
        sh = shap_map.get(f, 0.0)
        # Higher MI sits closer to inner intelligence core; distinct angular sector per domain
        radial = 5.2 - 3.0 * math.sqrt(mi / max(max_mi, 1e-6))
        theta = dom_angle[dom] + (k - 1.5) * 0.26
        phi = 0.55 * ((k % 3) - 1) + (0.35 if sh > 0.3 else -0.25)
        x = radial * math.cos(theta) * math.cos(phi)
        z = radial * math.sin(theta) * math.cos(phi)
        y = radial * math.sin(phi) * 1.4
        dv = div_map.get(f, {})
        nm = num_map.get(f, {})
        node_rows.append(
            {
                "feature": f,
                "domain": dom,
                "mi_bits": round(mi, 6),
                "mean_abs_shap": round(sh, 5),
                "perm_auc_drop": round(perm_map.get(f, 0.0), 6),
                "orig_synth_nwd": round(float(dv.get("norm_wasserstein_std", dv.get("tvd_orig_vs_synth", 0.0))), 5),
                "codebook_collision_pct": round(float(nm.get("codebook_collision_pct", 100.0)), 3),
                "univariate_roc_auc": round(float(nm.get("univariate_roc_auc", 0.5)), 6),
                "coord_x": round(x, 4),
                "coord_y": round(y, 4),
                "coord_z": round(z, 4),
            }
        )
    return pl.DataFrame(node_rows), pl.DataFrame(edge_rows)


def build_archetype_manifold_3d(deep: Dict[str, Any]) -> pl.DataFrame:
    """Create 3D landscape points from aggregate binned t-SNE grid (zero raw rows)."""
    t5 = deep["track5_fraud_archetypes"]
    centers = t5["manifold_archetype_centers"]
    rows = []
    for cell in t5["manifold_tsne_grid_24x24"]:
        cx, cy = float(cell["x_center"]), float(cell["y_center"])
        fc = int(cell["fraud_sample_count"])
        lc = int(cell["legit_sample_count"])
        share = float(cell["sample_fraud_share"])
        nearest = min(centers, key=lambda a: (cx - a["x_mean"]) ** 2 + (cy - a["y_mean"]) ** 2)
        # Height encodes fraud elevation combined with log density for spatial readability
        z_height = (share * 4.5) + 0.18 * math.log1p(fc)
        rows.append(
            {
                "x": round(cx * 0.16, 4),
                "y": round(z_height, 4),
                "z": round(cy * 0.16, 4),
                "fraud_count": fc,
                "legit_count": lc,
                "total_count": fc + lc,
                "fraud_share": round(share, 4),
                "nearest_archetype": f"A{nearest['cluster_id']}",
                "archetype_label": str(nearest["label"]),
            }
        )
    return pl.DataFrame(rows)


def build_olap_segment_cubes(X_raw, y: np.ndarray, slot1_oof: np.ndarray) -> pl.DataFrame:
    """Pre-aggregate multi-dimensional segment OLAP cube via Polars (privacy-safe aggregates only)."""
    flag_sum = X_raw[BIN_FLAGS].astype(np.int32).sum(axis=1).values
    vel_zero = (X_raw["velocity_score"].values == 0.0).astype(bool)

    df = pl.DataFrame(
        {
            "merchant_category": X_raw["merchant_category"].astype(str).values,
            "auth_method": X_raw["auth_method"].astype(str).values,
            "active_flags_bucket": np.where(flag_sum >= 3, "3+", flag_sum.astype(str)),
            "is_velocity_zero": vel_zero,
            "amount_usd": X_raw["amount_usd"].astype(np.float64).values,
            "merchant_risk_score": X_raw["merchant_risk_score"].astype(np.float64).values,
            "velocity_score": X_raw["velocity_score"].astype(np.float64).values,
            "is_fraud": y.astype(np.int32),
            "slot1_pred": slot1_oof.astype(np.float64),
        }
    )

    agg = (
        df.group_by(["merchant_category", "auth_method", "active_flags_bucket", "is_velocity_zero"])
        .agg(
            [
                pl.len().alias("row_count"),
                pl.col("is_fraud").sum().alias("fraud_count"),
                pl.col("amount_usd").sum().alias("total_amount_usd"),
                (pl.col("amount_usd") * pl.col("is_fraud")).sum().alias("fraud_dollars"),
                pl.col("slot1_pred").mean().alias("mean_slot1_pred"),
                pl.col("merchant_risk_score").mean().alias("mean_merchant_risk"),
                pl.col("velocity_score").mean().alias("mean_velocity"),
            ]
        )
        .sort("row_count", descending=True)
    )

    # Append exact Wilson 95% CIs safely
    rc_list = agg["row_count"].to_list()
    fc_list = agg["fraud_count"].to_list()
    ci_lo, ci_hi, rate_pct, ratio = [], [], [], []
    pred_list = agg["mean_slot1_pred"].to_list()
    for n, k, mp in zip(rc_list, fc_list, pred_list):
        r, lo, hi = wilson_ci(int(k), int(n))
        rate_pct.append(round(100.0 * r, 4))
        ci_lo.append(round(100.0 * lo, 4))
        ci_hi.append(round(100.0 * hi, 4))
        ratio.append(round(float(mp) / max(r, 1e-6), 4) if k > 0 else 0.0)

    return agg.with_columns(
        [
            pl.Series("fraud_rate_pct", rate_pct),
            pl.Series("wilson_ci_low_pct", ci_lo),
            pl.Series("wilson_ci_high_pct", ci_hi),
            (pl.col("mean_slot1_pred") * 100.0).round(4).alias("mean_slot1_pred_pct"),
            pl.Series("pred_vs_emp_ratio", ratio),
            pl.col("total_amount_usd").round(2),
            pl.col("fraud_dollars").round(2),
            pl.col("mean_merchant_risk").round(2),
            pl.col("mean_velocity").round(2),
        ]
    ).drop("mean_slot1_pred")


def upgrade_discovery_registry(deep: Dict[str, Any], stats_tests: Dict[str, Any], orig_reg: Dict[str, Any]) -> Dict[str, Any]:
    """Standardize Validated / Exploratory / Rejected / Inconclusive epistemic classification with tailored chart bindings."""
    t6_stack = deep["track6_feature_interactions"]["risk_flag_stacking"]
    flag5 = next((r for r in t6_stack if r["active_flags"] == 5), None)
    st_map = {t["id"]: t for t in stats_tests["tests"]}
    t9_vel0 = next((r for r in deep["track9_model_disagreement"]["regime_auc_comparison"] if "Velocity == 0.0" in r["regime"]), None)

    chart_binding = {
        "DISC-01": "codebooks",
        "DISC-02": "id_drift_null",
        "DISC-03": "orig_vs_synth_drift",
        "DISC-04": "safe_harbors",
        "DISC-05": "glm_interactions",
        "DISC-06": "archetype_isoforest",
        "DISC-07": "collision_ceiling",
        "DISC-08": "regime_complementarity",
        "DISC-09": "hour_null",
        "DISC-10": "vel0_neural_lift",
        "DISC-11": "round_dollar_exploratory",
        "DISC-12": "flag5_inconclusive",
    }

    epistemic_map = {
        "DISC-01": "Validated",
        "DISC-02": "Rejected",
        "DISC-03": "Rejected",
        "DISC-04": "Validated",
        "DISC-05": "Validated",
        "DISC-06": "Validated",
        "DISC-07": "Validated",
        "DISC-08": "Validated",
        "DISC-09": "Rejected",
    }

    upgraded: List[Dict[str, Any]] = []
    for d in orig_reg["discoveries"]:
        item = dict(d)
        did = item["id"]
        item["epistemic_status"] = epistemic_map.get(did, "Validated")
        item["evidence_view_type"] = chart_binding.get(did, "codebooks")
        if did == "DISC-03":
            item["title"] = "Appending Raw 20k Original Rows Hurts Competition CV Due to Copula & Balance Shift"
            item["epistemic_status"] = "Rejected"
            item["limitations"] = (
                "Raw row appending rejected (-0.000220 CV), while out-of-dataset oracle meta-logit transfer "
                "remained beneficial (0.933789 zero-shot transfer AUC). Original 20k sample holds 339 positives."
            )
        upgraded.append(item)

    if t9_vel0:
        upgraded.append(
            {
                "id": "DISC-10",
                "track": "Track 9 — Regime Exploration",
                "title": "Neural Tabular Models Outperform GBDTs (+156 bps) Inside Zero-Velocity Safe Regime",
                "hypothesis": "Continuous neural representations (`TabM PLE`, `EntityGatedResMLP`) generalize more cleanly than tree splits inside the sparse `velocity_score == 0.0` regime.",
                "methodology": "Subgroup ROC-AUC comparison across all 6 model families on `velocity_score == 0.0` (`n = 48,499`).",
                "sample_size": f"n = {t9_vel0['n']:,} (positives = {t9_vel0['positives']})",
                "statistical_evidence": (
                    f"tabm_ple ROC-AUC = {t9_vel0['tabm_ple']:.6f}, nn_emb_ve = {t9_vel0['nn_emb_ve']:.6f} vs "
                    f"lgb_vd_3seed = {t9_vel0['lgb_vd_3seed']:.6f} and xgb_vd_3seed = {t9_vel0['xgb_vd_3seed']:.6f}."
                ),
                "effect_size": f"+{((t9_vel0['tabm_ple'] - t9_vel0['lgb_vd_3seed']) * 10000):.1f} bps ROC-AUC over best GBDT.",
                "validation_result": "Exploratory (Confirmed in CV; Small Positive Count k=19)",
                "epistemic_status": "Exploratory",
                "evidence_view_type": "vel0_neural_lift",
                "limitations": "Only 19 fraud cases exist in `velocity_score == 0.0`; wider rank variance requires replication on real streams before standalone gating.",
                "reproducibility": "python -u src/deep_excavation.py",
            }
        )

    st06 = st_map.get("ST-06", {})
    upgraded.append(
        {
            "id": "DISC-11",
            "track": "Track 1 — Precision Artifact Probe",
            "title": "Exact Integer-Dollar (.00) Transactions Show Weak Precision Elevation",
            "hypothesis": "Transactions rounded to exact integer dollars (`amount_usd % 1 == 0`) carry systematically higher fraud incidence than `.99` retail pricing.",
            "methodology": "2×2 Chi-square contingency test + Haldane Woolf OR (`n_00 = 6,559`) against non-round amounts.",
            "sample_size": st06.get("sample_size", "n_00=6,559, n_other=693,401"),
            "statistical_evidence": (
                f"OR = 1.264 [1.066, 1.498] (2.089% vs 1.670%), FDR q = {st06.get('fdr_q_value', 0.0107):.4f}, "
                f"yet Cramer's V = 0.00295 (explains minimal global variance)."
            ),
            "effect_size": "Cramer's V = 0.00295 (+0.42 pp localized shift; weak standalone discriminator).",
            "validation_result": "Exploratory (Significant OR, Tiny Effect Size)",
            "epistemic_status": "Exploratory",
            "evidence_view_type": "round_dollar_exploratory",
            "limitations": "Large-N statistical significance does not imply standalone tree-split value; useful only inside dense ensemble calibration.",
            "reproducibility": "python -u src/deep_excavation.py",
        }
    )

    if flag5:
        upgraded.append(
            {
                "id": "DISC-12",
                "track": "Track 6 — Sparse Extremum Boundary",
                "title": "Tail Calibration Uncertainty When All 5 Binary Risk Flags Co-Occur",
                "hypothesis": "Simultaneous activation of all 5 binary fraud flags (`is_foreign`, `new_merchant`, `vpn`, `ip_mismatch`, `billing_mismatch`) guarantees exact deterministic probability 1.000.",
                "methodology": "Exact Wilson 95% confidence interval estimation over the extremal cell (`active_flags == 5`) and Slot 1 calibration residual check.",
                "sample_size": f"n = {flag5['count']} transactions ({flag5['positives']} frauds)",
                "statistical_evidence": (
                    f"Empirical fraud = {flag5['fraud_rate_pct']:.1f}% ({flag5['positives']}/{flag5['count']}), "
                    f"Wilson 95% CI = [{flag5['ci_low_pct']:.2f}%, {flag5['ci_high_pct']:.1f}%]; Slot 1 predicts 93.46%."
                ),
                "effect_size": f"CI Span = {100.0 - flag5['ci_low_pct']:.2f} percentage points due to n={flag5['count']} sample starvation.",
                "validation_result": "Inconclusive (Insufficient Extreme-Cell Sample n=4)",
                "epistemic_status": "Inconclusive",
                "evidence_view_type": "flag5_inconclusive",
                "limitations": "Only 4 observations exist in train; impossible to distinguish true deterministic certainty (`1.00`) from ~`0.90–0.95` regularized posterior risk.",
                "reproducibility": "python -u src/deep_excavation.py",
            }
        )

    counts = {s: sum(1 for d in upgraded if d["epistemic_status"] == s) for s in ["Validated", "Exploratory", "Rejected", "Inconclusive"]}
    return {
        "registry_version": "2.0-nexus",
        "total_records": len(upgraded),
        "epistemic_counts": counts,
        "confirmed_count": counts["Validated"],
        "rejected_or_nuanced_count": counts["Rejected"] + counts["Exploratory"] + counts["Inconclusive"],
        "discoveries": upgraded,
    }


def run_phase02_nexus_upgrade() -> None:
    """Materialize Parquet OLAP cubes, DuckDB analytical DB, 3D MDS/manifold coordinates & 4-tier Discovery Registry."""
    t0 = time.time()
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)

    deep = json.loads((REP_DIR / "deep_excavation.json").read_text(encoding="utf-8"))
    stats_tests = json.loads((REP_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
    orig_reg = json.loads((REP_DIR / "discovery_registry.json").read_text(encoding="utf-8"))
    ens_res = json.loads((REP_DIR / "item9_ensemble_results.json").read_text(encoding="utf-8"))

    X_raw, y, X_test_raw, _, _ = load_raw_data()
    free_mem(X_test_raw)
    splits = get_cv_splits(y)
    slot1_oof = reconstruct_slot1_oof(y, splits)

    models_df = build_models_3d_registry(ens_res, y)
    feat_nodes_df, copula_edges_df = build_feature_copula_3d(deep)
    arch_3d_df = build_archetype_manifold_3d(deep)
    olap_df = build_olap_segment_cubes(X_raw, y, slot1_oof)
    reg_v2 = upgrade_discovery_registry(deep, stats_tests, orig_reg)

    disc_df = pl.DataFrame(reg_v2["discoveries"])
    st_df = pl.DataFrame(stats_tests["tests"])
    op_df = pl.DataFrame(deep["track12_operational_intelligence"]["operating_curve"])

    models_df.write_parquet(PARQUET_DIR / "models_registry.parquet")
    feat_nodes_df.write_parquet(PARQUET_DIR / "feature_copula_3d.parquet")
    copula_edges_df.write_parquet(PARQUET_DIR / "copula_edges.parquet")
    arch_3d_df.write_parquet(PARQUET_DIR / "archetype_manifold_3d.parquet")
    olap_df.write_parquet(PARQUET_DIR / "olap_segment_cubes.parquet")
    disc_df.write_parquet(PARQUET_DIR / "discoveries.parquet")
    st_df.write_parquet(PARQUET_DIR / "statistical_tests.parquet")
    op_df.write_parquet(PARQUET_DIR / "operating_points.parquet")

    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()
    dcon = duckdb.connect(str(DUCKDB_PATH))
    parquet_tables = [
        "models_registry",
        "feature_copula_3d",
        "copula_edges",
        "archetype_manifold_3d",
        "olap_segment_cubes",
        "discoveries",
        "statistical_tests",
        "operating_points",
    ]
    for tbl in parquet_tables:
        pq = (PARQUET_DIR / f"{tbl}.parquet").as_posix()
        dcon.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_parquet('{pq}')")
    dcon.close()

    # Persist enriched spatial & registry JSON snapshots cleanly
    deep["nexus_spatial"] = {
        "models_3d": models_df.to_dicts(),
        "feature_nodes_3d": feat_nodes_df.to_dicts(),
        "feature_edges_3d": copula_edges_df.to_dicts(),
        "archetype_manifold_3d": arch_3d_df.to_dicts(),
        "olap_total_cells": len(olap_df),
    }
    (REP_DIR / "deep_excavation.json").write_text(json.dumps(deep, indent=2), encoding="utf-8")
    (REP_DIR / "discovery_registry.json").write_text(json.dumps(reg_v2, indent=2), encoding="utf-8")

    # Sync SQLite workbench.db discoveries cleanly via existing helper
    from research.plot_and_store import build_sqlite_workbench_db
    imb_diag = json.loads((REP_DIR / "final_imbalanced_diagnostics.json").read_text(encoding="utf-8"))
    build_sqlite_workbench_db(deep, stats_tests, reg_v2, ens_res, imb_diag)

    # Materialize unified v2.1 analytical Parquet cubes + DuckDB tables (experiments, tracks, ensembles, scalars)
    from research.build_nexus_v21_olap import build_v21_unified_parquet_and_duckdb
    v21_counts = build_v21_unified_parquet_and_duckdb(REP_DIR, PARQUET_DIR, DUCKDB_PATH)

    free_mem(X_raw, slot1_oof)
    print(
        f"[Phase 02 / v2.1 NEXUS Complete] {len(v21_counts)} Parquet/DuckDB cubes built in {time.time() - t0:.2f}s | "
        f"OLAP cells={len(olap_df)} | Experiments={v21_counts.get('experiments_autopsy', 0)} | Discoveries={reg_v2['epistemic_counts']}",
        flush=True,
    )


if __name__ == "__main__":
    run_phase02_nexus_upgrade()
