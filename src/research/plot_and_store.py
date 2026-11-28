"""Publication-quality research visual generation (assets/excavation_*.png) and SQLite workbench builder."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ASSETS_DIR = Path("assets")
DB_PATH = Path("backend") / "data" / "workbench.db"


def generate_excavation_figures(results: Dict, stats_tests: Dict, registry: Dict) -> list[str]:
    """Generate 6 high-DPI publication charts cleanly inside assets/ using aggregate results only."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
    saved: list[str] = []

    # 1. Orig vs Synth Divergence & Conditional Drift
    t3 = results["track3_orig_vs_synth"]
    num_rows = [r for r in t3["per_feature_divergence"] if r["type"] == "numeric"]
    num_rows = sorted(num_rows, key=lambda d: d["norm_wasserstein_std"], reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    labels = [r["feature"] for r in num_rows][::-1]
    nwd = [r["norm_wasserstein_std"] for r in num_rows][::-1]
    ks_v = [r["ks_stat"] for r in num_rows][::-1]
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos - 0.18, nwd, height=0.35, color="#0072B2", label="Norm. Wasserstein (std)")
    axes[0].barh(y_pos + 0.18, ks_v, height=0.35, color="#D55E00", label="KS D Statistic")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlabel("Distribution Shift Magnitude (Orig 20k vs Synth 700k)")
    axes[0].set_title("Per-Feature Orig-to-Synth Drift (13 Numerics)")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(axis="x", alpha=0.25)

    top_pairs = t3["top_distorted_pairs"][:10][::-1]
    p_labels = [f"{d['feature_a'][:11]} × {d['feature_b'][:11]}" for d in top_pairs]
    ro = [d["r_orig"] for d in top_pairs]
    rs = [d["r_synth"] for d in top_pairs]
    py = np.arange(len(p_labels))
    axes[1].barh(py - 0.18, ro, height=0.35, color="#64748b", label="Original (N=20k)")
    axes[1].barh(py + 0.18, rs, height=0.35, color="#009E73", label="Synthetic Comp (N=700k)")
    axes[1].axvline(0.0, color="#0f172a", lw=0.8)
    axes[1].set_yticks(py)
    axes[1].set_yticklabels(p_labels, fontsize=8.5)
    axes[1].set_xlabel("Spearman Rank Correlation (r)")
    axes[1].set_title(f"Top Copula Correlation Shifts (Frobenius Δ = {t3['copula_spearman_frobenius_num_flag']:.3f})")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    p1 = ASSETS_DIR / "excavation_01_orig_vs_synth_shift.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Target Mutual Information & Discrete Codebook Collisions
    t2 = results["track2_distribution_science"]
    t4 = results["track4_feature_relationships"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    mi_top = t4["target_mutual_information"][:14][::-1]
    axes[0].barh([d["feature"] for d in mi_top], [d["mi_bits"] for d in mi_top], color="#2563eb")
    axes[0].set_xlabel("Mutual Information with is_fraud (bits, n=100k)")
    axes[0].set_title("Track 4: Non-Linear Mutual Information Ranking")
    axes[0].grid(axis="x", alpha=0.25)

    cb_rows = sorted(t2["numeric_distributions"], key=lambda d: d["train_unique"])[:10]
    axes[1].barh(
        [f"{d['feature']} ({d['combined_unique']:,})" for d in cb_rows],
        [d["codebook_collision_pct"] for d in cb_rows],
        color="#059669",
    )
    axes[1].set_xlim(97.0, 100.2)
    axes[1].set_xlabel("Value Repetition / Collision Rate (%) Across 999,944 Rows")
    axes[1].set_title("Track 2: Finite Synthetic Codebook Repetitions")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    p2 = ASSETS_DIR / "excavation_02_codebooks_mi.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Track 5: Fraud Archetype Profiles & Manifold + IsolationForest
    t5 = results["track5_fraud_archetypes"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

    grid = t5["manifold_tsne_grid_24x24"]
    gx = [g["x_center"] for g in grid]
    gy = [g["y_center"] for g in grid]
    g_share = [g["sample_fraud_share"] for g in grid]
    g_sz = [max(18, min(260, (g["fraud_sample_count"] + g["legit_sample_count"]) * 4.5)) for g in grid]
    sc = axes[0].scatter(gx, gy, c=g_share, s=g_sz, cmap="RdYlBu_r", alpha=0.88, edgecolors="#334155", linewidths=0.4)
    cbar = plt.colorbar(sc, ax=axes[0])
    cbar.set_label("Fraud Share in Aggregate Cell")
    for c in t5["manifold_archetype_centers"]:
        axes[0].scatter([c["x_mean"]], [c["y_mean"]], marker="X", s=160, color="#0f172a", edgecolors="white", linewidths=1.2, zorder=5)
        axes[0].annotate(f"A{c['cluster_id']}", (c["x_mean"], c["y_mean"]), textcoords="offset points", xytext=(6, 4), fontweight="bold", fontsize=9)
    axes[0].set_title(f"2D Binned t-SNE Density (Zero Raw Rows, Split-Half ARI={t5['split_half_ari']:.3f})")
    axes[0].set_xlabel("Manifold Dim 1")
    axes[0].set_ylabel("Manifold Dim 2")
    axes[0].grid(alpha=0.2)

    iso_d = t5["isolation_forest_deciles"]
    axes[1].bar([str(d["decile"]) for d in iso_d], [d["fraud_rate_pct"] for d in iso_d], color="#7c3aed", alpha=0.85)
    axes[1].axhline(1.67, color="#dc2626", ls="--", lw=1.2, label="Global Base Rate (1.67%)")
    axes[1].set_xlabel("Isolation Forest Anomaly Score Decile (1=Normal, 10=Extreme Outlier)")
    axes[1].set_ylabel("Observed Fraud Rate (%)")
    axes[1].set_title(f"Unsupervised Anomaly Alignment (IsoForest AUC = {t5['isolation_forest_auc']:.4f})")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    p3 = ASSETS_DIR / "excavation_03_archetypes_anomaly.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Track 7: Error Forensics (FN vs TP shifts) & Resolution Label Conflict
    t7 = results["track7_error_forensics"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    shifts = t7["feature_shifts_fn_tp_fp_tn"][:10][::-1]
    vals = [d["fn_vs_tp_rank_biserial"] for d in shifts]
    cols = ["#dc2626" if v < 0 else "#0072B2" for v in vals]
    axes[0].barh([d["feature"] for d in shifts], vals, color=cols)
    axes[0].axvline(0.0, color="#0f172a", lw=0.8)
    axes[0].set_xlabel("Mann-Whitney Rank-Biserial r (Negative => Lower in Missed Frauds)")
    axes[0].set_title("Track 7: Why Slot 1 Misses 6,079 Frauds (FN vs TP Drivers)")
    axes[0].grid(axis="x", alpha=0.25)

    confs = t7["label_conflict_resolutions"]
    x_c = np.arange(len(confs))
    axes[1].plot(x_c, [c["resolution_empirical_max_auc"] for c in confs], "o-", color="#0072B2", lw=2, label="Resolution Bucket Max AUC")
    axes[1].axhline(0.949422, color="#059669", ls="--", lw=1.5, label="Slot 1 Nested OOF (0.949422)")
    ax2 = axes[1].twinx()
    ax2.bar(x_c, [c["conflict_row_pct"] for c in confs], width=0.45, color="#f59e0b", alpha=0.35, label="% Rows in Label-Conflict Buckets")
    axes[1].set_xticks(x_c)
    axes[1].set_xticklabels([c["resolution"] for c in confs], rotation=20, fontsize=8.5)
    axes[1].set_ylabel("Empirical Ceiling ROC-AUC")
    ax2.set_ylabel("Rows in Conflicting Buckets (%)")
    axes[1].set_title("Multi-Resolution Collision & Ambiguity Ceiling")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    p4 = ASSETS_DIR / "excavation_04_error_conflict.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Track 8: Global TreeSHAP + Permutation AUC + ALE Curve
    t8 = results["track8_xai"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    sh_top = t8["global_mean_abs_shap"][:12][::-1]
    sh_cols = ["#D55E00" if d["direction_corr"] >= 0 else "#0072B2" for d in sh_top]
    axes[0].barh([d["feature"] for d in sh_top], [d["mean_abs_shap"] for d in sh_top], color=sh_cols)
    axes[0].set_xlabel("Mean |TreeSHAP| (log-odds impact, Fold-0 Val n=12k)")
    axes[0].set_title("Track 8: Surrogate Global TreeSHAP Drivers (+Risk Orange / -Risk Blue)")
    axes[0].grid(axis="x", alpha=0.25)

    ale_mrs = t8["pdp_and_ale"]["merchant_risk_score"]["ale"]
    ale_vel = t8["pdp_and_ale"]["velocity_score"]["ale"]
    axes[1].plot([p["x"] for p in ale_mrs], [p["ale_centered_logit"] for p in ale_mrs], "o-", color="#D55E00", lw=2, label="merchant_risk_score (ALE)")
    axes[1].plot([p["x"] for p in ale_vel], [p["ale_centered_logit"] for p in ale_vel], "s--", color="#0072B2", lw=2, label="velocity_score (ALE)")
    axes[1].axhline(0.0, color="#64748b", ls=":", lw=1.0)
    axes[1].set_xlabel("Feature Value")
    axes[1].set_ylabel("Centered Accumulated Local Effect (log-odds)")
    axes[1].set_title("First-Order ALE: Threshold & Velocity Step Escalation (Log-Odds)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    p5 = ASSETS_DIR / "excavation_05_xai_shap_ale.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Tracks 9, 11, 12: Six-Family Regime AUC Gain + Reliability + Dollar ROI Curve
    t9 = results["track9_model_disagreement"]
    t11 = results["track11_calibration_science"]
    t12 = results["track12_operational_intelligence"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)

    # Panel A: Reliability curve of Slot 1 vs TabM PLE
    s1_cal = [m for m in t11["model_calibration_profiles"] if m["model"] == "Slot1_Ensemble"][0]
    b_x = [b["mean_pred"] for b in s1_cal["reliability_bins"]]
    b_y = [b["empirical_rate"] for b in s1_cal["reliability_bins"]]
    axes[0].plot([0, max(b_x)], [0, max(b_x)], "k--", lw=1.0, label="Perfect Calibration")
    axes[0].plot(b_x, b_y, "o-", color="#0072B2", lw=2, label=f"Slot 1 (ECE={s1_cal['ece_quantile15']:.5f})")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Mean Predicted Probability (log)")
    axes[0].set_ylabel("Observed Fraud Rate (log)")
    axes[0].set_title("Track 11: Quantile Reliability Curve")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel B: Case Recall vs Dollar Capture Rate across Alert Budget
    oc = t12["operating_curve"]
    rates = [r["alert_rate_pct"] for r in oc]
    axes[1].plot(rates, [100.0 * r["recall"] for r in oc], "o-", color="#059669", lw=2, label="Case Recall (%)")
    axes[1].plot(rates, [r["dollar_capture_rate_pct"] for r in oc], "s--", color="#D55E00", lw=2, label="Dollar Volume Captured (%)")
    axes[1].set_xlabel("Alert Queue Capacity (% Transactions Reviewed)")
    axes[1].set_ylabel("Fraud Capture (%)")
    axes[1].set_title("Track 12: Case Recall vs Fraud Dollar Capture")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    # Panel C: Regime-level Slot 1 ensemble gain over best single model
    short_reg = {
        "All Rows (N=699,960)": "All Rows",
        "Zero Risk Flags (n=549,155)": "Zero Risk Flags",
        "2+ Risk Flags (n=12,839)": "2+ Risk Flags",
        "No Authentication (n=67,384)": "No Authentication",
        "Biometric Auth (n=93,858)": "Biometric Auth",
        "Gift Cards / Crypto / Gaming": "Gift/Crypto/Gaming",
        "Velocity == 0.0 (n=48,499)": "Velocity == 0.0",
        "High Amount >= $250": "Amount >= $250",
        "Senior Age >= 65": "Senior Age >= 65",
    }
    regs = t9["regime_auc_comparison"]
    reg_labels = [short_reg.get(r["regime"], r["regime"][:22]) for r in regs][::-1]
    axes[2].barh(reg_labels, [r["slot1_gain_vs_best_single"] * 10000 for r in regs][::-1], color="#7c3aed")
    axes[2].axvline(0.0, color="#0f172a", lw=0.8)
    axes[2].set_xlabel("Slot 1 Lift Over Best Single (bps AUC)")
    axes[2].set_title("Track 9: Six-Family Ensemble Lift by Regime")
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    p6 = ASSETS_DIR / "excavation_06_cal_roi_complementarity.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def build_sqlite_workbench_db(
    excavation: Dict,
    stats_tests: Dict,
    registry: Dict,
    ensemble_results: Dict,
    imbalanced_diag: Dict,
) -> Path:
    """Persist aggregate-only research tables cleanly into SQLite (parameterized SQL, zero raw rows)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        );
        CREATE TABLE models (
            model TEXT PRIMARY KEY,
            family TEXT NOT NULL,
            oof_auc REAL NOT NULL,
            oof_logloss REAL NOT NULL
        );
        CREATE TABLE ensembles (
            strategy TEXT PRIMARY KEY,
            nested_oof_auc REAL NOT NULL,
            nested_logloss REAL,
            delta_vs_best_single REAL,
            weights_json TEXT NOT NULL
        );
        CREATE TABLE statistical_tests (
            id TEXT PRIMARY KEY,
            hypothesis_id TEXT NOT NULL,
            title TEXT NOT NULL,
            test_name TEXT NOT NULL,
            sample_size TEXT NOT NULL,
            statistic REAL NOT NULL,
            p_value REAL NOT NULL,
            fdr_q_value REAL NOT NULL,
            effect_size TEXT NOT NULL,
            ci_95 TEXT NOT NULL,
            outcome TEXT NOT NULL
        );
        CREATE TABLE discoveries (
            id TEXT PRIMARY KEY,
            track TEXT NOT NULL,
            title TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            methodology TEXT NOT NULL,
            sample_size TEXT NOT NULL,
            statistical_evidence TEXT NOT NULL,
            effect_size TEXT NOT NULL,
            validation_result TEXT NOT NULL,
            epistemic_status TEXT NOT NULL,
            evidence_view_type TEXT NOT NULL,
            limitations TEXT NOT NULL,
            reproducibility TEXT NOT NULL
        );
        CREATE TABLE fraud_archetypes (
            cluster_id INTEGER PRIMARY KEY,
            descriptor TEXT NOT NULL,
            count INTEGER NOT NULL,
            share_pct REAL NOT NULL,
            means_json TEXT NOT NULL,
            synthetic_centroid_json TEXT NOT NULL
        );
        CREATE TABLE operating_points (
            alert_rate_pct REAL PRIMARY KEY,
            threshold REAL NOT NULL,
            alerts INTEGER NOT NULL,
            tp INTEGER NOT NULL,
            fp INTEGER NOT NULL,
            fn INTEGER NOT NULL,
            tn INTEGER NOT NULL,
            precision REAL NOT NULL,
            recall REAL NOT NULL,
            f1 REAL NOT NULL,
            lift_vs_prior REAL NOT NULL,
            fraud_dollars_captured REAL NOT NULL,
            fraud_dollars_missed REAL NOT NULL,
            dollar_capture_rate_pct REAL NOT NULL
        );
        """
    )

    # Populate models cleanly
    def _fam(name: str) -> str:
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

    for row in ensemble_results["individual_models"]:
        cur.execute(
            "INSERT INTO models (model, family, oof_auc, oof_logloss) VALUES (?, ?, ?, ?)",
            (row["model"], _fam(row["model"]), float(row["oof_auc"]), float(row["oof_logloss"])),
        )

    for s in ensemble_results["ensemble_strategies"]:
        cur.execute(
            "INSERT OR REPLACE INTO ensembles (strategy, nested_oof_auc, nested_logloss, delta_vs_best_single, weights_json) VALUES (?, ?, ?, ?, ?)",
            (
                s["strategy"],
                float(s["nested_oof_auc"]),
                float(s["nested_logloss"]) if s["nested_logloss"] is not None else None,
                float(s["delta_vs_best_single"]),
                json.dumps(s["mean_weights"]),
            ),
        )

    for st in stats_tests["tests"]:
        cur.execute(
            """INSERT INTO statistical_tests
               (id, hypothesis_id, title, test_name, sample_size, statistic, p_value, fdr_q_value, effect_size, ci_95, outcome)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                st["id"],
                st["hypothesis_id"],
                st["title"],
                st["test_name"],
                st["sample_size"],
                float(st["statistic"]),
                float(st["p_value"]),
                float(st["fdr_q_value"]),
                st["effect_size"],
                st["ci_95"],
                st["outcome"],
            ),
        )

    for d in registry["discoveries"]:
        cur.execute(
            """INSERT INTO discoveries
               (id, track, title, hypothesis, methodology, sample_size, statistical_evidence, effect_size, validation_result, epistemic_status, evidence_view_type, limitations, reproducibility)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                d["id"],
                d["track"],
                d["title"],
                d["hypothesis"],
                d["methodology"],
                d["sample_size"],
                d["statistical_evidence"],
                d["effect_size"],
                d["validation_result"],
                d.get("epistemic_status", "Validated"),
                d.get("evidence_view_type", "codebooks"),
                d["limitations"],
                d["reproducibility"],
            ),
        )

    for arch in excavation["track5_fraud_archetypes"]["archetypes"]:
        cur.execute(
            """INSERT INTO fraud_archetypes
               (cluster_id, descriptor, count, share_pct, means_json, synthetic_centroid_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                int(arch["cluster_id"]),
                arch["auto_descriptor"],
                int(arch["count"]),
                float(arch["share_pct"]),
                json.dumps(arch["means"]),
                json.dumps(arch["synthetic_centroid_profile"]),
            ),
        )

    for op in excavation["track12_operational_intelligence"]["operating_curve"]:
        cur.execute(
            """INSERT INTO operating_points
               (alert_rate_pct, threshold, alerts, tp, fp, fn, tn, precision, recall, f1, lift_vs_prior, fraud_dollars_captured, fraud_dollars_missed, dollar_capture_rate_pct)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                float(op["alert_rate_pct"]),
                float(op["threshold"]),
                int(op["alerts"]),
                int(op["tp"]),
                int(op["fp"]),
                int(op["fn"]),
                int(op["tn"]),
                float(op["precision"]),
                float(op["recall"]),
                float(op["f1"]),
                float(op["lift_vs_prior"]),
                float(op["fraud_dollars_captured"]),
                float(op["fraud_dollars_missed"]),
                float(op["dollar_capture_rate_pct"]),
            ),
        )

    cur.execute(
        "INSERT INTO metadata (key, value_json) VALUES (?, ?)",
        ("overview_kpis", json.dumps({"slot1": imbalanced_diag["slot1_ensemble"], "best_single": imbalanced_diag["best_single_model"], "surrogate": excavation["surrogate_bundle_meta"]})),
    )

    conn.commit()
    conn.close()
    return DB_PATH
