"""Generate notebooks/s6e11_deep_excavation.ipynb cleanly from verified Stage A aggregate artifacts."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "s6e11_deep_excavation.ipynb"


def build_notebook() -> Path:
    """Create a reproducible, aggregate-driven Plotly research notebook spanning all 12 tracks."""
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Kaggle Playground Series S6E11 — Deep 12-Track Fraud Excavation & Research Notebook

**Project Goal:** Go beyond `0.949422` OOF ROC-AUC (`0.94960` Public LB) to reverse-engineer the synthetic data generator, quantify unsupervised fraud archetypes, audit error & resolution limits, compute TreeSHAP/ALE attributions, verify FDR-corrected scientific hypotheses, and model financial alert-queue ROI.

> **Evidence & Privacy Rule:** This notebook reads strictly pre-computed aggregate artifacts (`reports/deep_excavation.json`, `reports/statistical_tests.json`, `reports/discovery_registry.json`) generated reproducibly by `python -u src/deep_excavation.py`, ensuring zero raw CSV rows are ever printed or exposed in outputs."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REP_DIR = Path("../reports") if (Path("../reports/deep_excavation.json")).exists() else Path("reports")
deep = json.loads((REP_DIR / "deep_excavation.json").read_text(encoding="utf-8"))
st_tests = json.loads((REP_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
registry = json.loads((REP_DIR / "discovery_registry.json").read_text(encoding="utf-8"))
ens = json.loads((REP_DIR / "item9_ensemble_results.json").read_text(encoding="utf-8"))

print(f"Loaded 12-track excavation | Hypotheses={st_tests['n_hypotheses_tested']} | Discoveries={registry['total_records']}")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Track 1–3: Synthetic vs. Original Reverse Engineering & Finite Discrete Codebooks"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """t3 = deep["track3_orig_vs_synth"]
div_num = pd.DataFrame([r for r in t3["per_feature_divergence"] if r["type"] == "numeric"]).sort_values("norm_wasserstein_std", ascending=False)
fig = px.bar(
    div_num,
    x="norm_wasserstein_std",
    y="feature",
    orientation="h",
    color="ks_stat",
    color_continuous_scale="Viridis",
    title=f"Orig (20k) vs Synthetic Comp (700k) Feature Drift | Copula Frobenius Shift = {t3['copula_spearman_frobenius_num_flag']:.4f}",
    labels={"norm_wasserstein_std": "Normalized 1-Wasserstein (Std Units)", "feature": "Feature"},
)
fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=460, template="plotly_white")
fig.show()

t2_num = pd.DataFrame(deep["track2_distribution_science"]["numeric_distributions"])
display(t2_num[["feature", "train_unique", "combined_unique", "codebook_collision_pct", "entropy_bits", "skewness", "univariate_roc_auc"]])"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Track 5–7: Fraud Archetypes, Manifold Structure, Error Forensics & Label-Conflict Ceiling"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """t5 = deep["track5_fraud_archetypes"]
grid_df = pd.DataFrame(t5["manifold_tsne_grid_24x24"])
centers_df = pd.DataFrame(t5["manifold_archetype_centers"])

fig_m = px.scatter(
    grid_df,
    x="x_center",
    y="y_center",
    size=grid_df["fraud_sample_count"] + grid_df["legit_sample_count"],
    color="sample_fraud_share",
    color_continuous_scale="RdYlBu_r",
    title=f"Aggregate 2D t-SNE Binned Density (Zero Raw Rows) | KMeans k={t5['selected_archetype_k']} Split-Half ARI={t5['split_half_ari']:.3f}",
)
fig_m.add_trace(go.Scatter(x=centers_df["x_mean"], y=centers_df["y_mean"], mode="markers+text",
    text=[f"A{c}" for c in centers_df["cluster_id"]], textposition="top center",
    marker=dict(symbol="x", size=14, color="black"), name="Archetype Centroids"))
fig_m.update_layout(height=480, template="plotly_white")
fig_m.show()

t7 = deep["track7_error_forensics"]
conf_df = pd.DataFrame(t7["label_conflict_resolutions"])
display(conf_df)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Track 6 & Track 9: Haldane-Anscombe Interaction Saturation & Six-Family Regime Lift"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """t6 = deep["track6_feature_interactions"]
inter_df = pd.DataFrame(t6["pairwise_glm_interactions"])
display(inter_df[["pair", "n_11", "observed_11_pct", "additive_logodds_expected_11_pct", "beta_interaction", "wald_z", "p_value", "regime"]])

t9 = deep["track9_model_disagreement"]
reg_df = pd.DataFrame(t9["regime_auc_comparison"])
fig_r = px.bar(reg_df, x="slot1_gain_vs_best_single", y="regime", color="best_single_family", orientation="h",
               title="Track 9: Slot 1 Ensemble Lift vs Best Single Model by Operational Regime")
fig_r.update_layout(height=420, template="plotly_white")
fig_r.show()
display(reg_df[["regime", "n", "positives", "Slot1_Ensemble", "lgb_vd_3seed", "tabm_ple", "nn_emb_ve", "best_single_family"]])"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Track 8, 9, 11 & 12: TreeSHAP, Calibration Reliability & Financial ROI Surface"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """t8 = deep["track8_xai"]
sh_df = pd.DataFrame(t8["global_mean_abs_shap"]).head(12)
fig_sh = px.bar(sh_df.iloc[::-1], x="mean_abs_shap", y="feature", color="direction_corr",
                color_continuous_scale="RdBu_r", orientation="h",
                title="Global Mean |TreeSHAP| (Surrogate Fold-0 LightGBM, n=12,000 Val Sample)")
fig_sh.update_layout(height=440, template="plotly_white")
fig_sh.show()

t12 = deep["track12_operational_intelligence"]
oc_df = pd.DataFrame(t12["operating_curve"])
fig_roi = go.Figure()
fig_roi.add_trace(go.Scatter(x=oc_df["alert_rate_pct"], y=oc_df["recall"] * 100.0, mode="lines+markers", name="Case Recall (%)"))
fig_roi.add_trace(go.Scatter(x=oc_df["alert_rate_pct"], y=oc_df["dollar_capture_rate_pct"], mode="lines+markers", name="Dollar Capture (%)"))
fig_roi.update_layout(title="Slot 1 Alert Capacity Tradeoff: Fraud Case Recall vs Dollar Volume Captured",
                      xaxis_title="Alert Rate (% Reviewed)", yaxis_title="Capture Rate (%)", height=420, template="plotly_white")
fig_roi.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Track 10: Pre-Registered Statistical Hypotheses (FDR-Adjusted) & Discovery Registry"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """st_df = pd.DataFrame(st_tests["tests"])
disc_df = pd.DataFrame(registry["discoveries"])
display(st_df[["id", "title", "test_name", "p_value", "fdr_q_value", "effect_size", "outcome"]])
display(disc_df[["id", "track", "title", "validation_result", "effect_size"]])"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    nbf.validate(nb)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse(cell["source"])
    NB_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    return NB_PATH


if __name__ == "__main__":
    p = build_notebook()
    print(f"Generated & validated {p}")
