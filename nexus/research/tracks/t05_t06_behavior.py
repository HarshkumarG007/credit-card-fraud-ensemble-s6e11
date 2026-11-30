"""
nexus/research/tracks/t05_t06_behavior.py — Tracks T05 and T06
================================================================
Computes aggregated behavioral archetypes, quantile 10x10 3D risk terrain,
and Slot 1 hard-miss FN segments (every cell enforces K_MIN >= 50).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from nexus.research.common.folds import NUMERIC_COLS, clamp01, r4, r5
from nexus.research.common.stats import K_MIN


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def run_t05_archetypes_and_terrain(
    train_df: pd.DataFrame,
    y: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """T05: Deterministic 5-cluster KMeans archetypes on behavioral features + quantile 10x10 PCA risk grid."""
    beh_cols = [
        "velocity_score",
        "merchant_risk_score",
        "amount_usd",
        "distance_from_home_km",
        "txn_count_last_24h",
        "cvv_retry_count",
    ]
    x_beh = StandardScaler().fit_transform(train_df[beh_cols].to_numpy(dtype=np.float32)).astype(np.float32)

    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(x_beh), size=60_000, replace=False)
    km_ref = KMeans(n_clusters=5, random_state=42, n_init=5)
    km_ref.fit(x_beh[sub_idx])
    labels_ref = km_ref.predict(x_beh)
    ref_sub = labels_ref[sub_idx]

    ari_scores: list[float] = []
    for seed_i in range(5):
        boot = rng.choice(sub_idx, size=40_000, replace=False)
        km_b = KMeans(n_clusters=5, random_state=10 + seed_i, n_init=5)
        km_b.fit(x_beh[boot])
        pred_sub = km_b.predict(x_beh[sub_idx])
        ari_scores.append(float(adjusted_rand_score(ref_sub, pred_sub)))
    mean_ari = float(np.mean(ari_scores))

    archetype_rows: list[dict[str, Any]] = []
    for cid in range(5):
        mask = labels_ref == cid
        cnt = int(np.sum(mask))
        if cnt < K_MIN:
            continue
        fr = float(np.mean(y[mask]))
        local_ari = max(-1.0, min(1.0, mean_ari))
        archetype_rows.append(
            {
                "n": cnt,
                "cluster": cid,
                "fraud_rate": clamp01(r4(fr)),
                "stability_ari": round(local_ari, 3),
            }
        )

    # 2D PCA terrain over full 13 numerics using 10x10 quantile bins so every grid cell satisfies n >= 50
    x_num = StandardScaler().fit_transform(train_df[list(NUMERIC_COLS)].to_numpy(dtype=np.float32)).astype(np.float32)
    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(x_num)
    qx = pd.qcut(pcs[:, 0], q=10, labels=False, duplicates="drop")
    qy = pd.qcut(pcs[:, 1], q=10, labels=False, duplicates="drop")
    grid_df = pd.DataFrame({"x": qx.astype(int), "y": qy.astype(int), "y_true": y})
    grouped = grid_df.groupby(["x", "y"])["y_true"].agg(["count", "mean"]).reset_index()

    total_n = float(len(y))
    terrain_rows: list[dict[str, Any]] = []
    for _, r in grouped.iterrows():
        cell_n = int(r["count"])
        if cell_n < K_MIN:
            continue
        terrain_rows.append(
            {
                "x": int(r["x"]),
                "y": int(r["y"]),
                "n": cell_n,
                "density": r5(cell_n / total_n),
                "fraud_rate": clamp01(r4(float(r["mean"]))),
            }
        )
    return {"rows": archetype_rows}, {"rows": terrain_rows}


def run_t06_hard_segments(
    train_df: pd.DataFrame,
    y: np.ndarray,
    slot1_oof: np.ndarray,
    *,
    threshold: float = 0.25,
) -> dict[str, Any]:
    """T06: Slot 1 false-negative concentration across cohort positive segments (pos count >= 50)."""
    pos_mask = y == 1
    missed = pos_mask & (slot1_oof < threshold)

    candidate_masks: list[tuple[str, np.ndarray]] = []
    for col in ("merchant_category", "auth_method", "channel", "device_type"):
        vals = train_df[col].astype(str)
        for level in sorted(vals.unique()):
            candidate_masks.append((f"{col}={level}", (vals == level).to_numpy()))

    candidate_masks.append(("velocity_gt_0", (train_df["velocity_score"].to_numpy() > 0.0)))
    candidate_masks.append(("is_foreign_transaction=1", (train_df["is_foreign_transaction"].to_numpy() == 1)))
    candidate_masks.append(("used_vpn=1", (train_df["used_vpn"].to_numpy() == 1)))
    candidate_masks.append(("no_flags_active", (
        (train_df["is_foreign_transaction"].to_numpy() == 0)
        & (train_df["is_new_merchant"].to_numpy() == 0)
        & (train_df["used_vpn"].to_numpy() == 0)
        & (train_df["ip_country_mismatch"].to_numpy() == 0)
        & (train_df["billing_shipping_mismatch"].to_numpy() == 0)
    )))

    rows: list[dict[str, Any]] = []
    for seg_name, mask in candidate_masks:
        seg_pos_n = int(np.sum(mask & pos_mask))
        if seg_pos_n < K_MIN:
            continue
        seg_fn = int(np.sum(mask & missed))
        rate, lo, hi = _wilson_ci(seg_fn, seg_pos_n)
        rows.append(
            {
                "n": seg_pos_n,
                "segment": seg_name,
                "fn_rate": round(rate, 3),
                "ci_low": round(lo, 3),
                "ci_high": round(hi, 3),
            }
        )
    rows.sort(key=lambda r: r["fn_rate"], reverse=True)
    return {"rows": rows[:16]}
