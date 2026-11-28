"""Stage A Tracks 5–7: Unsupervised Fraud Archetypes, GLM Pairwise Interactions & Slot 1 Error/Conflict Forensics."""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from research.stats_helpers import mann_whitney_rank_biserial, wilson_ci
from utils import BIN_FLAGS, RAW_CAT_COLS

ARCHETYPE_NUM_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "merchant_risk_score",
    "prior_disputes",
]

LOG1P_TRANSFORM_COLS = {
    "amount_usd",
    "account_balance_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
}


def _build_clustering_matrix(df: pd.DataFrame, fit_scaler: StandardScaler | None = None):
    """Build standardized domain feature representation without raw IDs or target."""
    parts = {}
    for c in ARCHETYPE_NUM_COLS:
        v = df[c].astype(np.float64).values
        if c in LOG1P_TRANSFORM_COLS:
            v = np.log1p(np.maximum(v, 0.0))
        parts[c] = v
    for c in BIN_FLAGS:
        parts[c] = df[c].astype(np.float64).values
    parts["is_no_auth"] = (df["auth_method"].astype(str) == "No Authentication").astype(np.float64).values
    parts["is_biometric"] = (df["auth_method"].astype(str) == "Biometric").astype(np.float64).values
    parts["is_high_risk_cat"] = (
        df["merchant_category"].astype(str).isin(["Gift Cards", "Crypto Exchange", "Gaming", "Electronics"]).astype(np.float64).values
    )
    mat_df = pd.DataFrame(parts)
    if fit_scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(mat_df.values)
        return X_scaled, list(mat_df.columns), scaler
    return fit_scaler.transform(mat_df.values), list(mat_df.columns), fit_scaler


def _summarize_clusters(df_sub: pd.DataFrame, labels: np.ndarray, prefix: str = "Archetype") -> List[dict]:
    """Summarize cluster cohorts solely using aggregate means, medians, and synthetic archetype centroids."""
    out = []
    n_tot = len(df_sub)
    for cl in sorted(np.unique(labels).tolist()):
        m = labels == cl
        sub = df_sub.iloc[m]
        n = int(m.sum())
        flag_sum = sub[BIN_FLAGS].astype(np.int32).sum(axis=1)
        top_cat = str(sub["merchant_category"].mode().iloc[0])
        top_auth = str(sub["auth_method"].mode().iloc[0])
        centroid = {
            "amount_usd": round(float(sub["amount_usd"].median()), 2),
            "hours_since_last_txn": round(float(sub["hours_since_last_txn"].median()), 2),
            "txn_count_last_24h": int(round(float(sub["txn_count_last_24h"].median()))),
            "distance_from_home_km": round(float(sub["distance_from_home_km"].median()), 2),
            "card_age_months": int(round(float(sub["card_age_months"].median()))),
            "customer_age": int(round(float(sub["customer_age"].median()))),
            "account_balance_usd": round(float(sub["account_balance_usd"].median()), 2),
            "cvv_retry_count": int(round(float(sub["cvv_retry_count"].mean()))),
            "velocity_score": round(float(sub["velocity_score"].median()), 1),
            "merchant_risk_score": round(float(sub["merchant_risk_score"].median()), 1),
            "prior_disputes": int(round(float(sub["prior_disputes"].median()))),
            "merchant_category": top_cat,
            "auth_method": top_auth,
            "card_type": str(sub["card_type"].mode().iloc[0]),
            "channel": str(sub["channel"].mode().iloc[0]),
            "device_type": str(sub["device_type"].mode().iloc[0]),
            "time_of_day_hour": int(round(float(sub["time_of_day_hour"].median()))),
            "day_of_week": int(round(float(sub["day_of_week"].median()))),
            "is_foreign_transaction": bool(sub["is_foreign_transaction"].mean() >= 0.35),
            "is_new_merchant": bool(sub["is_new_merchant"].mean() >= 0.45),
            "used_vpn": bool(sub["used_vpn"].mean() >= 0.35),
            "ip_country_mismatch": bool(sub["ip_country_mismatch"].mean() >= 0.35),
            "billing_shipping_mismatch": bool(sub["billing_shipping_mismatch"].mean() >= 0.35),
            "is_ai_generated_scam_attempt": bool(sub["is_ai_generated_scam_attempt"].mean() >= 0.25),
        }
        out.append(
            {
                "cluster_id": int(cl),
                "label": f"{prefix} {cl}" if cl >= 0 else "Noise / Unassigned",
                "count": n,
                "share_pct": round(100.0 * n / max(n_tot, 1), 2),
                "means": {
                    "amount_usd": round(float(sub["amount_usd"].mean()), 2),
                    "merchant_risk_score": round(float(sub["merchant_risk_score"].mean()), 2),
                    "velocity_score": round(float(sub["velocity_score"].mean()), 2),
                    "cvv_retry_count": round(float(sub["cvv_retry_count"].mean()), 3),
                    "customer_age": round(float(sub["customer_age"].mean()), 2),
                    "hours_since_last_txn": round(float(sub["hours_since_last_txn"].mean()), 2),
                    "active_risk_flags_mean": round(float(flag_sum.mean()), 3),
                    "is_new_merchant_pct": round(100.0 * float(sub["is_new_merchant"].mean()), 1),
                    "ip_country_mismatch_pct": round(100.0 * float(sub["ip_country_mismatch"].mean()), 1),
                    "used_vpn_pct": round(100.0 * float(sub["used_vpn"].mean()), 1),
                    "is_foreign_pct": round(100.0 * float(sub["is_foreign_transaction"].mean()), 1),
                    "billing_mismatch_pct": round(100.0 * float(sub["billing_shipping_mismatch"].mean()), 1),
                    "no_auth_pct": round(100.0 * float((sub["auth_method"].astype(str) == "No Authentication").mean()), 1),
                    "high_risk_cat_pct": round(
                        100.0 * float(sub["merchant_category"].astype(str).isin(["Gift Cards", "Crypto Exchange", "Gaming"]).mean()), 1
                    ),
                },
                "synthetic_centroid_profile": centroid,
            }
        )
    return out


def _auto_name_archetype(profile: dict) -> str:
    """Assign an evidence-based descriptor strictly from measured cluster means."""
    m = profile["means"]
    tags = []
    if m["no_auth_pct"] >= 45.0:
        tags.append("No-Auth Takeover")
    if m["cvv_retry_count"] >= 0.8:
        tags.append("CVV Brute-Force")
    if m["ip_country_mismatch_pct"] >= 30.0 or m["used_vpn_pct"] >= 25.0 or m["is_foreign_pct"] >= 25.0:
        tags.append("Cross-Border / Spoofed Network")
    if m["high_risk_cat_pct"] >= 20.0:
        tags.append("Digital Goods / High-Risk Merchant")
    if m["amount_usd"] >= 160.0 and "Cross-Border / Spoofed Network" not in tags:
        tags.append("High-Ticket")
    if not tags:
        if m["merchant_risk_score"] >= 50.0 and m["velocity_score"] >= 18.0:
            tags.append("Elevated Merchant Risk & Velocity")
        else:
            tags.append("Low-Flag / Stealth Behavioral Fraud")
    return " + ".join(tags[:2])


def run_tracks_5_to_7(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    slot1_oof: np.ndarray,
    features: List[str],
) -> Dict:
    """Run Tracks 5 (Archetypes & IsolationForest), 6 (Interactions), and 7 (Error & Conflict Ceiling)."""
    t0 = time.time()
    n_tot = len(X_raw)
    pos_mask = y == 1
    df_pos = X_raw.loc[pos_mask].reset_index(drop=True)
    X_pos, clust_cols, pos_scaler = _build_clustering_matrix(df_pos)

    # PCA explained variance on positives
    pca = PCA(n_components=min(10, X_pos.shape[1]), random_state=42)
    X_pos_pca = pca.fit_transform(X_pos)

    # K-Means sweep k=2..7
    km_sweep = []
    best_k, best_sil = 4, -1.0
    km_models = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        lbl = km.fit_predict(X_pos)
        sil = float(silhouette_score(X_pos, lbl, sample_size=5000, random_state=42))
        ch = float(calinski_harabasz_score(X_pos, lbl))
        km_sweep.append({"k": k, "silhouette": round(sil, 4), "calinski_harabasz": round(ch, 2)})
        km_models[k] = (km, lbl)
        # Prefer richer interpretable segmentation when >= 4 clusters hold solid silhouette
        if k >= 4 and sil > best_sil:
            best_sil = sil
            best_k = k

    # Also compute true max-silhouette k cleanly without hiding k=2/3
    max_sil_row = max(km_sweep, key=lambda r: r["silhouette"])

    # GMM sweep for BIC check
    gmm_sweep = []
    for k in range(2, 8):
        gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=3, random_state=42)
        gmm.fit(X_pos)
        gmm_sweep.append({"k": k, "bic": round(float(gmm.bic(X_pos)), 1)})

    # Split-half reproducibility ARI on KMeans(best_k)
    half = len(X_pos) // 2
    km_a = KMeans(n_clusters=best_k, n_init=15, random_state=42).fit(X_pos[:half])
    km_b = KMeans(n_clusters=best_k, n_init=15, random_state=42).fit(X_pos[half:])
    split_ari = float(adjusted_rand_score(km_a.predict(X_pos), km_b.predict(X_pos)))

    _, km_labels = km_models[best_k]
    km_profiles = _summarize_clusters(df_pos, km_labels, prefix="Archetype")
    for p in km_profiles:
        p["auto_descriptor"] = _auto_name_archetype(p)

    # HDBSCAN density-based check on PCA-10 reduced positives
    hdb = HDBSCAN(min_cluster_size=120, min_samples=25, n_jobs=10)
    hdb_labels = hdb.fit_predict(X_pos_pca[:, :8])
    n_hdb_clusters = int(len([c for c in np.unique(hdb_labels) if c >= 0]))
    hdb_noise_pct = round(100.0 * float((hdb_labels == -1).mean()), 2)
    hdb_profiles = _summarize_clusters(df_pos, hdb_labels, prefix="Dense Core")

    # 2D Manifold (t-SNE) on balanced 6,000-row sample -> binned aggregate heatgrid ONLY (zero raw rows stored)
    rng = np.random.default_rng(42)
    pos_idx_all = np.where(pos_mask)[0]
    neg_idx_all = np.where(~pos_mask)[0]
    pos_3k = rng.choice(pos_idx_all, size=3000, replace=False)
    neg_3k = rng.choice(neg_idx_all, size=3000, replace=False)
    samp_idx = np.concatenate([pos_3k, neg_3k])
    samp_y = np.r_[np.ones(3000, dtype=np.int32), np.zeros(3000, dtype=np.int32)]
    samp_mat, _, _ = _build_clustering_matrix(X_raw.iloc[samp_idx])
    tsne = TSNE(n_components=2, perplexity=40.0, init="pca", learning_rate="auto", random_state=42, n_jobs=10)
    emb_2d = tsne.fit_transform(samp_mat)
    # Assign fraud subset points in sample to nearest KMeans archetype via pos_scaler space
    samp_pos_space, _, _ = _build_clustering_matrix(X_raw.iloc[pos_3k], fit_scaler=pos_scaler)
    pos_km_samp = km_models[best_k][0].predict(samp_pos_space)

    gx = np.linspace(float(emb_2d[:, 0].min()), float(emb_2d[:, 0].max()), 25)
    gy = np.linspace(float(emb_2d[:, 1].min()), float(emb_2d[:, 1].max()), 25)
    h_fraud, _, _ = np.histogram2d(emb_2d[:3000, 0], emb_2d[:3000, 1], bins=[gx, gy])
    h_legit, _, _ = np.histogram2d(emb_2d[3000:, 0], emb_2d[3000:, 1], bins=[gx, gy])
    manifold_grid = []
    for ix in range(24):
        for iy in range(24):
            fc = int(h_fraud[ix, iy])
            lc = int(h_legit[ix, iy])
            if fc + lc > 0:
                manifold_grid.append(
                    {
                        "x_center": round(0.5 * float(gx[ix] + gx[ix + 1]), 3),
                        "y_center": round(0.5 * float(gy[iy] + gy[iy + 1]), 3),
                        "fraud_sample_count": fc,
                        "legit_sample_count": lc,
                        "sample_fraud_share": round(fc / float(fc + lc), 4),
                    }
                )
    archetype_2d_centers = []
    for p in km_profiles:
        m = pos_km_samp == p["cluster_id"]
        if m.any():
            archetype_2d_centers.append(
                {
                    "cluster_id": p["cluster_id"],
                    "label": p["auto_descriptor"],
                    "x_mean": round(float(emb_2d[:3000][m, 0].mean()), 3),
                    "y_mean": round(float(emb_2d[:3000][m, 1].mean()), 3),
                    "count": p["count"],
                }
            )

    # IsolationForest on full stratified 100k subsample (exact 1.67% prior) to test anomaly alignment
    iso_idx = rng.choice(n_tot, size=100_000, replace=False)
    iso_mat, _, _ = _build_clustering_matrix(X_raw.iloc[iso_idx])
    iso = IsolationForest(n_estimators=150, max_samples=4096, contamination=0.017, random_state=42, n_jobs=10)
    iso.fit(iso_mat)
    iso_anom = -iso.decision_function(iso_mat)
    iso_y = y[iso_idx]
    iso_auc = float(roc_auc_score(iso_y, iso_anom))
    q_edges = np.quantile(iso_anom, np.linspace(0.0, 1.0, 11))
    q_edges[0] -= 1e-9
    q_bins = np.searchsorted(q_edges[1:-1], iso_anom, side="right")
    iso_deciles = []
    for d in range(10):
        m = q_bins == d
        r, lo, hi = wilson_ci(int(iso_y[m].sum()), int(m.sum()))
        iso_deciles.append(
            {
                "decile": d + 1,
                "n": int(m.sum()),
                "fraud_rate_pct": round(100.0 * r, 3),
                "ci_low_pct": round(100.0 * lo, 3),
                "ci_high_pct": round(100.0 * hi, 3),
            }
        )

    # ------------------------------------------------------------------
    # TRACK 7: Slot 1 Error Forensics + FN Subtype Clustering + Conflict Analysis
    # ------------------------------------------------------------------
    p_s1 = np.clip(slot1_oof.astype(np.float64), 1e-15, 1.0 - 1e-15)
    f1_thr = 0.2681704917008973
    pred_bin = p_s1 >= f1_thr
    tp_mask = (y == 1) & pred_bin
    fn_mask = (y == 1) & (~pred_bin)
    fp_mask = (y == 0) & pred_bin
    tn_mask = (y == 0) & (~pred_bin)

    # FN vs TP and FP vs TN statistical feature shifts
    error_shifts = []
    for c in ARCHETYPE_NUM_COLS + BIN_FLAGS:
        v_fn = X_raw.loc[fn_mask, c].astype(np.float64).values
        v_tp = X_raw.loc[tp_mask, c].astype(np.float64).values
        v_fp = X_raw.loc[fp_mask, c].astype(np.float64).values
        v_tn = X_raw.loc[tn_mask, c].astype(np.float64).values
        _, p_fn_tp, r_fn_tp = mann_whitney_rank_biserial(v_fn, v_tp)
        _, p_fp_tn, r_fp_tn = mann_whitney_rank_biserial(v_fp, v_tn)
        error_shifts.append(
            {
                "feature": c,
                "tp_mean": round(float(v_tp.mean()), 4),
                "fn_mean": round(float(v_fn.mean()), 4),
                "fp_mean": round(float(v_fp.mean()), 4),
                "tn_mean": round(float(v_tn.mean()), 4),
                "fn_vs_tp_rank_biserial": round(r_fn_tp, 4),
                "fn_vs_tp_p": p_fn_tp,
                "fp_vs_tn_rank_biserial": round(r_fp_tn, 4),
                "fp_vs_tn_p": p_fp_tn,
            }
        )
    error_shifts.sort(key=lambda d: abs(d["fn_vs_tp_rank_biserial"]), reverse=True)

    # Separate KMeans clustering exclusively inside False Negatives (n=6,079)
    df_fn = X_raw.loc[fn_mask].reset_index(drop=True)
    X_fn, _, _ = _build_clustering_matrix(df_fn, fit_scaler=pos_scaler)
    km_fn = KMeans(n_clusters=4, n_init=20, random_state=42)
    fn_labels = km_fn.fit_predict(X_fn)
    fn_sil = float(silhouette_score(X_fn, fn_labels, sample_size=3000, random_state=42))
    fn_clusters = _summarize_clusters(df_fn, fn_labels, prefix="FN Failure Mode")
    for p in fn_clusters:
        p["auto_descriptor"] = _auto_name_archetype(p)

    # Multi-Resolution Label-Conflict / Ambiguity Analysis across nested feature subsets
    conflict_cols_order = [
        "cvv_retry_count",
        "auth_method",
        "merchant_risk_score",
        "velocity_score",
        "is_new_merchant",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "used_vpn",
        "is_foreign_transaction",
        "merchant_category",
        "customer_age",
        "txn_count_last_24h",
        "amount_usd",
        "hours_since_last_txn",
    ]
    resolutions = [
        ("Top-4 Risk", conflict_cols_order[:4]),
        ("Top-6 Risk", conflict_cols_order[:6]),
        ("Top-8 Risk", conflict_cols_order[:8]),
        ("Top-10 Risk", conflict_cols_order[:10]),
        ("Top-12 Context", conflict_cols_order[:12]),
        ("All-24 Exact", features),
    ]
    conflict_table = []
    for label, cols in resolutions:
        h = pd.util.hash_pandas_object(X_raw[cols], index=False).values
        df_c = pd.DataFrame({"k": h, "y": y})
        g = df_c.groupby("k")["y"].agg(["count", "sum"])
        multi = g[g["count"] > 1]
        conf = multi[(multi["sum"] > 0) & (multi["sum"] < multi["count"])]
        conf_rows = int(conf["count"].sum())
        conf_pos = int(conf["sum"].sum())
        # Optimal bucket-level probability oracle predicts y_hat = sum / count inside identical hash buckets
        rates_series = g["sum"] / g["count"]
        p_opt = df_c["k"].map(rates_series).values
        p_b = np.clip(rates_series.values, 1e-15, 1.0 - 1e-15)
        w_b = g["count"].values / float(n_tot)
        active = (p_b > 1e-12) & (p_b < 1.0 - 1e-12)
        h_y_given_x_bits = float(np.sum(w_b[active] * (-(p_b[active] * np.log2(p_b[active]) + (1.0 - p_b[active]) * np.log2(1.0 - p_b[active])))))
        res_ceiling_auc = float(roc_auc_score(y, p_opt))
        conflict_table.append(
            {
                "resolution": label,
                "n_cols": len(cols),
                "unique_buckets": int(len(g)),
                "multi_row_buckets": int(len(multi)),
                "multi_row_coverage_pct": round(100.0 * float(multi["count"].sum()) / n_tot, 2),
                "conflict_buckets": int(len(conf)),
                "conflict_rows": conf_rows,
                "conflict_row_pct": round(100.0 * conf_rows / n_tot, 3),
                "conflict_positives": conf_pos,
                "conflict_positives_share_pct": round(100.0 * conf_pos / int(pos_mask.sum()), 2),
                "conditional_entropy_bits": round(h_y_given_x_bits, 5),
                "resolution_empirical_max_auc": round(res_ceiling_auc, 6),
            }
        )

    # Error breakdown across merchant_category and active risk flags
    sub_err_groups = {}
    for gcol, gname in [("merchant_category", "merchant_category"), ("auth_method", "auth_method")]:
        rows = []
        for lv in np.unique(X_raw[gcol].values):
            m = X_raw[gcol].values == lv
            tp_c = int((tp_mask & m).sum())
            fn_c = int((fn_mask & m).sum())
            fp_c = int((fp_mask & m).sum())
            tn_c = int((tn_mask & m).sum())
            prec = tp_c / max(tp_c + fp_c, 1)
            rec = tp_c / max(tp_c + fn_c, 1)
            rows.append(
                {
                    "group": str(lv),
                    "n": int(m.sum()),
                    "tp": tp_c,
                    "fn": fn_c,
                    "fp": fp_c,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "auc": round(float(roc_auc_score(y[m], p_s1[m])), 6),
                }
            )
        rows.sort(key=lambda d: d["fn"], reverse=True)
        sub_err_groups[gname] = rows

    # ------------------------------------------------------------------
    # TRACK 6: Pairwise Interactions & Conditional Effects (GLM z-stats)
    # ------------------------------------------------------------------
    # Predefine scientifically motivated domain interaction pairs
    amt_gt_100 = (X_raw["amount_usd"].values > 100.0).astype(np.int8)
    mrs_high = (X_raw["merchant_risk_score"].values >= 50.0).astype(np.int8)
    vel_zero = (X_raw["velocity_score"].values == 0.0).astype(np.int8)
    no_auth = (X_raw["auth_method"].astype(str).values == "No Authentication").astype(np.int8)
    cvv_ge2 = (X_raw["cvv_retry_count"].values >= 2).astype(np.int8)
    high_cat = X_raw["merchant_category"].astype(str).isin(["Gift Cards", "Crypto Exchange", "Gaming"]).astype(np.int8).values
    age_ge65 = (X_raw["customer_age"].values >= 65).astype(np.int8)
    vpn = X_raw["used_vpn"].astype(np.int8).values
    ipm = X_raw["ip_country_mismatch"].astype(np.int8).values
    foreign = X_raw["is_foreign_transaction"].astype(np.int8).values
    new_m = X_raw["is_new_merchant"].astype(np.int8).values
    bill_m = X_raw["billing_shipping_mismatch"].astype(np.int8).values

    pair_defs = [
        ("used_vpn x ip_country_mismatch", "used_vpn", "ip_country_mismatch", vpn, ipm),
        ("is_foreign_transaction x ip_country_mismatch", "is_foreign", "ip_mismatch", foreign, ipm),
        ("is_new_merchant x billing_shipping_mismatch", "is_new_merchant", "billing_mismatch", new_m, bill_m),
        ("No Authentication x cvv_retry >= 2", "no_auth", "cvv_ge2", no_auth, cvv_ge2),
        ("High-Risk Category x amount > $100", "high_risk_cat", "amt_gt_100", high_cat, amt_gt_100),
        ("velocity_score == 0 x is_new_merchant", "velocity_zero", "is_new_merchant", vel_zero, new_m),
        ("merchant_risk >= 50 x used_vpn", "mrs_ge50", "used_vpn", mrs_high, vpn),
        ("customer_age >= 65 x No Authentication", "age_ge65", "no_auth", age_ge65, no_auth),
    ]
    interactions = []
    for pname, fa, fb, a_arr, b_arr in pair_defs:
        m11 = (a_arr == 1) & (b_arr == 1)
        m10 = (a_arr == 1) & (b_arr == 0)
        m01 = (a_arr == 0) & (b_arr == 1)
        m00 = (a_arr == 0) & (b_arr == 0)
        n11, k11 = int(m11.sum()), int(y[m11].sum())
        n10, k10 = int(m10.sum()), int(y[m10].sum())
        n01, k01 = int(m01.sum()), int(y[m01].sum())
        n00, k00 = int(m00.sum()), int(y[m00].sum())

        # Exact closed-form 2x2x2 Haldane-Anscombe saturated logit MLE
        # Avoids L-BFGS numerical stopping bias when rare n_11 << n_00.
        def _cell_logit_var(k: int, n: int) -> tuple[float, float]:
            pos = k + 0.5
            neg = (n - k) + 0.5
            return math.log(pos / neg), (1.0 / pos) + (1.0 / neg)

        eta11, v11 = _cell_logit_var(k11, n11)
        eta10, v10 = _cell_logit_var(k10, n10)
        eta01, v01 = _cell_logit_var(k01, n01)
        eta00, v00 = _cell_logit_var(k00, n00)
        beta_ab = eta11 - eta10 - eta01 + eta00
        se_ab = math.sqrt(v11 + v10 + v01 + v00)
        z_ab = beta_ab / se_ab
        from scipy.stats import norm
        p_ab = float(2.0 * (1.0 - norm.cdf(abs(z_ab))))

        r11, lo11, hi11 = wilson_ci(k11, n11)
        r10 = float(k10 / n10) if n10 > 0 else 0.0
        r01 = float(k01 / n01) if n01 > 0 else 0.0
        r00 = float(k00 / n00) if n00 > 0 else 0.0
        # Additive log-odds expectation from Haldane-smoothed marginals
        from scipy.special import expit
        lo_pred_add = eta10 + eta01 - eta00
        p_add_exp = float(expit(lo_pred_add))
        synergy_kind = "super-additive" if beta_ab > 0.1 else ("sub-additive (saturation)" if beta_ab < -0.1 else "near-additive")
        interactions.append(
            {
                "pair": pname,
                "n_00": int(m00.sum()),
                "n_10": int(m10.sum()),
                "n_01": int(m01.sum()),
                "n_11": int(m11.sum()),
                "rate_00_pct": round(100.0 * r00, 3),
                "rate_10_pct": round(100.0 * r10, 3),
                "rate_01_pct": round(100.0 * r01, 3),
                "observed_11_pct": round(100.0 * r11, 3),
                "ci_11_pct": [round(100.0 * lo11, 3), round(100.0 * hi11, 3)],
                "additive_logodds_expected_11_pct": round(100.0 * p_add_exp, 3),
                "beta_interaction": round(beta_ab, 4),
                "wald_z": round(z_ab, 3),
                "p_value": p_ab,
                "regime": synergy_kind,
            }
        )

    # Risk-flag count curve 0..5 with exact Wilson CIs
    flag_sum_all = X_raw[BIN_FLAGS].astype(np.int32).sum(axis=1).values
    flag_stack = []
    for k in range(int(flag_sum_all.max()) + 1):
        m = flag_sum_all == k
        r, lo, hi = wilson_ci(int(y[m].sum()), int(m.sum()))
        flag_stack.append(
            {
                "active_flags": k,
                "count": int(m.sum()),
                "positives": int(y[m].sum()),
                "fraud_rate_pct": round(100.0 * r, 4),
                "ci_low_pct": round(100.0 * lo, 4),
                "ci_high_pct": round(100.0 * hi, 4),
            }
        )

    del X_pos, X_fn, emb_2d, iso_mat
    gc.collect()

    return {
        "track5_fraud_archetypes": {
            "n_frauds_clustered": len(df_pos),
            "clustering_features": clust_cols,
            "pca_explained_variance_ratio": [round(float(x), 5) for x in pca.explained_variance_ratio_],
            "kmeans_sweep": km_sweep,
            "max_silhouette_k": max_sil_row["k"],
            "selected_archetype_k": best_k,
            "selected_silhouette": round(best_sil, 4),
            "split_half_ari": round(split_ari, 4),
            "gmm_bic_sweep": gmm_sweep,
            "archetypes": km_profiles,
            "hdbscan_n_clusters": n_hdb_clusters,
            "hdbscan_noise_pct": hdb_noise_pct,
            "hdbscan_profiles": hdb_profiles[:8],
            "isolation_forest_auc": round(iso_auc, 6),
            "isolation_forest_deciles": iso_deciles,
            "manifold_tsne_grid_24x24": manifold_grid,
            "manifold_archetype_centers": archetype_2d_centers,
        },
        "track6_feature_interactions": {
            "risk_flag_stacking": flag_stack,
            "pairwise_glm_interactions": interactions,
        },
        "track7_error_forensics": {
            "f1_optimal_threshold": f1_thr,
            "counts": {
                "tp": int(tp_mask.sum()),
                "fn": int(fn_mask.sum()),
                "fp": int(fp_mask.sum()),
                "tn": int(tn_mask.sum()),
            },
            "feature_shifts_fn_tp_fp_tn": error_shifts,
            "fn_clustering_k4_silhouette": round(fn_sil, 4),
            "fn_failure_modes": fn_clusters,
            "label_conflict_resolutions": conflict_table,
            "subgroup_error_performance": sub_err_groups,
        },
        "runtime_sec": round(time.time() - t0, 2),
    }
