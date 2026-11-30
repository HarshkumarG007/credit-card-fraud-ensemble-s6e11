"""Stage A Tracks 1–4: Dataset Forensics, Distribution Science, Orig-vs-Synth Reverse Engineering & Feature Graph."""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, kurtosis, skew, spearmanr
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import roc_auc_score

from research.stats_helpers import (
    compute_psi,
    cramers_v_and_chi2,
    herfindahl_concentration,
    jensen_shannon_divergence_aligned,
    numeric_orig_vs_synth_metrics,
    shannon_entropy_bits,
    total_variation_distance,
    wilson_ci,
)
from utils import BIN_FLAGS, RAW_CAT_COLS

NUMERIC_13 = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]

CODEBOOK_CONTINUOUS_6 = [
    "amount_usd",
    "account_balance_usd",
    "merchant_risk_score",
    "velocity_score",
    "distance_from_home_km",
    "hours_since_last_txn",
]


def compute_exact_24col_duplicates(
    X_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    features: List[str],
) -> Dict[str, int]:
    """Dynamically count exact multi-column duplicates within train/test and between test and train."""
    h_tr = pd.util.hash_pandas_object(X_raw[features], index=False)
    h_te = pd.util.hash_pandas_object(X_test_raw[features], index=False)
    s_tr = set(h_tr.tolist())
    return {
        "exact_24col_dups_train": int(h_tr.duplicated().sum()),
        "exact_24col_dups_test": int(h_te.duplicated().sum()),
        "exact_24col_test_in_train": int(h_te.isin(s_tr).sum()),
    }


def run_tracks_1_to_4(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    X_test_raw: pd.DataFrame,
    X_orig: pd.DataFrame,
    y_orig: np.ndarray,
    features: List[str],
) -> Dict:
    """Execute Tracks 1–4 quantitatively on full datasets + deterministic subsamples for MI/Copula."""
    t0 = time.time()
    n_tr = len(X_raw)
    n_te = len(X_test_raw)
    n_or = len(X_orig)
    base_rate = float(y.mean())

    # ------------------------------------------------------------------
    # TRACK 1: Dataset Forensics (precision, fractional grids, invariants)
    # ------------------------------------------------------------------
    precision_anomalies = []
    for col in ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"]:
        vals = X_raw[col].astype(np.float64).values
        cents = np.round((vals - np.floor(vals)) * 100.0).astype(np.int32)
        is_round_00 = cents == 0
        is_99 = cents == 99
        r_all, _, _ = wilson_ci(int(y.sum()), n_tr)
        r_00, lo_00, hi_00 = wilson_ci(int(y[is_round_00].sum()), int(is_round_00.sum()))
        r_99, lo_99, hi_99 = wilson_ci(int(y[is_99].sum()), int(is_99.sum()))
        _, p_00, _, _ = cramers_v_and_chi2(is_round_00.astype(np.int8), y)
        precision_anomalies.append(
            {
                "column": col,
                "round_00_count": int(is_round_00.sum()),
                "round_00_share_pct": round(100.0 * float(is_round_00.mean()), 3),
                "round_00_fraud_rate_pct": round(100.0 * r_00, 3),
                "round_00_ci_pct": [round(100.0 * lo_00, 3), round(100.0 * hi_00, 3)],
                "round_00_chi2_p": p_00,
                "ending_99_count": int(is_99.sum()),
                "ending_99_share_pct": round(100.0 * float(is_99.mean()), 3),
                "ending_99_fraud_rate_pct": round(100.0 * r_99, 3),
                "base_rate_pct": round(100.0 * r_all, 3),
            }
        )

    # Structural banking invariants & statistical tests
    inv_defs = [
        (
            "amount_gt_balance",
            "amount_usd > account_balance_usd",
            (X_raw["amount_usd"].values > X_raw["account_balance_usd"].values),
        ),
        (
            "card_age_vs_adult_age",
            "card_age_months / 12 > customer_age - 18",
            ((X_raw["card_age_months"].values / 12.0) > (X_raw["customer_age"].values - 18.0)),
        ),
        (
            "hours_gt24_with_recent_txn",
            "hours_since_last_txn > 24 & txn_count_last_24h > 0",
            ((X_raw["hours_since_last_txn"].values > 24.0) & (X_raw["txn_count_last_24h"].values > 0)),
        ),
        (
            "zero_distance_txn",
            "distance_from_home_km == 0.0",
            (X_raw["distance_from_home_km"].values == 0.0),
        ),
        (
            "velocity_zero_gate",
            "velocity_score == 0.0",
            (X_raw["velocity_score"].values == 0.0),
        ),
        (
            "merchant_risk_below_13_1",
            "merchant_risk_score < 13.1",
            (X_raw["merchant_risk_score"].values < 13.1),
        ),
    ]
    invariants = []
    for name, expr, mask in inv_defs:
        n1 = int(mask.sum())
        k1 = int(y[mask].sum())
        n0 = n_tr - n1
        k0 = int(y.sum()) - k1
        rate_in, lo_in, hi_in = wilson_ci(k1, n1)
        rate_out, _, _ = wilson_ci(k0, n0)
        table = np.array([[k1, n1 - k1], [k0, n0 - k0]], dtype=np.int64)
        odds_ratio, p_val = fisher_exact(table) if min(k1, n1 - k1) < 100 else (float((k1 / max(n1 - k1, 1)) / (k0 / max(n0 - k0, 1))), cramers_v_and_chi2(mask.astype(np.int8), y)[1])
        invariants.append(
            {
                "name": name,
                "condition": expr,
                "count": n1,
                "share_pct": round(100.0 * n1 / n_tr, 4),
                "fraud_count": k1,
                "fraud_rate_pct": round(100.0 * rate_in, 4),
                "fraud_ci_pct": [round(100.0 * lo_in, 4), round(100.0 * hi_in, 4)],
                "complement_fraud_rate_pct": round(100.0 * rate_out, 4),
                "odds_ratio": float(odds_ratio) if np.isfinite(odds_ratio) else 0.0,
                "p_value": float(p_val),
            }
        )

    dup_stats = compute_exact_24col_duplicates(X_raw, X_test_raw, features)
    track1 = {
        "n_train": n_tr,
        "n_test": n_te,
        "n_orig": n_or,
        "missing_cells_train": int(X_raw.isna().sum().sum()),
        "missing_cells_test": int(X_test_raw.isna().sum().sum()),
        **dup_stats,
        "precision_anomalies": precision_anomalies,
        "structural_invariants": invariants,
    }

    # ------------------------------------------------------------------
    # TRACK 2: Distribution Science & Finite Codebook Audit
    # ------------------------------------------------------------------
    distributions = []
    for col in NUMERIC_13:
        s_tr = X_raw[col].astype(np.float64).values
        s_te = X_test_raw[col].astype(np.float64).values
        s_comb = np.concatenate([s_tr, s_te])
        uniq_tr = int(np.unique(s_tr).size)
        uniq_comb = int(np.unique(s_comb).size)
        collision_pct = 100.0 * (1.0 - uniq_comb / float(len(s_comb)))
        # Top-10 frequent exact values coverage
        _, cnts = np.unique(s_tr, return_counts=True)
        top10_cov = 100.0 * float(np.sort(cnts)[::-1][:10].sum()) / float(n_tr)
        p50 = float(np.median(s_tr))
        p99 = float(np.percentile(s_tr, 99))
        p999 = float(np.percentile(s_tr, 99.9))
        ent_bits = shannon_entropy_bits(s_tr, bins=None if uniq_tr <= 2000 else 64)
        hhi = herfindahl_concentration(s_tr)
        auc_raw = float(roc_auc_score(y, s_tr))
        auc_dir = max(auc_raw, 1.0 - auc_raw)
        distributions.append(
            {
                "feature": col,
                "train_unique": uniq_tr,
                "combined_unique": uniq_comb,
                "codebook_collision_pct": round(collision_pct, 3),
                "top10_value_share_pct": round(top10_cov, 2),
                "hhi": hhi,
                "entropy_bits": round(ent_bits, 4),
                "mean": float(np.mean(s_tr)),
                "std": float(np.std(s_tr)),
                "skewness": float(skew(s_tr)),
                "excess_kurtosis": float(kurtosis(s_tr)),
                "min": float(np.min(s_tr)),
                "p50": p50,
                "p99": p99,
                "p99_9": p999,
                "max": float(np.max(s_tr)),
                "univariate_roc_auc": round(auc_dir, 6),
                "auc_sign": "+" if auc_raw >= 0.5 else "-",
            }
        )

    # Quantile fraud curves with Wilson 95% CIs for 6 key numerics
    quantile_curves = {}
    for col in ["merchant_risk_score", "velocity_score", "customer_age", "amount_usd", "hours_since_last_txn", "account_balance_usd"]:
        arr = X_raw[col].astype(np.float64).values
        edges = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, 16)))
        edges[0] -= 1e-9
        bin_idx = np.searchsorted(edges[1:-1], arr, side="right")
        pts = []
        for b in range(int(bin_idx.max()) + 1):
            m = bin_idx == b
            cnt = int(m.sum())
            pos = int(y[m].sum())
            r, lo, hi = wilson_ci(pos, cnt)
            pts.append(
                {
                    "bin": b,
                    "label": f"{edges[b]:.1f}-{edges[b+1]:.1f}",
                    "n": cnt,
                    "positives": pos,
                    "fraud_rate_pct": round(100.0 * r, 4),
                    "ci_low_pct": round(100.0 * lo, 4),
                    "ci_high_pct": round(100.0 * hi, 4),
                    "mean_val": float(arr[m].mean()),
                }
            )
        quantile_curves[col] = pts

    # Categorical & binary frequency/fraud summaries with Wilson CIs
    cat_profiles = {}
    for col in RAW_CAT_COLS + BIN_FLAGS:
        vals = X_raw[col].values
        levels = np.unique(vals)
        rows = []
        for lv in levels:
            m = vals == lv
            cnt = int(m.sum())
            pos = int(y[m].sum())
            r, lo, hi = wilson_ci(pos, cnt)
            rows.append(
                {
                    "level": str(lv),
                    "count": cnt,
                    "share_pct": round(100.0 * cnt / n_tr, 3),
                    "positives": pos,
                    "fraud_rate_pct": round(100.0 * r, 4),
                    "ci_low_pct": round(100.0 * lo, 4),
                    "ci_high_pct": round(100.0 * hi, 4),
                    "lift_vs_base": round(r / base_rate, 3),
                }
            )
        rows.sort(key=lambda d: d["fraud_rate_pct"], reverse=True)
        _, p_c, v_c, _ = cramers_v_and_chi2(vals, y)
        cat_profiles[col] = {"cramers_v": round(v_c, 5), "chi2_p": float(p_c), "levels": rows}

    track2 = {
        "numeric_distributions": distributions,
        "quantile_curves_15": quantile_curves,
        "categorical_and_flag_profiles": cat_profiles,
    }

    # ------------------------------------------------------------------
    # TRACK 3: Synthetic vs Original Reverse Engineering
    # ------------------------------------------------------------------
    orig_vs_synth_features = []
    for col in features:
        if col in NUMERIC_13:
            m_os = numeric_orig_vs_synth_metrics(X_orig[col].values, X_raw[col].values)
            m_ts = compute_psi(X_raw[col].values, X_test_raw[col].values, n_bins=20)
            from scipy.stats import ks_2samp
            ks_tt = ks_2samp(X_raw[col].values, X_test_raw[col].values)
            orig_vs_synth_features.append(
                {
                    "feature": col,
                    "type": "numeric",
                    "wasserstein": round(m_os["wasserstein"], 5),
                    "norm_wasserstein_std": round(m_os["norm_wasserstein_std"], 5),
                    "jsd_bits": round(m_os["jsd_bits"], 6),
                    "ks_stat": round(m_os["ks_stat"], 5),
                    "ks_pvalue": m_os["ks_pvalue"],
                    "psi_orig_vs_synth": round(m_os["psi"], 6),
                    "psi_test_vs_train": round(m_ts, 6),
                    "ks_test_vs_train_stat": round(float(ks_tt.statistic), 5),
                    "ks_test_vs_train_p": float(ks_tt.pvalue),
                    "synth_in_orig_exact_pct": m_os["synth_in_orig_exact_pct"],
                    "orig_mean": round(m_os["orig_mean"], 4),
                    "synth_mean": round(m_os["synth_mean"], 4),
                }
            )
        else:
            o_v = X_orig[col].astype(str).values if col in RAW_CAT_COLS else X_orig[col].astype(np.int8).values
            s_v = X_raw[col].astype(str).values if col in RAW_CAT_COLS else X_raw[col].astype(np.int8).values
            t_v = X_test_raw[col].astype(str).values if col in RAW_CAT_COLS else X_test_raw[col].astype(np.int8).values
            jsd = jensen_shannon_divergence_aligned(o_v, s_v, is_categorical=True)
            tvd = total_variation_distance(o_v, s_v)
            tvd_tt = total_variation_distance(t_v, s_v)
            comb_vals = np.concatenate([o_v, s_v])
            comb_grp = np.r_[np.zeros(len(o_v), dtype=np.int8), np.ones(len(s_v), dtype=np.int8)]
            chi2_val, p_val, cv, _ = cramers_v_and_chi2(comb_vals, comb_grp)
            orig_vs_synth_features.append(
                {
                    "feature": col,
                    "type": "categorical" if col in RAW_CAT_COLS else "binary",
                    "tvd_orig_vs_synth": round(tvd, 5),
                    "tvd_test_vs_train": round(tvd_tt, 5),
                    "jsd_bits": round(jsd, 6),
                    "chi2_homogeneity": round(chi2_val, 3),
                    "chi2_pvalue": float(p_val),
                    "cramers_v_domain_shift": round(cv, 5),
                    "orig_mean_or_top": round(float(o_v.mean()), 5) if col in BIN_FLAGS else str(pd.Series(o_v).mode().iloc[0]),
                    "synth_mean_or_top": round(float(s_v.mean()), 5) if col in BIN_FLAGS else str(pd.Series(s_v).mode().iloc[0]),
                }
            )

    # Encode 24 features numerically for Copula / Spearman comparison between Orig (20k) and Synth (100k sample)
    rng = np.random.default_rng(42)
    idx_s100k = rng.choice(n_tr, size=100_000, replace=False)

    def _encode_numeric_matrix(df: pd.DataFrame) -> np.ndarray:
        out = pd.DataFrame(index=df.index)
        for c in features:
            if c in RAW_CAT_COLS:
                # Target-free alphabetical index only for dependence shape; Cramer's V computed separately
                cats = sorted(X_raw[c].astype(str).unique().tolist())
                cmap = {v: i for i, v in enumerate(cats)}
                out[c] = df[c].astype(str).map(cmap).fillna(-1).astype(np.float64)
            else:
                out[c] = df[c].astype(np.float64)
        return out.values

    M_orig = _encode_numeric_matrix(X_orig)
    M_synth_100k = _encode_numeric_matrix(X_raw.iloc[idx_s100k])
    R_orig, _ = spearmanr(M_orig, axis=0)
    R_synth, _ = spearmanr(M_synth_100k, axis=0)
    R_diff = np.abs(R_synth - R_orig)
    np.fill_diagonal(R_diff, 0.0)

    copula_deltas = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            if features[i] in RAW_CAT_COLS or features[j] in RAW_CAT_COLS:
                continue
            r_o = float(R_orig[i, j])
            r_s = float(R_synth[i, j])
            copula_deltas.append(
                {
                    "feature_a": features[i],
                    "feature_b": features[j],
                    "r_orig": round(r_o, 5),
                    "r_synth": round(r_s, 5),
                    "abs_delta_r": round(abs(r_s - r_o), 5),
                }
            )
    copula_deltas.sort(key=lambda d: d["abs_delta_r"], reverse=True)

    # Conditional P(is_fraud | subgroup) shift between Orig (20k) and Synth (700k)
    cond_shifts = []
    for c in ["merchant_category", "auth_method", "cvv_retry_count"]:
        for lv in np.unique(X_raw[c].values):
            mo = X_orig[c].values == lv
            ms = X_raw[c].values == lv
            no, ns = int(mo.sum()), int(ms.sum())
            if no < 30:
                continue
            ro, _, _ = wilson_ci(int(y_orig[mo].sum()), no)
            rs, _, _ = wilson_ci(int(y[ms].sum()), ns)
            cond_shifts.append(
                {
                    "subgroup": f"{c}={lv}",
                    "orig_n": no,
                    "orig_fraud_pct": round(100.0 * ro, 3),
                    "synth_n": ns,
                    "synth_fraud_pct": round(100.0 * rs, 3),
                    "abs_pp_diff": round(100.0 * abs(rs - ro), 3),
                    "ratio_synth_over_orig": round(rs / max(ro, 1e-6), 3),
                }
            )
    cond_shifts.sort(key=lambda d: d["abs_pp_diff"], reverse=True)

    frob_norm = float(np.linalg.norm(R_synth[:13, :13] - R_orig[:13, :13]))  # all non-cat pairs below too
    num_flag_idx = [i for i, c in enumerate(features) if c not in RAW_CAT_COLS]
    R_num_o = R_orig[np.ix_(num_flag_idx, num_flag_idx)]
    R_num_s = R_synth[np.ix_(num_flag_idx, num_flag_idx)]
    frob_num_flag = float(np.linalg.norm(R_num_s - R_num_o))

    track3 = {
        "orig_fraud_rate_pct": round(100.0 * float(y_orig.mean()), 4),
        "synth_fraud_rate_pct": round(100.0 * base_rate, 4),
        "per_feature_divergence": orig_vs_synth_features,
        "copula_spearman_frobenius_num_flag": round(frob_num_flag, 5),
        "max_abs_spearman_shift": copula_deltas[0]["abs_delta_r"] if copula_deltas else 0.0,
        "top_distorted_pairs": copula_deltas[:15],
        "top_preserved_strong_pairs": sorted(
            [d for d in copula_deltas if abs(d["r_orig"]) >= 0.05 or abs(d["r_synth"]) >= 0.05],
            key=lambda d: d["abs_delta_r"],
        )[:10],
        "conditional_target_shifts": cond_shifts[:15],
    }

    # ------------------------------------------------------------------
    # TRACK 4: Feature Relationships, Mutual Information & Dependence Graph
    # ------------------------------------------------------------------
    discrete_mask = [c in RAW_CAT_COLS or c in BIN_FLAGS or c in ("cvv_retry_count", "prior_disputes", "day_of_week", "time_of_day_hour", "txn_count_last_24h", "customer_age", "card_age_months") for c in features]
    mi_vals = mutual_info_classif(M_synth_100k, y[idx_s100k], discrete_features=discrete_mask, random_state=42, n_neighbors=5)
    mi_target = [
        {"feature": f, "mi_nats": round(float(m), 6), "mi_bits": round(float(m / math.log(2.0)), 6)}
        for f, m in zip(features, mi_vals)
    ]
    mi_target.sort(key=lambda d: d["mi_bits"], reverse=True)

    # Pairwise feature network edges (Spearman r for non-cat + Cramer's V for any pair + MI)
    edges = []
    # Compute full Spearman & selective MI on top correlated/coupled pairs cleanly
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            fa, fb = features[i], features[j]
            if fa in RAW_CAT_COLS or fb in RAW_CAT_COLS:
                _, p_v, cv, _ = cramers_v_and_chi2(
                    X_raw[fa].iloc[idx_s100k].values if fa in RAW_CAT_COLS or fa in BIN_FLAGS else pd.qcut(X_raw[fa].iloc[idx_s100k], q=10, duplicates="drop").astype(str).values,
                    X_raw[fb].iloc[idx_s100k].values if fb in RAW_CAT_COLS or fb in BIN_FLAGS else pd.qcut(X_raw[fb].iloc[idx_s100k], q=10, duplicates="drop").astype(str).values,
                )
                strength = cv
                metric_kind = "cramers_v"
                signed_r = cv
            else:
                signed_r = float(R_synth[i, j])
                strength = abs(signed_r)
                metric_kind = "spearman_r"
            if strength >= 0.03:
                edges.append(
                    {
                        "source": fa,
                        "target": fb,
                        "strength": round(strength, 5),
                        "signed_r": round(signed_r, 5),
                        "metric": metric_kind,
                    }
                )
    edges.sort(key=lambda d: d["strength"], reverse=True)

    # Also compute MI between top numeric couples on 30k subsample for Track 4
    idx_30k = idx_s100k[:30_000]
    for e in edges[:15]:
        i_a = features.index(e["source"])
        i_b = features.index(e["target"])
        if discrete_mask[i_a] and not discrete_mask[i_b]:
            mi_ab = float(mutual_info_classif(M_synth_100k[:30_000, [i_b]], M_synth_100k[:30_000, i_a].astype(int), random_state=42)[0])
        elif not discrete_mask[i_a] and discrete_mask[i_b]:
            mi_ab = float(mutual_info_classif(M_synth_100k[:30_000, [i_a]], M_synth_100k[:30_000, i_b].astype(int), random_state=42)[0])
        else:
            mi_ab = float(mutual_info_regression(M_synth_100k[:30_000, [i_a]], M_synth_100k[:30_000, i_b], random_state=42)[0])
        e["pairwise_mi_bits"] = round(mi_ab / math.log(2.0), 5)

    track4 = {
        "mi_sample_size": len(idx_s100k),
        "target_mutual_information": mi_target,
        "strong_feature_edges": edges[:25],
    }

    del M_orig, M_synth_100k
    gc.collect()
    return {
        "track1_dataset_forensics": track1,
        "track2_distribution_science": track2,
        "track3_orig_vs_synth": track3,
        "track4_feature_relationships": track4,
        "runtime_sec": round(time.time() - t0, 2),
    }
