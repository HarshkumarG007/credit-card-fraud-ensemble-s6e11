import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import numpy as np
import pandas as pd

from build_view_c import CAT_COLS_VC, add_view_c_static_features, build_view_c_fold, load_oracle_arrays
from features import _smoothed_woe_te
from probe_breakthrough_signals import eval_fold0_lgb
from utils import (
    OOF_DIR,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_raw_data,
)

warnings.filterwarnings("ignore")

BASE_FOLD0_AUC_REF = 0.946768

CONTINUOUS_6 = [
    "amount_usd",
    "account_balance_usd",
    "merchant_risk_score",
    "velocity_score",
    "distance_from_home_km",
    "hours_since_last_txn",
]
INT_NUMERIC_3 = [
    "card_age_months",
    "customer_age",
    "txn_count_last_24h",
]
ALL_EXACT_COLS = CONTINUOUS_6 + INT_NUMERIC_3

AUDIT_DISPLAY_COLS = [
    "merchant_risk_score",
    "velocity_score",
    "cvv_retry_count",
    "auth_method",
    "amount_usd",
    "customer_age",
    "is_new_merchant",
    "ip_country_mismatch",
]


def run_residual_audit(X_raw: pd.DataFrame, y: np.ndarray, oof_path: str) -> dict:
    """Audit per-row binary log-loss, top 15 FN/FP errors, and subgroup error concentrations."""
    p = np.load(oof_path).astype(np.float64)
    assert len(p) == len(y)
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    row_ll = -(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip))

    pos_mask = y == 1
    neg_mask = y == 0
    overall_mean_ll = float(row_ll.mean())
    total_ll_sum = float(row_ll.sum())

    print("=== 1. WORST-ERROR RESIDUAL AUDIT (oof_lgb_3seed.npy) ===", flush=True)
    for label, mask in [("ALL", np.ones_like(y, dtype=bool)), ("POS (y=1)", pos_mask), ("NEG (y=0)", neg_mask)]:
        vals = row_ll[mask]
        q50, q90, q99 = np.percentile(vals, [50, 90, 99])
        share = 100.0 * float(vals.sum()) / total_ll_sum
        print(
            f"  [{label:9s}] n={int(mask.sum()):6d} | mean_ll={vals.mean():.6f} | p50={q50:.6f} | "
            f"p90={q90:.6f} | p99={q99:.6f} | max={vals.max():.6f} | loss_share={share:.2f}%",
            flush=True,
        )

    df_err = X_raw[AUDIT_DISPLAY_COLS].copy()
    df_err["y"] = y
    df_err["p"] = np.round(p, 6)
    df_err["row_ll"] = np.round(row_ll, 4)

    fn_df = df_err[pos_mask].sort_values("p", ascending=True).head(15)
    fp_df = df_err[neg_mask].sort_values("p", ascending=False).head(15)

    print("\n--- Top 15 Worst False Negatives (y=1, lowest predicted p) ---", flush=True)
    print(fn_df.to_string(index=True), flush=True)

    print("\n--- Top 15 Worst False Positives (y=0, highest predicted p) ---", flush=True)
    print(fp_df.to_string(index=True), flush=True)

    # Subgroup error concentration across categoricals, binary flags, discrete ints, and numeric deciles
    spikes = []
    discrete_check = [
        "merchant_category",
        "card_type",
        "auth_method",
        "channel",
        "device_type",
        "cvv_retry_count",
        "prior_disputes",
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
        "day_of_week",
        "time_of_day_hour",
        "customer_age",
    ]
    eval_tmp = pd.DataFrame({"y": y, "ll": row_ll, "p": p})
    for col in discrete_check:
        g = (
            eval_tmp.groupby(X_raw[col], observed=True)
            .agg(n=("ll", "count"), fraud_rate=("y", "mean"), mean_pred=("p", "mean"), mean_ll=("ll", "mean"), loss_sum=("ll", "sum"))
            .reset_index()
            .rename(columns={col: "bucket"})
        )
        g["feature"] = col
        g["bucket"] = g["bucket"].astype(str)
        g["loss_ratio_vs_global"] = g["mean_ll"] / overall_mean_ll
        g["loss_share_pct"] = 100.0 * g["loss_sum"] / total_ll_sum
        spikes.append(g)

    for col in CONTINUOUS_6 + ["card_age_months", "txn_count_last_24h"]:
        dec = pd.qcut(X_raw[col], q=10, duplicates="drop")
        g = (
            eval_tmp.groupby(dec, observed=True)
            .agg(n=("ll", "count"), fraud_rate=("y", "mean"), mean_pred=("p", "mean"), mean_ll=("ll", "mean"), loss_sum=("ll", "sum"))
            .reset_index()
            .rename(columns={col: "bucket"})
        )
        g["feature"] = f"{col}_decile"
        g["bucket"] = g["bucket"].astype(str)
        g["loss_ratio_vs_global"] = g["mean_ll"] / overall_mean_ll
        g["loss_share_pct"] = 100.0 * g["loss_sum"] / total_ll_sum
        spikes.append(g)

    # Check high-frequency exact numeric values (count >= 100) for abnormal error concentration
    exact_spikes = []
    for col in CONTINUOUS_6:
        vc = X_raw[col].value_counts()
        frequent_vals = vc[vc >= 100].index
        if len(frequent_vals) > 0:
            sub_mask = X_raw[col].isin(frequent_vals)
            g = (
                eval_tmp[sub_mask]
                .groupby(X_raw.loc[sub_mask, col])
                .agg(n=("ll", "count"), fraud_rate=("y", "mean"), mean_pred=("p", "mean"), mean_ll=("ll", "mean"), loss_sum=("ll", "sum"))
                .reset_index()
                .rename(columns={col: "bucket"})
            )
            g["feature"] = f"{col}_exact_ge100"
            g["bucket"] = g["bucket"].astype(str)
            g["loss_ratio_vs_global"] = g["mean_ll"] / overall_mean_ll
            g["loss_share_pct"] = 100.0 * g["loss_sum"] / total_ll_sum
            exact_spikes.append(g)

    all_spikes = pd.concat(spikes + exact_spikes, axis=0, ignore_index=True)
    all_spikes_filtered = all_spikes[all_spikes["n"] >= 100].sort_values("mean_ll", ascending=False)
    print("\n--- Top 20 Highest Error-Concentration Subgroups (n >= 100, sorted by mean_ll) ---", flush=True)
    print(
        all_spikes_filtered[["feature", "bucket", "n", "fraud_rate", "mean_pred", "mean_ll", "loss_ratio_vs_global", "loss_share_pct"]]
        .head(20)
        .to_string(index=False),
        flush=True,
    )

    # Specifically inspect worst calibrated subgroups (|fraud_rate - mean_pred| or top exact spikes)
    if exact_spikes:
        es_df = pd.concat(exact_spikes, axis=0, ignore_index=True).sort_values("mean_ll", ascending=False)
        print("\n--- Top 15 High-Frequency Exact Continuous Values (n >= 100) by Mean LogLoss ---", flush=True)
        print(
            es_df[["feature", "bucket", "n", "fraud_rate", "mean_pred", "mean_ll", "loss_ratio_vs_global"]]
            .head(15)
            .to_string(index=False),
            flush=True,
        )

    return {
        "overall_mean_ll": overall_mean_ll,
        "pos_mean_ll": float(row_ll[pos_mask].mean()),
        "neg_mean_ll": float(row_ll[neg_mask].mean()),
        "pos_loss_share_pct": float(100.0 * row_ll[pos_mask].sum() / total_ll_sum),
        "top_20_error_subgroups": all_spikes_filtered.head(20).to_dict(orient="records"),
    }


def run_exact_numeric_te_probe(
    X_raw: pd.DataFrame, y: np.ndarray, X_test_raw: pd.DataFrame
) -> dict:
    """Fold-0 probe encoding exact raw + 2-decimal numeric values as inner-OOF TE (m=20) + train+test freq."""
    t0 = time.time()
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]
    y_tr0, y_va0 = y[tr_idx], y[va_idx]

    oracle_data = load_oracle_arrays()
    tr_vc_static, _, kept_vb_cols = add_view_c_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(oracle_data)

    X_tr0_base, X_va0_base, _, _ = build_view_c_fold(
        tr_vc_static.iloc[tr_idx], y_tr0, tr_vc_static.iloc[va_idx], None, kept_vb_cols, seed=SEED
    )
    X_tr0_base = X_tr0_base.reset_index(drop=True)
    X_va0_base = X_va0_base.reset_index(drop=True)
    free_mem(tr_vc_static)

    print("\n=== 2. FOLD-0 EXACT-VALUE NUMERIC-AS-CATEGORICAL TE + FREQ PROBE ===", flush=True)
    n_tr = len(X_raw)
    tr_extra = {}
    va_extra = {}

    for col in ALL_EXACT_COLS:
        # A. Exact raw value string key
        raw_comb = pd.concat([X_raw[col], X_test_raw[col]], axis=0, ignore_index=True).astype(str)
        vc_raw = raw_comb.value_counts()
        nunique_raw = len(vc_raw)
        non_sing_pct = 100.0 * float((raw_comb.map(vc_raw).values > 1).mean())
        raw_cnt_tr = np.log1p(raw_comb.iloc[:n_tr].map(vc_raw).values).astype(np.float32)

        raw_s_tr = raw_comb.iloc[:n_tr].iloc[tr_idx].reset_index(drop=True)
        raw_s_va = raw_comb.iloc[:n_tr].iloc[va_idx].reset_index(drop=True)
        te_raw_tr, te_raw_other = _smoothed_woe_te(raw_s_tr, y_tr0, [raw_s_va], smooth_m=20.0, inner_splits=5, seed=SEED)

        tr_extra[f"ex_te_{col}_raw"] = te_raw_tr.astype(np.float32)
        va_extra[f"ex_te_{col}_raw"] = te_raw_other[0].astype(np.float32)
        tr_extra[f"ex_cnt_{col}_raw"] = raw_cnt_tr[tr_idx]
        va_extra[f"ex_cnt_{col}_raw"] = raw_cnt_tr[va_idx]

        r2_info = ""
        if col in CONTINUOUS_6:
            r2_vals = np.round(
                np.concatenate([X_raw[col].values, X_test_raw[col].values]).astype(np.float64), 2
            )
            r2_comb = pd.Series(r2_vals).astype(str)
            vc_r2 = r2_comb.value_counts()
            r2_cnt_tr = np.log1p(r2_comb.iloc[:n_tr].map(vc_r2).values).astype(np.float32)
            r2_s_tr = r2_comb.iloc[:n_tr].iloc[tr_idx].reset_index(drop=True)
            r2_s_va = r2_comb.iloc[:n_tr].iloc[va_idx].reset_index(drop=True)
            te_r2_tr, te_r2_other = _smoothed_woe_te(r2_s_tr, y_tr0, [r2_s_va], smooth_m=20.0, inner_splits=5, seed=SEED)

            tr_extra[f"ex_te_{col}_r2"] = te_r2_tr.astype(np.float32)
            va_extra[f"ex_te_{col}_r2"] = te_r2_other[0].astype(np.float32)
            tr_extra[f"ex_cnt_{col}_r2"] = r2_cnt_tr[tr_idx]
            va_extra[f"ex_cnt_{col}_r2"] = r2_cnt_tr[va_idx]
            r2_non_sing = 100.0 * float((r2_comb.map(vc_r2).values > 1).mean())
            r2_info = f" | r2_nunique={len(vc_r2):6d} ({r2_non_sing:5.1f}% non-sing)"

        print(
            f"  [{col:21s}] raw_nunique={nunique_raw:6d} ({non_sing_pct:5.1f}% non-sing){r2_info}",
            flush=True,
        )

    b_tr = pd.DataFrame(tr_extra)
    b_va = pd.DataFrame(va_extra)
    res = eval_fold0_lgb(
        X_tr0_base,
        y_tr0,
        X_va0_base,
        y_va0,
        b_tr,
        b_va,
        CAT_COLS_VC,
        "Exact_Num_As_Cat_TE_Freq",
    )
    delta = res["fold0_auc"] - BASE_FOLD0_AUC_REF
    res["base_fold0_ref"] = BASE_FOLD0_AUC_REF
    res["delta_vs_base"] = delta
    res["prep_plus_fit_time_s"] = round(time.time() - t0, 1)

    print(
        f"\n[ExactNum_TE_Freq Probe] (+{res['added_cols']} cols) Fold 0 AUC={res['fold0_auc']:.6f} "
        f"({delta:+.6f} vs lgb_vc {BASE_FOLD0_AUC_REF:.6f}) | LogLoss={res['fold0_logloss']:.6f} | "
        f"iter={res['best_iter']} | total={res['prep_plus_fit_time_s']}s",
        flush=True,
    )
    print(f"Top new feature gains (%): {res['top_added_gain_pct']}", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    audit_res = run_residual_audit(X_raw, y, str(OOF_DIR / "oof_lgb_3seed.npy"))
    probe_res = run_exact_numeric_te_probe(X_raw, y, X_test_raw)

    out_path = REP_DIR / "error_and_exact_te_probe.json"
    with open(out_path, "w") as f:
        json.dump({"residual_audit": audit_res, "exact_num_te_probe": probe_res}, f, indent=2)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
