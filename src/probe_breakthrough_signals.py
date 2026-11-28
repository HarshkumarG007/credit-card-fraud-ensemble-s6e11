import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from build_view_c import CAT_COLS_VC, add_view_c_static_features, build_view_c_fold, load_oracle_arrays
from features import _smoothed_woe_te
from utils import (
    BIN_FLAGS,
    DATA_DIR,
    RAW_CAT_COLS,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_original_data,
    load_raw_data,
)

warnings.filterwarnings("ignore")

LGB_VC_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 10000,
    "learning_rate": 0.02,
    "num_leaves": 4,
    "max_bin": 1024,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.35,
    "reg_alpha": 1.0,
    "reg_lambda": 10.0,
    "n_jobs": 10,
    "verbose": -1,
    "random_state": SEED,
}


def eval_fold0_lgb(
    X_tr_base: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_base: pd.DataFrame,
    y_va: np.ndarray,
    extra_tr: pd.DataFrame | None,
    extra_va: pd.DataFrame | None,
    cat_cols: list[str],
    label: str,
) -> dict:
    """Evaluate Fold 0 LightGBM (lgb_vc config) on base View C + optional signal block."""
    t0 = time.time()
    X_tr = pd.concat([X_tr_base, extra_tr], axis=1) if extra_tr is not None else X_tr_base.copy()
    X_va = pd.concat([X_va_base, extra_va], axis=1) if extra_va is not None else X_va_base.copy()

    for c in cat_cols:
        tr_s = X_tr[c].astype(str)
        cats = sorted(tr_s.unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = tr_s.astype(dt)
        X_va[c] = X_va[c].astype(str).astype(dt)

    model = lgb.LGBMClassifier(**LGB_VC_PARAMS)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    va_p = model.predict_proba(X_va)[:, 1]
    auc = float(roc_auc_score(y_va, va_p))
    ll = float(log_loss(y_va, np.clip(va_p, 1e-15, 1.0 - 1e-15)))
    best_it = int(model.best_iteration_)

    # Check top added-feature gain share if extra cols were provided
    top_new = []
    if extra_tr is not None and len(extra_tr.columns) > 0:
        gains = model.booster_.feature_importance(importance_type="gain")
        tot_gain = max(float(gains.sum()), 1e-12)
        fmap = dict(zip(model.booster_.feature_name(), gains))
        new_gains = [(c, 100.0 * float(fmap.get(c, 0.0)) / tot_gain) for c in extra_tr.columns]
        new_gains.sort(key=lambda x: x[1], reverse=True)
        top_new = [(c, round(g, 3)) for c, g in new_gains[:5]]

    elapsed = round(time.time() - t0, 1)
    free_mem(X_tr, X_va, model)
    return {
        "block": label,
        "added_cols": 0 if extra_tr is None else int(extra_tr.shape[1]),
        "fold0_auc": auc,
        "fold0_logloss": ll,
        "best_iter": best_it,
        "time_s": elapsed,
        "top_added_gain_pct": top_new,
    }


def build_block_a_id_probe(train_len: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Block A: raw id, normalized id, modular periodicities, and id-neighbor feature-only diffs."""
    tr_id_df = pd.read_csv(DATA_DIR / "train.csv", usecols=["id", "amount_usd", "merchant_risk_score", "velocity_score", "hours_since_last_txn"])
    te_id_df = pd.read_csv(DATA_DIR / "test.csv", usecols=["id", "amount_usd", "merchant_risk_score", "velocity_score", "hours_since_last_txn"])
    comb = pd.concat([tr_id_df, te_id_df], axis=0, ignore_index=True).sort_values("id").reset_index(drop=True)

    feat_cols: list[str] = []
    out = pd.DataFrame({"id": comb["id"].values})
    out["id_raw"] = comb["id"].astype(np.int32)
    out["id_norm"] = (comb["id"].values.astype(np.float64) / 1e6).astype(np.float32)
    feat_cols.extend(["id_raw", "id_norm"])
    for k in (2, 3, 5, 7, 10, 24, 100):
        c = f"id_mod_{k}"
        out[c] = (comb["id"].values % k).astype(np.int16)
        feat_cols.append(c)

    for col in ("amount_usd", "merchant_risk_score", "velocity_score", "hours_since_last_txn"):
        s = comb[col].astype(np.float32)
        c1, c2, c3 = f"{col}_id_lag1_diff", f"{col}_id_lead1_diff", f"{col}_id_roll5_diff"
        out[c1] = (s - s.shift(1).fillna(s)).astype(np.float32)
        out[c2] = (s.shift(-1).fillna(s) - s).astype(np.float32)
        rm = s.rolling(5, center=True, min_periods=1).mean().astype(np.float32)
        out[c3] = (s - rm).astype(np.float32)
        feat_cols.extend([c1, c2, c3])

    tr_out = out.set_index("id").loc[tr_id_df["id"].values, feat_cols].reset_index(drop=True)
    free_mem(tr_id_df, te_id_df, comb, out)
    return tr_out, tr_out


def build_block_b_orig_knn(X_raw_tr: pd.DataFrame, orig_features: list[str]) -> pd.DataFrame:
    """Block B: exact categorical-profile match rates + batched L2 k-NN (k=5, 25) to original dataset."""
    orig_data = load_original_data(orig_features)
    assert orig_data is not None, "Original dataset missing for Block B"
    X_orig, y_orig = orig_data
    orig_prior = float(y_orig.mean())

    out = pd.DataFrame(index=np.arange(len(X_raw_tr)))

    # 1. Exact categorical / risk-profile match statistics against 20,000 original rows
    profile_specs = {
        "mc_am_ch_dev_ct": ["merchant_category", "auth_method", "channel", "device_type", "card_type"],
        "cvv_flags": ["cvv_retry_count", "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch"],
        "age_mc_am": ["customer_age", "merchant_category", "auth_method"],
    }
    orig_tmp = X_orig.copy()
    orig_tmp["_y"] = y_orig
    for name, cols in profile_specs.items():
        grp = orig_tmp.groupby(cols, observed=True)["_y"].agg(["count", "sum"]).reset_index()
        grp[f"orig_prof_cnt_{name}"] = np.log1p(grp["count"].values).astype(np.float32)
        grp[f"orig_prof_rate_{name}"] = ((grp["sum"].values + 20.0 * orig_prior) / (grp["count"].values + 20.0)).astype(np.float32)
        merged = X_raw_tr[cols].merge(grp[cols + [f"orig_prof_cnt_{name}", f"orig_prof_rate_{name}"]], on=cols, how="left")
        out[f"orig_prof_cnt_{name}"] = merged[f"orig_prof_cnt_{name}"].fillna(0.0).astype(np.float32).values
        out[f"orig_prof_rate_{name}"] = merged[f"orig_prof_rate_{name}"].fillna(orig_prior).astype(np.float32).values
    del orig_tmp

    # 2. Fast exact Euclidean k-NN in standardized numeric + scaled OHE categorical space
    num_cols = [c for c in orig_features if c not in RAW_CAT_COLS]
    tr_num = X_raw_tr[num_cols].values.astype(np.float32)
    or_num = X_orig[num_cols].values.astype(np.float32)
    mu = or_num.mean(axis=0, keepdims=True)
    sd = np.maximum(or_num.std(axis=0, keepdims=True), 1e-5)
    tr_num = (tr_num - mu) / sd
    or_num = (or_num - mu) / sd

    tr_ohe_parts = [tr_num]
    or_ohe_parts = [or_num]
    for c in RAW_CAT_COLS:
        cats = sorted(X_orig[c].astype(str).unique().tolist())
        or_s = X_orig[c].astype(str).values
        tr_s = X_raw_tr[c].astype(str).values
        scale = np.float32(0.7)
        tr_ohe = np.column_stack([(tr_s == cat).astype(np.float32) * scale for cat in cats])
        or_ohe = np.column_stack([(or_s == cat).astype(np.float32) * scale for cat in cats])
        tr_ohe_parts.append(tr_ohe)
        or_ohe_parts.append(or_ohe)

    A = np.hstack(tr_ohe_parts).astype(np.float32)
    B = np.hstack(or_ohe_parts).astype(np.float32)
    b_sq = np.sum(B * B, axis=1, keepdims=True).T  # (1, 20000)

    pos_mask = y_orig == 1
    B_pos = B[pos_mask]  # (339, d)
    b_pos_sq = np.sum(B_pos * B_pos, axis=1, keepdims=True).T
    B_neg = B[~pos_mask]
    b_neg_sq = np.sum(B_neg * B_neg, axis=1, keepdims=True).T

    n = len(A)
    pos_d5 = np.empty(n, dtype=np.float32)
    pos_d25 = np.empty(n, dtype=np.float32)
    neg_d5 = np.empty(n, dtype=np.float32)
    neg_d25 = np.empty(n, dtype=np.float32)
    knn_rate_5 = np.empty(n, dtype=np.float32)
    knn_rate_25 = np.empty(n, dtype=np.float32)

    batch = 4096
    for s in range(0, n, batch):
        e = min(s + batch, n)
        Ab = A[s:e]
        a_sq = np.sum(Ab * Ab, axis=1, keepdims=True)

        d2_all = np.maximum(a_sq + b_sq - 2.0 * (Ab @ B.T), 0.0)
        idx25 = np.argpartition(d2_all, 25, axis=1)[:, :25]
        row_idx = np.arange(e - s)[:, None]
        top25_d2 = d2_all[row_idx, idx25]
        order = np.argsort(top25_d2, axis=1)
        top25_idx = idx25[row_idx, order]
        top25_d = np.sqrt(top25_d2[row_idx, order] + 1e-8)
        top25_y = y_orig[top25_idx].astype(np.float32)
        w25 = 1.0 / (top25_d + 0.1)
        knn_rate_25[s:e] = np.sum(top25_y * w25, axis=1) / np.sum(w25, axis=1)
        knn_rate_5[s:e] = np.sum(top25_y[:, :5] * w25[:, :5], axis=1) / np.sum(w25[:, :5], axis=1)

        d2_pos = np.maximum(a_sq + b_pos_sq - 2.0 * (Ab @ B_pos.T), 0.0)
        p_top25 = np.sqrt(np.partition(d2_pos, 25, axis=1)[:, :25] + 1e-8)
        p_top5 = np.sqrt(np.partition(d2_pos, 5, axis=1)[:, :5] + 1e-8)
        pos_d5[s:e] = p_top5.mean(axis=1)
        pos_d25[s:e] = p_top25.mean(axis=1)

        d2_neg = np.maximum(a_sq + b_neg_sq - 2.0 * (Ab @ B_neg.T), 0.0)
        n_top25 = np.sqrt(np.partition(d2_neg, 25, axis=1)[:, :25] + 1e-8)
        n_top5 = np.sqrt(np.partition(d2_neg, 5, axis=1)[:, :5] + 1e-8)
        neg_d5[s:e] = n_top5.mean(axis=1)
        neg_d25[s:e] = n_top25.mean(axis=1)

    out["orig_knn_pos_d5"] = pos_d5
    out["orig_knn_pos_d25"] = pos_d25
    out["orig_knn_neg_d5"] = neg_d5
    out["orig_knn_neg_d25"] = neg_d25
    out["orig_knn_log_ratio_5"] = np.log((neg_d5 + 1e-4) / (pos_d5 + 1e-4)).astype(np.float32)
    out["orig_knn_log_ratio_25"] = np.log((neg_d25 + 1e-4) / (pos_d25 + 1e-4)).astype(np.float32)
    out["orig_knn_w_rate_5"] = knn_rate_5
    out["orig_knn_w_rate_25"] = knn_rate_25

    free_mem(X_orig, A, B, B_pos, B_neg, tr_ohe_parts, or_ohe_parts)
    return out


def build_block_c_fingerprints(X_raw: pd.DataFrame, X_test_raw: pd.DataFrame) -> pd.DataFrame:
    """Block C: feature-only pseudo-cardholder tuple fingerprints over combined train+test."""
    n_tr = len(X_raw)
    comb = pd.concat([X_raw, X_test_raw], axis=0, ignore_index=True)
    comb["dist_round0"] = np.round(comb["distance_from_home_km"].values, 0).astype(np.int32)

    fp_groups = {
        "fp_age_ct_cm_dev": ["customer_age", "card_type", "card_age_months", "device_type"],
        "fp_age_dist0_ct": ["customer_age", "dist_round0", "card_type"],
        "fp_age_ct_cm": ["customer_age", "card_type", "card_age_months"],
        "fp_mc_ch_am": ["merchant_category", "channel", "auth_method"],
    }
    target_nums = ["amount_usd", "merchant_risk_score", "velocity_score", "hours_since_last_txn"]

    tr_cols = {}
    for gname, gcols in fp_groups.items():
        grp = comb.groupby(gcols, sort=False)
        cnt = grp["amount_usd"].transform("count").values[:n_tr]
        tr_cols[f"vc_blkC_{gname}_logcnt"] = np.log1p(cnt).astype(np.float32)
        for ncol in target_nums:
            vals = comb[ncol].values.astype(np.float64)
            gm = grp[ncol].transform("mean").values.astype(np.float64)
            gs = grp[ncol].transform("std").fillna(0.0).values.astype(np.float64)
            z = ((vals - gm) / (gs + 1e-5)).astype(np.float32)
            pr = grp[ncol].rank(pct=True).values.astype(np.float32)
            tr_cols[f"vc_blkC_{gname}_{ncol}_z"] = z[:n_tr]
            tr_cols[f"vc_blkC_{gname}_{ncol}_pct"] = pr[:n_tr]

    free_mem(comb)
    return pd.DataFrame(tr_cols)


def build_block_d_highorder_te(
    X_raw_tr: pd.DataFrame, y_tr: np.ndarray, X_raw_va: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Block D: top 15 3-way & 4-way inner-OOF smoothed WOE target encodings for Fold 0."""
    def _prep_tokens(d: pd.DataFrame, mrs_edges: np.ndarray, vel_edges: np.ndarray) -> dict[str, pd.Series]:
        return {
            "mrs": pd.Series(np.searchsorted(mrs_edges, d["merchant_risk_score"].values), index=d.index).astype(str),
            "vel": pd.Series(np.searchsorted(vel_edges, d["velocity_score"].values), index=d.index).astype(str),
            "cvv": d["cvv_retry_count"].astype(str),
            "am": d["auth_method"].astype(str),
            "new": d["is_new_merchant"].astype(str),
            "ip": d["ip_country_mismatch"].astype(str),
            "bill": d["billing_shipping_mismatch"].astype(str),
            "vpn": d["used_vpn"].astype(str),
            "scam": d["is_ai_generated_scam_attempt"].astype(str),
            "for": d["is_foreign_transaction"].astype(str),
            "mc": d["merchant_category"].astype(str),
        }

    mrs_edges = np.unique(np.quantile(X_raw_tr["merchant_risk_score"].values, np.linspace(0.0, 1.0, 17)[1:-1]))
    vel_edges = np.unique(np.quantile(X_raw_tr["velocity_score"].values, np.linspace(0.0, 1.0, 17)[1:-1]))
    t_tr = _prep_tokens(X_raw_tr, mrs_edges, vel_edges)
    t_va = _prep_tokens(X_raw_va, mrs_edges, vel_edges)

    combos = [
        ("mrs", "vel", "am"),
        ("mrs", "vel", "cvv"),
        ("mrs", "am", "cvv"),
        ("vel", "am", "cvv"),
        ("am", "cvv", "ip"),
        ("am", "cvv", "new"),
        ("am", "ip", "bill"),
        ("for", "ip", "vpn"),
        ("for", "new", "bill"),
        ("mc", "am", "cvv"),
        ("mrs", "am", "ip"),
        ("vel", "ip", "bill"),
        ("mrs", "vel", "am", "cvv"),
        ("am", "cvv", "ip", "new"),
        ("for", "ip", "vpn", "bill"),
    ]

    tr_dict = {}
    va_dict = {}
    for tup in combos:
        name = "te_ho_" + "_".join(tup)
        k_tr = t_tr[tup[0]].copy()
        k_va = t_va[tup[0]].copy()
        for tok in tup[1:]:
            k_tr = k_tr + "_" + t_tr[tok]
            k_va = k_va + "_" + t_va[tok]
        tr_enc, others_enc = _smoothed_woe_te(k_tr, y_tr, [k_va], smooth_m=30.0, inner_splits=5, seed=SEED)
        tr_dict[name] = tr_enc.astype(np.float32)
        va_dict[name] = others_enc[0].astype(np.float32)

    return pd.DataFrame(tr_dict, index=X_raw_tr.index), pd.DataFrame(va_dict, index=X_raw_va.index)


def build_block_e_kinematics(X_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Block E: kinematic & risk-density ratios."""
    out = pd.DataFrame(index=X_raw_df.index)
    out["impossible_travel_speed"] = (
        X_raw_df["distance_from_home_km"].values.astype(np.float64)
        / (X_raw_df["hours_since_last_txn"].values.astype(np.float64) + 0.1)
    ).astype(np.float32)
    out["amount_to_balance_ratio"] = (
        X_raw_df["amount_usd"].values.astype(np.float64)
        / (np.abs(X_raw_df["account_balance_usd"].values.astype(np.float64)) + 1.0)
    ).astype(np.float32)
    out["merchant_cvv_risk"] = (
        X_raw_df["merchant_risk_score"].values.astype(np.float32)
        * X_raw_df["cvv_retry_count"].values.astype(np.float32)
    )
    out["velocity_cvv_risk"] = (
        X_raw_df["velocity_score"].values.astype(np.float32)
        * X_raw_df["cvv_retry_count"].values.astype(np.float32)
    )
    out["foreign_distance"] = (
        X_raw_df["distance_from_home_km"].values.astype(np.float32)
        * X_raw_df["is_foreign_transaction"].values.astype(np.float32)
    )
    out["total_red_flags"] = (
        X_raw_df[BIN_FLAGS].sum(axis=1).values
        + (X_raw_df["cvv_retry_count"].values > 0).astype(np.int8)
        + (X_raw_df["prior_disputes"].values > 0).astype(np.int8)
    ).astype(np.int8)
    out["amount_per_txn_24h"] = (
        X_raw_df["amount_usd"].values.astype(np.float64)
        / (X_raw_df["txn_count_last_24h"].values.astype(np.float64) + 1.0)
    ).astype(np.float32)
    return out


def main() -> None:
    t_all = time.time()
    X_raw, y, X_test_raw, _, orig_features = load_raw_data()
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

    print(f"=== FOLD-0 BREAKTHROUGH SIGNAL PROBE (Base = View C, cols={X_tr0_base.shape[1]}) ===", flush=True)
    results = []
    res_base = eval_fold0_lgb(X_tr0_base, y_tr0, X_va0_base, y_va0, None, None, CAT_COLS_VC, "Base_ViewC_lgb_vc")
    base_auc = res_base["fold0_auc"]
    res_base["delta_vs_base"] = 0.0
    results.append(res_base)
    print(f"[Base] Fold 0 AUC={base_auc:.6f} | iter={res_base['best_iter']} | {res_base['time_s']}s", flush=True)

    # Prebuild static probe blocks aligned to train indices cleanly
    t_prep = time.time()
    blk_a_full, _ = build_block_a_id_probe(len(X_raw))
    blk_b_full = build_block_b_orig_knn(X_raw, orig_features)
    blk_c_full = build_block_c_fingerprints(X_raw, X_test_raw)
    blk_e_full = build_block_e_kinematics(X_raw)
    blk_d_tr, blk_d_va = build_block_d_highorder_te(
        X_raw.iloc[tr_idx].reset_index(drop=True), y_tr0, X_raw.iloc[va_idx].reset_index(drop=True)
    )
    print(f"[Probe Prep] All 5 feature blocks ready in {time.time() - t_prep:.1f}s", flush=True)
    free_mem(X_raw, X_test_raw)

    blocks = [
        ("Block_A_ID_RowOrder", blk_a_full.iloc[tr_idx].reset_index(drop=True), blk_a_full.iloc[va_idx].reset_index(drop=True)),
        ("Block_B_Orig_kNN_Exact", blk_b_full.iloc[tr_idx].reset_index(drop=True), blk_b_full.iloc[va_idx].reset_index(drop=True)),
        ("Block_C_PseudoFingerprints", blk_c_full.iloc[tr_idx].reset_index(drop=True), blk_c_full.iloc[va_idx].reset_index(drop=True)),
        ("Block_D_3Way_4Way_TE", blk_d_tr, blk_d_va),
        ("Block_E_Kinematic_Ratios", blk_e_full.iloc[tr_idx].reset_index(drop=True), blk_e_full.iloc[va_idx].reset_index(drop=True)),
    ]

    for label, b_tr, b_va in blocks:
        r = eval_fold0_lgb(X_tr0_base, y_tr0, X_va0_base, y_va0, b_tr, b_va, CAT_COLS_VC, label)
        r["delta_vs_base"] = r["fold0_auc"] - base_auc
        results.append(r)
        print(
            f"[{label}] (+{r['added_cols']} cols) Fold 0 AUC={r['fold0_auc']:.6f} ({r['delta_vs_base']:+.6f}) | "
            f"iter={r['best_iter']} | {r['time_s']}s | top={r['top_added_gain_pct'][:3]}",
            flush=True,
        )

    print("\n=== FOLD-0 BREAKTHROUGH SIGNAL PROBE SUMMARY TABLE ===", flush=True)
    summary_df = pd.DataFrame(
        [
            {
                "block": r["block"],
                "added_cols": r["added_cols"],
                "fold0_auc": round(r["fold0_auc"], 6),
                "delta_vs_base": round(r["delta_vs_base"], 6),
                "fold0_logloss": round(r["fold0_logloss"], 6),
                "best_iter": r["best_iter"],
                "time_s": r["time_s"],
            }
            for r in results
        ]
    )
    print(summary_df.to_string(index=False), flush=True)

    with open(REP_DIR / "fold0_breakthrough_probe.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved reports/fold0_breakthrough_probe.json in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
