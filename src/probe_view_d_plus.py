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
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from build_view_b import ORACLE_LOGIT_KEYS, PRIOR_KEYS
from build_view_d import CAT_COLS_VD, add_view_d_static_features, build_view_d_fold, load_oracle_arrays
from tune_view_d_fold0 import EXACT_CODEBOOK_9, multismooth_woe_te
from utils import BIN_FLAGS, REP_DIR, SEED, free_mem, get_cv_splits, load_raw_data

warnings.filterwarnings("ignore")

LGB_VD_F0_REF = 0.947597
SPLINE_VD_F0_REF = 0.946459

REMAINING_DISCRETE_8 = [
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
    "merchant_category",
    "auth_method",
    "channel",
    "device_type",
    "card_type",
]
MED_CODEBOOKS_5 = [
    "merchant_risk_score",
    "velocity_score",
    "customer_age",
    "card_age_months",
    "txn_count_last_24h",
]
RISK_FLAGS_6 = [
    "cvv_retry_count",
    "auth_method",
    "is_new_merchant",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "used_vpn",
]


def eval_fold0_lgb_cfg(
    X_tr_base: pd.DataFrame, y_tr: np.ndarray, X_va_base: pd.DataFrame, y_va: np.ndarray,
    extra_tr: pd.DataFrame | None, extra_va: pd.DataFrame | None,
    num_leaves: int, colsample: float, label: str,
) -> dict:
    t0 = time.time()
    X_tr = pd.concat([X_tr_base, extra_tr], axis=1) if extra_tr is not None else X_tr_base.copy()
    X_va = pd.concat([X_va_base, extra_va], axis=1) if extra_va is not None else X_va_base.copy()
    for c in CAT_COLS_VD:
        tr_s = X_tr[c].astype(str)
        cats = sorted(tr_s.unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = tr_s.astype(dt)
        X_va[c] = X_va[c].astype(str).astype(dt)

    m = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=10000, learning_rate=0.02,
        num_leaves=num_leaves, max_bin=1024, min_child_samples=200, subsample=0.8,
        subsample_freq=1, colsample_bytree=colsample, reg_alpha=1.0, reg_lambda=10.0,
        n_jobs=10, verbose=-1, random_state=SEED,
    )
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(200, verbose=False)])
    va_p = m.predict_proba(X_va)[:, 1]
    auc = float(roc_auc_score(y_va, va_p))
    ll = float(log_loss(y_va, np.clip(va_p, 1e-15, 1.0 - 1e-15)))
    it = int(m.best_iteration_)

    top_new = []
    if extra_tr is not None and len(extra_tr.columns) > 0:
        gains = m.booster_.feature_importance(importance_type="gain")
        tot = max(float(gains.sum()), 1e-12)
        fmap = dict(zip(m.booster_.feature_name(), gains))
        top_new = sorted([(c, round(100.0 * float(fmap.get(c, 0.0)) / tot, 3)) for c in extra_tr.columns], key=lambda x: x[1], reverse=True)[:5]

    el = round(time.time() - t0, 1)
    free_mem(X_tr, X_va, m)
    return {
        "label": label,
        "added_cols": 0 if extra_tr is None else int(extra_tr.shape[1]),
        "num_leaves": num_leaves,
        "colsample": colsample,
        "fold0_auc": auc,
        "delta_vs_vd": auc - LGB_VD_F0_REF,
        "fold0_logloss": ll,
        "best_iter": it,
        "time_s": el,
        "top_new_gain_pct": top_new,
    }


def main() -> None:
    t_all = time.time()
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]
    y_tr0, y_va0 = y[tr_idx], y[va_idx]

    oracle_data = load_oracle_arrays()
    tr_static, _, kept_vb_cols = add_view_d_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(oracle_data)

    X_tr0, X_va0, _, te_cols_vd = build_view_d_fold(
        tr_static.iloc[tr_idx], y_tr0, tr_static.iloc[va_idx], None, kept_vb_cols, seed=SEED
    )
    X_tr0 = X_tr0.reset_index(drop=True)
    X_va0 = X_va0.reset_index(drop=True)
    free_mem(tr_static)

    # Block 1: Exact-Codebook Frequencies (9) + Remaining Discrete TEs (8)
    print("=== BLOCK 1: EXACT CODEBOOK FREQS + REMAINING DISCRETE TEs ===", flush=True)
    b1_tr, b1_va = {}, {}
    n_tr = len(X_raw)
    for col in EXACT_CODEBOOK_9:
        comb_s = pd.concat([X_raw[col], X_test_raw[col]], axis=0, ignore_index=True).astype(str)
        vc = comb_s.value_counts().to_dict()
        cnt_tr_all = np.log1p(comb_s.iloc[:n_tr].map(vc).fillna(0.0).values).astype(np.float32)
        b1_tr[f"vdp_logcnt_{col}"] = cnt_tr_all[tr_idx]
        b1_va[f"vdp_logcnt_{col}"] = cnt_tr_all[va_idx]
    for col in REMAINING_DISCRETE_8:
        res = multismooth_woe_te(
            X_raw[col].iloc[tr_idx].reset_index(drop=True),
            y_tr0,
            [X_raw[col].iloc[va_idx].reset_index(drop=True)],
            [10.0], inner_splits=5, seed=SEED,
        )
        b1_tr[f"vdp_te_{col}_m10"] = res[10.0][0]
        b1_va[f"vdp_te_{col}_m10"] = res[10.0][1][0]
    b1_tr_df, b1_va_df = pd.DataFrame(b1_tr), pd.DataFrame(b1_va)
    res_b1 = eval_fold0_lgb_cfg(X_tr0, y_tr0, X_va0, y_va0, b1_tr_df, b1_va_df, 4, 0.35, "Block1_Freq_DiscTE")
    print(f"  [Block 1] (+{res_b1['added_cols']}) AUC={res_b1['fold0_auc']:.6f} ({res_b1['delta_vs_vd']:+.6f}) | top={res_b1['top_new_gain_pct'][:3]} | {res_b1['time_s']}s", flush=True)

    # Block 2: Exact-Codebook x Flag 2-Way TEs (m=15, 30 pairs)
    print("\n=== BLOCK 2: EXACT CODEBOOK x FLAG 2-WAY TEs (30 pairs, m=15) ===", flush=True)
    b2_tr, b2_va = {}, {}
    xr_tr0 = X_raw.iloc[tr_idx].reset_index(drop=True)
    xr_va0 = X_raw.iloc[va_idx].reset_index(drop=True)
    free_mem(X_raw, X_test_raw)
    for c_num in MED_CODEBOOKS_5:
        for c_flg in RISK_FLAGS_6:
            k_tr = xr_tr0[c_num].astype(str) + "_" + xr_tr0[c_flg].astype(str)
            k_va = xr_va0[c_num].astype(str) + "_" + xr_va0[c_flg].astype(str)
            res = multismooth_woe_te(k_tr, y_tr0, [k_va], [15.0], inner_splits=5, seed=SEED)
            b2_tr[f"vdp_te2_{c_num}_{c_flg}"] = res[15.0][0]
            b2_va[f"vdp_te2_{c_num}_{c_flg}"] = res[15.0][1][0]
    b2_tr_df, b2_va_df = pd.DataFrame(b2_tr), pd.DataFrame(b2_va)
    res_b2 = eval_fold0_lgb_cfg(X_tr0, y_tr0, X_va0, y_va0, b2_tr_df, b2_va_df, 4, 0.35, "Block2_CodebookXFlag_TE2")
    print(f"  [Block 2] (+{res_b2['added_cols']}) AUC={res_b2['fold0_auc']:.6f} ({res_b2['delta_vs_vd']:+.6f}) | top={res_b2['top_new_gain_pct'][:3]} | {res_b2['time_s']}s", flush=True)

    # Combined Block 1 + Block 2 quick check if either helped
    res_b12 = eval_fold0_lgb_cfg(
        X_tr0, y_tr0, X_va0, y_va0,
        pd.concat([b1_tr_df, b2_tr_df], axis=1),
        pd.concat([b1_va_df, b2_va_df], axis=1),
        4, 0.35, "Block1+2_Combined",
    )
    print(f"  [Blk 1+2] (+{res_b12['added_cols']}) AUC={res_b12['fold0_auc']:.6f} ({res_b12['delta_vs_vd']:+.6f}) | {res_b12['time_s']}s", flush=True)
    free_mem(b1_tr_df, b1_va_df, b2_tr_df, b2_va_df, xr_tr0, xr_va0)

    # Block 3A: LightGBM Additive & Colsample Check on View D
    print("\n=== BLOCK 3A: LIGHTGBM ADDITIVE & COLSAMPLE CHECK ON VIEW D ===", flush=True)
    lgb_add_results = []
    for nl, cs in [(2, 0.35), (3, 0.35), (6, 0.35), (4, 0.30)]:
        r = eval_fold0_lgb_cfg(X_tr0, y_tr0, X_va0, y_va0, None, None, nl, cs, f"LGB_VD_L{nl}_cs{int(cs*100)}")
        lgb_add_results.append(r)
        print(f"  [{r['label']:18s}] AUC={r['fold0_auc']:.6f} ({r['delta_vs_vd']:+.6f}) | LL={r['fold0_logloss']:.6f} | iter={r['best_iter']} | {r['time_s']}s", flush=True)

    # Block 3B: Spline-GAM Capacity + Pairwise vd_te_* Products on View D
    print("\n=== BLOCK 3B: SPLINE-GAM CAPACITY & PAIRWISE vd_te PRODUCTS (Fold 0) ===", flush=True)
    cols_set = set(X_tr0.columns)
    spline_cols = [c for c in ["merchant_risk_score", "velocity_score", "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "orig_pred_logit", "merchant_velocity_interaction"] if c in cols_set]
    ohe_cols = [c for c in CAT_COLS_VD + ["customer_age", "card_age_months", "cvv_retry_count", "prior_disputes", "txn_count_last_24h", "day_of_week", "time_of_day_hour"] if c in cols_set]
    pass_cols = [c for c in BIN_FLAGS if c in cols_set]

    X_sp_tr = X_tr0.copy()
    X_sp_va = X_va0.copy()
    for c in ohe_cols:
        X_sp_tr[c] = X_sp_tr[c].astype(str)
        X_sp_va[c] = X_sp_va[c].astype(str)

    # Add pairwise products of top 5 View D exact TEs
    top_vd_te = [
        "vd_te_merchant_risk_score_m10",
        "vd_te_velocity_score_m10",
        "vd_te_customer_age_m10",
        "vd_te_hours_since_last_txn_m10",
        "vd_te_amount_usd_m10",
    ]
    pair_prod_cols = []
    for i in range(len(top_vd_te)):
        for j in range(i + 1, len(top_vd_te)):
            a, b = top_vd_te[i], top_vd_te[j]
            pname = f"prod_{i}_{j}"
            X_sp_tr[pname] = (X_sp_tr[a].values * X_sp_tr[b].values).astype(np.float32)
            X_sp_va[pname] = (X_sp_va[a].values * X_sp_va[b].values).astype(np.float32)
            pair_prod_cols.append(pname)

    base_scale_cols = (
        [c for c in ORACLE_LOGIT_KEYS + PRIOR_KEYS if c in cols_set and c != "orig_pred_logit"]
        + [c for c in ("amount_cents", "balance_cents", "hours_frac", "distance_frac") if c in cols_set]
        + [c for c in X_tr0.columns if c.endswith("_freq_all")]
        + [c for c in X_tr0.columns if c.startswith("vc_") and "_z_by_" in c]
        + te_cols_vd
    )

    spline_results = []
    for n_knots, c_val, add_prod in [
        (16, 0.5, False),
        (24, 0.5, False),
        (32, 0.5, False),
        (24, 0.1, False),
        (24, 2.0, False),
        (24, 0.5, True),
        (16, 0.5, True),
    ]:
        ft = time.time()
        sc = base_scale_cols + (pair_prod_cols if add_prod else [])
        pre = ColumnTransformer(
            transformers=[
                ("spline", SplineTransformer(n_knots=n_knots, degree=3, knots="quantile", sparse_output=True), spline_cols),
                ("scale", StandardScaler(with_mean=False), sc),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ohe_cols),
                ("bin", "passthrough", pass_cols),
            ],
            sparse_threshold=1.0,
        )
        M_tr = pre.fit_transform(X_sp_tr)
        M_va = pre.transform(X_sp_va)
        clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
        clf.fit(M_tr, y_tr0)
        p = clf.predict_proba(M_va)[:, 1]
        auc = float(roc_auc_score(y_va0, p))
        ll = float(log_loss(y_va0, np.clip(p, 1e-15, 1.0 - 1e-15)))
        rec = {
            "n_knots": n_knots, "C": c_val, "pairwise_prod": add_prod,
            "dim": int(M_tr.shape[1]), "fold0_auc": auc,
            "delta_vs_spline_vd": auc - SPLINE_VD_F0_REF, "logloss": ll, "time_s": round(time.time() - ft, 1),
        }
        spline_results.append(rec)
        print(
            f"  [Spline knots={n_knots:2d}, C={c_val:3.1f}, prod={str(add_prod):5s}] dim={M_tr.shape[1]:3d} | "
            f"AUC={auc:.6f} ({auc - SPLINE_VD_F0_REF:+.6f} vs spline_vd) | LL={ll:.6f} | {rec['time_s']}s",
            flush=True,
        )
        free_mem(pre, M_tr, M_va, clf)

    payload = {
        "lgb_vd_f0_ref": LGB_VD_F0_REF,
        "spline_vd_f0_ref": SPLINE_VD_F0_REF,
        "block1": res_b1,
        "block2": res_b2,
        "block1_plus_2": res_b12,
        "block3_lgb_additive": lgb_add_results,
        "block3_spline": spline_results,
        "total_time_s": round(time.time() - t_all, 1),
    }
    out_json = REP_DIR / "view_d_plus_probe.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_json} in {payload['total_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
