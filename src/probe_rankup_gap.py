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
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from build_view_d import CAT_COLS_VD, add_view_d_static_features, build_view_d_fold, load_oracle_arrays
from tune_view_d_fold0 import EXACT_CODEBOOK_9, multismooth_woe_te
from utils import BIN_FLAGS, RAW_CAT_COLS, SEED, free_mem, get_cv_splits, load_raw_data

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.time()
    X_raw, y, X_test_raw, _, features = load_raw_data()
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]
    y_tr0, y_va0 = y[tr_idx], y[va_idx]

    oracle_data = load_oracle_arrays()
    tr_static, _, kept_vb_cols = add_view_d_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(oracle_data)

    X_tr0, X_va0, _, _ = build_view_d_fold(
        tr_static.iloc[tr_idx], y_tr0, tr_static.iloc[va_idx], None, kept_vb_cols, seed=SEED
    )
    X_tr0 = X_tr0.reset_index(drop=True)
    X_va0 = X_va0.reset_index(drop=True)
    free_mem(tr_static)

    # Prepare Tree-categorical version once
    X_tr_t = X_tr0.copy()
    X_va_t = X_va0.copy()
    for c in CAT_COLS_VD:
        tr_s = X_tr_t[c].astype(str)
        cats = sorted(tr_s.unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr_t[c] = tr_s.astype(dt)
        X_va_t[c] = X_va_t[c].astype(str).astype(dt)

    print("=== HYPOTHESIS TEST 1: VIEW D TREE DEPTH SWEEP ON FOLD 0 ===", flush=True)
    for nl, mcs in [(4, 200), (15, 100), (31, 50), (63, 30)]:
        ft = time.time()
        m = lgb.LGBMClassifier(
            objective="binary", metric="auc", n_estimators=5000, learning_rate=0.03,
            num_leaves=nl, max_bin=1024, min_child_samples=mcs, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=10.0,
            n_jobs=10, verbose=-1, random_state=SEED,
        )
        m.fit(X_tr_t, y_tr0, eval_set=[(X_va_t, y_va0)], callbacks=[lgb.early_stopping(150, verbose=False)])
        auc = float(roc_auc_score(y_va0, m.predict_proba(X_va_t)[:, 1]))
        print(f"  View D LGBM leaves={nl:2d}, mcs={mcs:3d} | Fold 0 AUC={auc:.6f} | iter={m.best_iteration_:4d} | {time.time()-ft:.1f}s", flush=True)
        free_mem(m)

    print("\n=== HYPOTHESIS TEST 2: EXACT CODEBOOK 2-WAY INTERACTION TEs (Fold 0) ===", flush=True)
    xr_tr = X_raw.iloc[tr_idx].reset_index(drop=True)
    xr_va = X_raw.iloc[va_idx].reset_index(drop=True)
    free_mem(X_raw, X_test_raw)

    pair_specs = [
        ("merchant_risk_score", "velocity_score"),
        ("merchant_risk_score", "customer_age"),
        ("merchant_risk_score", "auth_method"),
        ("merchant_risk_score", "cvv_retry_count"),
        ("velocity_score", "customer_age"),
        ("velocity_score", "hours_since_last_txn"),
        ("amount_usd", "merchant_category"),
        ("amount_usd", "hours_since_last_txn"),
        ("customer_age", "card_age_months"),
        ("account_balance_usd", "customer_age"),
    ]
    pair_tr, pair_va = {}, {}
    for a, b in pair_specs:
        ka_tr = xr_tr[a].astype(str) + "_" + xr_tr[b].astype(str)
        ka_va = xr_va[a].astype(str) + "_" + xr_va[b].astype(str)
        res = multismooth_woe_te(ka_tr, y_tr0, [ka_va], [10.0], inner_splits=5, seed=SEED)
        pair_tr[f"p2_te_{a}_{b}"] = res[10.0][0]
        pair_va[f"p2_te_{a}_{b}"] = res[10.0][1][0]

    X_tr_p2 = pd.concat([X_tr_t, pd.DataFrame(pair_tr)], axis=1)
    X_va_p2 = pd.concat([X_va_t, pd.DataFrame(pair_va)], axis=1)
    ft = time.time()
    m_p2 = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=10000, learning_rate=0.02,
        num_leaves=4, max_bin=1024, min_child_samples=200, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=10.0,
        n_jobs=10, verbose=-1, random_state=SEED,
    )
    m_p2.fit(X_tr_p2, y_tr0, eval_set=[(X_va_p2, y_va0)], callbacks=[lgb.early_stopping(200, verbose=False)])
    p2_auc = float(roc_auc_score(y_va0, m_p2.predict_proba(X_va_p2)[:, 1]))
    gains = m_p2.booster_.feature_importance(importance_type="gain")
    tot = max(float(gains.sum()), 1e-12)
    fmap = dict(zip(m_p2.booster_.feature_name(), gains))
    top_p2 = sorted([(c, round(100.0 * fmap.get(c, 0.0) / tot, 3)) for c in pair_tr], key=lambda x: x[1], reverse=True)[:5]
    print(f"  View D + 10 Exact 2-Way TEs | Fold 0 AUC={p2_auc:.6f} (vs 0.947597 base) | iter={m_p2.best_iteration_} | {time.time()-ft:.1f}s | top={top_p2}", flush=True)
    free_mem(m_p2, X_tr_p2, X_va_p2, X_tr_t, X_va_t)

    print("\n=== HYPOTHESIS TEST 3: HIGH-DIM EXACT CODEBOOK SPARSE OHE + SPLINE LINEAR MODEL ===", flush=True)
    ft = time.time()
    # One-hot ALL discrete raw numeric codebooks + categoricals + spline numeric backbone
    ohe_cols = list(RAW_CAT_COLS) + EXACT_CODEBOOK_9 + ["prior_disputes", "day_of_week", "time_of_day_hour"]
    ohe = OneHotEncoder(min_frequency=5, handle_unknown="ignore", sparse_output=True)
    X_tr_ohe = ohe.fit_transform(xr_tr[ohe_cols].astype(str))
    X_va_ohe = ohe.transform(xr_va[ohe_cols].astype(str))
    sp = SplineTransformer(n_knots=16, degree=3, knots="quantile", sparse_output=True)
    sp_cols = ["merchant_risk_score", "velocity_score", "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "orig_pred_logit"]
    X_tr_sp = sp.fit_transform(X_tr0[sp_cols])
    X_va_sp = sp.transform(X_va0[sp_cols])
    X_tr_lin = sparse.hstack([X_tr_ohe, X_tr_sp, sparse.csr_matrix(xr_tr[BIN_FLAGS].values.astype(np.float32))]).tocsr()
    X_va_lin = sparse.hstack([X_va_ohe, X_va_sp, sparse.csr_matrix(xr_va[BIN_FLAGS].values.astype(np.float32))]).tocsr()
    for c_val in [0.1, 0.5]:
        clf = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs")
        clf.fit(X_tr_lin, y_tr0)
        p_lin = clf.predict_proba(X_va_lin)[:, 1]
        lin_auc = float(roc_auc_score(y_va0, p_lin))
        print(f"  Sparse Codebook OHE (dim={X_tr_lin.shape[1]}) LR C={c_val} | Fold 0 AUC={lin_auc:.6f} | {time.time()-ft:.1f}s", flush=True)
    print(f"=== RANK-UP GAP DIAGNOSTIC COMPLETE IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
