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
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from build_view_b import (
    ORACLE_LOGIT_KEYS, PRIOR_KEYS,
    add_view_b_static_features, build_view_b_fold, load_oracle_arrays,
)
from utils import (
    BIN_FLAGS, N_SPLITS, OOF_DIR, RAW_CAT_COLS, REP_DIR, SEED,
    free_mem, get_cv_splits, load_raw_data, oof_exists,
)

warnings.filterwarnings("ignore")


def main() -> None:
    model_name = "spline_gam_view_b"
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, _ = add_view_b_static_features(X_raw, X_test_raw, oracle_data, None)
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    oof = np.zeros(len(tr_static), dtype=np.float64)
    test_pred = np.zeros(len(te_static), dtype=np.float64)
    fold_aucs = []

    spline_cols = [
        "merchant_risk_score", "velocity_score", "amount_usd",
        "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
    ]
    if "orig_pred_logit" in tr_static.columns:
        spline_cols.append("orig_pred_logit")

    ohe_cols = RAW_CAT_COLS + [
        "customer_age", "card_age_months", "cvv_retry_count",
        "prior_disputes", "txn_count_last_24h", "day_of_week", "time_of_day_hour",
    ]
    pass_cols = BIN_FLAGS + ["amount_is_whole", "is_velocity_zero", "is_mrs_below_13_1"]

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        X_tr, X_va, X_te, vb_te_cols = build_view_b_fold(
            tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, seed=SEED + fold
        )
        scale_cols = (
            [c for c in ORACLE_LOGIT_KEYS + PRIOR_KEYS if c in X_tr.columns]
            + ["amount_cents", "balance_cents", "hours_frac", "distance_frac"]
            + [c for c in X_tr.columns if c.endswith("_freq_all")]
            + vb_te_cols
        )

        pre = ColumnTransformer(
            transformers=[
                ("spline", SplineTransformer(n_knots=16, degree=3, knots="quantile", sparse_output=True), spline_cols),
                ("scale", StandardScaler(with_mean=False), scale_cols),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ohe_cols),
                ("bin", "passthrough", pass_cols),
            ],
            sparse_threshold=0.8,
        )
        X_tr_mat = pre.fit_transform(X_tr)
        X_va_mat = pre.transform(X_va)
        X_te_mat = pre.transform(X_te)

        clf = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
        clf.fit(X_tr_mat, y[tr_idx])
        va_p = clf.predict_proba(X_va_mat)[:, 1]
        oof[va_idx] = va_p
        test_pred += clf.predict_proba(X_te_mat)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        print(
            f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | dim={X_tr_mat.shape[1]} | {time.time()-ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, pre, X_tr_mat, X_va_mat, X_te_mat, clf)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    with open(REP_DIR / "spline_gam_view_b_metrics.json", "w") as f:
        json.dump({
            "model": model_name,
            "oof_auc": full_auc,
            "oof_logloss": full_ll,
            "fold_aucs": fold_aucs,
            "time_s": elapsed,
        }, f, indent=2)


if __name__ == "__main__":
    main()
