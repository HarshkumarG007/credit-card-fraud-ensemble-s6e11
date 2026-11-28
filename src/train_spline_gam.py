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
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from utils import (
    BIN_FLAGS, N_SPLITS, OOF_DIR, RAW_CAT_COLS, REP_DIR,
    free_mem, get_cv_splits, load_raw_data, oof_exists,
)

warnings.filterwarnings("ignore")


def main() -> None:
    model_name = "spline_gam"
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    # Add sharp threshold indicators that splines alone smooth across
    for df in (X_raw, X_test_raw):
        df["is_velocity_zero"] = (df["velocity_score"] == 0).astype(np.int8)
        df["is_mrs_below_13_1"] = (df["merchant_risk_score"] < 13.1).astype(np.int8)

    spline_cols = [
        "merchant_risk_score", "velocity_score", "amount_usd",
        "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
    ]
    ohe_cols = RAW_CAT_COLS + [
        "customer_age", "card_age_months", "cvv_retry_count",
        "prior_disputes", "txn_count_last_24h", "day_of_week", "time_of_day_hour",
    ]
    pass_cols = BIN_FLAGS + ["is_velocity_zero", "is_mrs_below_13_1"]

    splits = get_cv_splits(y)
    oof = np.zeros(len(X_raw), dtype=np.float64)
    test_pred = np.zeros(len(X_test_raw), dtype=np.float64)
    fold_aucs = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        pre = ColumnTransformer(
            transformers=[
                ("spline", SplineTransformer(n_knots=16, degree=3, knots="quantile", sparse_output=True), spline_cols),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ohe_cols),
                ("bin", "passthrough", pass_cols),
            ],
            sparse_threshold=0.8,
        )
        X_tr_mat = pre.fit_transform(X_raw.iloc[tr_idx])
        X_va_mat = pre.transform(X_raw.iloc[va_idx])
        X_te_mat = pre.transform(X_test_raw)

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
        free_mem(pre, X_tr_mat, X_va_mat, X_te_mat, clf)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    with open(REP_DIR / "spline_gam_metrics.json", "w") as f:
        json.dump({
            "model": model_name,
            "oof_auc": full_auc,
            "oof_logloss": full_ll,
            "fold_aucs": fold_aucs,
            "time_s": elapsed,
        }, f, indent=2)


if __name__ == "__main__":
    main()
