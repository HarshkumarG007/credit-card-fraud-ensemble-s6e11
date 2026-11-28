import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from build_view_b import ORACLE_LOGIT_KEYS, PRIOR_KEYS
from build_view_c import CAT_COLS_VC, add_view_c_static_features, build_view_c_fold, load_oracle_arrays
from utils import (
    BIN_FLAGS,
    N_SPLITS,
    OOF_DIR,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_raw_data,
    oof_exists,
)

warnings.filterwarnings("ignore")


def main() -> None:
    model_name = "spline_gam_vc"
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, kept_vb_cols = add_view_c_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    oof = np.zeros(len(tr_static), dtype=np.float64)
    test_pred = np.zeros(len(te_static), dtype=np.float64)
    fold_aucs = []

    spline_candidates = [
        "merchant_risk_score",
        "velocity_score",
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "account_balance_usd",
        "orig_pred_logit",
        "merchant_velocity_interaction",
    ]
    ohe_candidates = CAT_COLS_VC + [
        "customer_age",
        "card_age_months",
        "cvv_retry_count",
        "prior_disputes",
        "txn_count_last_24h",
        "day_of_week",
        "time_of_day_hour",
    ]

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        X_tr, X_va, X_te, te_cols = build_view_c_fold(
            tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED + fold
        )
        cols_set = set(X_tr.columns)
        spline_cols = [c for c in spline_candidates if c in cols_set]
        ohe_cols = [c for c in ohe_candidates if c in cols_set]
        pass_cols = [c for c in BIN_FLAGS if c in cols_set]
        for c in ohe_cols:
            X_tr[c] = X_tr[c].astype(str)
            X_va[c] = X_va[c].astype(str)
            X_te[c] = X_te[c].astype(str)

        scale_cols = (
            [c for c in ORACLE_LOGIT_KEYS + PRIOR_KEYS if c in cols_set and c != "orig_pred_logit"]
            + [c for c in ("amount_cents", "balance_cents", "hours_frac", "distance_frac") if c in cols_set]
            + [c for c in X_tr.columns if c.endswith("_freq_all")]
            + [c for c in X_tr.columns if c.startswith("vc_") and "_z_by_" in c]
            + te_cols
        )

        pre = ColumnTransformer(
            transformers=[
                ("spline", SplineTransformer(n_knots=16, degree=3, knots="quantile", sparse_output=True), spline_cols),
                ("scale", StandardScaler(with_mean=False), scale_cols),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ohe_cols),
                ("bin", "passthrough", pass_cols),
            ],
            sparse_threshold=1.0,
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
            f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | dim={X_tr_mat.shape[1]} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, pre, X_tr_mat, X_va_mat, X_te_mat, clf)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    with open(REP_DIR / f"{model_name}_metrics.json", "w") as f:
        json.dump(
            {
                "model": model_name,
                "oof_auc": full_auc,
                "oof_logloss": full_ll,
                "fold_aucs": fold_aucs,
                "time_s": elapsed,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
