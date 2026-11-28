import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from utils import (
    BIN_FLAGS,
    N_SPLITS,
    OOF_DIR,
    RAW_CAT_COLS,
    REP_DIR,
    SEED,
    free_mem,
    load_original_data,
    load_raw_data,
)

warnings.filterwarnings("ignore")

V1_COMP_BLEND_REF = 0.933442
ORACLE_V2_CACHE = OOF_DIR / "orig_oracle_v2_features.npz"
ORACLE_V2_JSON = REP_DIR / "orig_oracle_v2_metrics.json"


def _to_logit(p: np.ndarray) -> np.ndarray:
    """Convert calibrated probabilities cleanly into finite float32 logits."""
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6)).astype(np.float32)


def main() -> None:
    t0 = time.time()
    X_raw, y, X_test_raw, _, features = load_raw_data()
    orig_loaded = load_original_data(features)
    if orig_loaded is None:
        raise FileNotFoundError("Original dataset credit_card_fraud_2026.csv not found!")
    X_orig, y_orig = orig_loaded
    print(
        f"Loaded original dataset: {X_orig.shape}, fraud_rate={y_orig.mean():.6f} "
        f"({y_orig.sum()}/{len(y_orig)})",
        flush=True,
    )

    for c in RAW_CAT_COLS:
        unseen = set(X_orig[c].unique()) - set(X_raw[c].unique())
        assert not unseen, f"Unseen categories in orig[{c}]: {unseen}"

    if ORACLE_V2_CACHE.exists() and ORACLE_V2_JSON.exists():
        print(f"[SKIP] Found cached {ORACLE_V2_CACHE} and {ORACLE_V2_JSON}", flush=True)
        return

    skf_orig = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # 1. orig_lgb_stump: Pure additive LightGBM stumps (num_leaves=2)
    t_lgb = time.time()
    X_orig_lgb = X_orig.copy()
    X_tr_lgb = X_raw.copy()
    X_te_lgb = X_test_raw.copy()
    for c in RAW_CAT_COLS:
        cats = sorted(X_raw[c].unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_orig_lgb[c] = X_orig_lgb[c].astype(dt)
        X_tr_lgb[c] = X_tr_lgb[c].astype(dt)
        X_te_lgb[c] = X_te_lgb[c].astype(dt)

    orig_oof_stump = np.zeros(len(X_orig), dtype=np.float64)
    tr_pred_stump = np.zeros(len(X_raw), dtype=np.float64)
    te_pred_stump = np.zeros(len(X_test_raw), dtype=np.float64)
    stump_iters = []

    for f, (i_tr, i_va) in enumerate(skf_orig.split(X_orig_lgb, y_orig)):
        m = lgb.LGBMClassifier(
            objective="binary",
            metric="auc",
            n_estimators=10000,
            learning_rate=0.02,
            num_leaves=2,
            max_bin=512,
            min_child_samples=20,
            colsample_bytree=0.5,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=1.0,
            reg_lambda=10.0,
            n_jobs=10,
            random_state=SEED + f,
            verbose=-1,
        )
        m.fit(
            X_orig_lgb.iloc[i_tr],
            y_orig[i_tr],
            eval_set=[(X_orig_lgb.iloc[i_va], y_orig[i_va])],
            callbacks=[lgb.early_stopping(250, verbose=False)],
        )
        orig_oof_stump[i_va] = m.predict_proba(X_orig_lgb.iloc[i_va])[:, 1]
        tr_pred_stump += m.predict_proba(X_tr_lgb)[:, 1] / N_SPLITS
        te_pred_stump += m.predict_proba(X_te_lgb)[:, 1] / N_SPLITS
        stump_iters.append(int(m.best_iteration_))
        free_mem(m)

    stump_orig_auc = float(roc_auc_score(y_orig, orig_oof_stump))
    stump_orig_ll = float(log_loss(y_orig, np.clip(orig_oof_stump, 1e-15, 1.0 - 1e-15)))
    stump_tr_auc = float(roc_auc_score(y, tr_pred_stump))
    print(
        f"[orig_lgb_stump] orig_AUC={stump_orig_auc:.6f} | orig_LL={stump_orig_ll:.6f} | "
        f"comp_transfer_AUC={stump_tr_auc:.6f} ({stump_tr_auc - V1_COMP_BLEND_REF:+.6f} vs v1) | "
        f"iters={stump_iters} | {time.time() - t_lgb:.1f}s",
        flush=True,
    )
    free_mem(X_orig_lgb, X_tr_lgb, X_te_lgb)

    # 2. orig_cat_d2: Shallow CatBoost depth=2 GPU
    t_cat = time.time()
    X_orig_cb = X_orig.copy()
    X_tr_cb = X_raw.copy()
    X_te_cb = X_test_raw.copy()
    for c in RAW_CAT_COLS:
        X_orig_cb[c] = X_orig_cb[c].astype(str)
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)

    orig_oof_cat = np.zeros(len(X_orig), dtype=np.float64)
    tr_pred_cat = np.zeros(len(X_raw), dtype=np.float64)
    te_pred_cat = np.zeros(len(X_test_raw), dtype=np.float64)
    cat_iters = []

    for f, (i_tr, i_va) in enumerate(skf_orig.split(X_orig_cb, y_orig)):
        cb = CatBoostClassifier(
            iterations=6000,
            learning_rate=0.03,
            depth=2,
            border_count=254,
            l2_leaf_reg=10.0,
            eval_metric="AUC",
            task_type="GPU",
            gpu_ram_part=0.75,
            early_stopping_rounds=250,
            allow_writing_files=False,
            random_seed=SEED + f,
            verbose=0,
        )
        cb.fit(
            X_orig_cb.iloc[i_tr],
            y_orig[i_tr],
            cat_features=RAW_CAT_COLS,
            eval_set=(X_orig_cb.iloc[i_va], y_orig[i_va]),
        )
        orig_oof_cat[i_va] = cb.predict_proba(X_orig_cb.iloc[i_va])[:, 1]
        tr_pred_cat += cb.predict_proba(X_tr_cb)[:, 1] / N_SPLITS
        te_pred_cat += cb.predict_proba(X_te_cb)[:, 1] / N_SPLITS
        cat_iters.append(int(cb.get_best_iteration()))
        free_mem(cb)

    cat_orig_auc = float(roc_auc_score(y_orig, orig_oof_cat))
    cat_orig_ll = float(log_loss(y_orig, np.clip(orig_oof_cat, 1e-15, 1.0 - 1e-15)))
    cat_tr_auc = float(roc_auc_score(y, tr_pred_cat))
    print(
        f"[orig_cat_d2]   orig_AUC={cat_orig_auc:.6f} | orig_LL={cat_orig_ll:.6f} | "
        f"comp_transfer_AUC={cat_tr_auc:.6f} ({cat_tr_auc - V1_COMP_BLEND_REF:+.6f} vs v1) | "
        f"iters={cat_iters} | {time.time() - t_cat:.1f}s",
        flush=True,
    )
    free_mem(X_orig_cb, X_tr_cb, X_te_cb)

    # 3. orig_spline_gam: SplineTransformer(12) + OHE + L2 LogisticRegression
    t_gam = time.time()
    X_orig_sp = X_orig.copy()
    X_tr_sp = X_raw.copy()
    X_te_sp = X_test_raw.copy()
    for d in (X_orig_sp, X_tr_sp, X_te_sp):
        d["is_velocity_zero"] = (d["velocity_score"] == 0).astype(np.int8)
        d["is_mrs_below_13_1"] = (d["merchant_risk_score"] < 13.1).astype(np.int8)

    spline_cols = [
        "merchant_risk_score",
        "velocity_score",
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "account_balance_usd",
    ]
    ohe_cols = RAW_CAT_COLS + [
        "customer_age",
        "card_age_months",
        "cvv_retry_count",
        "prior_disputes",
        "txn_count_last_24h",
        "day_of_week",
        "time_of_day_hour",
    ]
    pass_cols = BIN_FLAGS + ["is_velocity_zero", "is_mrs_below_13_1"]
    for c in ohe_cols:
        X_orig_sp[c] = X_orig_sp[c].astype(str)
        X_tr_sp[c] = X_tr_sp[c].astype(str)
        X_te_sp[c] = X_te_sp[c].astype(str)

    orig_oof_gam = np.zeros(len(X_orig), dtype=np.float64)
    tr_pred_gam = np.zeros(len(X_raw), dtype=np.float64)
    te_pred_gam = np.zeros(len(X_test_raw), dtype=np.float64)
    gam_dims = []

    for f, (i_tr, i_va) in enumerate(skf_orig.split(X_orig_sp, y_orig)):
        pre = ColumnTransformer(
            transformers=[
                (
                    "spline",
                    SplineTransformer(n_knots=12, degree=3, knots="quantile", sparse_output=True),
                    spline_cols,
                ),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ohe_cols),
                ("bin", "passthrough", pass_cols),
            ],
            sparse_threshold=1.0,
        )
        M_tr = pre.fit_transform(X_orig_sp.iloc[i_tr])
        M_va = pre.transform(X_orig_sp.iloc[i_va])
        M_comp_tr = pre.transform(X_tr_sp)
        M_comp_te = pre.transform(X_te_sp)

        clf = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
        clf.fit(M_tr, y_orig[i_tr])
        orig_oof_gam[i_va] = clf.predict_proba(M_va)[:, 1]
        tr_pred_gam += clf.predict_proba(M_comp_tr)[:, 1] / N_SPLITS
        te_pred_gam += clf.predict_proba(M_comp_te)[:, 1] / N_SPLITS
        gam_dims.append(int(M_tr.shape[1]))
        free_mem(pre, M_tr, M_va, M_comp_tr, M_comp_te, clf)

    gam_orig_auc = float(roc_auc_score(y_orig, orig_oof_gam))
    gam_orig_ll = float(log_loss(y_orig, np.clip(orig_oof_gam, 1e-15, 1.0 - 1e-15)))
    gam_tr_auc = float(roc_auc_score(y, tr_pred_gam))
    print(
        f"[orig_spline_gam] orig_AUC={gam_orig_auc:.6f} | orig_LL={gam_orig_ll:.6f} | "
        f"comp_transfer_AUC={gam_tr_auc:.6f} ({gam_tr_auc - V1_COMP_BLEND_REF:+.6f} vs v1) | "
        f"dim={gam_dims[0]} | {time.time() - t_gam:.1f}s",
        flush=True,
    )
    free_mem(X_orig_sp, X_tr_sp, X_te_sp)

    # 4. Compute logits & equal blend orig_v2_blend_logit
    orig_stump_logit_o = _to_logit(orig_oof_stump)
    orig_cat_d2_logit_o = _to_logit(orig_oof_cat)
    orig_gam_logit_o = _to_logit(orig_oof_gam)
    orig_v2_blend_logit_o = ((orig_stump_logit_o + orig_cat_d2_logit_o + orig_gam_logit_o) / 3.0).astype(np.float32)

    orig_stump_logit_tr = _to_logit(tr_pred_stump)
    orig_cat_d2_logit_tr = _to_logit(tr_pred_cat)
    orig_gam_logit_tr = _to_logit(tr_pred_gam)
    orig_v2_blend_logit_tr = ((orig_stump_logit_tr + orig_cat_d2_logit_tr + orig_gam_logit_tr) / 3.0).astype(np.float32)

    orig_stump_logit_te = _to_logit(te_pred_stump)
    orig_cat_d2_logit_te = _to_logit(te_pred_cat)
    orig_gam_logit_te = _to_logit(te_pred_gam)
    orig_v2_blend_logit_te = ((orig_stump_logit_te + orig_cat_d2_logit_te + orig_gam_logit_te) / 3.0).astype(np.float32)

    blend_orig_auc = float(roc_auc_score(y_orig, orig_v2_blend_logit_o))
    blend_tr_auc = float(roc_auc_score(y, orig_v2_blend_logit_tr))
    print(
        f"\n[orig_v2_blend_logit] orig_AUC={blend_orig_auc:.6f} | "
        f"comp_transfer_AUC={blend_tr_auc:.6f} ({blend_tr_auc - V1_COMP_BLEND_REF:+.6f} vs v1 {V1_COMP_BLEND_REF:.6f})",
        flush=True,
    )

    payload = {
        "orig_stump_logit_orig": orig_stump_logit_o,
        "orig_cat_d2_logit_orig": orig_cat_d2_logit_o,
        "orig_gam_logit_orig": orig_gam_logit_o,
        "orig_v2_blend_logit_orig": orig_v2_blend_logit_o,
        "orig_stump_logit_tr": orig_stump_logit_tr,
        "orig_cat_d2_logit_tr": orig_cat_d2_logit_tr,
        "orig_gam_logit_tr": orig_gam_logit_tr,
        "orig_v2_blend_logit_tr": orig_v2_blend_logit_tr,
        "orig_stump_logit_te": orig_stump_logit_te,
        "orig_cat_d2_logit_te": orig_cat_d2_logit_te,
        "orig_gam_logit_te": orig_gam_logit_te,
        "orig_v2_blend_logit_te": orig_v2_blend_logit_te,
    }
    for k, arr in payload.items():
        assert np.isfinite(arr).all(), f"Non-finite values in {k}"
    np.savez(ORACLE_V2_CACHE, **payload)

    report = {
        "orig_rows": int(len(X_orig)),
        "v1_comp_blend_auc_ref": V1_COMP_BLEND_REF,
        "orig_lgb_stump": {
            "orig_auc": stump_orig_auc,
            "orig_logloss": stump_orig_ll,
            "comp_transfer_auc": stump_tr_auc,
            "delta_vs_v1": round(stump_tr_auc - V1_COMP_BLEND_REF, 6),
            "best_iters": stump_iters,
        },
        "orig_cat_d2": {
            "orig_auc": cat_orig_auc,
            "orig_logloss": cat_orig_ll,
            "comp_transfer_auc": cat_tr_auc,
            "delta_vs_v1": round(cat_tr_auc - V1_COMP_BLEND_REF, 6),
            "best_iters": cat_iters,
        },
        "orig_spline_gam": {
            "orig_auc": gam_orig_auc,
            "orig_logloss": gam_orig_ll,
            "comp_transfer_auc": gam_tr_auc,
            "delta_vs_v1": round(gam_tr_auc - V1_COMP_BLEND_REF, 6),
            "dim": gam_dims[0],
        },
        "orig_v2_blend": {
            "orig_auc": blend_orig_auc,
            "comp_transfer_auc": blend_tr_auc,
            "delta_vs_v1": round(blend_tr_auc - V1_COMP_BLEND_REF, 6),
        },
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(ORACLE_V2_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {ORACLE_V2_CACHE} & {ORACLE_V2_JSON} in {report['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
