import argparse
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from build_view_d import (
    CAT_COLS_VD,
    add_view_d_static_features,
    build_view_d_fold,
    load_oracle_arrays,
)
from tune_view_d_fold0 import multismooth_woe_te
from utils import OOF_DIR, SEED, free_mem, get_cv_splits, load_raw_data

CAT_COLS_VE = CAT_COLS_VD
VIEW_E_SMOOTH_M = 15.0
ORACLE_V2_CACHE = OOF_DIR / "orig_oracle_v2_features.npz"
ORACLE_V2_COLS = ["orig_stump_logit", "orig_gam_logit", "orig_v2_blend_logit"]

EXACT_2WAY_PAIRS_6 = [
    ("ve_te2_mrs_cvv", "merchant_risk_score", "cvv_retry_count"),
    ("ve_te2_age_card", "customer_age", "card_age_months"),
    ("ve_te2_mrs_auth", "merchant_risk_score", "auth_method"),
    ("ve_te2_vel_hrs", "velocity_score", "hours_since_last_txn"),
    ("ve_te2_hrs_tod", "hours_since_last_txn", "time_of_day_hour"),
    ("ve_te2_amt_mc", "amount_usd", "merchant_category"),
]


def load_oracle_v2_arrays() -> Optional[dict]:
    """Load precomputed Stage 1 v2 original-dataset oracle logits if available."""
    if not ORACLE_V2_CACHE.exists():
        return None
    data = np.load(ORACLE_V2_CACHE)
    return {k: data[k] for k in data.files}


def add_view_e_static_features(
    X_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    oracle_data: Optional[dict] = None,
    oracle_v2_data: Optional[dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Build static View D features plus upgraded v2 original-dataset oracle logits."""
    if oracle_data is None:
        oracle_data = load_oracle_arrays()
    if oracle_v2_data is None:
        oracle_v2_data = load_oracle_v2_arrays()
    if oracle_v2_data is None:
        raise FileNotFoundError(
            f"Missing {ORACLE_V2_CACHE}. Run src/train_orig_oracle_v2.py first."
        )

    tr_static, te_static, kept_vb_cols = add_view_d_static_features(
        X_raw, X_test_raw, oracle_data
    )
    for col in ORACLE_V2_COLS:
        tr_static[col] = oracle_v2_data[f"{col}_tr"].astype(np.float32)
        te_static[col] = oracle_v2_data[f"{col}_te"].astype(np.float32)
    return tr_static, te_static, kept_vb_cols


def build_view_e_fold(
    X_tr_static: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_static: pd.DataFrame,
    X_te_static: Optional[pd.DataFrame],
    kept_vb_cols: List[str],
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], List[str]]:
    """Build leak-free View E (143 cols): View D (134) + 3 v2 oracle logits + 6 exact 2-way TEs (m=15)."""
    tr, va, te, te_cols_vd = build_view_d_fold(
        X_tr_static, y_tr, X_va_static, X_te_static, kept_vb_cols, seed=seed
    )

    for col in ORACLE_V2_COLS:
        tr[col] = X_tr_static[col].values.astype(np.float32)
        va[col] = X_va_static[col].values.astype(np.float32)
        if te is not None and X_te_static is not None:
            te[col] = X_te_static[col].values.astype(np.float32)

    ve_te_cols: List[str] = []
    for cname, col_a, col_b in EXACT_2WAY_PAIRS_6:
        k_tr = tr[col_a].astype(str) + "|" + tr[col_b].astype(str)
        k_va = va[col_a].astype(str) + "|" + va[col_b].astype(str)
        others = [k_va]
        if te is not None:
            others.append(te[col_a].astype(str) + "|" + te[col_b].astype(str))

        res_m = multismooth_woe_te(
            k_tr, y_tr, others, [VIEW_E_SMOOTH_M], inner_splits=5, seed=seed
        )
        tr_enc, others_enc = res_m[VIEW_E_SMOOTH_M]
        tr[cname] = tr_enc.astype(np.float32)
        va[cname] = others_enc[0].astype(np.float32)
        if te is not None:
            te[cname] = others_enc[1].astype(np.float32)
        ve_te_cols.append(cname)

    assert tr.shape[1] == 143, f"Unexpected View E width: {tr.shape[1]}"
    return tr, va, te, te_cols_vd + ve_te_cols


def verify_view_e_zero_leakage() -> None:
    """Verify View E fold transforms have 0.0 val-order invariance leakage, finite values, and 143 cols."""
    t0 = time.time()
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    oracle_data = load_oracle_arrays()
    oracle_v2_data = load_oracle_v2_arrays()
    tr_static, te_static, kept_vb_cols = add_view_e_static_features(
        X_raw, X_test_raw, oracle_data, oracle_v2_data
    )
    free_mem(X_raw, X_test_raw, oracle_data, oracle_v2_data)

    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]

    X_tr1, X_va1, X_te1, te_cols = build_view_e_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED
    )
    perm = np.random.default_rng(777).permutation(len(va_idx))
    X_tr2, X_va2_perm, _, _ = build_view_e_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx].iloc[perm], None, kept_vb_cols, seed=SEED
    )
    inv_perm = np.argsort(perm)
    X_va2 = X_va2_perm.iloc[inv_perm].reset_index(drop=True)
    X_va1_r = X_va1.reset_index(drop=True)

    num_cols = [c for c in X_tr1.columns if c not in CAT_COLS_VE]
    check_cols = te_cols + [c for c in X_tr1.columns if "_q32" in c or "_q64" in c]
    max_tr = max(float(np.max(np.abs(X_tr1[c].values - X_tr2[c].values))) for c in check_cols)
    max_va = max(float(np.max(np.abs(X_va1_r[c].values - X_va2[c].values))) for c in check_cols)
    cat_ok = bool((X_va1_r["cvv_auth_interaction"].values == X_va2["cvv_auth_interaction"].values).all())

    assert all(np.isfinite(X_tr1[c].values).all() for c in num_cols), "Non-finite in X_tr1"
    assert all(np.isfinite(X_va1_r[c].values).all() for c in num_cols), "Non-finite in X_va1"
    assert all(np.isfinite(X_te1[c].values).all() for c in num_cols), "Non-finite in X_te1"
    assert max_tr == 0.0 and max_va == 0.0 and cat_ok, (
        f"Leakage check failed: max_tr={max_tr}, max_va={max_va}, cat_ok={cat_ok}"
    )

    print(
        f"[View E Zero-Leakage Check] cols={X_tr1.shape[1]} (te={len(te_cols)}, m={int(VIEW_E_SMOOTH_M)}) | "
        f"max|tr1-tr2|={max_tr:.2e} | max|va1-va2|={max_va:.2e} | cat_invariance={cat_ok} | "
        f"finite=True | {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run zero-leakage invariance check")
    args = parser.parse_args()
    if args.verify:
        verify_view_e_zero_leakage()
