import argparse
import json
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from build_view_b import add_view_b_static_features, build_view_b_fold, load_oracle_arrays
from features import _smoothed_woe_te
from utils import (
    RAW_CAT_COLS,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_raw_data,
)

PRUNED_COLS_JSON = REP_DIR / "pruned_view_b_cols.json"

GROUP_KEYS = ["customer_age", "merchant_category", "auth_method", "channel"]
GROUP_NUMS = [
    "merchant_risk_score",
    "velocity_score",
    "amount_usd",
    "account_balance_usd",
    "hours_since_last_txn",
]
# High-leverage conditional diff pairs (keeps total View C feature count <= 125)
DIFF_PAIRS = {
    ("amount_usd", "merchant_category"),
    ("merchant_risk_score", "merchant_category"),
    ("velocity_score", "merchant_category"),
    ("amount_usd", "auth_method"),
    ("merchant_risk_score", "auth_method"),
    ("velocity_score", "auth_method"),
    ("amount_usd", "customer_age"),
    ("account_balance_usd", "customer_age"),
}

CAT_COLS_VC = RAW_CAT_COLS + ["cvv_auth_interaction"]


def load_pruned_view_b_cols() -> List[str]:
    """Load gain-pruned View B column names produced by audit_view_b_importance.py."""
    if not PRUNED_COLS_JSON.exists():
        raise FileNotFoundError(
            f"Missing {PRUNED_COLS_JSON}. Run src/audit_view_b_importance.py first."
        )
    with open(PRUNED_COLS_JSON) as f:
        return list(json.load(f)["kept_cols"])


def add_view_c_static_features(
    X_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    oracle_data: Optional[dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Build pruned static View B features plus leak-free View C feature-only interactions and group-by stats."""
    kept_vb_cols = load_pruned_view_b_cols()
    tr_static, te_static, _ = add_view_b_static_features(X_raw, X_test_raw, oracle_data, None)

    n_tr = len(tr_static)
    comb = pd.concat(
        [X_raw[GROUP_KEYS + GROUP_NUMS], X_test_raw[GROUP_KEYS + GROUP_NUMS]],
        axis=0,
        ignore_index=True,
    )

    vc_static_cols: List[str] = []

    # 1. Explicit domain interactions requested from Item 4/6 error & gain diagnostics
    for d in (tr_static, te_static):
        d["merchant_velocity_interaction"] = (
            d["merchant_risk_score"].values.astype(np.float64)
            * d["velocity_score"].values.astype(np.float64)
        ).astype(np.float32)
        d["cvv_auth_interaction"] = (
            d["cvv_retry_count"].astype(str) + "_" + d["auth_method"].astype(str)
        )
    vc_static_cols.extend(["merchant_velocity_interaction", "cvv_auth_interaction"])

    # 2. Strictly feature-only group-by aggregations across combined train + test (no target used)
    tr_grp_dict = {}
    te_grp_dict = {}
    for gcol in GROUP_KEYS:
        grouped = comb.groupby(gcol, sort=False)
        for ncol in GROUP_NUMS:
            col_vals = comb[ncol].values.astype(np.float64)
            g_mean = grouped[ncol].transform("mean").values.astype(np.float64)
            g_std = grouped[ncol].transform("std").fillna(0.0).values.astype(np.float64)
            diff_vals = (col_vals - g_mean).astype(np.float32)
            z_vals = ((col_vals - g_mean) / (g_std + 1e-5)).astype(np.float32)
            pct_vals = grouped[ncol].rank(pct=True).values.astype(np.float32)

            z_name = f"vc_{ncol}_z_by_{gcol}"
            p_name = f"vc_{ncol}_pct_by_{gcol}"
            tr_grp_dict[z_name] = z_vals[:n_tr]
            te_grp_dict[z_name] = z_vals[n_tr:]
            tr_grp_dict[p_name] = pct_vals[:n_tr]
            te_grp_dict[p_name] = pct_vals[n_tr:]
            vc_static_cols.extend([z_name, p_name])

            if (ncol, gcol) in DIFF_PAIRS:
                d_name = f"vc_{ncol}_diff_by_{gcol}"
                tr_grp_dict[d_name] = diff_vals[:n_tr]
                te_grp_dict[d_name] = diff_vals[n_tr:]
                vc_static_cols.append(d_name)

    del comb
    tr_static = pd.concat([tr_static, pd.DataFrame(tr_grp_dict, index=tr_static.index)], axis=1)
    te_static = pd.concat([te_static, pd.DataFrame(te_grp_dict, index=te_static.index)], axis=1)
    free_mem(tr_grp_dict, te_grp_dict)

    # Downcast static float64 columns to float32 for strict < 11.5 GB RAM safety
    for d in (tr_static, te_static):
        for c in d.columns:
            if pd.api.types.is_float_dtype(d[c]) and d[c].dtype != np.float32:
                d[c] = d[c].astype(np.float32)

    return tr_static, te_static, kept_vb_cols


def build_view_c_fold(
    X_tr_static: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_static: pd.DataFrame,
    X_te_static: Optional[pd.DataFrame],
    kept_vb_cols: List[str],
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], List[str]]:
    """Apply fold-pure View B transforms, keep pruned View B + View C cols, add inner-OOF vc_te_cvv_auth."""
    tr_full, va_full, te_full, vb_te_cols = build_view_b_fold(
        X_tr_static, y_tr, X_va_static, X_te_static, seed=seed
    )

    vc_static_new = [
        c
        for c in X_tr_static.columns
        if c == "merchant_velocity_interaction"
        or c == "cvv_auth_interaction"
        or c.startswith("vc_")
    ]
    selected_cols = kept_vb_cols + vc_static_new

    tr = tr_full[selected_cols].copy()
    va = va_full[selected_cols].copy()
    te = te_full[selected_cols].copy() if te_full is not None else None
    free_mem(tr_full, va_full, te_full)

    # Strict inner-OOF smoothed log-odds TE for explicit cvv_auth_interaction
    others = [va["cvv_auth_interaction"]] + ([te["cvv_auth_interaction"]] if te is not None else [])
    tr_te, others_te = _smoothed_woe_te(
        tr["cvv_auth_interaction"], y_tr, others, smooth_m=30.0, inner_splits=5, seed=seed
    )
    tr["vc_te_cvv_auth"] = tr_te.astype(np.float32)
    va["vc_te_cvv_auth"] = others_te[0].astype(np.float32)
    if te is not None:
        te["vc_te_cvv_auth"] = others_te[1].astype(np.float32)

    assert tr.shape[1] <= 125, f"View C column budget exceeded: {tr.shape[1]} > 125"
    te_cols = [c for c in vb_te_cols if c in tr.columns] + ["vc_te_cvv_auth"]
    return tr, va, te, te_cols


def verify_view_c_zero_leakage() -> None:
    """Verify View C fold transforms have 0.0 val-order invariance leakage, finite values, and <= 125 cols."""
    t0 = time.time()
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, kept_vb_cols = add_view_c_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]

    X_tr1, X_va1, X_te1, te_cols = build_view_c_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED
    )
    perm = np.random.default_rng(777).permutation(len(va_idx))
    X_tr2, X_va2_perm, _, _ = build_view_c_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx].iloc[perm], None, kept_vb_cols, seed=SEED
    )
    inv_perm = np.argsort(perm)
    X_va2 = X_va2_perm.iloc[inv_perm].reset_index(drop=True)
    X_va1_r = X_va1.reset_index(drop=True)

    num_cols = [c for c in X_tr1.columns if c not in CAT_COLS_VC]
    check_num_cols = te_cols + [c for c in X_tr1.columns if "_q32" in c or "_q64" in c]
    max_tr = max(float(np.max(np.abs(X_tr1[c].values - X_tr2[c].values))) for c in check_num_cols)
    max_va = max(float(np.max(np.abs(X_va1_r[c].values - X_va2[c].values))) for c in check_num_cols)
    cat_ok = bool((X_va1_r["cvv_auth_interaction"].values == X_va2["cvv_auth_interaction"].values).all())

    assert all(np.isfinite(X_tr1[c].values).all() for c in num_cols), "Non-finite in X_tr1"
    assert all(np.isfinite(X_va1_r[c].values).all() for c in num_cols), "Non-finite in X_va1"
    assert all(np.isfinite(X_te1[c].values).all() for c in num_cols), "Non-finite in X_te1"
    assert max_tr == 0.0 and max_va == 0.0 and cat_ok, (
        f"Leakage check failed: max_tr={max_tr}, max_va={max_va}, cat_ok={cat_ok}"
    )

    print(
        f"[View C Zero-Leakage Check] cols={X_tr1.shape[1]} (<=125 OK) | te={len(te_cols)} | "
        f"cat_cols={len(CAT_COLS_VC)} | max|tr1-tr2|={max_tr:.2e} | max|va1-va2|={max_va:.2e} | "
        f"cat_invariance={cat_ok} | finite=True | {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run zero-leakage and shape audit")
    args = parser.parse_args()
    if args.verify:
        verify_view_c_zero_leakage()
