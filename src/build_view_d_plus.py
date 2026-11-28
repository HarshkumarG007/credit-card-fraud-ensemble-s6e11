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
from probe_view_d_plus import REMAINING_DISCRETE_8
from tune_view_d_fold0 import EXACT_CODEBOOK_9, multismooth_woe_te
from utils import SEED, free_mem, get_cv_splits, load_raw_data

CAT_COLS_VDP = CAT_COLS_VD
VIEW_D_PLUS_M = 10.0


def add_view_d_plus_static_features(
    X_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    oracle_data: Optional[dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Build static View D features plus combined train+test exact log1p(count) for 9 codebooks."""
    tr_static, te_static, kept_vb_cols = add_view_d_static_features(X_raw, X_test_raw, oracle_data)
    n_tr = len(X_raw)
    tr_cnts = {}
    te_cnts = {}
    for col in EXACT_CODEBOOK_9:
        comb_s = pd.concat([X_raw[col], X_test_raw[col]], axis=0, ignore_index=True).astype(str)
        vc = comb_s.value_counts().to_dict()
        mapped = np.log1p(comb_s.map(vc).fillna(0.0).values).astype(np.float32)
        cname = f"vdp_logcnt_{col}"
        tr_cnts[cname] = mapped[:n_tr]
        te_cnts[cname] = mapped[n_tr:]

    tr_static = pd.concat([tr_static, pd.DataFrame(tr_cnts, index=tr_static.index)], axis=1)
    te_static = pd.concat([te_static, pd.DataFrame(te_cnts, index=te_static.index)], axis=1)
    free_mem(tr_cnts, te_cnts)
    return tr_static, te_static, kept_vb_cols


def build_view_d_plus_fold(
    X_tr_static: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_static: pd.DataFrame,
    X_te_static: Optional[pd.DataFrame],
    kept_vb_cols: List[str],
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], List[str]]:
    """Build leak-free View D+ (151 cols): View D (134) + 9 exact logcnt + 8 discrete TEs (m=10)."""
    tr, va, te, te_cols_vd = build_view_d_fold(
        X_tr_static, y_tr, X_va_static, X_te_static, kept_vb_cols, seed=seed
    )

    logcnt_cols = [f"vdp_logcnt_{c}" for c in EXACT_CODEBOOK_9]
    for c in logcnt_cols:
        tr[c] = X_tr_static[c].values.astype(np.float32)
        va[c] = X_va_static[c].values.astype(np.float32)
        if te is not None and X_te_static is not None:
            te[c] = X_te_static[c].values.astype(np.float32)

    vdp_te_cols: List[str] = []
    for col in REMAINING_DISCRETE_8:
        others = [va[col]] + ([te[col]] if te is not None else [])
        res_m = multismooth_woe_te(
            tr[col], y_tr, others, [VIEW_D_PLUS_M], inner_splits=5, seed=seed
        )
        tr_enc, others_enc = res_m[VIEW_D_PLUS_M]
        cname = f"vdp_te_{col}_m{int(VIEW_D_PLUS_M)}"
        tr[cname] = tr_enc.astype(np.float32)
        va[cname] = others_enc[0].astype(np.float32)
        if te is not None:
            te[cname] = others_enc[1].astype(np.float32)
        vdp_te_cols.append(cname)

    assert tr.shape[1] == 151, f"Unexpected View D+ width: {tr.shape[1]}"
    return tr, va, te, te_cols_vd + vdp_te_cols


def verify_view_d_plus_zero_leakage() -> None:
    """Verify View D+ fold transforms have 0.0 val-order invariance leakage, finite values, and 151 cols."""
    t0 = time.time()
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, kept_vb_cols = add_view_d_plus_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]

    X_tr1, X_va1, X_te1, te_cols = build_view_d_plus_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED
    )
    perm = np.random.default_rng(777).permutation(len(va_idx))
    X_tr2, X_va2_perm, _, _ = build_view_d_plus_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx].iloc[perm], None, kept_vb_cols, seed=SEED
    )
    inv_perm = np.argsort(perm)
    X_va2 = X_va2_perm.iloc[inv_perm].reset_index(drop=True)
    X_va1_r = X_va1.reset_index(drop=True)

    num_cols = [c for c in X_tr1.columns if c not in CAT_COLS_VDP]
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
        f"[View D+ Zero-Leakage Check] cols={X_tr1.shape[1]} (te={len(te_cols)}) | "
        f"max|tr1-tr2|={max_tr:.2e} | max|va1-va2|={max_va:.2e} | cat_invariance={cat_ok} | "
        f"finite=True | {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run zero-leakage invariance check")
    args = parser.parse_args()
    if args.verify:
        verify_view_d_plus_zero_leakage()
