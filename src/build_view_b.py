import argparse
import json
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from features import _smoothed_woe_te
from utils import (
    BIN_FLAGS, OOF_DIR, RAW_CAT_COLS, REP_DIR, SEED,
    get_cv_splits, load_original_data, load_raw_data,
)

ORACLE_CACHE = OOF_DIR / "orig_oracle_features.npz"
ABLATION_JSON = REP_DIR / "orig_oracle_ablation.json"
PRIOR_KEYS = [
    "orig_te_mc", "orig_te_am", "orig_te_age", "orig_te_cvv",
    "orig_te_am_cvv", "orig_te_mrs_b5", "orig_te_vel_b5",
]
ORACLE_LOGIT_KEYS = ["orig_lgb_logit", "orig_cat_logit", "orig_pred_logit"]


def load_oracle_arrays() -> Optional[dict]:
    """Load precomputed original-dataset oracle logits and priors if available."""
    if not ORACLE_CACHE.exists():
        return None
    data = np.load(ORACLE_CACHE)
    return {k: data[k] for k in data.files}


def should_use_orig_aug() -> bool:
    """Return True only if Item 6 Step 1 confirmed outer train-fold orig augmentation beat 0.948062."""
    if not ABLATION_JSON.exists():
        return False
    with open(ABLATION_JSON) as f:
        return bool(json.load(f).get("keep_orig_train_aug", False))


def _add_row_view_b(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    out["amount_cents"] = np.round(out["amount_usd"].values.astype(np.float64) % 1.0, 4).astype(np.float32)
    out["balance_cents"] = np.round(out["account_balance_usd"].values.astype(np.float64) % 1.0, 4).astype(np.float32)
    out["hours_frac"] = np.round(out["hours_since_last_txn"].values.astype(np.float64) % 1.0, 4).astype(np.float32)
    out["distance_frac"] = np.round(out["distance_from_home_km"].values.astype(np.float64) % 1.0, 4).astype(np.float32)
    out["amount_is_whole"] = (np.isclose(out["amount_cents"], 0.0, atol=1e-4)).astype(np.int8)
    out["is_velocity_zero"] = (out["velocity_score"] == 0).astype(np.int8)
    out["is_mrs_below_13_1"] = (out["merchant_risk_score"] < 13.1).astype(np.int8)
    out["risk_flag_sum"] = out[BIN_FLAGS].sum(axis=1).astype(np.int8)
    return out


def add_view_b_static_features(
    X_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    oracle_data: Optional[dict] = None,
    X_orig: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Add oracle features, decimal/cents artifacts, and combined train+test frequencies."""
    tr = _add_row_view_b(X_raw)
    te = _add_row_view_b(X_test_raw)
    orig = _add_row_view_b(X_orig) if X_orig is not None else None

    if oracle_data is not None:
        for k in ORACLE_LOGIT_KEYS + PRIOR_KEYS:
            tr[k] = oracle_data[f"{k}_tr"].astype(np.float32)
            te[k] = oracle_data[f"{k}_te"].astype(np.float32)
            if orig is not None:
                orig[k] = oracle_data[f"{k}_orig"].astype(np.float32)

    # Combined train + test frequency encodings for all 24 raw columns (covariate density only)
    raw_24 = [c for c in X_raw.columns]
    comb_len = float(len(tr) + len(te))
    for col in raw_24:
        combined_s = pd.concat([X_raw[col], X_test_raw[col]], ignore_index=True)
        vc = (combined_s.value_counts() / comb_len).to_dict()
        tr[f"{col}_freq_all"] = np.log1p(tr[col].map(vc).fillna(0.0).values * 1000.0).astype(np.float32)
        te[f"{col}_freq_all"] = np.log1p(te[col].map(vc).fillna(0.0).values * 1000.0).astype(np.float32)
        if orig is not None:
            orig[f"{col}_freq_all"] = np.log1p(orig[col].map(vc).fillna(0.0).values * 1000.0).astype(np.float32)

    if orig is not None:
        tr["is_orig"] = np.int8(0)
        te["is_orig"] = np.int8(0)
        orig["is_orig"] = np.int8(1)

    return tr, te, orig


def build_view_b_fold(
    X_tr_static: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_static: pd.DataFrame,
    X_te_static: Optional[pd.DataFrame] = None,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], List[str]]:
    """Compute fold-pure q32/q64 quantile bins and 2-way inner-OOF smoothed WOE TEs."""
    tr = X_tr_static.copy()
    va = X_va_static.copy()
    te = X_te_static.copy() if X_te_static is not None else None
    dfs = [tr, va] + ([te] if te is not None else [])

    # 4. Quantile-binned numeric duplicates (q=32 and q=64, edges fit strictly on tr)
    q_cols = [
        "merchant_risk_score", "velocity_score", "amount_usd",
        "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
    ]
    for col in q_cols:
        tr_vals = tr[col].values
        for q in (32, 64):
            qs = np.linspace(0.0, 1.0, q + 1)[1:-1]
            edges = np.unique(np.quantile(tr_vals, qs))
            for d in dfs:
                d[f"{col}_q{q}"] = np.searchsorted(edges, d[col].values).astype(np.int16)

    # Also build an 8-quantile age bin strictly on tr for 2-way risk interactions
    age8_edges = np.unique(np.quantile(tr["customer_age"].values, np.linspace(0.0, 1.0, 9)[1:-1]))
    age8_tr = pd.Series(np.searchsorted(age8_edges, tr["customer_age"].values), index=tr.index).astype(str)
    age8_va = pd.Series(np.searchsorted(age8_edges, va["customer_age"].values), index=va.index).astype(str)
    age8_te = pd.Series(np.searchsorted(age8_edges, te["customer_age"].values), index=te.index).astype(str) if te is not None else None

    # 5. High-signal 2-way categorical combos encoded via strict inner-OOF smoothed log-odds TE
    def _build_2way_keys(d: pd.DataFrame, age8_s: pd.Series) -> Dict[str, pd.Series]:
        am_s = d["auth_method"].astype(str)
        mc_s = d["merchant_category"].astype(str)
        ch_s = d["channel"].astype(str)
        dev_s = d["device_type"].astype(str)
        ct_s = d["card_type"].astype(str)
        cvv_s = d["cvv_retry_count"].astype(str)
        age_s = d["customer_age"].astype(str)
        rsum_s = d["risk_flag_sum"].astype(str)
        mrs32_s = d["merchant_risk_score_q32"].astype(str)
        vel32_s = d["velocity_score_q32"].astype(str)
        amt32_s = d["amount_usd_q32"].astype(str)
        return {
            "am_mc": am_s + "_" + mc_s,
            "am_cvv": am_s + "_" + cvv_s,
            "am_rsum": am_s + "_" + rsum_s,
            "mc_ch": mc_s + "_" + ch_s,
            "mc_dev": mc_s + "_" + dev_s,
            "mc_new": mc_s + "_" + d["is_new_merchant"].astype(str),
            "ct_mc": ct_s + "_" + mc_s,
            "vpn_ip": d["used_vpn"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
            "for_ip": d["is_foreign_transaction"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
            "new_bill": d["is_new_merchant"].astype(str) + "_" + d["billing_shipping_mismatch"].astype(str),
            "age_am": age_s + "_" + am_s,
            "age_mc": age_s + "_" + mc_s,
            "age_scam": age_s + "_" + d["is_ai_generated_scam_attempt"].astype(str),
            "mrs32_vel32": mrs32_s + "_" + vel32_s,
            "mrs32_am": mrs32_s + "_" + am_s,
            "vel32_cvv": vel32_s + "_" + cvv_s,
            "mrs32_age8": mrs32_s + "_" + age8_s,
            "amt32_mc": amt32_s + "_" + mc_s,
        }

    k_tr = _build_2way_keys(tr, age8_tr)
    k_va = _build_2way_keys(va, age8_va)
    k_te = _build_2way_keys(te, age8_te) if te is not None else None

    te_col_names = []
    for name in k_tr:
        others = [k_va[name]] + ([k_te[name]] if k_te is not None else [])
        tr_te, others_te = _smoothed_woe_te(
            k_tr[name], y_tr, others, smooth_m=30.0, inner_splits=5, seed=seed
        )
        col_name = f"vb_te_{name}"
        tr[col_name] = tr_te
        va[col_name] = others_te[0]
        if te is not None:
            te[col_name] = others_te[1]
        te_col_names.append(col_name)

    return tr, va, te, te_col_names


def verify_view_b_zero_leakage() -> None:
    """Verify View B fold transforms have 0.0 test/val-order invariance leakage."""
    t0 = time.time()
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, _ = add_view_b_static_features(X_raw, X_test_raw, oracle_data, None)
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]

    X_tr1, X_va1, X_te1, te_cols = build_view_b_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, seed=SEED
    )
    perm = np.random.default_rng(777).permutation(len(va_idx))
    X_tr2, X_va2_perm, _, _ = build_view_b_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx].iloc[perm], None, seed=SEED
    )
    inv_perm = np.argsort(perm)
    X_va2 = X_va2_perm.iloc[inv_perm].reset_index(drop=True)
    X_va1_r = X_va1.reset_index(drop=True)

    check_cols = te_cols + [c for c in X_tr1.columns if "_q32" in c or "_q64" in c]
    max_tr = max(float(np.max(np.abs(X_tr1[c].values - X_tr2[c].values))) for c in check_cols)
    max_va = max(float(np.max(np.abs(X_va1_r[c].values - X_va2[c].values))) for c in check_cols)
    print(
        f"[View B Zero-Leakage Check] cols={X_tr1.shape[1]} (te={len(te_cols)}) | "
        f"max |tr1-tr2|={max_tr:.1e} | max |va1-va2|={max_va:.1e} | {time.time()-t0:.1f}s",
        flush=True,
    )
    assert max_tr == 0.0 and max_va == 0.0, f"Leakage detected in View B! tr={max_tr}, va={max_va}"
    for c in X_tr1.columns:
        if c not in RAW_CAT_COLS:
            assert np.isfinite(X_tr1[c].values).all() and np.isfinite(X_va1_r[c].values).all(), f"Non-finite in {c}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify_view_b_zero_leakage()
