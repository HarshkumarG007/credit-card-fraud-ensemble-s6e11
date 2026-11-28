from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

RAW_CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BIN_FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
AUTH_ORD_MAP = {
    "Biometric": 0,
    "PIN": 1,
    "OTP": 2,
    "3D Secure": 3,
    "No Authentication": 4,
}


def add_row_features(
    df: pd.DataFrame,
    use_group_a: bool = True,
    use_group_b: bool = True,
) -> pd.DataFrame:
    """Add deterministic row-level domain, transform, cutoff, and interaction features."""
    out = df.copy()
    for c in BIN_FLAGS:
        if c in out.columns:
            out[c] = out[c].astype(np.int8)

    if use_group_a:
        out["is_velocity_zero"] = (out["velocity_score"] == 0).astype(np.int8)
        out["is_mrs_below_13_1"] = (out["merchant_risk_score"] < 13.1).astype(np.int8)
        out["is_mrs_peak_65_80"] = (
            (out["merchant_risk_score"] >= 65.0) & (out["merchant_risk_score"] <= 80.5)
        ).astype(np.int8)
        out["is_mrs_gt_80"] = (out["merchant_risk_score"] > 80.5).astype(np.int8)

        out["amount_to_balance"] = (
            out["amount_usd"] / (out["account_balance_usd"] + 1.0)
        ).astype(np.float32)
        out["amount_gt_balance"] = (out["amount_usd"] > out["account_balance_usd"]).astype(np.int8)
        out["balance_minus_amount"] = (out["account_balance_usd"] - out["amount_usd"]).astype(np.float32)
        out["log_amount"] = np.log1p(out["amount_usd"]).astype(np.float32)
        out["log_balance"] = np.log1p(out["account_balance_usd"]).astype(np.float32)
        out["log_hours"] = np.log1p(out["hours_since_last_txn"]).astype(np.float32)
        out["inv_hours"] = (1.0 / (out["hours_since_last_txn"] + 0.1)).astype(np.float32)
        out["is_recent_txn_1h"] = (out["hours_since_last_txn"] < 1.0).astype(np.int8)
        out["is_recent_txn_2h"] = (out["hours_since_last_txn"] < 2.2).astype(np.int8)
        out["log_distance"] = np.log1p(out["distance_from_home_km"]).astype(np.float32)

        card_yrs = out["card_age_months"] / 12.0
        out["card_age_ratio"] = (card_yrs / np.maximum(out["customer_age"], 1.0)).astype(np.float32)
        out["age_when_card_opened"] = (out["customer_age"] - card_yrs).astype(np.float32)
        out["txn_rate_per_hour"] = (
            out["txn_count_last_24h"] / np.maximum(out["hours_since_last_txn"], 0.05)
        ).astype(np.float32)
        out["hours_gt_24_and_txncnt_gt_0"] = (
            (out["hours_since_last_txn"] > 24.0) & (out["txn_count_last_24h"] > 0)
        ).astype(np.int8)

        out["hour_sin"] = np.sin(2.0 * np.pi * out["time_of_day_hour"] / 24.0).astype(np.float32)
        out["hour_cos"] = np.cos(2.0 * np.pi * out["time_of_day_hour"] / 24.0).astype(np.float32)
        out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)
        out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)
        out["age_bracket"] = np.where(
            out["customer_age"] < 33, 0, np.where(out["customer_age"] < 61, 1, 2)
        ).astype(np.int8)

    if use_group_b:
        risk_sum = out[BIN_FLAGS].sum(axis=1).astype(np.int8)
        out["risk_flag_sum"] = risk_sum
        no_auth = (out["auth_method"] == "No Authentication").astype(np.int8)
        out["no_auth_flag"] = no_auth
        out["strong_auth_flag"] = out["auth_method"].isin(["Biometric", "PIN"]).astype(np.int8)
        out["auth_risk_ord"] = out["auth_method"].map(AUTH_ORD_MAP).fillna(2).astype(np.int8)
        out["total_risk_signals"] = (
            risk_sum
            + out["cvv_retry_count"].astype(np.int8)
            + (out["prior_disputes"] > 0).astype(np.int8)
            + no_auth
        ).astype(np.int8)

        out["vpn_x_ip_mismatch"] = (out["used_vpn"] * out["ip_country_mismatch"]).astype(np.int8)
        out["foreign_x_ip_mismatch"] = (out["is_foreign_transaction"] * out["ip_country_mismatch"]).astype(np.int8)
        out["new_merch_x_bill_ship"] = (out["is_new_merchant"] * out["billing_shipping_mismatch"]).astype(np.int8)
        out["no_auth_x_cvv"] = (no_auth * out["cvv_retry_count"]).astype(np.int8)
        out["scam_x_age"] = (out["is_ai_generated_scam_attempt"] * out["customer_age"]).astype(np.float32)

        out["cvv_x_mrs"] = (out["cvv_retry_count"] * out["merchant_risk_score"]).astype(np.float32)
        out["cvv_x_vel"] = (out["cvv_retry_count"] * out["velocity_score"]).astype(np.float32)
        out["mrs_x_vel"] = (out["merchant_risk_score"] * out["velocity_score"]).astype(np.float32)
        out["risk_sum_x_mrs"] = (risk_sum * out["merchant_risk_score"]).astype(np.float32)
        out["risk_sum_x_vel"] = (risk_sum * out["velocity_score"]).astype(np.float32)
        out["risk_sum_x_cvv"] = (risk_sum * out["cvv_retry_count"]).astype(np.int8)
        out["mrs_plus_vel"] = (out["merchant_risk_score"] + out["velocity_score"]).astype(np.float32)
        out["mrs_minus_vel"] = (out["merchant_risk_score"] - out["velocity_score"]).astype(np.float32)
        out["mrs_div_vel"] = (out["merchant_risk_score"] / (out["velocity_score"] + 1.0)).astype(np.float32)

    return out


def _smoothed_woe_te(
    tr_keys: pd.Series,
    y_tr: np.ndarray,
    other_keys: List[pd.Series],
    smooth_m: float = 30.0,
    inner_splits: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Compute leak-free inner-OOF smoothed centered log-odds (WOE) target encoding via fast bincount."""
    y_f = y_tr.astype(np.float64)

    codes_tr, uniques = pd.factorize(tr_keys, sort=False)
    n_cats = len(uniques)
    cat_index = pd.Index(uniques)

    tr_out = np.zeros(len(tr_keys), dtype=np.float32)
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    for in_tr, in_va in skf.split(np.zeros(len(tr_keys)), y_tr):
        c_in = codes_tr[in_tr]
        valid = c_in >= 0
        c_v = c_in[valid]
        y_v = y_f[in_tr][valid]
        prior_in = float(np.mean(y_v))
        prior_in_lo = float(np.log(prior_in / (1.0 - prior_in)))
        cnt = np.bincount(c_v, minlength=n_cats).astype(np.float64)
        pos_sum = np.bincount(c_v, weights=y_v, minlength=n_cats).astype(np.float64)
        pos = pos_sum + smooth_m * prior_in
        neg = (cnt - pos_sum) + smooth_m * (1.0 - prior_in)
        woe_arr = (np.log(pos / neg) - prior_in_lo).astype(np.float32)

        va_c = codes_tr[in_va]
        tr_out[in_va] = np.where(va_c >= 0, woe_arr[np.maximum(va_c, 0)], 0.0)

    valid_full = codes_tr >= 0
    prior_full = float(np.mean(y_f[valid_full]))
    prior_full_lo = float(np.log(prior_full / (1.0 - prior_full)))
    cnt_full = np.bincount(codes_tr[valid_full], minlength=n_cats).astype(np.float64)
    pos_full = np.bincount(codes_tr[valid_full], weights=y_f[valid_full], minlength=n_cats).astype(np.float64)
    pos_f = pos_full + smooth_m * prior_full
    neg_f = (cnt_full - pos_full) + smooth_m * (1.0 - prior_full)
    woe_full = (np.log(pos_f / neg_f) - prior_full_lo).astype(np.float32)

    others_out = []
    for ok in other_keys:
        idx = cat_index.get_indexer(ok)
        others_out.append(np.where(idx >= 0, woe_full[np.maximum(idx, 0)], 0.0).astype(np.float32))
    return tr_out, others_out


def fit_transform_fold_features(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    X_te: Optional[pd.DataFrame] = None,
    use_group_c: bool = True,
    use_group_d: bool = True,
    use_group_e_freq: bool = True,
    use_group_e_te: bool = True,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Compute strictly fold-fit group aggregations, residuals, frequencies, and inner-OOF TE."""
    tr = X_tr.copy()
    va = X_va.copy()
    te = X_te.copy() if X_te is not None else None
    dfs = [tr, va] + ([te] if te is not None else [])

    # Group C: Within-category statistics (fit on tr only)
    if use_group_c:
        mc_targets = ["amount_usd", "merchant_risk_score", "velocity_score", "hours_since_last_txn"]
        for col in mc_targets:
            grp = tr.groupby("merchant_category", observed=False)[col].agg(["mean", "std"])
            mean_mp = grp["mean"].to_dict()
            std_mp = grp["std"].replace(0, 1.0).fillna(1.0).to_dict()
            for d in dfs:
                m_val = d["merchant_category"].map(mean_mp).astype(np.float32)
                s_val = d["merchant_category"].map(std_mp).astype(np.float32)
                d[f"{col}_z_mc"] = ((d[col] - m_val) / s_val).astype(np.float32)
                d[f"{col}_ratio_mc"] = (d[col] / (m_val + 1e-3)).astype(np.float32)

        for col in ["merchant_risk_score", "velocity_score"]:
            grp = tr.groupby("auth_method", observed=False)[col].agg(["mean", "std"])
            mean_mp = grp["mean"].to_dict()
            std_mp = grp["std"].replace(0, 1.0).fillna(1.0).to_dict()
            for d in dfs:
                m_val = d["auth_method"].map(mean_mp).astype(np.float32)
                s_val = d["auth_method"].map(std_mp).astype(np.float32)
                d[f"{col}_z_am"] = ((d[col] - m_val) / s_val).astype(np.float32)

        mc_ch_key_tr = tr["merchant_category"].astype(str) + "_" + tr["channel"].astype(str)
        mc_ch_means = tr.groupby(mc_ch_key_tr)["amount_usd"].mean().to_dict()
        global_amt = float(tr["amount_usd"].mean())
        for d in dfs:
            k = d["merchant_category"].astype(str) + "_" + d["channel"].astype(str)
            d["amount_ratio_mc_ch"] = (
                d["amount_usd"] / (k.map(mc_ch_means).fillna(global_amt) + 1e-3)
            ).astype(np.float32)

    # Group D: Synthetic residual features (fit on tr only)
    if use_group_d:
        vel_cols = [
            "txn_count_last_24h", "hours_since_last_txn", "cvv_retry_count",
            "is_foreign_transaction", "is_new_merchant", "used_vpn",
            "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
        ]
        if "log_hours" in tr.columns:
            vel_cols += ["log_hours", "inv_hours"]
        ridge_v = Ridge(alpha=5.0)
        ridge_v.fit(tr[vel_cols].astype(np.float32), tr["velocity_score"].astype(np.float32))
        for d in dfs:
            v_hat = ridge_v.predict(d[vel_cols].astype(np.float32))
            d["velocity_expected"] = v_hat.astype(np.float32)
            d["velocity_residual"] = (d["velocity_score"] - v_hat).astype(np.float32)

        mc_dummies_tr = pd.get_dummies(tr["merchant_category"], prefix="mc", dtype=np.float32)
        mrs_extra = ["amount_usd", "is_foreign_transaction", "is_new_merchant"]
        X_mrs_tr = pd.concat([mc_dummies_tr, tr[mrs_extra].astype(np.float32)], axis=1)
        ridge_m = Ridge(alpha=5.0)
        ridge_m.fit(X_mrs_tr, tr["merchant_risk_score"].astype(np.float32))
        for d in dfs:
            mc_d = pd.get_dummies(d["merchant_category"], prefix="mc", dtype=np.float32).reindex(
                columns=mc_dummies_tr.columns, fill_value=0.0
            )
            X_mrs_d = pd.concat([mc_d, d[mrs_extra].astype(np.float32)], axis=1)
            m_hat = ridge_m.predict(X_mrs_d)
            d["mrs_residual"] = (d["merchant_risk_score"] - m_hat).astype(np.float32)

    # Group E1: Frequency encoding (fit on tr only, normalized by len(tr))
    if use_group_e_freq:
        freq_cols = [
            "customer_age", "card_age_months", "merchant_risk_score",
            "velocity_score", "amount_usd", "account_balance_usd",
            "hours_since_last_txn", "distance_from_home_km",
            "merchant_category", "auth_method",
        ]
        n_tr = float(len(tr))
        for col in freq_cols:
            vc = (tr[col].value_counts() / n_tr).to_dict()
            for d in dfs:
                d[f"{col}_freq"] = np.log1p(d[col].map(vc).fillna(0.0).values * 1000.0).astype(np.float32)

    # Group E2: Inner-OOF smoothed log-odds Target Encoding
    if use_group_e_te:
        def _build_te_keys(d: pd.DataFrame) -> Dict[str, pd.Series]:
            age_s = d["customer_age"].astype(str)
            am_s = d["auth_method"].astype(str)
            mc_s = d["merchant_category"].astype(str)
            ch_s = d["channel"].astype(str)
            cvv_s = d["cvv_retry_count"].astype(str)
            mrs_b2 = (np.round(d["merchant_risk_score"] / 2.0) * 2.0).astype(int).astype(str)
            vel_b2 = (np.round(d["velocity_score"] / 2.0) * 2.0).astype(int).astype(str)
            rsum_s = d["risk_flag_sum"].astype(str) if "risk_flag_sum" in d.columns else d[BIN_FLAGS].sum(axis=1).astype(str)
            return {
                "customer_age": d["customer_age"],
                "card_age_months": d["card_age_months"],
                "time_of_day_hour": d["time_of_day_hour"],
                "mrs_bin2": mrs_b2,
                "vel_bin2": vel_b2,
                "am_mc": am_s + "_" + mc_s,
                "am_cvv": am_s + "_" + cvv_s,
                "mc_new": mc_s + "_" + d["is_new_merchant"].astype(str),
                "mc_ch": mc_s + "_" + ch_s,
                "vpn_ip": d["used_vpn"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
                "for_ip": d["is_foreign_transaction"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
                "new_bill": d["is_new_merchant"].astype(str) + "_" + d["billing_shipping_mismatch"].astype(str),
                "age_scam": age_s + "_" + d["is_ai_generated_scam_attempt"].astype(str),
                "am_cvv_rsum": am_s + "_" + cvv_s + "_" + rsum_s,
            }

        keys_tr = _build_te_keys(tr)
        keys_va = _build_te_keys(va)
        keys_te = _build_te_keys(te) if te is not None else None
        for name in keys_tr:
            others = [keys_va[name]] + ([keys_te[name]] if keys_te is not None else [])
            tr_te, others_te = _smoothed_woe_te(
                keys_tr[name], y_tr, others, smooth_m=30.0, inner_splits=5, seed=seed
            )
            tr[f"te_{name}"] = tr_te
            va[f"te_{name}"] = others_te[0]
            if te is not None:
                te[f"te_{name}"] = others_te[1]

    return tr, va, te


def _fit_quantile_edges(arr: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute strictly fold-fit internal quantile bin edges."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.unique(np.quantile(arr, qs))


def build_item4_fold_features(
    X_tr_raw: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_raw: pd.DataFrame,
    X_te_raw: Optional[pd.DataFrame] = None,
    variant: str = "raw_e2",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Build disciplined float32/int8 fold-pure feature sets for Item 4 ablations.

    Variants:
      - 'raw': 24 raw features
      - 'raw_e2': 24 raw + 14 E2 inner-OOF WOE TEs (38 cols)
      - 'sel_rich_te': selective domain flags + category z-scores + freq + 20 rich TEs (57 cols)
      - 'targeted_2way': curated additive signals + targeted 2-way binned pairwise WOE TEs (~55 cols)
    """
    tr = X_tr_raw.copy()
    va = X_va_raw.copy()
    te = X_te_raw.copy() if X_te_raw is not None else None
    dfs = [tr, va] + ([te] if te is not None else [])

    for d in dfs:
        for c in BIN_FLAGS:
            d[c] = d[c].astype(np.int8)
        for c in d.columns:
            if c not in RAW_CAT_COLS and c not in BIN_FLAGS:
                if pd.api.types.is_float_dtype(d[c]):
                    d[c] = d[c].astype(np.float32)

    if variant == "raw":
        return tr, va, te

    if variant == "raw_e2":
        return fit_transform_fold_features(
            tr, y_tr, va, te,
            use_group_c=False, use_group_d=False, use_group_e_freq=False, use_group_e_te=True,
            seed=seed,
        )

    if variant == "sel_rich_te":
        for d in dfs:
            d["risk_flag_sum"] = d[BIN_FLAGS].sum(axis=1).astype(np.int8)
            d["is_velocity_zero"] = (d["velocity_score"] == 0).astype(np.int8)
            d["is_mrs_below_13_1"] = (d["merchant_risk_score"] < 13.1).astype(np.int8)
            d["no_auth_flag"] = (d["auth_method"] == "No Authentication").astype(np.int8)
            d["total_risk_signals"] = (
                d["risk_flag_sum"] + d["cvv_retry_count"].astype(np.int8) + d["no_auth_flag"]
            ).astype(np.int8)
            d["amount_to_balance"] = (d["amount_usd"] / (d["account_balance_usd"] + 1.0)).astype(np.float32)

        for col in ("merchant_risk_score", "amount_usd"):
            grp = tr.groupby("merchant_category", observed=False)[col].agg(["mean", "std"])
            m_mp = grp["mean"].to_dict()
            s_mp = grp["std"].replace(0, 1.0).fillna(1.0).to_dict()
            for d in dfs:
                d[f"{col}_z_mc"] = (
                    (d[col] - d["merchant_category"].map(m_mp)) / d["merchant_category"].map(s_mp)
                ).astype(np.float32)

        n_tr = float(len(tr))
        for col in ("customer_age", "card_age_months", "merchant_risk_score", "velocity_score", "account_balance_usd"):
            vc = (tr[col].value_counts() / n_tr).to_dict()
            for d in dfs:
                d[f"{col}_freq"] = np.log1p(d[col].map(vc).fillna(0.0).values * 1000.0).astype(np.float32)

        def _rich_keys(d: pd.DataFrame) -> Dict[str, pd.Series]:
            am_s = d["auth_method"].astype(str)
            mc_s = d["merchant_category"].astype(str)
            ch_s = d["channel"].astype(str)
            cvv_s = d["cvv_retry_count"].astype(str)
            age_s = d["customer_age"].astype(str)
            rsum_s = d["risk_flag_sum"].astype(str)
            return {
                "customer_age": d["customer_age"],
                "card_age_months": d["card_age_months"],
                "time_of_day_hour": d["time_of_day_hour"],
                "day_of_week": d["day_of_week"],
                "prior_disputes": d["prior_disputes"],
                "txn_count_last_24h": d["txn_count_last_24h"],
                "mrs_exact": d["merchant_risk_score"],
                "vel_exact": d["velocity_score"],
                "hrs_r1": np.round(d["hours_since_last_txn"], 1),
                "amt_r0": np.round(d["amount_usd"], 0),
                "am_mc": am_s + "_" + mc_s,
                "am_cvv": am_s + "_" + cvv_s,
                "mc_new": mc_s + "_" + d["is_new_merchant"].astype(str),
                "mc_ch": mc_s + "_" + ch_s,
                "vpn_ip": d["used_vpn"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
                "for_ip": d["is_foreign_transaction"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
                "new_bill": d["is_new_merchant"].astype(str) + "_" + d["billing_shipping_mismatch"].astype(str),
                "age_scam": age_s + "_" + d["is_ai_generated_scam_attempt"].astype(str),
                "age_am": age_s + "_" + am_s,
                "am_cvv_rsum": am_s + "_" + cvv_s + "_" + rsum_s,
            }

        k_tr = _rich_keys(tr)
        k_va = _rich_keys(va)
        k_te = _rich_keys(te) if te is not None else None
        for name in k_tr:
            others = [k_va[name]] + ([k_te[name]] if k_te is not None else [])
            tr_te, others_te = _smoothed_woe_te(k_tr[name], y_tr, others, smooth_m=25.0, inner_splits=5, seed=seed)
            tr[f"te_{name}"] = tr_te
            va[f"te_{name}"] = others_te[0]
            if te is not None:
                te[f"te_{name}"] = others_te[1]
        return tr, va, te

    if variant == "targeted_2way":
        # Clean high-signal numeric interactions & cutoffs
        for d in dfs:
            d["risk_flag_sum"] = d[BIN_FLAGS].sum(axis=1).astype(np.int8)
            d["no_auth_flag"] = (d["auth_method"] == "No Authentication").astype(np.int8)
            d["total_risk_signals"] = (
                d["risk_flag_sum"] + d["cvv_retry_count"].astype(np.int8) + d["no_auth_flag"]
            ).astype(np.int8)
            d["is_velocity_zero"] = (d["velocity_score"] == 0).astype(np.int8)
            d["is_mrs_below_13_1"] = (d["merchant_risk_score"] < 13.1).astype(np.int8)
            d["amount_to_balance"] = (d["amount_usd"] / (d["account_balance_usd"] + 1.0)).astype(np.float32)
            d["mrs_x_vel"] = (d["merchant_risk_score"] * d["velocity_score"]).astype(np.float32)
            d["mrs_div_vel"] = (d["merchant_risk_score"] / (d["velocity_score"] + 1.0)).astype(np.float32)

        for col in ("merchant_risk_score", "amount_usd"):
            grp = tr.groupby("merchant_category", observed=False)[col].agg(["mean", "std"])
            m_mp = grp["mean"].to_dict()
            s_mp = grp["std"].replace(0, 1.0).fillna(1.0).to_dict()
            for d in dfs:
                d[f"{col}_z_mc"] = (
                    (d[col] - d["merchant_category"].map(m_mp)) / d["merchant_category"].map(s_mp)
                ).astype(np.float32)

        vel_cols = [
            "txn_count_last_24h", "hours_since_last_txn", "cvv_retry_count",
            "is_foreign_transaction", "is_new_merchant", "used_vpn",
            "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
        ]
        ridge_v = Ridge(alpha=5.0)
        ridge_v.fit(tr[vel_cols].astype(np.float32), tr["velocity_score"].astype(np.float32))
        for d in dfs:
            d["velocity_residual"] = (
                d["velocity_score"] - ridge_v.predict(d[vel_cols].astype(np.float32))
            ).astype(np.float32)

        # Strictly fold-fit quantile edges for 2-way binned pairwise WOE TEs
        mrs_edges = _fit_quantile_edges(tr["merchant_risk_score"].values, 10)
        vel_edges = _fit_quantile_edges(tr["velocity_score"].values, 10)
        age_edges = _fit_quantile_edges(tr["customer_age"].values, 6)
        hrs_edges = _fit_quantile_edges(tr["hours_since_last_txn"].values, 6)
        amt_edges = _fit_quantile_edges(tr["amount_usd"].values, 5)

        def _t2w_keys(d: pd.DataFrame) -> Dict[str, pd.Series]:
            am_s = d["auth_method"].astype(str)
            mc_s = d["merchant_category"].astype(str)
            cvv_s = d["cvv_retry_count"].astype(str)
            age_s = d["customer_age"].astype(str)
            rsum_s = d["risk_flag_sum"].astype(str)

            mrs_b2 = (np.round(d["merchant_risk_score"] / 2.0) * 2.0).astype(int).astype(str)
            vel_b2 = (np.round(d["velocity_score"] / 2.0) * 2.0).astype(int).astype(str)
            mrs10 = pd.Series(np.searchsorted(mrs_edges, d["merchant_risk_score"].values), index=d.index).astype(str)
            vel10 = pd.Series(np.searchsorted(vel_edges, d["velocity_score"].values), index=d.index).astype(str)
            age6 = pd.Series(np.searchsorted(age_edges, d["customer_age"].values), index=d.index).astype(str)
            hrs6 = pd.Series(np.searchsorted(hrs_edges, d["hours_since_last_txn"].values), index=d.index).astype(str)
            amt5 = pd.Series(np.searchsorted(amt_edges, d["amount_usd"].values), index=d.index).astype(str)

            return {
                # Proven 1D/categorical TEs
                "customer_age": d["customer_age"],
                "mrs_bin2": mrs_b2,
                "vel_bin2": vel_b2,
                "am_mc": am_s + "_" + mc_s,
                "am_cvv": am_s + "_" + cvv_s,
                "mc_new": mc_s + "_" + d["is_new_merchant"].astype(str),
                "vpn_ip": d["used_vpn"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
                "for_ip": d["is_foreign_transaction"].astype(str) + "_" + d["ip_country_mismatch"].astype(str),
                "new_bill": d["is_new_merchant"].astype(str) + "_" + d["billing_shipping_mismatch"].astype(str),
                "age_scam": age_s + "_" + d["is_ai_generated_scam_attempt"].astype(str),
                "am_cvv_rsum": am_s + "_" + cvv_s + "_" + rsum_s,
                # Targeted 2-way binned interaction TEs
                "mrs10_vel10": mrs10 + "_" + vel10,
                "mrs10_age6": mrs10 + "_" + age6,
                "vel10_age6": vel10 + "_" + age6,
                "mrs10_am": mrs10 + "_" + am_s,
                "vel10_am": vel10 + "_" + am_s,
                "mrs10_cvv": mrs10 + "_" + cvv_s,
                "vel10_cvv": vel10 + "_" + cvv_s,
                "mrs10_rsum": mrs10 + "_" + rsum_s,
                "vel10_hrs6": vel10 + "_" + hrs6,
                "mc_amt5": mc_s + "_" + amt5,
            }

        k_tr = _t2w_keys(tr)
        k_va = _t2w_keys(va)
        k_te = _t2w_keys(te) if te is not None else None
        for name in k_tr:
            others = [k_va[name]] + ([k_te[name]] if k_te is not None else [])
            tr_te, others_te = _smoothed_woe_te(k_tr[name], y_tr, others, smooth_m=30.0, inner_splits=5, seed=seed)
            tr[f"te_{name}"] = tr_te
            va[f"te_{name}"] = others_te[0]
            if te is not None:
                te[f"te_{name}"] = others_te[1]
        return tr, va, te

    raise ValueError(f"Unknown Item 4 feature variant: {variant}")
