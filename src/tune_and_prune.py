from pathlib import Path
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler, KBinsDiscretizer

from features import BIN_FLAGS, RAW_CAT_COLS, _smoothed_woe_te, add_row_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("playground-series-s6e11")


def build_selective_features(
    X_tr_raw: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_raw: pd.DataFrame,
    seed: int = 42,
    use_selective_fe: bool = True,
    use_rich_te: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = X_tr_raw.copy()
    va = X_va_raw.copy()

    for c in BIN_FLAGS:
        tr[c] = tr[c].astype(np.int8)
        va[c] = va[c].astype(np.int8)

    if use_selective_fe:
        for d in (tr, va):
            d["risk_flag_sum"] = d[BIN_FLAGS].sum(axis=1).astype(np.int8)
            d["is_velocity_zero"] = (d["velocity_score"] == 0).astype(np.int8)
            d["is_mrs_below_13_1"] = (d["merchant_risk_score"] < 13.1).astype(np.int8)
            d["no_auth_flag"] = (d["auth_method"] == "No Authentication").astype(np.int8)
            d["total_risk_signals"] = (
                d["risk_flag_sum"] + d["cvv_retry_count"].astype(np.int8) + d["no_auth_flag"]
            ).astype(np.int8)
            d["amount_to_balance"] = (d["amount_usd"] / (d["account_balance_usd"] + 1.0)).astype(np.float32)

        # Within merchant_category z-score of merchant_risk_score and amount_usd
        for col in ("merchant_risk_score", "amount_usd"):
            grp = tr.groupby("merchant_category", observed=False)[col].agg(["mean", "std"])
            m_mp = grp["mean"].to_dict()
            s_mp = grp["std"].replace(0, 1.0).fillna(1.0).to_dict()
            for d in (tr, va):
                d[f"{col}_z_mc"] = ((d[col] - d["merchant_category"].map(m_mp)) / d["merchant_category"].map(s_mp)).astype(np.float32)

        # Frequency encoding for top discrete/multimodal columns
        n_tr = float(len(tr))
        for col in ("customer_age", "card_age_months", "merchant_risk_score", "velocity_score", "account_balance_usd"):
            vc = (tr[col].value_counts() / n_tr).to_dict()
            for d in (tr, va):
                d[f"{col}_freq"] = np.log1p(d[col].map(vc).fillna(0.0).values * 1000.0).astype(np.float32)

    if use_rich_te:
        def _keys(d: pd.DataFrame) -> dict[str, pd.Series]:
            am_s = d["auth_method"].astype(str)
            mc_s = d["merchant_category"].astype(str)
            ch_s = d["channel"].astype(str)
            cvv_s = d["cvv_retry_count"].astype(str)
            age_s = d["customer_age"].astype(str)
            rsum_s = d[BIN_FLAGS].sum(axis=1).astype(str)
            return {
                # Exact discrete modes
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
                # Key 2-way & 3-way interactions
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

        k_tr = _keys(tr)
        k_va = _keys(va)
        for name in k_tr:
            tr_te, [va_te] = _smoothed_woe_te(k_tr[name], y_tr, [k_va[name]], smooth_m=25.0, inner_splits=5, seed=seed)
            tr[f"te_{name}"] = tr_te
            va[f"te_{name}"] = va_te

    return tr, va


def eval_lgb_fold0(name: str, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, params: dict) -> float:
    t0 = time.time()
    Xt = X_tr.copy()
    Xv = X_va.copy()
    for c in RAW_CAT_COLS:
        Xt[c] = Xt[c].astype("category")
        Xv[c] = Xv[c].astype("category")
    m = lgb.LGBMClassifier(**params)
    m.fit(Xt, y_tr, eval_set=[(Xv, y_va)], callbacks=[lgb.early_stopping(120, verbose=False)])
    p = m.predict_proba(Xv)[:, 1]
    auc = roc_auc_score(y_va, p)
    print(f"[{name:34s}] cols={Xt.shape[1]:2d} | Fold0 AUC={auc:.6f} | iter={m.best_iteration_:4d} | {time.time()-t0:.1f}s", flush=True)
    return float(auc)


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].astype(np.int32).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    X_raw = train[features].copy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(X_raw, y))
    X_tr0, y_tr0 = X_raw.iloc[tr_idx], y[tr_idx]
    X_va0, y_va0 = X_raw.iloc[va_idx], y[va_idx]

    base_raw = dict(
        objective="binary", metric="auc", n_estimators=8000, learning_rate=0.03,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=10.0,
        n_jobs=-1, random_state=42, verbose=-1,
    )

    print("=== 1. ULTRA-SHALLOW DEPTH SWEEP ON RAW FEATURES (FOLD 0) ===", flush=True)
    for nl, mcs in [(2, 200), (3, 200), (4, 150), (5, 150), (6, 150)]:
        eval_lgb_fold0(f"raw_leaves{nl}_mcs{mcs}", X_tr0, y_tr0, X_va0, y_va0, {**base_raw, "num_leaves": nl, "min_child_samples": mcs})

    print("\n=== 2. SELECTIVE FE + RICH OOF WOE TE ON BEST SHALLOW TREES (FOLD 0) ===", flush=True)
    X_tr_te, X_va_te = build_selective_features(X_tr0, y_tr0, X_va0, use_selective_fe=False, use_rich_te=True)
    X_tr_both, X_va_both = build_selective_features(X_tr0, y_tr0, X_va0, use_selective_fe=True, use_rich_te=True)
    for nl, mcs in [(3, 200), (4, 150), (5, 150)]:
        eval_lgb_fold0(f"richTE_leaves{nl}", X_tr_te, y_tr0, X_va_te, y_va0, {**base_raw, "num_leaves": nl, "min_child_samples": mcs})
        eval_lgb_fold0(f"selFE+richTE_leaves{nl}", X_tr_both, y_tr0, X_va_both, y_va0, {**base_raw, "num_leaves": nl, "min_child_samples": mcs})

    print("\n=== 3. SPLINE + OHE + RICH TE LOGISTIC GAM PROBE (FOLD 0) ===", flush=True)
    t0 = time.time()
    num_cont = [c for c in features if c not in RAW_CAT_COLS and c not in BIN_FLAGS and X_raw[c].nunique() > 10]
    te_cols = [c for c in X_tr_both.columns if c.startswith("te_")]
    other_num = [c for c in X_tr_both.columns if c not in RAW_CAT_COLS and c not in num_cont and c not in te_cols]
    ohe_cols = RAW_CAT_COLS + ["customer_age", "cvv_retry_count", "prior_disputes", "txn_count_last_24h", "day_of_week", "time_of_day_hour"]
    cont_spline_cols = ["merchant_risk_score", "velocity_score", "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "card_age_months"]

    pre_gam = ColumnTransformer([
        ("spline", SplineTransformer(n_knots=12, degree=3, knots="quantile"), cont_spline_cols),
        ("te_std", StandardScaler(), te_cols + other_num),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20), ohe_cols),
    ])
    X_tr_gam = pre_gam.fit_transform(X_tr_both)
    X_va_gam = pre_gam.transform(X_va_both)
    lr_gam = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs")
    lr_gam.fit(X_tr_gam, y_tr0)
    p_gam = lr_gam.predict_proba(X_va_gam)[:, 1]
    print(f"[Spline_GAM_LR (C=0.5)            ] dim={X_tr_gam.shape[1]:3d} | Fold0 AUC={roc_auc_score(y_va0, p_gam):.6f} | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
