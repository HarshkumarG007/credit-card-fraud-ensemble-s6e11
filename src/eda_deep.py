from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

DATA_DIR = Path("playground-series-s6e11")
OUT_DIR = Path("reports")


def quantile_profile(df: pd.DataFrame, col: str, target: str = "is_fraud", q: int = 10) -> pd.DataFrame:
    s = df[col]
    try:
        bins = pd.qcut(s, q=q, duplicates="drop")
    except Exception:
        bins = pd.cut(s, bins=q)
    grp = df.groupby(bins, observed=True)[target].agg(["count", "sum", "mean"])
    grp["fraud_pct"] = (grp["mean"] * 100).round(3)
    return grp


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["is_fraud"].astype(int).values
    features = [c for c in test.columns if c != "id"]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]

    print("=== 1. QUANTILE FRAUD-RATE PROFILES ===")
    cont_cols = [
        "merchant_risk_score", "velocity_score", "customer_age",
        "hours_since_last_txn", "amount_usd", "distance_from_home_km",
        "account_balance_usd", "card_age_months"
    ]
    for c in cont_cols:
        print(f"\n[{c}] (12-quantile fraud profile):")
        print(quantile_profile(train, c, q=12).to_string())

    print("\n=== 2. CATEGORICAL × CONTINUOUS RELATIONSHIPS ===")
    print("\n[merchant_risk_score by merchant_category]:")
    print(train.groupby("merchant_category")["merchant_risk_score"].agg(["count", "mean", "std", "min", "median", "max"]).sort_values("mean", ascending=False).to_string())

    print("\n[amount_usd by merchant_category]:")
    print(train.groupby("merchant_category")["amount_usd"].agg(["count", "mean", "median", "std"]).sort_values("mean", ascending=False).to_string())

    print("\n[auth_method × channel crosstab (counts & fraud%)]:")
    ct_cnt = pd.crosstab(train["auth_method"], train["channel"])
    ct_fr = (pd.crosstab(train["auth_method"], train["channel"], values=train["is_fraud"], aggfunc="mean") * 100).round(3)
    print("Counts:\n", ct_cnt.to_string())
    print("Fraud %:\n", ct_fr.to_string())

    print("\n[channel × device_type fraud %]:")
    ct_cd = (pd.crosstab(train["channel"], train["device_type"], values=train["is_fraud"], aggfunc="mean") * 100).round(3)
    print(ct_cd.to_string())

    print("\n=== 3. SYNTHETIC FEATURE DEPENDENCY PROBES ===")
    # Can velocity_score be predicted from txn_count_last_24h, hours_since_last_txn, etc.?
    reg_cols = [c for c in num_cols if c != "velocity_score"]
    X_v = train[reg_cols].astype(float)
    r = Ridge(alpha=1.0).fit(X_v, train["velocity_score"])
    v_pred = r.predict(X_v)
    r2_v = 1 - np.var(train["velocity_score"] - v_pred) / np.var(train["velocity_score"])
    print(f"Linear R^2 predicting velocity_score from other numeric cols: {r2_v:.4f}")
    coefs = pd.Series(r.coef_, index=reg_cols).sort_values(key=abs, ascending=False)
    print("Top Ridge coefs for velocity_score:\n", coefs.head(6).to_string())

    # Can merchant_risk_score be predicted from merchant_category + amount_usd + others?
    X_m = pd.get_dummies(train[["merchant_category", "amount_usd", "is_foreign_transaction", "is_new_merchant"]], drop_first=False).astype(float)
    r_m = Ridge(alpha=1.0).fit(X_m, train["merchant_risk_score"])
    m_pred = r_m.predict(X_m)
    r2_m = 1 - np.var(train["merchant_risk_score"] - m_pred) / np.var(train["merchant_risk_score"])
    print(f"Linear R^2 predicting merchant_risk_score from category+amount+flags: {r2_m:.4f}")

    print("\n=== 4. ZERO-FRAUD ZONE & TAIL THRESHOLD PROBE ===")
    for col in ["merchant_risk_score", "velocity_score", "amount_usd", "customer_age", "hours_since_last_txn", "distance_from_home_km"]:
        # check 5% tails and zero-fraud thresholds
        vals = train[col].values
        order = np.argsort(vals)
        y_ord = y[order]
        v_ord = vals[order]
        cum_pos_low = np.cumsum(y_ord)
        idx_first_pos = int(np.argmax(cum_pos_low > 0))
        cum_pos_high = np.cumsum(y_ord[::-1])
        idx_last_pos = len(y_ord) - 1 - int(np.argmax(cum_pos_high > 0))
        print(f"  {col}: first_fraud_at={v_ord[idx_first_pos]} (rows below={idx_first_pos}), last_fraud_at={v_ord[idx_last_pos]} (rows above={len(y_ord)-1-idx_last_pos})")

    # Check specific zero-fraud categorical/numeric slices
    print("\nChecking combinations with 0 fraud and count >= 500:")
    zero_slices = []
    for c1 in ["auth_method", "merchant_category", "cvv_retry_count", "txn_count_last_24h", "prior_disputes"]:
        g = train.groupby(c1)["is_fraud"].agg(["count", "sum", "mean"])
        z = g[(g["sum"] == 0) & (g["count"] >= 100)]
        if len(z):
            print(f"  1D zero-fraud in {c1}:\n{z}")
    # Check 2D combinations
    risk_sum = train[["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]].sum(axis=1)
    train["_risk_sum"] = risk_sum
    g2 = train.groupby(["_risk_sum", "cvv_retry_count", "auth_method"])["is_fraud"].agg(["count", "sum", "mean"])
    print("\nTop lowest-fraud (risk_sum, cvv_retry, auth_method) slices with count>=1000:")
    print(g2[g2["count"] >= 1000].sort_values("mean").head(15).to_string())
    print("\nTop highest-fraud (risk_sum, cvv_retry, auth_method) slices with count>=100:")
    print(g2[g2["count"] >= 100].sort_values("mean", ascending=False).head(15).to_string())

    print("\n=== 5. PURE LINEAR / LOGISTIC BASELINE PROBE (FOLD 0) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(train[features], y))
    num_f = [c for c in num_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_f),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500, C=1.0))])
    lr.fit(train[features].iloc[tr_idx], y[tr_idx])
    lr_pred = lr.predict_proba(train[features].iloc[va_idx])[:, 1]
    print(f"Fold-0 raw LogisticRegression AUC: {roc_auc_score(y[va_idx], lr_pred):.6f}")

    # Log-odds coefficients
    feat_names = pre.named_transformers_["num"].get_feature_names_out(num_f).tolist() + pre.named_transformers_["cat"].get_feature_names_out(cat_cols).tolist()
    lr_coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=feat_names).sort_values(key=abs, ascending=False)
    print("Top LogisticRegression standardized coefficients:\n", lr_coefs.head(25).to_string())

    # Plot 4 deeper insights
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, col in zip(axes.flat, ["merchant_risk_score", "velocity_score", "customer_age", "amount_usd"]):
        prof = quantile_profile(train, col, q=15)
        x_labels = [f"{iv.left:.1f}-{iv.right:.1f}" for iv in prof.index]
        ax.plot(range(len(prof)), prof["fraud_pct"], marker="o", linewidth=2, color="#1d4ed8")
        ax.set_title(f"Fraud Rate (%) across 15 Quantiles of {col}")
        ax.set_xticks(range(len(prof)))
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Fraud Rate (%)")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_quantiles.png", dpi=150)
    plt.close()
    print("\nSaved reports/eda_quantiles.png")


if __name__ == "__main__":
    main()
