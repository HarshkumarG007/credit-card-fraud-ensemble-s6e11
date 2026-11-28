from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore")

DATA_DIR = Path("playground-series-s6e11")


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].astype(int).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]

    print("=== 1. EXACT CUSTOMER_AGE FRAUD PROFILE ===")
    age_tbl = train.groupby("customer_age")["is_fraud"].agg(["count", "sum", "mean"])
    age_tbl["fraud_pct"] = (age_tbl["mean"] * 100).round(3)
    # Print compactly in ranges/every age
    for age, row in age_tbl.iterrows():
        print(f"age={age:2d}: n={int(row['count']):5d}, pos={int(row['sum']):4d}, rate={row['fraud_pct']:6.3f}%")

    print("\n=== 2. EXACT VELOCITY_SCORE & MERCHANT_RISK_SCORE FINE BINS ===")
    for col in ["merchant_risk_score", "velocity_score"]:
        bins = np.linspace(train[col].min(), train[col].max(), 21)
        grp = train.groupby(pd.cut(train[col], bins=bins, include_lowest=True), observed=True)["is_fraud"].agg(["count", "sum", "mean"])
        grp["fraud_pct"] = (grp["mean"] * 100).round(3)
        print(f"\n[{col} uniform 20 bins]:")
        print(grp.to_string())

    print("\n=== 3. SHALLOW DECISION TREE RULES (max_depth=4) ===")
    X_enc = pd.get_dummies(train[features], columns=cat_cols, drop_first=False).astype(np.float32)
    dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=500, class_weight="balanced", random_state=42)
    dt.fit(X_enc, y)
    print(export_text(dt, feature_names=list(X_enc.columns), decimals=3))

    print("\n=== 4. NON-LINEARITY DIAGNOSTIC: LGBM vs LOGISTIC REGRESSION (FOLD 0) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(train[features], y))

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    lr = Pipeline_lr = None
    X_tr_lr = pre.fit_transform(train[features].iloc[tr_idx])
    X_va_lr = pre.transform(train[features].iloc[va_idx])
    clf_lr = LogisticRegression(max_iter=500, C=1.0).fit(X_tr_lr, y[tr_idx])
    p_lr = clf_lr.predict_proba(X_va_lr)[:, 1]

    X_lgb = train[features].copy()
    for c in cat_cols:
        X_lgb[c] = X_lgb[c].astype("category")
    clf_lgb = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=31, n_jobs=-1, random_state=42, verbose=-1
    )
    clf_lgb.fit(
        X_lgb.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_lgb.iloc[va_idx], y[va_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    p_lgb = clf_lgb.predict_proba(X_lgb.iloc[va_idx])[:, 1]

    print(f"LR AUC  : {roc_auc_score(y[va_idx], p_lr):.6f}")
    print(f"LGB AUC : {roc_auc_score(y[va_idx], p_lgb):.6f}")
    for w in [0.1, 0.2, 0.3, 0.5]:
        print(f"Blend ({1-w:.1f} LGB + {w:.1f} LR prob) AUC: {roc_auc_score(y[va_idx], (1-w)*p_lgb + w*p_lr):.6f}")
    # Log-odds blend
    from scipy.special import logit, expit
    lo_lgb = logit(np.clip(p_lgb, 1e-7, 1 - 1e-7))
    lo_lr = logit(np.clip(p_lr, 1e-7, 1 - 1e-7))
    for w in [0.1, 0.2, 0.3, 0.5]:
        print(f"Logit blend ({1-w:.1f} LGB + {w:.1f} LR) AUC: {roc_auc_score(y[va_idx], expit((1-w)*lo_lgb + w*lo_lr)):.6f}")

    # Inspect where p_lgb and p_lr disagree most
    va_df = train.iloc[va_idx].copy()
    va_df["p_lr"] = p_lr
    va_df["p_lgb"] = p_lgb
    va_df["diff_lo"] = lo_lgb - lo_lr
    print("\nTop 10 rows where LGBM >> LR (positive diff_lo):")
    cols_show = ["amount_usd", "merchant_risk_score", "velocity_score", "customer_age", "cvv_retry_count",
                 "auth_method", "merchant_category", "hours_since_last_txn", "is_fraud", "p_lr", "p_lgb"]
    print(va_df.sort_values("diff_lo", ascending=False)[cols_show].head(10).to_string(index=False))
    print("\nTop 10 rows where LR >> LGBM (negative diff_lo):")
    print(va_df.sort_values("diff_lo", ascending=True)[cols_show].head(10).to_string(index=False))

    # Check pair interactions lift vs independent additive log-odds
    print("\n=== 5. PAIRWISE INTERACTION LIFT CHECK (on binary/cat pairs) ===")
    pairs = [
        ("merchant_category", "amount_usd_gt50"),
        ("is_foreign_transaction", "ip_country_mismatch"),
        ("used_vpn", "ip_country_mismatch"),
        ("is_new_merchant", "billing_shipping_mismatch"),
        ("auth_method", "cvv_retry_count"),
        ("is_ai_generated_scam_attempt", "customer_age_ge60"),
    ]
    train["amount_usd_gt50"] = (train["amount_usd"] > 50).astype(int)
    train["customer_age_ge60"] = (train["customer_age"] >= 60).astype(int)
    for a, b in pairs:
        tbl = train.groupby([a, b])["is_fraud"].agg(["count", "mean"])
        tbl["fraud_pct"] = (tbl["mean"] * 100).round(3)
        print(f"\n[{a} x {b}]:")
        print(tbl.to_string())


if __name__ == "__main__":
    main()
