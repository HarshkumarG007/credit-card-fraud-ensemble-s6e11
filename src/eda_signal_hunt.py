from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler
from sklearn.compose import ColumnTransformer
import xgboost as xgb

warnings.filterwarnings("ignore")

DATA_DIR = Path("playground-series-s6e11")


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["is_fraud"].astype(int).values
    features = [c for c in test.columns if c != "id"]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]

    # 1. ID lag autocorrelation & test adjacency check
    print("=== 1. ID AUTOCORRELATION & KEY UNIQUENESS CHECK ===")
    print("is_fraud lag-1 autocorr:", pd.Series(y).autocorr(lag=1))
    print("amount_usd lag-1 autocorr:", train["amount_usd"].autocorr(lag=1))
    print("customer_age lag-1 autocorr:", train["customer_age"].autocorr(lag=1))
    for cols in [
        ["customer_age", "card_age_months"],
        ["customer_age", "card_age_months", "card_type"],
        ["customer_age", "card_age_months", "card_type", "account_balance_usd"],
        ["account_balance_usd"],
    ]:
        nuniq = train[cols].drop_duplicates().shape[0]
        print(f"Unique tuples {cols}: {nuniq} / {len(train)} (ratio={nuniq/len(train):.4f})")

    # 2. Check if merchant_risk_score / velocity_score exact values have spikes
    for col in ["merchant_risk_score", "velocity_score", "card_age_months", "time_of_day_hour"]:
        g = train.groupby(col)["is_fraud"].agg(["count", "mean"])
        g_big = g[g["count"] >= 500]
        print(f"[{col}] values with n>=500: {len(g_big)}, fraud min={g_big['mean'].min():.4f}, max={g_big['mean'].max():.4f}")

    # 3. Fold-0 model family comparison on raw features
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(train[features], y))
    y_tr, y_va = y[tr_idx], y[va_idx]

    # 3a. LightGBM tuned shallow vs deeper
    X_lgb = train[features].copy()
    for c in cat_cols:
        X_lgb[c] = X_lgb[c].astype("category")
    for cfg_name, params in [
        ("LGB_leaves15_lr03", dict(num_leaves=15, learning_rate=0.03, min_child_samples=50, colsample_bytree=0.8, subsample=0.8, subsample_freq=1)),
        ("LGB_leaves7_lr05", dict(num_leaves=7, learning_rate=0.05, min_child_samples=100, colsample_bytree=0.7)),
        ("LGB_leaves63_reg", dict(num_leaves=63, learning_rate=0.03, min_child_samples=100, reg_alpha=1.0, reg_lambda=5.0, colsample_bytree=0.7)),
        ("LGB_age_cat", dict(num_leaves=15, learning_rate=0.03, min_child_samples=50, colsample_bytree=0.8)),
    ]:
        X_cur = X_lgb.copy()
        if cfg_name == "LGB_age_cat":
            X_cur["customer_age_cat"] = X_cur["customer_age"].astype("category")
            X_cur["card_age_cat"] = X_cur["card_age_months"].astype("category")
        m = lgb.LGBMClassifier(n_estimators=4000, n_jobs=-1, random_state=42, verbose=-1, **params)
        m.fit(X_cur.iloc[tr_idx], y_tr, eval_set=[(X_cur.iloc[va_idx], y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
        p = m.predict_proba(X_cur.iloc[va_idx])[:, 1]
        print(f"{cfg_name:22s}: AUC={roc_auc_score(y_va, p):.6f} (iter={m.best_iteration_})")

    # 3b. XGBoost GPU
    X_xgb = X_lgb.copy()
    m_xgb = xgb.XGBClassifier(
        n_estimators=4000, learning_rate=0.03, max_depth=4, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
        tree_method="hist", device="cuda", enable_categorical=True, eval_metric="auc",
        early_stopping_rounds=80, random_state=42,
    )
    m_xgb.fit(X_xgb.iloc[tr_idx], y_tr, eval_set=[(X_xgb.iloc[va_idx], y_va)], verbose=False)
    p_xgb = m_xgb.predict_proba(X_xgb.iloc[va_idx])[:, 1]
    print(f"{'XGB_GPU_depth4':22s}: AUC={roc_auc_score(y_va, p_xgb):.6f} (iter={m_xgb.best_iteration})")

    # 3c. CatBoost GPU (numeric + categorical as str)
    X_cb = train[features].copy()
    for c in cat_cols:
        X_cb[c] = X_cb[c].astype(str)
    m_cb = CatBoostClassifier(
        iterations=4000, learning_rate=0.05, depth=6, eval_metric="AUC",
        task_type="GPU", random_seed=42, early_stopping_rounds=100, verbose=0,
    )
    m_cb.fit(X_cb.iloc[tr_idx], y_tr, cat_features=cat_cols, eval_set=(X_cb.iloc[va_idx], y_va))
    p_cb = m_cb.predict_proba(X_cb.iloc[va_idx])[:, 1]
    print(f"{'CatBoost_GPU_d6':22s}: AUC={roc_auc_score(y_va, p_cb):.6f} (iter={m_cb.get_best_iteration()})")

    # 3d. Sklearn MLP on Quantile/Standardized + OHE
    pre = ColumnTransformer([
        ("num", StandardScaler(), [c for c in num_cols]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    X_tr_mlp = pre.fit_transform(train[features].iloc[tr_idx])
    X_va_mlp = pre.transform(train[features].iloc[va_idx])
    m_mlp = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, batch_size=2048,
                          learning_rate_init=1e-3, max_iter=25, early_stopping=True,
                          n_iter_no_change=5, random_state=42)
    m_mlp.fit(X_tr_mlp, y_tr)
    p_mlp = m_mlp.predict_proba(X_va_mlp)[:, 1]
    print(f"{'Sklearn_MLP_128_64':22s}: AUC={roc_auc_score(y_va, p_mlp):.6f}")

    # Blend check
    from scipy.special import logit, expit
    def lgt(p):
        return logit(np.clip(p, 1e-7, 1 - 1e-7))
    blend_eq = expit((lgt(p_xgb) + lgt(p_cb) + lgt(p_mlp)) / 3.0)
    print(f"{'Logit_Avg(XGB+CB+MLP)':22s}: AUC={roc_auc_score(y_va, blend_eq):.6f}")


if __name__ == "__main__":
    main()
