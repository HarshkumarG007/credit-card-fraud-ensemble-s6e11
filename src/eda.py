import json
from pathlib import Path
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

DATA_DIR = Path("playground-series-s6e11")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for numeric arrays."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return np.nan
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_counts = np.histogram(expected, bins=edges)[0] / len(expected)
    a_counts = np.histogram(actual, bins=edges)[0] / len(actual)
    e_counts = np.clip(e_counts, 1e-6, None)
    a_counts = np.clip(a_counts, 1e-6, None)
    return float(np.sum((a_counts - e_counts) * np.log(a_counts / e_counts)))


def main() -> None:
    print("Loading datasets...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print(f"train shape: {train.shape}, mem: {train.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    print(f"test  shape: {test.shape}, mem: {test.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    print(f"sub   shape: {sub.shape}")

    # ID checks
    print("\n--- ID CHECKS ---")
    print(f"train id: min={train['id'].min()}, max={train['id'].max()}, is_monotonic={train['id'].is_monotonic_increasing}, nunique={train['id'].nunique()}")
    print(f"test  id: min={test['id'].min()}, max={test['id'].max()}, is_monotonic={test['id'].is_monotonic_increasing}, nunique={test['id'].nunique()}")
    print(f"id overlap train/test: {len(set(train['id']).intersection(set(test['id'])))}")
    print(f"test['id'].equals(sub['id']): {test['id'].equals(sub['id'])}")

    # Target check
    print("\n--- TARGET DISTRIBUTION ---")
    vc = train["is_fraud"].value_counts(dropna=False)
    print(vc)
    fraud_rate = train["is_fraud"].mean()
    print(f"Fraud rate: {fraud_rate:.6f} ({fraud_rate*100:.4f}%)")
    print(f"Imbalance ratio (neg/pos): {(1 - fraud_rate) / fraud_rate:.2f}:1")

    # Missing values
    print("\n--- MISSING VALUES ---")
    tr_na = train.isna().sum()
    te_na = test.isna().sum()
    print("Train missing > 0:\n", tr_na[tr_na > 0])
    print("Test missing > 0:\n", te_na[te_na > 0])

    # Column types & separation
    features = [c for c in test.columns if c != "id"]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    print(f"\nFeatures ({len(features)}): numeric={len(num_cols)}, object/cat={len(cat_cols)}")
    print("Numeric cols:", num_cols)
    print("Categorical cols:", cat_cols)

    # Duplicate check (excluding id)
    print("\n--- DUPLICATES CHECK (excluding id) ---")
    tr_dups = train.duplicated(subset=features).sum()
    te_dups = test.duplicated(subset=features).sum()
    tr_set = set(map(tuple, train[features].itertuples(index=False, name=None)))
    te_dups_in_tr = sum(1 for row in test[features].itertuples(index=False, name=None) if row in tr_set)
    print(f"Train exact feature duplicates: {tr_dups}")
    print(f"Test exact feature duplicates: {te_dups}")
    print(f"Test rows matching exact train feature vector: {te_dups_in_tr}")
    if tr_dups > 0:
        dup_grp = train.groupby(features, dropna=False)["is_fraud"].agg(["count", "nunique", "mean"])
        conflicts = dup_grp[dup_grp["nunique"] > 1]
        print(f"Train duplicate feature groups with conflicting labels: {len(conflicts)}")

    # Numeric feature profiling
    print("\n--- NUMERIC FEATURES SUMMARY ---")
    y = train["is_fraud"].astype(int).values
    num_rows = []
    for c in num_cols:
        s_tr = train[c].astype(np.float64) if pd.api.types.is_bool_dtype(train[c]) else train[c]
        s_te = test[c].astype(np.float64) if pd.api.types.is_bool_dtype(test[c]) else test[c]
        vals = s_tr.values.astype(np.float64)
        is_int = bool(np.all(np.isclose(vals, np.round(vals), equal_nan=True)))
        n_uniq = int(train[c].nunique())
        auc = roc_auc_score(y, vals)
        auc_dir = max(auc, 1.0 - auc)
        sign = "+" if auc >= 0.5 else "-"
        corr = float(np.corrcoef(vals, y)[0, 1])
        ks_stat, _ = ks_2samp(vals[:100000], s_te.values.astype(np.float64)[:100000])
        psi = compute_psi(vals, s_te.values)
        num_rows.append({
            "feature": c,
            "dtype": str(train[c].dtype),
            "is_int": is_int,
            "nunique_tr": n_uniq,
            "nunique_te": int(test[c].nunique()),
            "min": float(s_tr.min()),
            "p01": float(s_tr.quantile(0.01)),
            "p50": float(s_tr.median()),
            "p99": float(s_tr.quantile(0.99)),
            "max": float(s_tr.max()),
            "mean_tr": float(s_tr.mean()),
            "mean_te": float(s_te.mean()),
            "std_tr": float(s_tr.std()),
            "skew": float(s_tr.skew()),
            "frac_zero": float((vals == 0).mean()),
            "frac_neg": float((vals < 0).mean()),
            "uni_auc": round(auc_dir, 5),
            "auc_dir": sign,
            "corr_y": round(corr, 5),
            "ks_tr_te": round(float(ks_stat), 5),
            "psi_tr_te": round(psi, 6),
        })
    num_df = pd.DataFrame(num_rows).sort_values("uni_auc", ascending=False)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    print(num_df.to_string(index=False))
    num_df.to_csv(OUT_DIR / "eda_numeric_summary.csv", index=False)

    # Categorical & low-cardinality feature profiling
    print("\n--- CATEGORICAL & BINARY FEATURES SUMMARY ---")
    low_card_cols = cat_cols + [c for c in num_cols if train[c].nunique() <= 24]
    cat_summary = {}
    for c in low_card_cols:
        tr_vc = train.groupby(c, dropna=False)["is_fraud"].agg(["count", "mean"])
        tr_vc["share_tr%"] = (tr_vc["count"] / len(train) * 100).round(3)
        tr_vc["fraud%"] = (tr_vc["mean"] * 100).round(3)
        tr_vc["lift"] = (tr_vc["mean"] / fraud_rate).round(3)
        te_vc = test[c].value_counts(normalize=True) * 100
        tr_vc["share_te%"] = tr_vc.index.map(te_vc).fillna(0).round(3)
        unseen = set(test[c].dropna().unique()) - set(train[c].dropna().unique())
        print(f"\n[{c}] nunique_tr={train[c].nunique()}, nunique_te={test[c].nunique()}, unseen_in_test={unseen}")
        print(tr_vc[["count", "share_tr%", "share_te%", "fraud%", "lift"]].sort_values("fraud%", ascending=False).to_string())
        cat_summary[c] = tr_vc.reset_index().to_dict(orient="records")

    # ID trend check
    print("\n--- ID ORDERING / DRIFT CHECK ---")
    train["id_bin"] = pd.qcut(train["id"], 10, labels=False)
    print(train.groupby("id_bin")["is_fraud"].agg(["count", "mean"]))
    train.drop(columns=["id_bin"], inplace=True)

    # Domain consistency & anomalies check
    print("\n--- DOMAIN CONSISTENCY CHECKS ---")
    checks = {
        "amount_gt_balance": (train["amount_usd"] > train["account_balance_usd"]).mean(),
        "amount_gt_balance_fraud_rate": train.loc[train["amount_usd"] > train["account_balance_usd"], "is_fraud"].mean(),
        "amount_le_balance_fraud_rate": train.loc[train["amount_usd"] <= train["account_balance_usd"], "is_fraud"].mean(),
        "card_age_yrs_gt_cust_age": ((train["card_age_months"] / 12.0) > train["customer_age"]).mean(),
        "card_age_yrs_gt_cust_age_minus18": ((train["card_age_months"] / 12.0) > (train["customer_age"] - 18)).mean(),
        "hours_gt_24_and_txncnt_gt_0": ((train["hours_since_last_txn"] > 24) & (train["txn_count_last_24h"] > 0)).mean(),
        "zero_balance_frac": (train["account_balance_usd"] == 0).mean(),
        "zero_distance_frac": (train["distance_from_home_km"] == 0).mean(),
    }
    for k, v in checks.items():
        print(f"  {k}: {v:.6f}")

    # Binary risk flag combinations
    bin_flags = [
        "is_foreign_transaction", "is_new_merchant", "used_vpn",
        "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"
    ]
    risk_sum = train[bin_flags].sum(axis=1)
    print("\n--- RISK FLAG COUNT VS FRAUD RATE ---")
    risk_tbl = train.groupby(risk_sum)["is_fraud"].agg(["count", "mean"]).assign(fraud_pct=lambda d: (d["mean"] * 100).round(3))
    print(risk_tbl)

    # Top correlations among numeric features
    print("\n--- TOP FEATURE CORRELATIONS (|r| > 0.10) ---")
    corr_mat = train[num_cols].corr()
    pairs = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            r = corr_mat.iloc[i, j]
            if abs(r) > 0.10:
                pairs.append((num_cols[i], num_cols[j], round(float(r), 4)))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    print(pairs[:30] if pairs else "No pairs with |r| > 0.10")

    # Decimal precision / quantization check
    print("\n--- DECIMAL PRECISION / QUANTIZATION CHECK ---")
    float_cols = [
        c for c in num_cols
        if not np.all(np.isclose(train[c].values.astype(np.float64), np.round(train[c].values.astype(np.float64))))
    ]
    for c in float_cols:
        s = train[c].head(50000).astype(str)
        decs = s.apply(lambda x: len(x.split(".")[1]) if "." in x else 0)
        print(f"  {c}: max_decimals={decs.max()}, median_decimals={decs.median()}, top_decimals={decs.value_counts().head(3).to_dict()}")

    # Adversarial validation (Train vs Test without id)
    print("\n--- ADVERSARIAL VALIDATION (Train vs Test, excluding id) ---")
    adv_X = pd.concat([train[features], test[features]], ignore_index=True)
    for c in cat_cols:
        adv_X[c] = adv_X[c].astype("category")
    adv_y = np.concatenate([np.zeros(len(train), dtype=np.int8), np.ones(len(test), dtype=np.int8)])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    adv_oof = np.zeros(len(adv_X))
    for fold, (tr_idx, va_idx) in enumerate(skf.split(adv_X, adv_y)):
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            n_jobs=-1,
            random_state=42 + fold,
            verbose=-1,
        )
        clf.fit(adv_X.iloc[tr_idx], adv_y[tr_idx])
        adv_oof[va_idx] = clf.predict_proba(adv_X.iloc[va_idx])[:, 1]
    adv_auc = roc_auc_score(adv_y, adv_oof)
    print(f"Adversarial Validation AUC (3-fold LGBM, no id): {adv_auc:.6f}")

    # Quick 1-fold LGBM feature importance & baseline signal check
    print("\n--- QUICK LGBM SIGNAL & IMPORTANCE PROBE ---")
    X_probe = train[features].copy()
    for c in cat_cols:
        X_probe[c] = X_probe[c].astype("category")
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf5.split(X_probe, y))
    probe = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    probe.fit(
        X_probe.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_probe.iloc[va_idx], y[va_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    probe_pred = probe.predict_proba(X_probe.iloc[va_idx])[:, 1]
    probe_auc = roc_auc_score(y[va_idx], probe_pred)
    print(f"Fold-0 quick LGBM AUC: {probe_auc:.6f} (best_iter={probe.best_iteration_})")
    imp = pd.DataFrame({
        "feature": features,
        "gain": probe.booster_.feature_importance(importance_type="gain"),
        "split": probe.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    print(imp.to_string(index=False))
    imp.to_csv(OUT_DIR / "eda_probe_importance.csv", index=False)

    # Generate diagnostic plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # 1. Top 12 gain features
    top_imp = imp.head(12).iloc[::-1]
    axes[0, 0].barh(top_imp["feature"], top_imp["gain"], color="#2563eb")
    axes[0, 0].set_title("Quick Probe LGBM Top-12 Feature Gain")
    axes[0, 0].set_xlabel("Total Split Gain")

    # 2. Risk flags count vs fraud rate
    axes[0, 1].bar(risk_tbl.index.astype(str), risk_tbl["fraud_pct"], color="#dc2626")
    axes[0, 1].set_title("Fraud Rate (%) by Binary Risk Flag Count")
    axes[0, 1].set_xlabel("Number of Active Risk Flags")
    axes[0, 1].set_ylabel("Fraud Rate (%)")

    # 3. Top numeric distributions (fraud vs non-fraud)
    top_num_feat = imp.loc[imp["feature"].isin(num_cols), "feature"].iloc[0]
    sns.kdeplot(data=train.sample(min(100000, len(train)), random_state=42),
                x=top_num_feat, hue="is_fraud", common_norm=False, ax=axes[1, 0])
    axes[1, 0].set_title(f"Distribution of {top_num_feat} by Target")

    # 4. Categorical fraud rate for merchant_category
    mc_tbl = train.groupby("merchant_category")["is_fraud"].mean().sort_values() * 100
    axes[1, 1].barh(mc_tbl.index, mc_tbl.values, color="#059669")
    axes[1, 1].set_title("Fraud Rate (%) by Merchant Category")
    axes[1, 1].set_xlabel("Fraud Rate (%)")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_overview.png", dpi=150)
    plt.close()

    summary = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "fraud_rate": float(fraud_rate),
        "fraud_count": int(train["is_fraud"].sum()),
        "train_dups": int(tr_dups),
        "test_dups": int(te_dups),
        "test_in_train_dups": int(te_dups_in_tr),
        "adversarial_auc": float(adv_auc),
        "probe_fold0_auc": float(probe_auc),
        "probe_best_iter": int(probe.best_iteration_),
        "domain_checks": {k: float(v) for k, v in checks.items()},
    }
    with open(OUT_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved reports to reports/")


if __name__ == "__main__":
    main()
