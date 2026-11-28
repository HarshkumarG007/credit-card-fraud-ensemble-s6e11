import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from build_view_b import (
    ORACLE_LOGIT_KEYS,
    PRIOR_KEYS,
    add_view_b_static_features,
    build_view_b_fold,
    load_oracle_arrays,
)
from utils import (
    RAW_CAT_COLS,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_raw_data,
)

warnings.filterwarnings("ignore")


def assign_family(col: str, raw_features: list[str]) -> str:
    if col in raw_features:
        return "raw_24"
    if col in ORACLE_LOGIT_KEYS:
        return "orig_pred_logit"
    if col in PRIOR_KEYS:
        return "orig_te"
    if col in ("amount_cents", "balance_cents", "hours_frac", "distance_frac", "amount_is_whole"):
        return "decimal_parts"
    if col in ("is_velocity_zero", "is_mrs_below_13_1", "risk_flag_sum"):
        return "row_flags"
    if col.endswith("_freq_all"):
        return "freq_enc"
    if col.endswith("_q32") or col.endswith("_q64"):
        return "quantile_bins"
    if col.startswith("vb_te_"):
        return "2way_te"
    return "other"


def main() -> None:
    t0 = time.time()
    X_raw, y, X_test_raw, _, raw_features = load_raw_data()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, _ = add_view_b_static_features(X_raw, X_test_raw, oracle_data, None)
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]
    X_tr, X_va, _, _ = build_view_b_fold(
        tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], None, seed=SEED
    )
    free_mem(tr_static, te_static)

    for c in RAW_CAT_COLS:
        cats = sorted(X_tr[c].unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = X_tr[c].astype(dt)
        X_va[c] = X_va[c].astype(dt)

    cols = list(X_tr.columns)
    print(f"[Audit] Fold 0 View B shape: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

    # 1. Fold 0 XGBoost View B (CUDA)
    t_xgb = time.time()
    xgb_params = {
        "n_estimators": 10000,
        "learning_rate": 0.02,
        "max_depth": 3,
        "max_bin": 1024,
        "colsample_bytree": 0.35,
        "subsample": 0.8,
        "min_child_weight": 50,
        "reg_lambda": 15.0,
        "reg_alpha": 1.0,
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "eval_metric": "auc",
        "early_stopping_rounds": 200,
        "random_state": SEED,
    }
    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], verbose=False)
    xgb_auc = float(roc_auc_score(y[va_idx], xgb_model.predict_proba(X_va)[:, 1]))
    xgb_booster = xgb_model.get_booster()
    xgb_gain_map = xgb_booster.get_score(importance_type="total_gain")
    xgb_split_map = xgb_booster.get_score(importance_type="weight")
    print(
        f"[Audit] Fold 0 xgb_view_b | AUC={xgb_auc:.6f} | iter={xgb_model.best_iteration} | {time.time() - t_xgb:.1f}s",
        flush=True,
    )
    free_mem(xgb_model, xgb_booster)

    # 2. Fold 0 LightGBM View B (10 CPU threads)
    t_lgb = time.time()
    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 10000,
        "learning_rate": 0.02,
        "num_leaves": 4,
        "max_bin": 1024,
        "min_child_samples": 150,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.35,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "n_jobs": 10,
        "verbose": -1,
        "random_state": SEED,
    }
    lgb_model = lgb.LGBMClassifier(**lgb_params)
    lgb_model.fit(
        X_tr,
        y[tr_idx],
        eval_set=[(X_va, y[va_idx])],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    lgb_auc = float(roc_auc_score(y[va_idx], lgb_model.predict_proba(X_va)[:, 1]))
    lgb_names = lgb_model.booster_.feature_name()
    lgb_gain_arr = lgb_model.booster_.feature_importance(importance_type="gain")
    lgb_split_arr = lgb_model.booster_.feature_importance(importance_type="split")
    lgb_gain_map = {n: float(v) for n, v in zip(lgb_names, lgb_gain_arr)}
    lgb_split_map = {n: int(v) for n, v in zip(lgb_names, lgb_split_arr)}
    print(
        f"[Audit] Fold 0 lgb_view_b | AUC={lgb_auc:.6f} | iter={lgb_model.best_iteration_} | {time.time() - t_lgb:.1f}s",
        flush=True,
    )
    free_mem(lgb_model, X_tr, X_va)

    rows = []
    for c in cols:
        xg = float(xgb_gain_map.get(c, 0.0))
        xs = int(xgb_split_map.get(c, 0))
        lg = float(lgb_gain_map.get(c, 0.0))
        ls = int(lgb_split_map.get(c, 0))
        rows.append(
            {
                "feature": c,
                "family": assign_family(c, raw_features),
                "xgb_total_gain": xg,
                "xgb_splits": xs,
                "lgb_total_gain": lg,
                "lgb_splits": ls,
            }
        )

    df = pd.DataFrame(rows)
    xgb_sum = max(df["xgb_total_gain"].sum(), 1e-12)
    lgb_sum = max(df["lgb_total_gain"].sum(), 1e-12)
    df["xgb_gain_pct"] = 100.0 * df["xgb_total_gain"] / xgb_sum
    df["lgb_gain_pct"] = 100.0 * df["lgb_total_gain"] / lgb_sum
    df["combined_gain_pct"] = 0.5 * (df["xgb_gain_pct"] + df["lgb_gain_pct"])
    df["total_splits"] = df["xgb_splits"] + df["lgb_splits"]
    df = df.sort_values("combined_gain_pct", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    csv_path = REP_DIR / "view_b_feature_importance.csv"
    df.to_csv(csv_path, index=False)

    print("\n=== View B Gain Breakdown by Family ===", flush=True)
    fam = (
        df.groupby("family", as_index=False)[["xgb_gain_pct", "lgb_gain_pct", "combined_gain_pct", "total_splits"]]
        .sum()
        .sort_values("combined_gain_pct", ascending=False)
    )
    fam["n_cols"] = df.groupby("family")["feature"].count().reindex(fam["family"]).values
    print(fam.to_string(index=False), flush=True)

    print("\n=== Top 20 Features by Combined Gain % ===", flush=True)
    print(
        df[["rank", "feature", "family", "xgb_gain_pct", "lgb_gain_pct", "combined_gain_pct", "total_splits"]]
        .head(20)
        .to_string(index=False),
        flush=True,
    )

    print("\n=== Bottom 15 Features by Combined Gain % ===", flush=True)
    print(
        df[["rank", "feature", "family", "xgb_gain_pct", "lgb_gain_pct", "combined_gain_pct", "total_splits"]]
        .tail(15)
        .to_string(index=False),
        flush=True,
    )

    # Prune near-zero-gain noise columns while preserving all 24 raw features and orig_pred_logit
    always_keep = set(raw_features) | {"orig_pred_logit"}
    # Keep derived features that meet a modest signal floor (combined_gain_pct >= 0.04%),
    # plus keep orig_lgb_logit / orig_cat_logit only if above floor
    keep_mask = df["feature"].isin(always_keep) | (df["combined_gain_pct"] >= 0.04)
    kept_cols = [c for c in cols if c in set(df.loc[keep_mask, "feature"])]
    dropped_cols = [c for c in cols if c not in set(kept_cols)]

    pruned_payload = {
        "fold0_xgb_auc": xgb_auc,
        "fold0_lgb_auc": lgb_auc,
        "n_total_view_b": len(cols),
        "n_kept": len(kept_cols),
        "n_dropped": len(dropped_cols),
        "gain_threshold_pct": 0.04,
        "kept_gain_retention_pct": float(df.loc[df["feature"].isin(kept_cols), "combined_gain_pct"].sum()),
        "kept_cols": kept_cols,
        "dropped_cols": dropped_cols,
    }
    json_path = REP_DIR / "pruned_view_b_cols.json"
    with open(json_path, "w") as f:
        json.dump(pruned_payload, f, indent=2)

    print(
        f"\n[Audit] Kept {len(kept_cols)}/{len(cols)} cols (retained {pruned_payload['kept_gain_retention_pct']:.3f}% gain). "
        f"Dropped {len(dropped_cols)}: {dropped_cols}",
        flush=True,
    )
    print(f"[Audit] Saved {csv_path} & {json_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
