import json
from pathlib import Path
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from features import RAW_CAT_COLS, add_row_features, fit_transform_fold_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("playground-series-s6e11")
REP_DIR = Path("reports")
REP_DIR.mkdir(parents=True, exist_ok=True)


def run_cv_experiment(
    name: str,
    train_raw: pd.DataFrame,
    y: np.ndarray,
    lgb_params: dict,
    use_a: bool = False,
    use_b: bool = False,
    use_c: bool = False,
    use_d: bool = False,
    use_e_freq: bool = False,
    use_e_te: bool = False,
) -> dict:
    t0 = time.time()
    df_row = add_row_features(train_raw, use_group_a=use_a, use_group_b=use_b)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(df_row), dtype=np.float64)
    fold_aucs = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(df_row, y)):
        X_tr = df_row.iloc[tr_idx]
        X_va = df_row.iloc[va_idx]
        if any([use_c, use_d, use_e_freq, use_e_te]):
            X_tr, X_va, _ = fit_transform_fold_features(
                X_tr, y[tr_idx], X_va, None,
                use_group_c=use_c,
                use_group_d=use_d,
                use_group_e_freq=use_e_freq,
                use_group_e_te=use_e_te,
                seed=42 + fold,
            )
        else:
            X_tr = X_tr.copy()
            X_va = X_va.copy()

        for c in RAW_CAT_COLS:
            X_tr[c] = X_tr[c].astype("category")
            X_va[c] = X_va[c].astype("category")

        m = lgb.LGBMClassifier(**lgb_params)
        m.set_params(random_state=42 + fold)
        m.fit(
            X_tr, y[tr_idx],
            eval_set=[(X_va, y[va_idx])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        p = m.predict_proba(X_va)[:, 1]
        oof[va_idx] = p
        fold_aucs.append(float(roc_auc_score(y[va_idx], p)))

    full_auc = float(roc_auc_score(y, oof))
    elapsed = round(time.time() - t0, 1)
    print(f"[{name:32s}] cols={X_tr.shape[1]:3d} | OOF AUC={full_auc:.6f} | mean={np.mean(fold_aucs):.6f} | time={elapsed}s")
    return {"name": name, "n_cols": int(X_tr.shape[1]), "oof_auc": full_auc, "fold_aucs": fold_aucs, "time_s": elapsed}


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].astype(np.int32).values
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    train_raw = train[features].copy()

    shallow_params = {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 4000,
        "learning_rate": 0.04,
        "num_leaves": 7,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "verbose": -1,
    }

    leaves5_params = {**shallow_params, "num_leaves": 5, "min_child_samples": 150}
    leaves11_params = {**shallow_params, "num_leaves": 11, "min_child_samples": 100}

    results = []
    # 1. Hyperparameter tuning on raw features first
    results.append(run_cv_experiment("raw_leaves5", train_raw, y, leaves5_params))
    results.append(run_cv_experiment("raw_leaves7", train_raw, y, shallow_params))
    results.append(run_cv_experiment("raw_leaves11", train_raw, y, leaves11_params))

    # Pick best raw tree complexity, then ablate FE groups cumulatively & individually
    best_raw = max(results, key=lambda r: r["oof_auc"])
    print(f"\nBest raw config: {best_raw['name']} ({best_raw['oof_auc']:.6f})")
    best_params = {"raw_leaves5": leaves5_params, "raw_leaves7": shallow_params, "raw_leaves11": leaves11_params}[best_raw["name"]]

    results.append(run_cv_experiment("+GroupA_ratios_cutoffs", train_raw, y, best_params, use_a=True))
    results.append(run_cv_experiment("+GroupB_risk_interactions", train_raw, y, best_params, use_a=True, use_b=True))
    results.append(run_cv_experiment("+GroupC_within_cat_stats", train_raw, y, best_params, use_a=True, use_b=True, use_c=True))
    results.append(run_cv_experiment("+GroupD_synth_residuals", train_raw, y, best_params, use_a=True, use_b=True, use_c=True, use_d=True))
    results.append(run_cv_experiment("+GroupE1_freq", train_raw, y, best_params, use_a=True, use_b=True, use_c=True, use_d=True, use_e_freq=True))
    results.append(run_cv_experiment("+GroupE2_oof_woe_te", train_raw, y, best_params, use_a=True, use_b=True, use_c=True, use_d=True, use_e_freq=True, use_e_te=True))

    # Also test TE alone on raw+A+B (to see if C/D/E1 add noise or help!)
    results.append(run_cv_experiment("raw+A+B+E2_no_CDE1", train_raw, y, best_params, use_a=True, use_b=True, use_e_te=True))
    results.append(run_cv_experiment("raw+E2_only", train_raw, y, best_params, use_e_te=True))

    with open(REP_DIR / "fe_ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved reports/fe_ablation_results.json")


if __name__ == "__main__":
    main()
