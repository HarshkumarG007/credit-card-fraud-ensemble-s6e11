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
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from utils import DATA_DIR, N_SPLITS, OOF_DIR, REP_DIR, SEED, SUB_DIR, validate_submission

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    features = [c for c in test.columns if c != "id"]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    bool_cols = [c for c in features if pd.api.types.is_bool_dtype(train[c])]

    X = train[features].copy()
    X_test = test[features].copy()
    y = train["is_fraud"].astype(np.int32).values

    for c in bool_cols:
        X[c] = X[c].astype(np.int8)
        X_test[c] = X_test[c].astype(np.int8)
    for c in cat_cols:
        X[c] = X[c].astype("category")
        X_test[c] = X_test[c].astype("category")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_pred = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    fold_aucs = []
    best_iters = []

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 3000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "min_child_samples": 50,
        "random_state": SEED,
        "n_jobs": 10,
        "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        ft0 = time.time()
        model = lgb.LGBMClassifier(**params)
        model.set_params(random_state=SEED + fold)
        model.fit(
            X.iloc[tr_idx], y[tr_idx],
            eval_set=[(X.iloc[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        va_pred = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof_pred[va_idx] = va_pred
        test_pred += model.predict_proba(X_test)[:, 1] / skf.n_splits
        f_auc = roc_auc_score(y[va_idx], va_pred)
        fold_aucs.append(float(f_auc))
        best_iters.append(int(model.best_iteration_))
        print(f"Fold {fold} | AUC: {f_auc:.6f} | best_iter: {model.best_iteration_:4d} | elapsed: {time.time() - ft0:.1f}s")

    full_auc = roc_auc_score(y, oof_pred)
    full_ll = log_loss(y, np.clip(oof_pred, 1e-15, 1 - 1e-15))
    print(f"\n=== BASELINE 5-FOLD LGBM SUMMARY ===")
    print(f"Full OOF ROC-AUC : {full_auc:.6f} (mean fold={np.mean(fold_aucs):.6f} +/- {np.std(fold_aucs):.6f})")
    print(f"Full OOF LogLoss : {full_ll:.6f}")
    print(f"Total runtime    : {time.time() - t0:.1f}s")

    np.save(OOF_DIR / "baseline_lgb_oof.npy", oof_pred)
    np.save(OOF_DIR / "baseline_lgb_test.npy", test_pred)

    sub = pd.DataFrame({"id": test["id"], "is_fraud": test_pred})
    validate_submission(sub, sample_sub, SUB_DIR / "baseline_lgb.csv")

    metrics = {
        "model": "baseline_lgb_raw24",
        "oof_auc": float(full_auc),
        "oof_logloss": float(full_ll),
        "fold_aucs": fold_aucs,
        "best_iters": best_iters,
        "runtime_sec": round(time.time() - t0, 2),
    }
    with open(REP_DIR / "baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
