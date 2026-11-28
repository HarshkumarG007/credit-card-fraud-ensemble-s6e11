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

from utils import (
    N_SPLITS, OOF_DIR, RAW_CAT_COLS, REP_DIR, SEED, SUB_DIR,
    free_mem, get_cv_splits, load_raw_data, oof_exists, validate_submission,
)

warnings.filterwarnings("ignore")


def train_lgb_model(
    model_name: str,
    params: dict,
    X_raw: pd.DataFrame,
    y: np.ndarray,
    X_test_raw: pd.DataFrame,
    splits: list,
    sample_sub: pd.DataFrame = None,
    sub_path=None,
) -> dict:
    """Train 5-fold LightGBM on raw 24 features with n_jobs=10."""
    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        pred = np.load(OOF_DIR / f"pred_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        if sub_path is not None and not sub_path.exists() and sample_sub is not None:
            sub = pd.DataFrame({"id": sample_sub["id"], "is_fraud": pred})
            validate_submission(sub, sample_sub, sub_path)
        return {"model": model_name, "oof_auc": auc, "skipped": True}

    t0 = time.time()
    oof = np.zeros(len(X_raw), dtype=np.float64)
    test_pred = np.zeros(len(X_test_raw), dtype=np.float64)
    fold_aucs = []
    best_iters = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        model = lgb.LGBMClassifier(**params, random_state=SEED + fold)
        model.fit(
            X_raw.iloc[tr_idx], y[tr_idx],
            eval_set=[(X_raw.iloc[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        va_p = model.predict_proba(X_raw.iloc[va_idx])[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_test_raw)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        best_iters.append(int(model.best_iteration_))
        print(
            f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | iter={model.best_iteration_:4d} | {time.time()-ft0:.1f}s",
            flush=True,
        )
        free_mem(model)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    if sub_path is not None and sample_sub is not None:
        sub = pd.DataFrame({"id": sample_sub["id"], "is_fraud": test_pred})
        validate_submission(sub, sample_sub, sub_path)

    return {
        "model": model_name,
        "oof_auc": full_auc,
        "oof_logloss": full_ll,
        "fold_aucs": fold_aucs,
        "best_iters": best_iters,
        "time_s": elapsed,
    }


def main() -> None:
    X_raw, y, X_test_raw, sample_sub, _ = load_raw_data()
    for c in RAW_CAT_COLS:
        cats = sorted(X_raw[c].unique().tolist())
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        X_raw[c] = X_raw[c].astype(dtype)
        X_test_raw[c] = X_test_raw[c].astype(dtype)

    splits = get_cv_splits(y)
    metrics = []

    # 1. Step 4B Winner: raw_L4_b1024_cs045
    params_l4 = {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 10000,
        "learning_rate": 0.03,
        "num_leaves": 4,
        "max_bin": 1024,
        "min_child_samples": 150,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.45,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "n_jobs": 10,
        "verbose": -1,
    }
    metrics.append(
        train_lgb_model(
            "lgb_L4_b1024", params_l4, X_raw, y, X_test_raw, splits,
            sample_sub=sample_sub, sub_path=SUB_DIR / "lgb_item4.csv",
        )
    )

    # 2. ExtraTrees randomized splits diversity model
    params_et = {
        "objective": "binary",
        "metric": "auc",
        "extra_trees": True,
        "n_estimators": 10000,
        "learning_rate": 0.02,
        "num_leaves": 4,
        "max_bin": 1024,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.45,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "n_jobs": 10,
        "verbose": -1,
    }
    metrics.append(train_lgb_model("lgb_et", params_et, X_raw, y, X_test_raw, splits))

    with open(REP_DIR / "lgb_zoo_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
