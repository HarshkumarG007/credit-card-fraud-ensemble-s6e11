import json
import time
import warnings

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from utils import (
    N_SPLITS, OOF_DIR, RAW_CAT_COLS, REP_DIR, SEED,
    free_mem, get_cv_splits, load_raw_data, oof_exists,
)

warnings.filterwarnings("ignore")


def train_cat_depth(
    model_name: str,
    depth: int,
    X_raw: pd.DataFrame,
    y: np.ndarray,
    X_test_raw: pd.DataFrame,
    splits: list,
) -> dict:
    """Train 5-fold CatBoost GPU model on raw features with strict border_count=254."""
    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return {"model": model_name, "oof_auc": auc, "skipped": True}

    t0 = time.time()
    oof = np.zeros(len(X_raw), dtype=np.float64)
    test_pred = np.zeros(len(X_test_raw), dtype=np.float64)
    fold_aucs = []
    best_iters = []

    cb_dir = REP_DIR / "catboost_info"
    cb_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "iterations": 10000,
        "learning_rate": 0.03,
        "depth": depth,
        "border_count": 254,
        "l2_leaf_reg": 8.0,
        "eval_metric": "AUC",
        "task_type": "GPU",
        "gpu_ram_part": 0.75,
        "early_stopping_rounds": 250,
        "train_dir": str(cb_dir),
        "verbose": 0,
    }

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        model = CatBoostClassifier(**params, random_seed=SEED + fold)
        model.fit(
            X_raw.iloc[tr_idx], y[tr_idx],
            cat_features=RAW_CAT_COLS,
            eval_set=(X_raw.iloc[va_idx], y[va_idx]),
        )
        va_p = model.predict_proba(X_raw.iloc[va_idx])[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_test_raw)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        best_iters.append(int(model.get_best_iteration()))
        print(
            f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | iter={model.get_best_iteration():4d} | {time.time()-ft0:.1f}s",
            flush=True,
        )
        free_mem(model)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)
    return {
        "model": model_name,
        "depth": depth,
        "oof_auc": full_auc,
        "oof_logloss": full_ll,
        "fold_aucs": fold_aucs,
        "best_iters": best_iters,
        "time_s": elapsed,
    }


def main() -> None:
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    for c in RAW_CAT_COLS:
        X_raw[c] = X_raw[c].astype(str)
        X_test_raw[c] = X_test_raw[c].astype(str)

    splits = get_cv_splits(y)
    metrics = []
    metrics.append(train_cat_depth("cat_d3", 3, X_raw, y, X_test_raw, splits))
    metrics.append(train_cat_depth("cat_d4", 4, X_raw, y, X_test_raw, splits))
    with open(REP_DIR / "catboost_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
