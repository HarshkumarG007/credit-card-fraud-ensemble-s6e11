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

from build_view_b import (
    add_view_b_static_features, build_view_b_fold, load_oracle_arrays, should_use_orig_aug,
)
from utils import (
    N_SPLITS, OOF_DIR, RAW_CAT_COLS, REP_DIR, SEED,
    free_mem, get_cv_splits, load_original_data, load_raw_data, oof_exists,
)

warnings.filterwarnings("ignore")


def main() -> None:
    model_name = "lgb_view_b"
    X_raw, y, X_test_raw, _, features = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    use_aug = should_use_orig_aug()
    X_orig, y_orig = load_original_data(features) if use_aug else (None, None)
    oracle_data = load_oracle_arrays()
    tr_static, te_static, orig_static = add_view_b_static_features(X_raw, X_test_raw, oracle_data, X_orig)
    free_mem(X_raw, X_test_raw, X_orig, oracle_data)

    splits = get_cv_splits(y)
    oof = np.zeros(len(tr_static), dtype=np.float64)
    test_pred = np.zeros(len(te_static), dtype=np.float64)
    fold_aucs = []
    best_iters = []

    params = {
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
    }

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        if use_aug and orig_static is not None:
            X_tr_in = pd.concat([tr_static.iloc[tr_idx], orig_static], axis=0, ignore_index=True)
            y_tr_in = np.concatenate([y[tr_idx], y_orig])
        else:
            X_tr_in = tr_static.iloc[tr_idx]
            y_tr_in = y[tr_idx]

        X_tr, X_va, X_te, _ = build_view_b_fold(
            X_tr_in, y_tr_in, tr_static.iloc[va_idx], te_static, seed=SEED + fold
        )
        for c in RAW_CAT_COLS:
            cats = sorted(X_tr[c].unique().tolist())
            dt = pd.CategoricalDtype(categories=cats, ordered=False)
            X_tr[c] = X_tr[c].astype(dt)
            X_va[c] = X_va[c].astype(dt)
            X_te[c] = X_te[c].astype(dt)

        model = lgb.LGBMClassifier(**params, random_state=SEED + fold)
        model.fit(
            X_tr, y_tr_in,
            eval_set=[(X_va, y[va_idx])],
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        va_p = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        best_iters.append(int(model.best_iteration_))
        print(
            f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | iter={model.best_iteration_:4d} | cols={X_tr.shape[1]} | aug={use_aug} | {time.time()-ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, X_tr_in, model)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    with open(REP_DIR / "lgb_view_b_metrics.json", "w") as f:
        json.dump({
            "model": model_name,
            "use_orig_aug": use_aug,
            "oof_auc": full_auc,
            "oof_logloss": full_ll,
            "fold_aucs": fold_aucs,
            "best_iters": best_iters,
            "time_s": elapsed,
        }, f, indent=2)


if __name__ == "__main__":
    main()
