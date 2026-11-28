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

from build_view_c import CAT_COLS_VC, add_view_c_static_features, build_view_c_fold, load_oracle_arrays
from utils import (
    N_SPLITS,
    OOF_DIR,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_raw_data,
    oof_exists,
)

warnings.filterwarnings("ignore")


def run_lgb_vc(model_name: str = "lgb_vc", base_seed: int = SEED) -> None:
    """Train 5-fold LightGBM on View C with constrained leaves and high split resolution."""
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, kept_vb_cols = add_view_c_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(X_raw, X_test_raw, oracle_data)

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
        "min_child_samples": 200,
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
        X_tr, X_va, X_te, _ = build_view_c_fold(
            tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED + fold
        )
        for c in CAT_COLS_VC:
            tr_s = X_tr[c].astype(str)
            cats = sorted(tr_s.unique().tolist())
            dt = pd.CategoricalDtype(categories=cats, ordered=False)
            X_tr[c] = tr_s.astype(dt)
            X_va[c] = X_va[c].astype(str).astype(dt)
            X_te[c] = X_te[c].astype(str).astype(dt)

        model = lgb.LGBMClassifier(**params, random_state=base_seed + fold)
        model.fit(
            X_tr,
            y[tr_idx],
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
            f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | iter={model.best_iteration_:4d} | cols={X_tr.shape[1]} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    with open(REP_DIR / f"{model_name}_metrics.json", "w") as f:
        json.dump(
            {
                "model": model_name,
                "base_seed": base_seed,
                "oof_auc": full_auc,
                "oof_logloss": full_ll,
                "fold_aucs": fold_aucs,
                "best_iters": best_iters,
                "time_s": elapsed,
            },
            f,
            indent=2,
        )


def main() -> None:
    run_lgb_vc("lgb_vc", SEED)


if __name__ == "__main__":
    main()
