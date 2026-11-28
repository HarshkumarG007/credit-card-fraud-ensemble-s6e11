import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
import xgboost as xgb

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


def encode_cats_for_fold(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame
) -> None:
    """Cast View C categorical columns to a common CategoricalDtype derived strictly from X_tr."""
    for c in CAT_COLS_VC:
        tr_s = X_tr[c].astype(str)
        cats = sorted(tr_s.unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = tr_s.astype(dt)
        X_va[c] = X_va[c].astype(str).astype(dt)
        X_te[c] = X_te[c].astype(str).astype(dt)


def run_xgb_lossguide_configs(configs: list[tuple[str, int, int]]) -> None:
    """Run one or more (model_name, max_leaves, seed_offset) View C XGBoost Lossguide models."""
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    pending = []
    for model_name, max_leaves, seed_offset in configs:
        if oof_exists(model_name):
            oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
            auc = float(roc_auc_score(y, oof))
            print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        else:
            pending.append((model_name, max_leaves, seed_offset))

    if not pending:
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, kept_vb_cols = add_view_c_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    state = {
        m: {
            "max_leaves": ml,
            "seed_offset": so,
            "oof": np.zeros(len(tr_static), dtype=np.float64),
            "test_pred": np.zeros(len(te_static), dtype=np.float64),
            "fold_aucs": [],
            "best_iters": [],
        }
        for m, ml, so in pending
    }

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        X_tr, X_va, X_te, _ = build_view_c_fold(
            tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED + fold
        )
        encode_cats_for_fold(X_tr, X_va, X_te)

        for model_name, st in state.items():
            mt0 = time.time()
            params = {
                "n_estimators": 10000,
                "learning_rate": 0.02,
                "grow_policy": "lossguide",
                "max_depth": 0,
                "max_leaves": st["max_leaves"],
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
                "random_state": SEED + st["seed_offset"] + fold,
            }
            model = xgb.XGBClassifier(**params)
            model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], verbose=False)
            va_p = model.predict_proba(X_va)[:, 1]
            st["oof"][va_idx] = va_p
            st["test_pred"] += model.predict_proba(X_te)[:, 1] / N_SPLITS
            f_auc = float(roc_auc_score(y[va_idx], va_p))
            st["fold_aucs"].append(f_auc)
            st["best_iters"].append(int(model.best_iteration))
            print(
                f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | iter={model.best_iteration:4d} | "
                f"cols={X_tr.shape[1]} | {time.time() - mt0:.1f}s",
                flush=True,
            )
            free_mem(model)

        free_mem(X_tr, X_va, X_te)
        print(f"[xgb_lossguide] Fold {fold} view/fit total: {time.time() - ft0:.1f}s", flush=True)

    for model_name, st in state.items():
        full_auc = float(roc_auc_score(y, st["oof"]))
        full_ll = float(log_loss(y, np.clip(st["oof"], 1e-15, 1 - 1e-15)))
        np.save(OOF_DIR / f"oof_{model_name}.npy", st["oof"])
        np.save(OOF_DIR / f"pred_{model_name}.npy", st["test_pred"])
        elapsed = round(time.time() - t0, 1)
        print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)
        with open(REP_DIR / f"{model_name}_metrics.json", "w") as f:
            json.dump(
                {
                    "model": model_name,
                    "max_leaves": st["max_leaves"],
                    "seed_offset": st["seed_offset"],
                    "oof_auc": full_auc,
                    "oof_logloss": full_ll,
                    "fold_aucs": st["fold_aucs"],
                    "best_iters": st["best_iters"],
                    "time_s": elapsed,
                },
                f,
                indent=2,
            )


def main() -> None:
    run_xgb_lossguide_configs([("xgb_lg4_vc", 4, 0), ("xgb_lg6_vc", 6, 0)])


if __name__ == "__main__":
    main()
