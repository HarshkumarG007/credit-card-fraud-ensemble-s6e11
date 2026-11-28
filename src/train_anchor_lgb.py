import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from features import RAW_CAT_COLS, add_row_features, fit_transform_fold_features
from utils import DATA_DIR, N_SPLITS, OOF_DIR, REP_DIR, SEED, SUB_DIR, free_mem, get_cv_splits, validate_submission

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    features = [c for c in test.columns if c != "id"]
    y = train["is_fraud"].astype(np.int32).values

    df_tr_row = add_row_features(train[features], use_group_a=False, use_group_b=False)
    df_te_row = add_row_features(test[features], use_group_a=False, use_group_b=False)

    splits = get_cv_splits(y)
    oof_pred = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    fold_aucs = []
    best_iters = []

    params = {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 5000,
        "learning_rate": 0.04,
        "num_leaves": 5,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        X_tr, X_va, X_te = fit_transform_fold_features(
            df_tr_row.iloc[tr_idx], y[tr_idx],
            df_tr_row.iloc[va_idx], df_te_row,
            use_group_c=False, use_group_d=False, use_group_e_freq=False, use_group_e_te=True,
            seed=SEED + fold,
        )
        for c in RAW_CAT_COLS:
            X_tr[c] = X_tr[c].astype("category")
            X_va[c] = X_va[c].astype("category")
            X_te[c] = X_te[c].astype("category")

        model = lgb.LGBMClassifier(**params, random_state=SEED + fold)
        model.fit(
            X_tr, y[tr_idx],
            eval_set=[(X_va, y[va_idx])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        va_p = model.predict_proba(X_va)[:, 1]
        oof_pred[va_idx] = va_p
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        best_iters.append(int(model.best_iteration_))
        print(
            f"Fold {fold} | AUC={f_auc:.6f} | best_iter={model.best_iteration_:4d} | cols={X_tr.shape[1]} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof_pred))
    full_ll = float(log_loss(y, np.clip(oof_pred, 1e-15, 1 - 1e-15)))
    print(f"\n=== ANCHOR 5-FOLD LGBM (raw+E2_only, num_leaves=5) ===")
    print(f"Full OOF ROC-AUC : {full_auc:.6f} (fold mean={np.mean(fold_aucs):.6f} +/- {np.std(fold_aucs):.6f})")
    print(f"Full OOF LogLoss : {full_ll:.6f} | Total time: {time.time() - t0:.1f}s", flush=True)

    np.save(OOF_DIR / "oof_lgb_raw_e2.npy", oof_pred)
    np.save(OOF_DIR / "pred_lgb_raw_e2.npy", test_pred)

    sub = pd.DataFrame({"id": test["id"], "is_fraud": test_pred})
    validate_submission(sub, sample_sub, SUB_DIR / "anchor_lgb_raw_e2.csv")

    metrics = {
        "model": "lgb_raw_e2_leaves5",
        "oof_auc": full_auc,
        "oof_logloss": full_ll,
        "fold_aucs": fold_aucs,
        "best_iters": best_iters,
        "runtime_sec": round(time.time() - t0, 2),
    }
    with open(REP_DIR / "anchor_lgb_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
