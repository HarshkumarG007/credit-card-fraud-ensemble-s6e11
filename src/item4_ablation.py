import argparse
import json
from pathlib import Path
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from features import RAW_CAT_COLS, build_item4_fold_features
from utils import DATA_DIR, N_SPLITS, OOF_DIR, REP_DIR, SEED, SUB_DIR, free_mem, get_cv_splits, validate_submission

warnings.filterwarnings("ignore")

ANCHOR_OOF_AUC = 0.947509
RESULTS_PATH = REP_DIR / "item4_ablation_results.json"

# Exact verified results from prior run (task-215.log lines 28-41) so completed configs are never re-run
COMPLETED_FROM_LOG = [
    {"name": "raw_e2_tight_prior_L5_b255", "variant": "raw_e2", "n_cols": 38, "oof_auc": 0.947431, "delta_vs_anchor": -0.000078, "oof_logloss": 0.045487, "mean_fold_auc": 0.947571, "best_iters": [1568, 1314, 1245, 493, 1861], "max_bin": 255, "num_leaves": 5, "colsample_bytree": 0.7, "time_s": 92.9},
    {"name": "raw_L4_b512_cs05", "variant": "raw", "n_cols": 24, "oof_auc": 0.947893, "delta_vs_anchor": 0.000384, "oof_logloss": 0.045188, "mean_fold_auc": 0.947942, "best_iters": [4298, 4179, 3651, 2523, 4144], "max_bin": 512, "num_leaves": 4, "colsample_bytree": 0.5, "time_s": 191.0},
    {"name": "raw_e2_L4_b512_cs05", "variant": "raw_e2", "n_cols": 38, "oof_auc": 0.947808, "delta_vs_anchor": 0.000299, "oof_logloss": 0.045324, "mean_fold_auc": 0.947897, "best_iters": [2025, 3262, 2909, 1554, 4101], "max_bin": 512, "num_leaves": 4, "colsample_bytree": 0.5, "time_s": 180.7},
    {"name": "sel_rich_te_L4_b512_cs05", "variant": "sel_rich_te", "n_cols": 57, "oof_auc": 0.947745, "delta_vs_anchor": 0.000236, "oof_logloss": 0.045221, "mean_fold_auc": 0.947833, "best_iters": [1561, 1538, 1516, 1290, 1955], "max_bin": 512, "num_leaves": 4, "colsample_bytree": 0.5, "time_s": 137.1},
    {"name": "targeted_2way_L4_b512_cs05", "variant": "targeted_2way", "n_cols": 56, "oof_auc": 0.947486, "delta_vs_anchor": -0.000023, "oof_logloss": 0.045277, "mean_fold_auc": 0.947557, "best_iters": [1911, 2273, 2986, 2744, 3554], "max_bin": 512, "num_leaves": 4, "colsample_bytree": 0.5, "time_s": 198.6},
    {"name": "raw_L2_b1024_cs05", "variant": "raw", "n_cols": 24, "oof_auc": 0.947163, "delta_vs_anchor": -0.000346, "oof_logloss": 0.045391, "mean_fold_auc": 0.947200, "best_iters": [8265, 8074, 9451, 5169, 9995], "max_bin": 1024, "num_leaves": 2, "colsample_bytree": 0.5, "time_s": 423.6},
    {"name": "raw_L3_b512_cs05", "variant": "raw", "n_cols": 24, "oof_auc": 0.947864, "delta_vs_anchor": 0.000355, "oof_logloss": 0.045186, "mean_fold_auc": 0.947917, "best_iters": [5421, 4886, 4671, 2717, 5504], "max_bin": 512, "num_leaves": 3, "colsample_bytree": 0.5, "time_s": 255.4},
    {"name": "raw_L3_b1024_cs045", "variant": "raw", "n_cols": 24, "oof_auc": 0.948018, "delta_vs_anchor": 0.000509, "oof_logloss": 0.045136, "mean_fold_auc": 0.948049, "best_iters": [5579, 4999, 5212, 3782, 4709], "max_bin": 1024, "num_leaves": 3, "colsample_bytree": 0.45, "time_s": 266.3},
    {"name": "raw_L4_b1024_cs045", "variant": "raw", "n_cols": 24, "oof_auc": 0.948062, "delta_vs_anchor": 0.000553, "oof_logloss": 0.045125, "mean_fold_auc": 0.948096, "best_iters": [4015, 4352, 3506, 2887, 4073], "max_bin": 1024, "num_leaves": 4, "colsample_bytree": 0.45, "time_s": 225.1},
    {"name": "raw_L5_b1024_cs045", "variant": "raw", "n_cols": 24, "oof_auc": 0.947894, "delta_vs_anchor": 0.000385, "oof_logloss": 0.045167, "mean_fold_auc": 0.947925, "best_iters": [3505, 2858, 3647, 2390, 2947], "max_bin": 1024, "num_leaves": 5, "colsample_bytree": 0.45, "time_s": 191.8},
]


def save_results_incremental(results: list) -> None:
    """Flush serialized metrics list to disk after every completed config."""
    clean = [{k: v for k, v in r.items() if k not in ("oof", "test_pred")} for r in results]
    with open(RESULTS_PATH, "w") as f:
        json.dump(clean, f, indent=2)


def run_5fold_lgb(
    name: str,
    X_raw: pd.DataFrame,
    y: np.ndarray,
    X_test_raw: pd.DataFrame,
    splits: list,
    variant: str,
    lgb_params: dict,
    early_stopping: int = 200,
) -> dict:
    """Run full 5-fold LightGBM on exact locked splits with float32 memory discipline."""
    t0 = time.time()
    oof = np.zeros(len(X_raw), dtype=np.float64)
    test_pred = np.zeros(len(X_test_raw), dtype=np.float64)
    fold_aucs = []
    best_iters = []
    n_cols = 0

    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va, X_te = build_item4_fold_features(
            X_raw.iloc[tr_idx], y[tr_idx],
            X_raw.iloc[va_idx], X_test_raw,
            variant=variant, seed=SEED + fold,
        )
        n_cols = int(X_tr.shape[1])
        for c in RAW_CAT_COLS:
            X_tr[c] = X_tr[c].astype("category")
            X_va[c] = X_va[c].astype("category")
            X_te[c] = X_te[c].astype("category")

        model = lgb.LGBMClassifier(**lgb_params, random_state=SEED + fold)
        model.fit(
            X_tr, y[tr_idx],
            eval_set=[(X_va, y[va_idx])],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
        )
        va_p = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        best_iters.append(int(model.best_iteration_))
        print(f"  [{name}] Fold {fold} AUC={f_auc:.6f} iter={model.best_iteration_:4d}", flush=True)
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    elapsed = round(time.time() - t0, 1)
    delta = full_auc - ANCHOR_OOF_AUC
    print(
        f"[{name:30s}] cols={n_cols:2d} | OOF AUC={full_auc:.6f} ({delta:+.6f}) | "
        f"mean={np.mean(fold_aucs):.6f} | LogLoss={full_ll:.6f} | iters={best_iters} | {elapsed}s",
        flush=True,
    )
    return {
        "name": name,
        "variant": variant,
        "n_cols": n_cols,
        "oof_auc": full_auc,
        "delta_vs_anchor": round(delta, 6),
        "oof_logloss": full_ll,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "fold_aucs": fold_aucs,
        "best_iters": best_iters,
        "max_bin": int(lgb_params.get("max_bin", 255)),
        "num_leaves": int(lgb_params["num_leaves"]),
        "colsample_bytree": float(lgb_params["colsample_bytree"]),
        "time_s": elapsed,
        "oof": oof,
        "test_pred": test_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-remaining", action="store_true")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    features = [c for c in test.columns if c != "id"]
    X_raw = train[features].copy()
    X_test_raw = test[features].copy()
    y = train["is_fraud"].astype(np.int32).values
    splits = get_cv_splits(y)

    base_512 = {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 10000,
        "learning_rate": 0.03,
        "num_leaves": 4,
        "max_bin": 512,
        "min_child_samples": 150,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "n_jobs": -1,
        "verbose": -1,
    }

    if args.only_remaining:
        results = list(COMPLETED_FROM_LOG)
        save_results_incremental(results)
        done_names = {r["name"] for r in results}
    else:
        results = []
        done_names = set()

    all_configs = [
        ("raw_e2_tight_prior_L5_b255", "raw_e2", {
            "objective": "binary", "metric": "auc", "n_estimators": 5000, "learning_rate": 0.04,
            "num_leaves": 5, "max_bin": 255, "min_child_samples": 100,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
            "reg_alpha": 1.0, "reg_lambda": 5.0, "n_jobs": -1, "verbose": -1,
        }, 100),
        ("raw_L4_b512_cs05", "raw", {**base_512, "colsample_bytree": 0.6}, 200),
        ("raw_e2_L4_b512_cs05", "raw_e2", base_512, 200),
        ("sel_rich_te_L4_b512_cs05", "sel_rich_te", base_512, 200),
        ("targeted_2way_L4_b512_cs05", "targeted_2way", base_512, 200),
        ("raw_L2_b1024_cs05", "raw", {**base_512, "num_leaves": 2, "max_bin": 1024, "colsample_bytree": 0.5, "min_child_samples": 200}, 200),
        ("raw_L3_b512_cs05", "raw", {**base_512, "num_leaves": 3, "max_bin": 512, "colsample_bytree": 0.5, "min_child_samples": 180}, 200),
        ("raw_L3_b1024_cs045", "raw", {**base_512, "num_leaves": 3, "max_bin": 1024, "colsample_bytree": 0.45, "min_child_samples": 180}, 200),
        ("raw_L4_b1024_cs045", "raw", {**base_512, "num_leaves": 4, "max_bin": 1024, "colsample_bytree": 0.45, "min_child_samples": 150}, 200),
        ("raw_L5_b1024_cs045", "raw", {**base_512, "num_leaves": 5, "max_bin": 1024, "colsample_bytree": 0.45, "min_child_samples": 150}, 200),
        ("raw_L3_b1024_cs06", "raw", {**base_512, "num_leaves": 3, "max_bin": 1024, "colsample_bytree": 0.6, "min_child_samples": 200}, 200),
    ]

    for exp_name, var, prm, es in all_configs:
        if exp_name in done_names:
            continue
        res = run_5fold_lgb(exp_name, X_raw, y, X_test_raw, splits, var, prm, early_stopping=es)
        results.append(res)
        save_results_incremental(results)
        # Persist .npy predictions for newly executed winning or candidate runs
        np.save(OOF_DIR / f"oof_{exp_name}.npy", res["oof"])
        np.save(OOF_DIR / f"pred_{exp_name}.npy", res["test_pred"])

    winner = max(results, key=lambda r: r["oof_auc"])
    print(
        f"\n=== ITEM 4 WINNER: {winner['name']} | OOF AUC={winner['oof_auc']:.6f} "
        f"({winner['delta_vs_anchor']:+.6f} vs anchor {ANCHOR_OOF_AUC:.6f}) ===",
        flush=True,
    )

    if "oof" in winner and winner["oof_auc"] > ANCHOR_OOF_AUC:
        np.save(OOF_DIR / "oof_lgb_item4.npy", winner["oof"])
        np.save(OOF_DIR / "pred_lgb_item4.npy", winner["test_pred"])
        sub = pd.DataFrame({"id": test["id"], "is_fraud": winner["test_pred"]})
        validate_submission(sub, sample_sub, SUB_DIR / "lgb_item4.csv")
    elif "oof" not in winner:
        print(
            f"NOTE: Overall winner '{winner['name']}' completed in the earlier run before OOF saving; "
            f"its OOF/submission was not re-run per instruction and will be generated as our Item 5 LightGBM model.",
            flush=True,
        )

    print(f"Incremental results saved to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
