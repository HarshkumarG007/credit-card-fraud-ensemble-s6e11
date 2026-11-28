import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
import xgboost as xgb

from build_view_d import (
    CAT_COLS_VD,
    add_view_d_static_features,
    build_view_d_fold,
    load_oracle_arrays,
)
from build_view_d_plus import (
    CAT_COLS_VDP,
    add_view_d_plus_static_features,
    build_view_d_plus_fold,
)
from utils import (
    N_SPLITS,
    OOF_DIR,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    get_ram_used_gb,
    load_raw_data,
)

warnings.filterwarnings("ignore")

RAM_LIMIT_GB = 11.5
SEEDS_EXTRA = [2026, 777]
SEEDS_DIR = OOF_DIR / "seeds"

CANDIDATES = {
    "lgb_vd": {
        "family": "lgb", "view": "view_d",
        "params": {
            "objective": "binary", "metric": "auc", "n_estimators": 10000, "learning_rate": 0.02,
            "num_leaves": 4, "max_bin": 1024, "min_child_samples": 200, "subsample": 0.8,
            "subsample_freq": 1, "colsample_bytree": 0.35, "reg_alpha": 1.0, "reg_lambda": 10.0,
            "n_jobs": 10, "verbose": -1,
        },
    },
    "lgb_L3_vd": {
        "family": "lgb", "view": "view_d",
        "params": {
            "objective": "binary", "metric": "auc", "n_estimators": 10000, "learning_rate": 0.02,
            "num_leaves": 3, "max_bin": 1024, "min_child_samples": 200, "subsample": 0.8,
            "subsample_freq": 1, "colsample_bytree": 0.35, "reg_alpha": 1.0, "reg_lambda": 10.0,
            "n_jobs": 10, "verbose": -1,
        },
    },
    "lgb_vdp": {
        "family": "lgb", "view": "view_d_plus",
        "params": {
            "objective": "binary", "metric": "auc", "n_estimators": 10000, "learning_rate": 0.02,
            "num_leaves": 4, "max_bin": 1024, "min_child_samples": 200, "subsample": 0.8,
            "subsample_freq": 1, "colsample_bytree": 0.35, "reg_alpha": 1.0, "reg_lambda": 10.0,
            "n_jobs": 10, "verbose": -1,
        },
    },
    "xgb_lg4_vd": {
        "family": "xgb", "view": "view_d",
        "params": {
            "n_estimators": 10000, "learning_rate": 0.02, "grow_policy": "lossguide", "max_depth": 0,
            "max_leaves": 4, "max_bin": 1024, "colsample_bytree": 0.35, "subsample": 0.8,
            "min_child_weight": 50, "reg_lambda": 15.0, "reg_alpha": 1.0, "tree_method": "hist",
            "device": "cuda", "enable_categorical": True, "eval_metric": "auc", "early_stopping_rounds": 200,
        },
    },
    "xgb_lg4_vdp": {
        "family": "xgb", "view": "view_d_plus",
        "params": {
            "n_estimators": 10000, "learning_rate": 0.02, "grow_policy": "lossguide", "max_depth": 0,
            "max_leaves": 4, "max_bin": 1024, "colsample_bytree": 0.35, "subsample": 0.8,
            "min_child_weight": 50, "reg_lambda": 15.0, "reg_alpha": 1.0, "tree_method": "hist",
            "device": "cuda", "enable_categorical": True, "eval_metric": "auc", "early_stopping_rounds": 200,
        },
    },
    "cat_vd": {
        "family": "cat", "view": "view_d",
        "params": {
            "iterations": 10000, "learning_rate": 0.03, "depth": 4, "border_count": 254,
            "l2_leaf_reg": 10.0, "eval_metric": "AUC", "task_type": "GPU", "gpu_ram_part": 0.75,
            "early_stopping_rounds": 250, "verbose": 0,
        },
    },
    "cat_d3_vd": {
        "family": "cat", "view": "view_d",
        "params": {
            "iterations": 10000, "learning_rate": 0.03, "depth": 3, "border_count": 254,
            "l2_leaf_reg": 10.0, "eval_metric": "AUC", "task_type": "GPU", "gpu_ram_part": 0.75,
            "early_stopping_rounds": 250, "verbose": 0,
        },
    },
    "cat_vdp": {
        "family": "cat", "view": "view_d_plus",
        "params": {
            "iterations": 10000, "learning_rate": 0.03, "depth": 4, "border_count": 254,
            "l2_leaf_reg": 10.0, "eval_metric": "AUC", "task_type": "GPU", "gpu_ram_part": 0.75,
            "early_stopping_rounds": 250, "verbose": 0,
        },
    },
}


def seed_paths(cfg_name: str, seed_val: int) -> tuple[Path, Path]:
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    return (
        SEEDS_DIR / f"{cfg_name}_s{seed_val}_oof.npy",
        SEEDS_DIR / f"{cfg_name}_s{seed_val}_pred.npy",
    )


def run_seed_worker(cfg_name: str, seed_val: int) -> None:
    cfg = CANDIDATES[cfg_name]
    oof_p, pred_p = seed_paths(cfg_name, seed_val)
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_p.exists() and pred_p.exists():
        auc = float(roc_auc_score(y, np.load(oof_p)))
        print(f"[SKIP SEED] {cfg_name} s{seed_val} exists | AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    if cfg["view"] == "view_d_plus":
        tr_static, te_static, kept_vb_cols = add_view_d_plus_static_features(X_raw, X_test_raw, oracle_data)
        cat_cols = CAT_COLS_VDP
    else:
        tr_static, te_static, kept_vb_cols = add_view_d_static_features(X_raw, X_test_raw, oracle_data)
        cat_cols = CAT_COLS_VD
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    oof = np.zeros(len(tr_static), dtype=np.float64)
    test_pred = np.zeros(len(te_static), dtype=np.float64)
    cb_dir = REP_DIR / "catboost_info"
    cb_dir.mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        if cfg["view"] == "view_d_plus":
            X_tr, X_va, X_te, _ = build_view_d_plus_fold(
                tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED + fold
            )
        else:
            X_tr, X_va, X_te, _ = build_view_d_fold(
                tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED + fold
            )

        fam = cfg["family"]
        params = dict(cfg["params"])
        if fam in ("lgb", "xgb"):
            for c in cat_cols:
                tr_s = X_tr[c].astype(str)
                cats = sorted(tr_s.unique().tolist())
                dt = pd.CategoricalDtype(categories=cats, ordered=False)
                X_tr[c] = tr_s.astype(dt)
                X_va[c] = X_va[c].astype(str).astype(dt)
                X_te[c] = X_te[c].astype(str).astype(dt)
            if fam == "lgb":
                model = lgb.LGBMClassifier(**params, random_state=seed_val + fold)
                model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], callbacks=[lgb.early_stopping(200, verbose=False)])
                it = int(model.best_iteration_)
            else:
                model = xgb.XGBClassifier(**params, random_state=seed_val + fold)
                model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], verbose=False)
                it = int(model.best_iteration)
        else:
            for c in cat_cols:
                X_tr[c] = X_tr[c].astype(str)
                X_va[c] = X_va[c].astype(str)
                X_te[c] = X_te[c].astype(str)
            model = CatBoostClassifier(**params, train_dir=str(cb_dir), random_seed=seed_val + fold)
            model.fit(X_tr, y[tr_idx], cat_features=cat_cols, eval_set=(X_va, y[va_idx]))
            it = int(model.get_best_iteration())

        va_p = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(f"[{cfg_name}:s{seed_val}] Fold {fold} | AUC={roc_auc_score(y[va_idx], va_p):.6f} | iter={it:4d} | {time.time() - ft0:.1f}s", flush=True)
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof))
    np.save(oof_p, oof)
    np.save(pred_p, test_pred)
    print(f"=== [{cfg_name}:s{seed_val}] Full OOF AUC={full_auc:.6f} | {time.time() - t0:.1f}s ===", flush=True)


def make_cpu_env() -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "10"
    env["MKL_NUM_THREADS"] = "10"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "10"
    return env


def run_worker_pair(gpu_cfg: str | None, cpu_cfg: str | None, seed_val: int, env: dict) -> None:
    ram_used = get_ram_used_gb()
    print(f"\n=== [Item 9 Seed s{seed_val}] RAM={ram_used:.2f} GB (ceiling={RAM_LIMIT_GB:.2f} GB) ===", flush=True)
    if gpu_cfg and cpu_cfg and ram_used < RAM_LIMIT_GB:
        print(f">>> [CONCURRENT] GPU={gpu_cfg} (s{seed_val}) + CPU={cpu_cfg} (s{seed_val})", flush=True)
        pg = subprocess.Popen([sys.executable, "-u", __file__, "--worker", gpu_cfg, "--seed", str(seed_val)], env=env)
        pc = subprocess.Popen([sys.executable, "-u", __file__, "--worker", cpu_cfg, "--seed", str(seed_val)], env=env)
        rg, rc = pg.wait(), pc.wait()
        if rg != 0 or rc != 0:
            raise RuntimeError(f"Seed wave failed: {gpu_cfg}={rg}, {cpu_cfg}={rc}")
        return

    for cfg in (gpu_cfg, cpu_cfg):
        if cfg:
            subprocess.run([sys.executable, "-u", __file__, "--worker", cfg, "--seed", str(seed_val)], env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.worker is not None:
        run_seed_worker(args.worker, args.seed)
        return

    t_all = time.time()
    _, y, _, _, _ = load_raw_data()
    winners: dict[str, tuple[str, float]] = {}
    print("=== Item 9 Family Winner Selection (View D vs View D+) ===", flush=True)
    for cfg_name, meta in CANDIDATES.items():
        op = OOF_DIR / f"oof_{cfg_name}.npy"
        pp = OOF_DIR / f"pred_{cfg_name}.npy"
        if not (op.exists() and pp.exists()):
            continue
        auc = float(roc_auc_score(y, np.load(op)))
        fam = meta["family"]
        print(f"  {fam:4s} | {cfg_name:12s} | OOF AUC={auc:.6f}", flush=True)
        if fam not in winners or auc > winners[fam][1]:
            winners[fam] = (cfg_name, auc)

    assert set(winners.keys()) == {"lgb", "xgb", "cat"}, f"Missing family winner: {winners}"
    print("Selected winners for 3-seed bagging:", winners, flush=True)

    env = make_cpu_env()
    for seed_val in SEEDS_EXTRA:
        run_worker_pair(winners["xgb"][0], winners["lgb"][0], seed_val, env)
        run_worker_pair(winners["cat"][0], None, seed_val, env)

    summary = {}
    print("\n=== Item 9 3-Seed Logit-Space Bagging Summary ===", flush=True)
    for fam, (cfg_name, s42_auc) in winners.items():
        oofs = [np.load(OOF_DIR / f"oof_{cfg_name}.npy").astype(np.float64)]
        preds = [np.load(OOF_DIR / f"pred_{cfg_name}.npy").astype(np.float64)]
        seed_aucs = {str(SEED): s42_auc}
        for s in SEEDS_EXTRA:
            op, pp = seed_paths(cfg_name, s)
            oa = np.load(op).astype(np.float64)
            pa = np.load(pp).astype(np.float64)
            seed_aucs[str(s)] = float(roc_auc_score(y, oa))
            oofs.append(oa)
            preds.append(pa)

        oof_3 = expit(np.mean([logit(np.clip(a, 1e-6, 1.0 - 1e-6)) for a in oofs], axis=0))
        pred_3 = expit(np.mean([logit(np.clip(a, 1e-6, 1.0 - 1e-6)) for a in preds], axis=0))
        bag_auc = float(roc_auc_score(y, oof_3))
        bag_ll = float(log_loss(y, np.clip(oof_3, 1e-15, 1.0 - 1e-15)))
        delta = bag_auc - s42_auc
        out_name = f"{fam}_vd_3seed"
        np.save(OOF_DIR / f"oof_{out_name}.npy", oof_3)
        np.save(OOF_DIR / f"pred_{out_name}.npy", pred_3)
        print(
            f"  {out_name:14s} (base={cfg_name:12s}) | s42={s42_auc:.6f} -> 3seed={bag_auc:.6f} ({delta:+.6f}) | LogLoss={bag_ll:.6f}",
            flush=True,
        )
        summary[out_name] = {
            "base_config": cfg_name,
            "seed_aucs": seed_aucs,
            "bag_3seed_oof_auc": bag_auc,
            "bag_3seed_oof_logloss": bag_ll,
            "delta_vs_seed42": delta,
        }
        del oofs, preds, oof_3, pred_3
        gc.collect()

    with open(REP_DIR / "item9_multiseed_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== Item 9 Stage 3 complete in {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
