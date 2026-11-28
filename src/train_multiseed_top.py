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

from build_view_b import add_view_b_static_features, build_view_b_fold, load_oracle_arrays
from build_view_c import CAT_COLS_VC, add_view_c_static_features, build_view_c_fold
from utils import (
    N_SPLITS,
    OOF_DIR,
    RAW_CAT_COLS,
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

CANDIDATE_CONFIGS = {
    "lgb_view_b": {
        "family": "lgb",
        "device_kind": "cpu",
        "view": "view_b",
        "params": {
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
        },
    },
    "lgb_vc": {
        "family": "lgb",
        "device_kind": "cpu",
        "view": "view_c",
        "params": {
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
        },
    },
    "xgb_view_b": {
        "family": "xgb",
        "device_kind": "gpu",
        "view": "view_b",
        "params": {
            "n_estimators": 10000,
            "learning_rate": 0.02,
            "max_depth": 3,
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
        },
    },
    "xgb_lg4_vc": {
        "family": "xgb",
        "device_kind": "gpu",
        "view": "view_c",
        "params": {
            "n_estimators": 10000,
            "learning_rate": 0.02,
            "grow_policy": "lossguide",
            "max_depth": 0,
            "max_leaves": 4,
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
        },
    },
    "xgb_lg6_vc": {
        "family": "xgb",
        "device_kind": "gpu",
        "view": "view_c",
        "params": {
            "n_estimators": 10000,
            "learning_rate": 0.02,
            "grow_policy": "lossguide",
            "max_depth": 0,
            "max_leaves": 6,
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
        },
    },
    "cat_view_b": {
        "family": "cat",
        "device_kind": "gpu",
        "view": "view_b",
        "params": {
            "iterations": 10000,
            "learning_rate": 0.03,
            "depth": 4,
            "border_count": 254,
            "l2_leaf_reg": 10.0,
            "eval_metric": "AUC",
            "task_type": "GPU",
            "gpu_ram_part": 0.75,
            "early_stopping_rounds": 250,
            "verbose": 0,
        },
    },
    "cat_vc": {
        "family": "cat",
        "device_kind": "gpu",
        "view": "view_c",
        "params": {
            "iterations": 10000,
            "learning_rate": 0.03,
            "depth": 4,
            "border_count": 254,
            "l2_leaf_reg": 10.0,
            "eval_metric": "AUC",
            "task_type": "GPU",
            "gpu_ram_part": 0.75,
            "early_stopping_rounds": 250,
            "verbose": 0,
        },
    },
}


def seed_paths(config_name: str, seed_val: int) -> tuple[Path, Path]:
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    return (
        SEEDS_DIR / f"{config_name}_s{seed_val}_oof.npy",
        SEEDS_DIR / f"{config_name}_s{seed_val}_pred.npy",
    )


def train_single_seed_worker(config_name: str, seed_val: int) -> None:
    """Train one 5-fold run for (config_name, seed_val) and save under oof/seeds/."""
    cfg = CANDIDATE_CONFIGS[config_name]
    oof_path, pred_path = seed_paths(config_name, seed_val)
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_path.exists() and pred_path.exists():
        auc = float(roc_auc_score(y, np.load(oof_path)))
        print(f"[SKIP SEED] {config_name} seed={seed_val} exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    if cfg["view"] == "view_b":
        tr_static, te_static, _ = add_view_b_static_features(X_raw, X_test_raw, oracle_data, None)
        kept_vb_cols = None
        cat_cols = RAW_CAT_COLS
    else:
        tr_static, te_static, kept_vb_cols = add_view_c_static_features(X_raw, X_test_raw, oracle_data)
        cat_cols = CAT_COLS_VC
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    oof = np.zeros(len(tr_static), dtype=np.float64)
    test_pred = np.zeros(len(te_static), dtype=np.float64)
    fold_aucs = []

    cb_dir = REP_DIR / "catboost_info"
    cb_dir.mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        if cfg["view"] == "view_b":
            X_tr, X_va, X_te, _ = build_view_b_fold(
                tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, seed=SEED + fold
            )
        else:
            X_tr, X_va, X_te, _ = build_view_c_fold(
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
                best_iter = int(model.best_iteration_)
            else:
                model = xgb.XGBClassifier(**params, random_state=seed_val + fold)
                model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], verbose=False)
                best_iter = int(model.best_iteration)
        else:
            for c in cat_cols:
                X_tr[c] = X_tr[c].astype(str)
                X_va[c] = X_va[c].astype(str)
                X_te[c] = X_te[c].astype(str)
            model = CatBoostClassifier(**params, train_dir=str(cb_dir), random_seed=seed_val + fold)
            model.fit(X_tr, y[tr_idx], cat_features=cat_cols, eval_set=(X_va, y[va_idx]))
            best_iter = int(model.get_best_iteration())

        va_p = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        print(
            f"[{config_name}:s{seed_val}] Fold {fold} | AUC={f_auc:.6f} | iter={best_iter:4d} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof))
    np.save(oof_path, oof)
    np.save(pred_path, test_pred)
    print(f"=== [{config_name}:s{seed_val}] Full OOF AUC={full_auc:.6f} | {time.time() - t0:.1f}s ===", flush=True)


def make_cpu_env() -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "10"
    env["MKL_NUM_THREADS"] = "10"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "10"
    return env


def run_worker_pair(gpu_cfg: str | None, cpu_cfg: str | None, seed_val: int, env: dict) -> None:
    """Launch at most 1 GPU worker + 1 CPU worker respecting the 11.5 GB RAM gate."""
    ram_used = get_ram_used_gb()
    print(f"\n=== [MultiSeed Wave s{seed_val}] RAM used={ram_used:.2f} GB (ceiling={RAM_LIMIT_GB:.2f} GB) ===", flush=True)
    if gpu_cfg and cpu_cfg and ram_used < RAM_LIMIT_GB:
        print(f">>> [CONCURRENT] GPU={gpu_cfg} (s{seed_val}) + CPU={cpu_cfg} (s{seed_val})", flush=True)
        p_gpu = subprocess.Popen([sys.executable, "-u", __file__, "--worker", gpu_cfg, "--seed", str(seed_val)], env=env)
        p_cpu = subprocess.Popen([sys.executable, "-u", __file__, "--worker", cpu_cfg, "--seed", str(seed_val)], env=env)
        rc_g = p_gpu.wait()
        rc_c = p_cpu.wait()
        if rc_g != 0 or rc_c != 0:
            raise RuntimeError(f"Worker pair failed: {gpu_cfg}={rc_g}, {cpu_cfg}={rc_c}")
        return

    for cfg in (gpu_cfg, cpu_cfg):
        if cfg:
            print(f">>> [SEQ WORKER] {cfg} (s{seed_val}) | RAM={get_ram_used_gb():.2f} GB", flush=True)
            subprocess.run([sys.executable, "-u", __file__, "--worker", cfg, "--seed", str(seed_val)], env=env, check=True)


def select_best_per_family(y: np.ndarray) -> dict[str, tuple[str, float]]:
    """Select the highest-OOF View B / View C config per model family (lgb, xgb, cat)."""
    best: dict[str, tuple[str, float]] = {}
    print("=== Multi-Seed Family Candidate Selection (View B vs View C) ===", flush=True)
    for cfg_name, meta in CANDIDATE_CONFIGS.items():
        oof_p = OOF_DIR / f"oof_{cfg_name}.npy"
        pred_p = OOF_DIR / f"pred_{cfg_name}.npy"
        if not (oof_p.exists() and pred_p.exists()):
            print(f"  [MISS] {cfg_name} not on disk", flush=True)
            continue
        auc = float(roc_auc_score(y, np.load(oof_p)))
        fam = meta["family"]
        print(f"  {fam:4s} | {cfg_name:14s} | OOF AUC={auc:.6f}", flush=True)
        if fam not in best or auc > best[fam][1]:
            best[fam] = (cfg_name, auc)
    print("Selected winners for 3-seed bagging:", best, flush=True)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None, help="Config name to run as worker")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed for worker mode")
    args = parser.parse_args()

    if args.worker is not None:
        train_single_seed_worker(args.worker, args.seed)
        return

    t_all = time.time()
    _, y, _, _, _ = load_raw_data()
    winners = select_best_per_family(y)
    assert set(winners.keys()) == {"lgb", "xgb", "cat"}, f"Missing family winner: {winners}"

    env = make_cpu_env()
    lgb_win = winners["lgb"][0]
    xgb_win = winners["xgb"][0]
    cat_win = winners["cat"][0]

    # Run XGB (GPU) + LGB (CPU) concurrently for each extra seed, then CatBoost (GPU) sequentially
    for seed_val in SEEDS_EXTRA:
        run_worker_pair(xgb_win, lgb_win, seed_val, env)
        run_worker_pair(cat_win, None, seed_val, env)

    # Blend 3 seeds (42, 2026, 777) in logit space and persist oof_<family>_3seed.npy / pred_<family>_3seed.npy
    summary = {}
    print("\n=== 3-Seed Logit-Space Bagging Summary ===", flush=True)
    for fam, (cfg_name, s42_auc) in winners.items():
        oof_s42 = np.load(OOF_DIR / f"oof_{cfg_name}.npy").astype(np.float64)
        pred_s42 = np.load(OOF_DIR / f"pred_{cfg_name}.npy").astype(np.float64)
        oof_list = [oof_s42]
        pred_list = [pred_s42]
        seed_aucs = {str(SEED): s42_auc}

        for s in SEEDS_EXTRA:
            op, pp = seed_paths(cfg_name, s)
            o_arr = np.load(op).astype(np.float64)
            p_arr = np.load(pp).astype(np.float64)
            seed_aucs[str(s)] = float(roc_auc_score(y, o_arr))
            oof_list.append(o_arr)
            pred_list.append(p_arr)

        oof_3 = expit(np.mean([logit(np.clip(a, 1e-6, 1.0 - 1e-6)) for a in oof_list], axis=0))
        pred_3 = expit(np.mean([logit(np.clip(a, 1e-6, 1.0 - 1e-6)) for a in pred_list], axis=0))

        bag_auc = float(roc_auc_score(y, oof_3))
        bag_ll = float(log_loss(y, np.clip(oof_3, 1e-15, 1.0 - 1e-15)))
        delta = bag_auc - s42_auc
        out_name = f"{fam}_3seed"
        np.save(OOF_DIR / f"oof_{out_name}.npy", oof_3)
        np.save(OOF_DIR / f"pred_{out_name}.npy", pred_3)
        print(
            f"  {out_name:12s} (base={cfg_name:12s}) | s42={s42_auc:.6f} -> 3seed={bag_auc:.6f} ({delta:+.6f}) | LogLoss={bag_ll:.6f}",
            flush=True,
        )
        summary[out_name] = {
            "base_config": cfg_name,
            "seed_aucs": seed_aucs,
            "bag_3seed_oof_auc": bag_auc,
            "bag_3seed_oof_logloss": bag_ll,
            "delta_vs_seed42": delta,
        }
        del oof_list, pred_list, oof_3, pred_3
        gc.collect()

    with open(REP_DIR / "multiseed_bagging_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== Stage 4 Multi-Seed Bagging complete in {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
