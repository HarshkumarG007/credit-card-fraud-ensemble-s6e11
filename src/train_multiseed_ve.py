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

from build_view_e import (
    CAT_COLS_VE,
    add_view_e_static_features,
    build_view_e_fold,
    load_oracle_arrays,
    load_oracle_v2_arrays,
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

VE_CANDIDATES = {
    "lgb": {
        "ve_name": "lgb_ve",
        "vd_refs": ["lgb_vd", "lgb_L3_vd"],
        "vd_3seed": "lgb_vd_3seed",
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
    "xgb": {
        "ve_name": "xgb_lg4_ve",
        "vd_refs": ["xgb_lg4_vd"],
        "vd_3seed": "xgb_vd_3seed",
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
    "cat": {
        "ve_name": "cat_ve",
        "vd_refs": ["cat_vd", "cat_d3_vd"],
        "vd_3seed": "cat_vd_3seed",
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
            "allow_writing_files": False,
            "verbose": 0,
        },
    },
}


def seed_paths(cfg_name: str, seed_val: int) -> tuple[Path, Path]:
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    return (
        SEEDS_DIR / f"{cfg_name}_s{seed_val}_oof.npy",
        SEEDS_DIR / f"{cfg_name}_s{seed_val}_pred.npy",
    )


def run_seed_worker(fam: str, seed_val: int) -> None:
    cfg = VE_CANDIDATES[fam]
    ve_name = cfg["ve_name"]
    oof_p, pred_p = seed_paths(ve_name, seed_val)
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_p.exists() and pred_p.exists():
        auc = float(roc_auc_score(y, np.load(oof_p)))
        print(f"[SKIP SEED] {ve_name} s{seed_val} exists | AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    oracle_v2_data = load_oracle_v2_arrays()
    tr_static, te_static, kept_vb_cols = add_view_e_static_features(
        X_raw, X_test_raw, oracle_data, oracle_v2_data
    )
    free_mem(X_raw, X_test_raw, oracle_data, oracle_v2_data)

    splits = get_cv_splits(y)
    oof = np.zeros(len(tr_static), dtype=np.float64)
    test_pred = np.zeros(len(te_static), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        X_tr, X_va, X_te, _ = build_view_e_fold(
            tr_static.iloc[tr_idx],
            y[tr_idx],
            tr_static.iloc[va_idx],
            te_static,
            kept_vb_cols,
            seed=SEED + fold,
        )

        params = dict(cfg["params"])
        if fam in ("lgb", "xgb"):
            for c in CAT_COLS_VE:
                tr_s = X_tr[c].astype(str)
                cats = sorted(tr_s.unique().tolist())
                dt = pd.CategoricalDtype(categories=cats, ordered=False)
                X_tr[c] = tr_s.astype(dt)
                X_va[c] = X_va[c].astype(str).astype(dt)
                X_te[c] = X_te[c].astype(str).astype(dt)
            if fam == "lgb":
                model = lgb.LGBMClassifier(**params, random_state=seed_val + fold)
                model.fit(
                    X_tr,
                    y[tr_idx],
                    eval_set=[(X_va, y[va_idx])],
                    callbacks=[lgb.early_stopping(200, verbose=False)],
                )
                it = int(model.best_iteration_)
            else:
                model = xgb.XGBClassifier(**params, random_state=seed_val + fold)
                model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], verbose=False)
                it = int(model.best_iteration)
        else:
            for c in CAT_COLS_VE:
                X_tr[c] = X_tr[c].astype(str)
                X_va[c] = X_va[c].astype(str)
                X_te[c] = X_te[c].astype(str)
            model = CatBoostClassifier(**params, random_seed=seed_val + fold)
            model.fit(X_tr, y[tr_idx], cat_features=CAT_COLS_VE, eval_set=(X_va, y[va_idx]))
            it = int(model.get_best_iteration())

        va_p = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(
            f"[{ve_name}:s{seed_val}] Fold {fold} | AUC={roc_auc_score(y[va_idx], va_p):.6f} | "
            f"iter={it:4d} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof))
    np.save(oof_p, oof)
    np.save(pred_p, test_pred)
    print(f"=== [{ve_name}:s{seed_val}] Full OOF AUC={full_auc:.6f} | {time.time() - t0:.1f}s ===", flush=True)


def make_cpu_env() -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "10"
    env["MKL_NUM_THREADS"] = "10"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "10"
    return env


def run_worker_pair(gpu_fam: str | None, cpu_fam: str | None, seed_val: int, env: dict) -> None:
    ram_used = get_ram_used_gb()
    print(f"\n=== [View E Seed s{seed_val}] RAM={ram_used:.2f} GB (ceiling={RAM_LIMIT_GB:.2f} GB) ===", flush=True)
    if gpu_fam and cpu_fam and ram_used < RAM_LIMIT_GB:
        print(f">>> [CONCURRENT] GPU={gpu_fam} (s{seed_val}) + CPU={cpu_fam} (s{seed_val})", flush=True)
        pg = subprocess.Popen([sys.executable, "-u", __file__, "--worker", gpu_fam, "--seed", str(seed_val)], env=env)
        pc = subprocess.Popen([sys.executable, "-u", __file__, "--worker", cpu_fam, "--seed", str(seed_val)], env=env)
        rg, rc = pg.wait(), pc.wait()
        if rg != 0 or rc != 0:
            raise RuntimeError(f"Seed wave failed: {gpu_fam}={rg}, {cpu_fam}={rc}")
        return

    for fam in (gpu_fam, cpu_fam):
        if fam:
            subprocess.run([sys.executable, "-u", __file__, "--worker", fam, "--seed", str(seed_val)], env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None, choices=["lgb", "xgb", "cat"])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.worker is not None:
        run_seed_worker(args.worker, args.seed)
        return

    t_all = time.time()
    _, y, _, _, _ = load_raw_data()

    print("=== VIEW E vs VIEW D WINNER CHECK FOR 3-SEED BAGGING ===", flush=True)
    active_fams: dict[str, dict] = {}
    summary: dict[str, dict] = {}

    for fam, meta in VE_CANDIDATES.items():
        ve_name = meta["ve_name"]
        ve_oof = np.load(OOF_DIR / f"oof_{ve_name}.npy")
        ve_auc = float(roc_auc_score(y, ve_oof))

        best_vd_name = None
        best_vd_auc = -1.0
        for rname in meta["vd_refs"]:
            rp = OOF_DIR / f"oof_{rname}.npy"
            if rp.exists():
                ra = float(roc_auc_score(y, np.load(rp)))
                if ra > best_vd_auc:
                    best_vd_auc = ra
                    best_vd_name = rname

        ve_won = ve_auc >= best_vd_auc
        print(
            f"  {fam:4s} | View E ({ve_name})={ve_auc:.6f} vs best View D ({best_vd_name})={best_vd_auc:.6f} | "
            f"bag_view_e={ve_won}",
            flush=True,
        )
        if ve_won:
            active_fams[fam] = {"base": ve_name, "s42_auc": ve_auc}
        else:
            vd3_path = OOF_DIR / f"oof_{meta['vd_3seed']}.npy"
            vd3_auc = float(roc_auc_score(y, np.load(vd3_path))) if vd3_path.exists() else None
            print(
                f"  -> Skipping View E 3-seed for {fam}; preserving existing View D bag {meta['vd_3seed']} (AUC={vd3_auc})",
                flush=True,
            )
            summary[f"{fam}_ve_3seed"] = {
                "skipped_view_e": True,
                "ve_auc": ve_auc,
                "best_vd_name": best_vd_name,
                "best_vd_auc": best_vd_auc,
                "preserved_bag": meta["vd_3seed"],
                "preserved_bag_auc": vd3_auc,
            }

    env = make_cpu_env()
    for seed_val in SEEDS_EXTRA:
        gpu_xgb = "xgb" if "xgb" in active_fams else None
        cpu_lgb = "lgb" if "lgb" in active_fams else None
        if gpu_xgb or cpu_lgb:
            run_worker_pair(gpu_xgb, cpu_lgb, seed_val, env)
        if "cat" in active_fams:
            run_worker_pair("cat", None, seed_val, env)

    print("\n=== VIEW E 3-SEED LOGIT-SPACE BAGGING SUMMARY ===", flush=True)
    for fam, info in active_fams.items():
        ve_name = info["base"]
        s42_auc = info["s42_auc"]
        oofs = [np.load(OOF_DIR / f"oof_{ve_name}.npy").astype(np.float64)]
        preds = [np.load(OOF_DIR / f"pred_{ve_name}.npy").astype(np.float64)]
        seed_aucs = {str(SEED): s42_auc}
        for s in SEEDS_EXTRA:
            op, pp = seed_paths(ve_name, s)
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
        out_name = f"{fam}_ve_3seed"
        np.save(OOF_DIR / f"oof_{out_name}.npy", oof_3)
        np.save(OOF_DIR / f"pred_{out_name}.npy", pred_3)
        print(
            f"  {out_name:14s} (base={ve_name:10s}) | s42={s42_auc:.6f} -> 3seed={bag_auc:.6f} "
            f"({delta:+.6f}) | LogLoss={bag_ll:.6f}",
            flush=True,
        )
        summary[out_name] = {
            "skipped_view_e": False,
            "base_config": ve_name,
            "seed_aucs": seed_aucs,
            "bag_3seed_oof_auc": bag_auc,
            "bag_3seed_oof_logloss": bag_ll,
            "delta_vs_seed42": delta,
        }
        del oofs, preds, oof_3, pred_3
        gc.collect()

    with open(REP_DIR / "item9_ve_multiseed_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== ITEM 9 STAGE 4 COMPLETE IN {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
