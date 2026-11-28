import argparse
import json
import os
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
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
import xgboost as xgb

from build_view_b import ORACLE_LOGIT_KEYS, PRIOR_KEYS
from build_view_e import (
    CAT_COLS_VE,
    ORACLE_V2_COLS,
    add_view_e_static_features,
    build_view_e_fold,
    load_oracle_arrays,
    load_oracle_v2_arrays,
)
from utils import (
    BIN_FLAGS,
    N_SPLITS,
    OOF_DIR,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    get_ram_used_gb,
    load_raw_data,
    oof_exists,
)

warnings.filterwarnings("ignore")

RAM_LIMIT_GB = 11.5

MODEL_SPECS = {
    "lgb_ve": {"kind": "lgb", "num_leaves": 4, "colsample": 0.35, "lr": 0.02, "n_est": 10000, "es": 200},
    "lgb_stump_ve": {"kind": "lgb", "num_leaves": 2, "colsample": 0.45, "lr": 0.03, "n_est": 15000, "es": 250},
    "xgb_lg4_ve": {"kind": "xgb", "max_leaves": 4},
    "cat_ve": {"kind": "cat", "depth": 4},
    "spline_gam_ve": {"kind": "spline", "n_knots": 16, "C": 0.5},
}


def _cast_cats_for_tree(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame, cat_cols: list[str]
) -> None:
    for c in cat_cols:
        tr_s = X_tr[c].astype(str)
        cats = sorted(tr_s.unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = tr_s.astype(dt)
        X_va[c] = X_va[c].astype(str).astype(dt)
        X_te[c] = X_te[c].astype(str).astype(dt)


def train_worker(model_name: str) -> None:
    """Train one 5-fold View E model under strict memory, thermal, and zero-leakage bounds."""
    if model_name == "nn_emb_ve":
        import train_nn_emb_ve
        train_nn_emb_ve.main()
        return

    spec = MODEL_SPECS[model_name]
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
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
    fold_aucs = []
    best_iters = []

    spline_candidates = [
        "merchant_risk_score",
        "velocity_score",
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "account_balance_usd",
        "orig_pred_logit",
        "orig_v2_blend_logit",
        "merchant_velocity_interaction",
    ]
    ohe_candidates = list(CAT_COLS_VE) + [
        "customer_age",
        "card_age_months",
        "cvv_retry_count",
        "prior_disputes",
        "txn_count_last_24h",
        "day_of_week",
        "time_of_day_hour",
    ]

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        X_tr, X_va, X_te, te_cols = build_view_e_fold(
            tr_static.iloc[tr_idx],
            y[tr_idx],
            tr_static.iloc[va_idx],
            te_static,
            kept_vb_cols,
            seed=SEED + fold,
        )

        best_iter = None
        if spec["kind"] == "lgb":
            _cast_cats_for_tree(X_tr, X_va, X_te, CAT_COLS_VE)
            model = lgb.LGBMClassifier(
                objective="binary",
                metric="auc",
                n_estimators=spec["n_est"],
                learning_rate=spec["lr"],
                num_leaves=spec["num_leaves"],
                max_bin=1024,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=spec["colsample"],
                reg_alpha=1.0,
                reg_lambda=10.0,
                n_jobs=10,
                verbose=-1,
                random_state=SEED + fold,
            )
            model.fit(
                X_tr,
                y[tr_idx],
                eval_set=[(X_va, y[va_idx])],
                callbacks=[lgb.early_stopping(spec["es"], verbose=False)],
            )
            va_p = model.predict_proba(X_va)[:, 1]
            te_p = model.predict_proba(X_te)[:, 1]
            best_iter = int(model.best_iteration_)
            info_str = f"iter={best_iter:5d} | cols={X_tr.shape[1]}"

        elif spec["kind"] == "xgb":
            _cast_cats_for_tree(X_tr, X_va, X_te, CAT_COLS_VE)
            model = xgb.XGBClassifier(
                n_estimators=10000,
                learning_rate=0.02,
                grow_policy="lossguide",
                max_depth=0,
                max_leaves=spec["max_leaves"],
                max_bin=1024,
                colsample_bytree=0.35,
                subsample=0.8,
                min_child_weight=50,
                reg_lambda=15.0,
                reg_alpha=1.0,
                tree_method="hist",
                device="cuda",
                enable_categorical=True,
                eval_metric="auc",
                early_stopping_rounds=200,
                random_state=SEED + fold,
            )
            model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], verbose=False)
            va_p = model.predict_proba(X_va)[:, 1]
            te_p = model.predict_proba(X_te)[:, 1]
            best_iter = int(model.best_iteration)
            info_str = f"iter={best_iter:5d} | cols={X_tr.shape[1]}"

        elif spec["kind"] == "cat":
            for c in CAT_COLS_VE:
                X_tr[c] = X_tr[c].astype(str)
                X_va[c] = X_va[c].astype(str)
                X_te[c] = X_te[c].astype(str)
            model = CatBoostClassifier(
                iterations=10000,
                learning_rate=0.03,
                depth=spec["depth"],
                border_count=254,
                l2_leaf_reg=10.0,
                eval_metric="AUC",
                task_type="GPU",
                gpu_ram_part=0.75,
                early_stopping_rounds=250,
                allow_writing_files=False,
                random_seed=SEED + fold,
                verbose=0,
            )
            model.fit(X_tr, y[tr_idx], cat_features=CAT_COLS_VE, eval_set=(X_va, y[va_idx]))
            va_p = model.predict_proba(X_va)[:, 1]
            te_p = model.predict_proba(X_te)[:, 1]
            best_iter = int(model.get_best_iteration())
            info_str = f"iter={best_iter:5d} | cols={X_tr.shape[1]}"

        else:  # spline_gam_ve
            cols_set = set(X_tr.columns)
            spline_cols = [c for c in spline_candidates if c in cols_set]
            ohe_cols = [c for c in ohe_candidates if c in cols_set]
            pass_cols = [c for c in BIN_FLAGS if c in cols_set]
            for c in ohe_cols:
                X_tr[c] = X_tr[c].astype(str)
                X_va[c] = X_va[c].astype(str)
                X_te[c] = X_te[c].astype(str)

            extra_oracle = [
                c
                for c in ORACLE_LOGIT_KEYS + PRIOR_KEYS + ORACLE_V2_COLS
                if c in cols_set and c not in spline_cols
            ]
            scale_cols = (
                extra_oracle
                + [c for c in ("amount_cents", "balance_cents", "hours_frac", "distance_frac") if c in cols_set]
                + [c for c in X_tr.columns if c.endswith("_freq_all")]
                + [c for c in X_tr.columns if c.startswith("vc_") and "_z_by_" in c]
                + te_cols
            )
            pre = ColumnTransformer(
                transformers=[
                    (
                        "spline",
                        SplineTransformer(
                            n_knots=spec["n_knots"], degree=3, knots="quantile", sparse_output=True
                        ),
                        spline_cols,
                    ),
                    ("scale", StandardScaler(with_mean=False), scale_cols),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ohe_cols),
                    ("bin", "passthrough", pass_cols),
                ],
                sparse_threshold=1.0,
            )
            X_tr_mat = pre.fit_transform(X_tr)
            X_va_mat = pre.transform(X_va)
            X_te_mat = pre.transform(X_te)
            model = LogisticRegression(C=spec["C"], max_iter=1000, solver="lbfgs")
            model.fit(X_tr_mat, y[tr_idx])
            va_p = model.predict_proba(X_va_mat)[:, 1]
            te_p = model.predict_proba(X_te_mat)[:, 1]
            info_str = f"dim={X_tr_mat.shape[1]}"
            free_mem(pre, X_tr_mat, X_va_mat, X_te_mat)

        oof[va_idx] = va_p
        test_pred += te_p / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        if best_iter is not None:
            best_iters.append(best_iter)
        print(
            f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | {info_str} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1.0 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(
        f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===",
        flush=True,
    )

    payload = {
        "model": model_name,
        "spec": spec,
        "oof_auc": full_auc,
        "oof_logloss": full_ll,
        "fold_aucs": fold_aucs,
        "time_s": elapsed,
    }
    if best_iters:
        payload["best_iters"] = best_iters
    with open(REP_DIR / f"{model_name}_metrics.json", "w") as f:
        json.dump(payload, f, indent=2)


def make_cpu_env() -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "10"
    env["MKL_NUM_THREADS"] = "10"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "10"
    return env


def run_wave(gpu_model: str | None, cpu_model: str | None, env: dict) -> None:
    ram_used = get_ram_used_gb()
    print(f"\n=== RAM GATE CHECK: used={ram_used:.2f} GB (ceiling={RAM_LIMIT_GB:.2f} GB) ===", flush=True)
    if gpu_model and cpu_model and ram_used < RAM_LIMIT_GB:
        print(f">>> [CONCURRENT] GPU={gpu_model} + CPU={cpu_model}", flush=True)
        t0 = time.time()
        pg = subprocess.Popen([sys.executable, "-u", __file__, "--worker", gpu_model], env=env)
        pc = subprocess.Popen([sys.executable, "-u", __file__, "--worker", cpu_model], env=env)
        rc_g, rc_c = pg.wait(), pc.wait()
        if rc_g != 0 or rc_c != 0:
            raise RuntimeError(f"Wave failed: {gpu_model}={rc_g}, {cpu_model}={rc_c}")
        print(f"<<< [CONCURRENT DONE] {time.time() - t0:.1f}s | RAM={get_ram_used_gb():.2f} GB", flush=True)
        return

    for m in (gpu_model, cpu_model):
        if m:
            print(f">>> [SEQ WORKER] {m} | RAM={get_ram_used_gb():.2f} GB", flush=True)
            subprocess.run([sys.executable, "-u", __file__, "--worker", m], env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None, help="Run a single View E model worker")
    parser.add_argument("--skip-nn", action="store_true", help="Run View E non-PyTorch waves only")
    args = parser.parse_args()

    if args.worker is not None:
        train_worker(args.worker)
        return

    t_all = time.time()
    env = make_cpu_env()
    print("=== ITEM 9 STAGE 3: VIEW E MULTI-MODEL WAVE START ===", flush=True)
    print(f"Initial RAM used: {get_ram_used_gb():.2f} GB | Thread caps: OMP=10, MKL=10, OPENBLAS=1, NUMEXPR=10", flush=True)

    subprocess.run([sys.executable, "-u", "src/build_view_e.py", "--verify"], env=env, check=True)

    run_wave("xgb_lg4_ve", "lgb_ve", env)
    run_wave("cat_ve", "lgb_stump_ve", env)

    if args.skip_nn:
        run_wave(None, "spline_gam_ve", env)
    else:
        import torch
        if torch.cuda.is_available():
            run_wave("nn_emb_ve", "spline_gam_ve", env)
        else:
            # Never run two CPU jobs together when PyTorch lacks CUDA
            run_wave(None, "spline_gam_ve", env)
            run_wave(None, "nn_emb_ve", env)

    print(f"\n=== ITEM 9 STAGE 3 COMPLETE IN {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
