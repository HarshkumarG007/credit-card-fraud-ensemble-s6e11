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
from build_view_d import (
    CAT_COLS_VD,
    add_view_d_static_features,
    build_view_d_fold,
    load_oracle_arrays,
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


def _cast_cats_for_tree(X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame) -> None:
    for c in CAT_COLS_VD:
        tr_s = X_tr[c].astype(str)
        cats = sorted(tr_s.unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = tr_s.astype(dt)
        X_va[c] = X_va[c].astype(str).astype(dt)
        X_te[c] = X_te[c].astype(str).astype(dt)


def train_view_d_worker(model_name: str) -> None:
    """Train one 5-fold View D model cleanly under strict memory and thread bounds."""
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    oracle_data = load_oracle_arrays()
    tr_static, te_static, kept_vb_cols = add_view_d_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(X_raw, X_test_raw, oracle_data)

    splits = get_cv_splits(y)
    oof = np.zeros(len(tr_static), dtype=np.float64)
    test_pred = np.zeros(len(te_static), dtype=np.float64)
    fold_aucs = []
    best_iters = []

    cb_dir = REP_DIR / "catboost_info"
    cb_dir.mkdir(parents=True, exist_ok=True)

    spline_candidates = [
        "merchant_risk_score",
        "velocity_score",
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "account_balance_usd",
        "orig_pred_logit",
        "merchant_velocity_interaction",
    ]
    ohe_candidates = CAT_COLS_VD + [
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
        X_tr, X_va, X_te, te_cols = build_view_d_fold(
            tr_static.iloc[tr_idx], y[tr_idx], tr_static.iloc[va_idx], te_static, kept_vb_cols, seed=SEED + fold
        )

        best_iter = None
        if model_name == "lgb_vd":
            _cast_cats_for_tree(X_tr, X_va, X_te)
            model = lgb.LGBMClassifier(
                objective="binary",
                metric="auc",
                n_estimators=10000,
                learning_rate=0.02,
                num_leaves=4,
                max_bin=1024,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.35,
                reg_alpha=1.0,
                reg_lambda=10.0,
                n_jobs=10,
                verbose=-1,
                random_state=SEED + fold,
            )
            model.fit(X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])], callbacks=[lgb.early_stopping(200, verbose=False)])
            va_p = model.predict_proba(X_va)[:, 1]
            te_p = model.predict_proba(X_te)[:, 1]
            best_iter = int(model.best_iteration_)
            info_str = f"iter={best_iter:4d} | cols={X_tr.shape[1]}"

        elif model_name == "xgb_lg4_vd":
            _cast_cats_for_tree(X_tr, X_va, X_te)
            model = xgb.XGBClassifier(
                n_estimators=10000,
                learning_rate=0.02,
                grow_policy="lossguide",
                max_depth=0,
                max_leaves=4,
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
            info_str = f"iter={best_iter:4d} | cols={X_tr.shape[1]}"

        elif model_name == "cat_vd":
            for c in CAT_COLS_VD:
                X_tr[c] = X_tr[c].astype(str)
                X_va[c] = X_va[c].astype(str)
                X_te[c] = X_te[c].astype(str)
            model = CatBoostClassifier(
                iterations=10000,
                learning_rate=0.03,
                depth=4,
                border_count=254,
                l2_leaf_reg=10.0,
                eval_metric="AUC",
                task_type="GPU",
                gpu_ram_part=0.75,
                early_stopping_rounds=250,
                train_dir=str(cb_dir),
                random_seed=SEED + fold,
                verbose=0,
            )
            model.fit(X_tr, y[tr_idx], cat_features=CAT_COLS_VD, eval_set=(X_va, y[va_idx]))
            va_p = model.predict_proba(X_va)[:, 1]
            te_p = model.predict_proba(X_te)[:, 1]
            best_iter = int(model.get_best_iteration())
            info_str = f"iter={best_iter:4d} | cols={X_tr.shape[1]}"

        elif model_name == "spline_gam_vd":
            cols_set = set(X_tr.columns)
            spline_cols = [c for c in spline_candidates if c in cols_set]
            ohe_cols = [c for c in ohe_candidates if c in cols_set]
            pass_cols = [c for c in BIN_FLAGS if c in cols_set]
            for c in ohe_cols:
                X_tr[c] = X_tr[c].astype(str)
                X_va[c] = X_va[c].astype(str)
                X_te[c] = X_te[c].astype(str)
            scale_cols = (
                [c for c in ORACLE_LOGIT_KEYS + PRIOR_KEYS if c in cols_set and c != "orig_pred_logit"]
                + [c for c in ("amount_cents", "balance_cents", "hours_frac", "distance_frac") if c in cols_set]
                + [c for c in X_tr.columns if c.endswith("_freq_all")]
                + [c for c in X_tr.columns if c.startswith("vc_") and "_z_by_" in c]
                + te_cols
            )
            pre = ColumnTransformer(
                transformers=[
                    ("spline", SplineTransformer(n_knots=16, degree=3, knots="quantile", sparse_output=True), spline_cols),
                    ("scale", StandardScaler(with_mean=False), scale_cols),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ohe_cols),
                    ("bin", "passthrough", pass_cols),
                ],
                sparse_threshold=1.0,
            )
            X_tr_mat = pre.fit_transform(X_tr)
            X_va_mat = pre.transform(X_va)
            X_te_mat = pre.transform(X_te)
            model = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
            model.fit(X_tr_mat, y[tr_idx])
            va_p = model.predict_proba(X_va_mat)[:, 1]
            te_p = model.predict_proba(X_te_mat)[:, 1]
            info_str = f"dim={X_tr_mat.shape[1]}"
            free_mem(pre, X_tr_mat, X_va_mat, X_te_mat)

        else:
            raise ValueError(f"Unknown View D worker model: {model_name}")

        oof[va_idx] = va_p
        test_pred += te_p / N_SPLITS
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs.append(f_auc)
        if best_iter is not None:
            best_iters.append(best_iter)
        print(f"[{model_name}] Fold {fold} | AUC={f_auc:.6f} | {info_str} | {time.time() - ft0:.1f}s", flush=True)
        free_mem(X_tr, X_va, X_te, model)

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1.0 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    payload = {
        "model": model_name,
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


def run_concurrent_or_seq(gpu_model: str, cpu_model: str, env: dict) -> None:
    """Launch at most 1 GPU + 1 CPU worker concurrently if RAM < 11.5 GB, else fall back sequentially."""
    ram_used = get_ram_used_gb()
    print(f"\n=== RAM GATE CHECK: used={ram_used:.2f} GB (ceiling={RAM_LIMIT_GB:.2f} GB) ===", flush=True)
    if ram_used >= RAM_LIMIT_GB:
        print(f"[RAM GATE TRIGGERED] RAM {ram_used:.2f} GB >= {RAM_LIMIT_GB:.2f} GB -> sequential fallback!", flush=True)
        subprocess.run([sys.executable, "-u", __file__, "--worker", gpu_model], env=env, check=True)
        subprocess.run([sys.executable, "-u", __file__, "--worker", cpu_model], env=env, check=True)
        return

    print(f">>> [CONCURRENT START] GPU={gpu_model} + CPU={cpu_model}", flush=True)
    t0 = time.time()
    p_gpu = subprocess.Popen([sys.executable, "-u", __file__, "--worker", gpu_model], env=env)
    p_cpu = subprocess.Popen([sys.executable, "-u", __file__, "--worker", cpu_model], env=env)
    rc_g = p_gpu.wait()
    rc_c = p_cpu.wait()
    if rc_g != 0 or rc_c != 0:
        raise RuntimeError(f"Wave failed: {gpu_model}={rc_g}, {cpu_model}={rc_c}")
    print(f"<<< [CONCURRENT DONE] GPU={gpu_model} + CPU={cpu_model} | {time.time() - t0:.1f}s | RAM={get_ram_used_gb():.2f} GB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None, help="Run a single View D model worker")
    args = parser.parse_args()

    if args.worker is not None:
        train_view_d_worker(args.worker)
        return

    t_all = time.time()
    env = make_cpu_env()
    print("=== ITEM 8 STAGE 2–4: VIEW D PIPELINE ORCHESTRATOR START ===", flush=True)
    print(f"Initial RAM used: {get_ram_used_gb():.2f} GB | Thread caps: OMP=10, MKL=10, OPENBLAS=1, NUMEXPR=10", flush=True)

    # Stage 2: Build & Verify View D zero-leakage invariance
    subprocess.run([sys.executable, "-u", "src/build_view_d.py", "--verify"], env=env, check=True)

    # Stage 3 Wave 1: xgb_lg4_vd (GPU CUDA) + lgb_vd (CPU 10 threads)
    run_concurrent_or_seq("xgb_lg4_vd", "lgb_vd", env)

    # Stage 3 Wave 2: cat_vd (GPU) + spline_gam_vd (CPU 10 threads)
    run_concurrent_or_seq("cat_vd", "spline_gam_vd", env)

    # Stage 4: Wide Nested-CV Re-Ensemble across all models
    subprocess.run([sys.executable, "-u", "src/ensemble.py"], env=env, check=True)

    print(f"\n=== ITEM 8 STAGES 2-4 COMPLETE IN {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
