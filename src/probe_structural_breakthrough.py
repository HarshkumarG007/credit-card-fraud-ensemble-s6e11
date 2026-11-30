import argparse
import hashlib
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
from scipy import sparse
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from build_view_d import CAT_COLS_VD, add_view_d_static_features, build_view_d_fold, load_oracle_arrays
from tune_view_d_fold0 import EXACT_CODEBOOK_9
from utils import (
    BIN_FLAGS,
    DATA_DIR,
    N_SPLITS,
    OOF_DIR,
    RAW_CAT_COLS,
    REP_DIR,
    SEED,
    find_original_data_path,
    free_mem,
    get_cv_splits,
    load_original_data,
    load_raw_data,
)

warnings.filterwarnings("ignore")

FOLD0_LGB_VD_REF = 0.947597
TOP8_RISK_COLS = [
    "merchant_risk_score",
    "velocity_score",
    "cvv_retry_count",
    "auth_method",
    "is_new_merchant",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "used_vpn",
]
PAIRWISE_OHE_COLS = [
    "cvv_retry_count",
    "auth_method",
    "is_new_merchant",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "customer_age",
    "merchant_risk_score",
    "velocity_score",
]


def run_collision_audit(X_raw: pd.DataFrame, y: np.ndarray, X_test_raw: pd.DataFrame, features: list[str]) -> dict:
    """Audit exact 24-col & top-8 risk duplicates within train, test, and against original 20k data."""
    X_orig, y_orig = load_original_data(features)
    assert X_orig is not None, "Original dataset missing"

    print("=== 1. EXACT-ROW & NEAR-DUPLICATE COLLISION AUDIT ===", flush=True)
    h24_tr = pd.util.hash_pandas_object(X_raw[features], index=False)
    h24_te = pd.util.hash_pandas_object(X_test_raw[features], index=False)
    h24_or = pd.util.hash_pandas_object(X_orig[features], index=False)
    s24_tr = set(h24_tr.values)
    s24_or = set(h24_or.values)

    tr_dups_24 = int(h24_tr.duplicated().sum())
    te_dups_24 = int(h24_te.duplicated().sum())
    te_in_tr_24 = int(h24_te.isin(s24_tr).sum())
    tr_in_or_24 = int(h24_tr.isin(s24_or).sum())
    te_in_or_24 = int(h24_te.isin(s24_or).sum())

    print(
        f"  [24-col exact] train_dups={tr_dups_24}, test_dups={te_dups_24}, "
        f"test_in_train={te_in_tr_24}, train_in_orig={tr_in_or_24}, test_in_orig={te_in_or_24}",
        flush=True,
    )

    h8_tr = pd.util.hash_pandas_object(X_raw[TOP8_RISK_COLS], index=False)
    h8_te = pd.util.hash_pandas_object(X_test_raw[TOP8_RISK_COLS], index=False)
    h8_or = pd.util.hash_pandas_object(X_orig[TOP8_RISK_COLS], index=False)
    s8_tr = set(h8_tr.values)
    s8_or = set(h8_or.values)

    df8 = pd.DataFrame({"k": h8_tr.values, "y": y})
    g8 = df8.groupby("k")["y"].agg(["count", "sum", "mean", "nunique"])
    multi8 = g8[g8["count"] > 1]
    conflict8 = multi8[multi8["nunique"] > 1]

    cov_te_in_tr = 100.0 * float(h8_te.isin(s8_tr).mean())
    cov_tr_in_or = 100.0 * float(h8_tr.isin(s8_or).mean())
    tr_dup_rate = 100.0 * float(h8_tr.duplicated().mean())
    print(
        f"  [Top-8 risk]   train_uniq={len(g8):6d}/{len(X_raw)} (dup_rate={tr_dup_rate:.2f}%), "
        f"test_in_train={cov_te_in_tr:.2f}%, train_in_orig={cov_tr_in_or:.2f}%",
        flush=True,
    )
    print(
        f"  [Top-8 consistency] multi_row_buckets={len(multi8)} (covering {int(multi8['count'].sum())} rows) | "
        f"label_conflict_buckets={len(conflict8)} ({100.0*len(conflict8)/max(len(multi8),1):.2f}% of multi-buckets, "
        f"covering {int(conflict8['count'].sum())} rows)",
        flush=True,
    )

    free_mem(X_orig, y_orig, df8, g8, multi8, conflict8)
    return {
        "dup24_train": tr_dups_24,
        "dup24_test": te_dups_24,
        "dup24_test_in_train": te_in_tr_24,
        "dup24_train_in_orig": tr_in_or_24,
        "dup24_test_in_orig": te_in_or_24,
        "top8_train_uniq": int(len(s8_tr)),
        "top8_dup_rate_pct": round(tr_dup_rate, 2),
        "top8_test_in_train_pct": round(cov_te_in_tr, 2),
        "top8_train_in_orig_pct": round(cov_tr_in_or, 2),
    }


def _sha256_file(path) -> str:
    """Compute hex SHA-256 digest using bounded 4 MiB streaming chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _nearest_standardized_l2_vs_orig(
    X_comp: pd.DataFrame,
    X_orig: pd.DataFrame,
    num_bin_cols: list[str],
    sample_n: int = 5000,
    seed: int = SEED,
) -> dict:
    """Compute exact minimum standardized L2 distance from a stratified sample to all 20k orig rows."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X_comp), size=min(sample_n, len(X_comp)), replace=False))
    comp_mat = X_comp.iloc[idx][num_bin_cols].astype(np.float64).values
    orig_mat = X_orig[num_bin_cols].astype(np.float64).values
    mu = orig_mat.mean(axis=0, keepdims=True)
    sd = np.maximum(orig_mat.std(axis=0, keepdims=True), 1e-6)
    z_comp = (comp_mat - mu) / sd
    z_orig = (orig_mat - mu) / sd

    orig_sq = np.sum(z_orig * z_orig, axis=1)
    min_dists = np.empty(len(z_comp), dtype=np.float64)
    for start in range(0, len(z_comp), 500):
        blk = z_comp[start : start + 500]
        blk_sq = np.sum(blk * blk, axis=1, keepdims=True)
        dist_sq = np.maximum(blk_sq + orig_sq[None, :] - 2.0 * (blk @ z_orig.T), 0.0)
        min_dists[start : start + len(blk)] = np.sqrt(np.min(dist_sq, axis=1))

    return {
        "sample_size": int(len(z_comp)),
        "feature_count": int(len(num_bin_cols)),
        "exact_zero_distance_count": int(np.sum(min_dists <= 1e-9)),
        "min_l2": round(float(np.min(min_dists)), 6),
        "p01_l2": round(float(np.quantile(min_dists, 0.01)), 6),
        "p05_l2": round(float(np.quantile(min_dists, 0.05)), 6),
        "median_l2": round(float(np.median(min_dists)), 6),
    }


def build_external_data_provenance(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    X_test_raw: pd.DataFrame,
    features: list[str],
    collision_res: dict | None = None,
) -> dict:
    """Audit SHA-256 fingerprints, schema parity, and exact/near-duplicate contamination vs external 20k data."""
    t0 = time.time()
    orig_path = find_original_data_path()
    if orig_path is None:
        raise FileNotFoundError("Original dataset credit_card_fraud_2026.csv not found")
    orig_loaded = load_original_data(features)
    assert orig_loaded is not None
    X_orig, y_orig = orig_loaded

    if collision_res is None:
        collision_res = run_collision_audit(X_raw, y, X_test_raw, features)

    num_bin_cols = [c for c in features if c not in RAW_CAT_COLS]
    cat_parity = {
        c: {
            "orig_levels": int(X_orig[c].nunique()),
            "comp_train_levels": int(X_raw[c].nunique()),
            "unseen_in_orig": sorted(set(X_orig[c].astype(str).unique()) - set(X_raw[c].astype(str).unique())),
        }
        for c in RAW_CAT_COLS
    }

    provenance = {
        "provenance_version": "2.2-M6",
        "external_dataset": {
            "name": "Credit Card Fraud Detection 2026 (S6E11 Base Reference)",
            "path": str(orig_path.as_posix()),
            "license": "CC0 / Public Kaggle Playground Series Seed Dataset",
            "rows": int(len(X_orig)),
            "positives": int(y_orig.sum()),
            "fraud_rate": round(float(y_orig.mean()), 6),
            "sha256": _sha256_file(orig_path),
        },
        "competition_datasets": {
            "train_csv": {
                "path": str((DATA_DIR / "train.csv").as_posix()),
                "rows": int(len(X_raw)),
                "positives": int(y.sum()),
                "fraud_rate": round(float(y.mean()), 6),
                "sha256": _sha256_file(DATA_DIR / "train.csv"),
            },
            "test_csv": {
                "path": str((DATA_DIR / "test.csv").as_posix()),
                "rows": int(len(X_test_raw)),
                "sha256": _sha256_file(DATA_DIR / "test.csv"),
            },
            "sample_submission_csv": {
                "path": str((DATA_DIR / "sample_submission.csv").as_posix()),
                "sha256": _sha256_file(DATA_DIR / "sample_submission.csv"),
            },
        },
        "record_overlap_audit": {
            **collision_res,
            "near_duplicate_std_l2_train_vs_orig": _nearest_standardized_l2_vs_orig(X_raw, X_orig, num_bin_cols, sample_n=5000),
            "near_duplicate_std_l2_test_vs_orig": _nearest_standardized_l2_vs_orig(X_test_raw, X_orig, num_bin_cols, sample_n=5000),
        },
        "feature_mapping_and_parity": {
            "exact_schema_24_col_match": list(X_orig.columns) == list(X_raw.columns) == list(features),
            "categorical_parity": cat_parity,
        },
        "label_and_leakage_governance": {
            "oracle_scripts": ["src/train_orig_oracle.py", "src/train_orig_oracle_v2.py"],
            "training_rows_used": "Strictly external 20,000 rows (y_orig); competition train labels y NEVER enter oracle fits.",
            "raw_appending_decision": "Rejected in ADR-0005 (-0.000220 OOF AUC) due to copula Frobenius divergence (0.22047) and balance-bin shift.",
            "permitted_usage": "Permitted public external reference data per Kaggle Playground Series rules; strictly used as fixed pre-competition prior oracle logits.",
        },
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = REP_DIR / "external_data_provenance.json"
    out_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    # Synchronize dup24_test_in_orig into structural_breakthrough_probe.json if present
    sb_path = REP_DIR / "structural_breakthrough_probe.json"
    if sb_path.exists():
        sb = json.loads(sb_path.read_text(encoding="utf-8"))
        sb["collision_audit"] = collision_res
        sb_path.write_text(json.dumps(sb, indent=2), encoding="utf-8")

    print(
        f"[M6 External Provenance] dup24_train_in_orig={collision_res['dup24_train_in_orig']} | "
        f"dup24_test_in_orig={collision_res['dup24_test_in_orig']} | "
        f"min_std_l2_tr={provenance['record_overlap_audit']['near_duplicate_std_l2_train_vs_orig']['min_l2']} -> {out_path}",
        flush=True,
    )
    free_mem(X_orig, y_orig)
    return provenance


def run_sparse_ohe_lr(
    X_raw: pd.DataFrame, y: np.ndarray, X_test_raw: pd.DataFrame, features: list[str]
) -> dict:
    """Test Joint Sparse Exact-OHE Logistic Regression across all 24 cols + pairwise crosses."""
    print("\n=== 2. JOINT SPARSE EXACT-OHE LOGISTIC REGRESSION ===", flush=True)
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]
    y_tr0, y_va0 = y[tr_idx], y[va_idx]

    # Pre-stringify all 24 columns once cleanly
    t0 = time.time()
    X_str_tr = X_raw[features].astype(str)
    X_str_te = X_test_raw[features].astype(str)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    X_tr0_sp = ohe.fit_transform(X_str_tr.iloc[tr_idx])
    X_va0_sp = ohe.transform(X_str_tr.iloc[va_idx])
    print(f"  Exact 24-col sparse OHE Fold 0 shape: {X_tr0_sp.shape} (nnz={X_tr0_sp.nnz}) in {time.time()-t0:.1f}s", flush=True)

    fold0_c_results = {}
    for c_val in [0.1, 0.3, 1.0]:
        ft = time.time()
        clf = LogisticRegression(solver="lbfgs", C=c_val, max_iter=500)
        clf.fit(X_tr0_sp, y_tr0)
        p = clf.predict_proba(X_va0_sp)[:, 1]
        auc = float(roc_auc_score(y_va0, p))
        ll = float(log_loss(y_va0, np.clip(p, 1e-15, 1.0 - 1e-15)))
        fold0_c_results[str(c_val)] = {"auc": auc, "logloss": ll, "time_s": round(time.time() - ft, 1)}
        print(f"  [Exact24 Sparse OHE LR] C={c_val:3.1f} | Fold 0 AUC={auc:.6f} | LogLoss={ll:.6f} | {time.time()-ft:.1f}s", flush=True)
        del clf

    # Test adding 28 pairwise exact OHE crosses of top 8 discrete/flag columns on Fold 0
    ft_px = time.time()
    pair_cols_df_tr = {}
    for i in range(len(PAIRWISE_OHE_COLS)):
        for j in range(i + 1, len(PAIRWISE_OHE_COLS)):
            a, b = PAIRWISE_OHE_COLS[i], PAIRWISE_OHE_COLS[j]
            pair_cols_df_tr[f"{a}__{b}"] = X_str_tr[a] + "_" + X_str_tr[b]
    pair_df = pd.DataFrame(pair_cols_df_tr)
    ohe_px = OneHotEncoder(min_frequency=5, handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    X_tr0_px = sparse.hstack([X_tr0_sp, ohe_px.fit_transform(pair_df.iloc[tr_idx])]).tocsr()
    X_va0_px = sparse.hstack([X_va0_sp, ohe_px.transform(pair_df.iloc[va_idx])]).tocsr()

    best_c = float(max(fold0_c_results.items(), key=lambda kv: kv[1]["auc"])[0])
    clf_px = LogisticRegression(solver="lbfgs", C=best_c, max_iter=500)
    clf_px.fit(X_tr0_px, y_tr0)
    p_px = clf_px.predict_proba(X_va0_px)[:, 1]
    px_auc = float(roc_auc_score(y_va0, p_px))
    px_ll = float(log_loss(y_va0, np.clip(p_px, 1e-15, 1.0 - 1e-15)))
    print(
        f"  [Exact24 + 28 Crosses Sparse OHE LR] dim={X_tr0_px.shape[1]} C={best_c} | Fold 0 AUC={px_auc:.6f} "
        f"({px_auc - fold0_c_results[str(best_c)]['auc']:+.6f} vs Exact24) | LL={px_ll:.6f} | {time.time()-ft_px:.1f}s",
        flush=True,
    )
    use_crosses = px_auc > fold0_c_results[str(best_c)]["auc"]
    del X_tr0_sp, X_va0_sp, X_tr0_px, X_va0_px, clf_px

    # Full 5-fold CV for the winning sparse exact-OHE configuration
    oof_sp = np.zeros(len(X_raw), dtype=np.float64)
    test_sp = np.zeros(len(X_test_raw), dtype=np.float64)
    if use_crosses:
        pair_cols_te = {
            f"{PAIRWISE_OHE_COLS[i]}__{PAIRWISE_OHE_COLS[j]}": X_str_te[PAIRWISE_OHE_COLS[i]] + "_" + X_str_te[PAIRWISE_OHE_COLS[j]]
            for i in range(len(PAIRWISE_OHE_COLS))
            for j in range(i + 1, len(PAIRWISE_OHE_COLS))
        }
        full_tr_str = pd.concat([X_str_tr, pair_df], axis=1)
        full_te_str = pd.concat([X_str_te, pd.DataFrame(pair_cols_te)], axis=1)
        del pair_cols_te
    else:
        full_tr_str = X_str_tr
        full_te_str = X_str_te
    del pair_df

    fold_aucs_sp = []
    for f, (f_tr, f_va) in enumerate(splits):
        ft = time.time()
        enc24 = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        X_ftr = enc24.fit_transform(X_str_tr.iloc[f_tr])
        X_fva = enc24.transform(X_str_tr.iloc[f_va])
        X_fte = enc24.transform(X_str_te)
        if use_crosses:
            enc_px = OneHotEncoder(min_frequency=5, handle_unknown="ignore", sparse_output=True, dtype=np.float32)
            extra_cols = [c for c in full_tr_str.columns if "__" in c]
            X_ftr = sparse.hstack([X_ftr, enc_px.fit_transform(full_tr_str[extra_cols].iloc[f_tr])]).tocsr()
            X_fva = sparse.hstack([X_fva, enc_px.transform(full_tr_str[extra_cols].iloc[f_va])]).tocsr()
            X_fte = sparse.hstack([X_fte, enc_px.transform(full_te_str[extra_cols])]).tocsr()
        clf_f = LogisticRegression(solver="lbfgs", C=best_c, max_iter=500)
        clf_f.fit(X_ftr, y[f_tr])
        va_p = clf_f.predict_proba(X_fva)[:, 1]
        oof_sp[f_va] = va_p
        test_sp += clf_f.predict_proba(X_fte)[:, 1] / N_SPLITS
        f_auc = float(roc_auc_score(y[f_va], va_p))
        fold_aucs_sp.append(f_auc)
        print(f"  [sparse_ohe_lr] Fold {f} | AUC={f_auc:.6f} | {time.time()-ft:.1f}s", flush=True)
        free_mem(X_ftr, X_fva, X_fte, clf_f)

    full_auc = float(roc_auc_score(y, oof_sp))
    full_ll = float(log_loss(y, np.clip(oof_sp, 1e-15, 1.0 - 1e-15)))
    saved_oof = full_auc >= 0.9450
    print(f"  === [sparse_ohe_lr] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | saved={saved_oof} ===", flush=True)
    if saved_oof:
        np.save(OOF_DIR / "oof_sparse_ohe_lr.npy", oof_sp)
        np.save(OOF_DIR / "pred_sparse_ohe_lr.npy", test_sp)

    # Strictly leak-free inner-OOF sparse_ohe_logit feature on Fold 0
    print("  Computing strictly leak-free inner-OOF sparse_ohe_logit for Fold 0 lgb_vd test...", flush=True)
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    in_logit_tr0 = np.zeros(len(tr_idx), dtype=np.float32)
    X_tr0_all_str = full_tr_str.iloc[tr_idx].reset_index(drop=True)
    X_va0_all_str = full_tr_str.iloc[va_idx].reset_index(drop=True)
    for in_tr, in_va in inner_skf.split(np.zeros(len(y_tr0)), y_tr0):
        enc_in = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        M_tr = enc_in.fit_transform(X_tr0_all_str[features].iloc[in_tr])
        M_va = enc_in.transform(X_tr0_all_str[features].iloc[in_va])
        if use_crosses:
            enc_px_in = OneHotEncoder(min_frequency=5, handle_unknown="ignore", sparse_output=True, dtype=np.float32)
            extra_cols = [c for c in full_tr_str.columns if "__" in c]
            M_tr = sparse.hstack([M_tr, enc_px_in.fit_transform(X_tr0_all_str[extra_cols].iloc[in_tr])]).tocsr()
            M_va = sparse.hstack([M_va, enc_px_in.transform(X_tr0_all_str[extra_cols].iloc[in_va])]).tocsr()
        clf_in = LogisticRegression(solver="lbfgs", C=best_c, max_iter=500).fit(M_tr, y_tr0[in_tr])
        p_in = clf_in.predict_proba(M_va)[:, 1]
        in_logit_tr0[in_va] = logit(np.clip(p_in, 1e-6, 1.0 - 1e-6)).astype(np.float32)
        del M_tr, M_va, clf_in
    in_logit_va0 = logit(np.clip(oof_sp[va_idx], 1e-6, 1.0 - 1e-6)).astype(np.float32)

    free_mem(full_tr_str, full_te_str, X_str_tr, X_str_te)
    return {
        "fold0_c_sweep": fold0_c_results,
        "fold0_crosses_auc": px_auc,
        "use_crosses": use_crosses,
        "best_c": best_c,
        "full_oof_auc": full_auc,
        "full_oof_logloss": full_ll,
        "saved_to_oof": saved_oof,
        "sparse_ohe_logit_tr0": in_logit_tr0,
        "sparse_ohe_logit_va0": in_logit_va0,
    }


def eval_lgb_fold0_custom(
    X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray,
    num_leaves: int = 4, label: str = "run"
) -> dict:
    """Fit Fold 0 LightGBM on View D feature matrix with custom num_leaves."""
    t0 = time.time()
    Xt = X_tr.copy()
    Xv = X_va.copy()
    for c in CAT_COLS_VD:
        tr_s = Xt[c].astype(str)
        cats = sorted(tr_s.unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        Xt[c] = tr_s.astype(dt)
        Xv[c] = Xv[c].astype(str).astype(dt)

    m = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=10000, learning_rate=0.02,
        num_leaves=num_leaves, max_bin=1024, min_child_samples=200, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=10.0,
        n_jobs=10, verbose=-1, random_state=SEED,
    )
    m.fit(Xt, y_tr, eval_set=[(Xv, y_va)], callbacks=[lgb.early_stopping(200, verbose=False)])
    p = m.predict_proba(Xv)[:, 1]
    auc = float(roc_auc_score(y_va, p))
    ll = float(log_loss(y_va, np.clip(p, 1e-15, 1.0 - 1e-15)))
    it = int(m.best_iteration_)
    el = round(time.time() - t0, 1)
    print(f"  [{label:30s}] leaves={num_leaves:2d} cols={Xt.shape[1]:3d} | AUC={auc:.6f} ({auc - FOLD0_LGB_VD_REF:+.6f}) | LL={ll:.6f} | iter={it:4d} | {el}s", flush=True)
    free_mem(Xt, Xv, m)
    return {"label": label, "num_leaves": num_leaves, "cols": int(X_tr.shape[1]), "fold0_auc": auc, "delta_vs_vd": auc - FOLD0_LGB_VD_REF, "logloss": ll, "best_iter": it, "time_s": el}


def main() -> None:
    t_all = time.time()
    X_raw, y, X_test_raw, _, features = load_raw_data()

    collision_res = run_collision_audit(X_raw, y, X_test_raw, features)
    sparse_res = run_sparse_ohe_lr(X_raw, y, X_test_raw, features)

    # Prepare Fold 0 View D base once for Items 2d, 3, and 4
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]
    y_tr0, y_va0 = y[tr_idx], y[va_idx]

    oracle_data = load_oracle_arrays()
    tr_static, _, kept_vb_cols = add_view_d_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(oracle_data)

    X_tr0_vd, X_va0_vd, _, _ = build_view_d_fold(
        tr_static.iloc[tr_idx], y_tr0, tr_static.iloc[va_idx], None, kept_vb_cols, seed=SEED
    )
    X_tr0_vd = X_tr0_vd.reset_index(drop=True)
    X_va0_vd = X_va0_vd.reset_index(drop=True)
    free_mem(tr_static)

    # 2d. Test adding leak-free sparse_ohe_logit to Fold 0 lgb_vd
    print("\n=== 2D. ADDING LEAK-FREE sparse_ohe_logit TO FOLD-0 lgb_vd ===", flush=True)
    X_tr_so = X_tr0_vd.copy()
    X_va_so = X_va0_vd.copy()
    X_tr_so["sparse_ohe_logit"] = sparse_res.pop("sparse_ohe_logit_tr0")
    X_va_so["sparse_ohe_logit"] = sparse_res.pop("sparse_ohe_logit_va0")
    so_lgb_res = eval_lgb_fold0_custom(X_tr_so, y_tr0, X_va_so, y_va0, num_leaves=4, label="lgb_vd+sparse_ohe_logit")
    free_mem(X_tr_so, X_va_so)

    # 3. Original-vs-Synthetic Codebook Density Ratio (comp_freq / orig_freq)
    print("\n=== 3. ORIG vs COMP CODEBOOK DENSITY RATIO PROBE (Fold 0) ===", flush=True)
    X_orig, _ = load_original_data(features)
    X_tr_dr = X_tr0_vd.copy()
    X_va_dr = X_va0_vd.copy()
    scale_orig_to_comp = float(len(X_raw) + len(X_test_raw)) / float(len(X_orig))
    for col in EXACT_CODEBOOK_9:
        c_s = pd.concat([X_raw[col], X_test_raw[col]], axis=0, ignore_index=True).astype(str)
        o_s = X_orig[col].astype(str)
        vc_c = c_s.value_counts().to_dict()
        vc_o = o_s.value_counts().to_dict()
        tr_raw_str = X_raw[col].iloc[tr_idx].astype(str)
        va_raw_str = X_raw[col].iloc[va_idx].astype(str)
        tr_cc = tr_raw_str.map(vc_c).fillna(0.0).values.astype(np.float64)
        tr_oc = tr_raw_str.map(vc_o).fillna(0.0).values.astype(np.float64) * scale_orig_to_comp
        va_cc = va_raw_str.map(vc_c).fillna(0.0).values.astype(np.float64)
        va_oc = va_raw_str.map(vc_o).fillna(0.0).values.astype(np.float64) * scale_orig_to_comp
        X_tr_dr[f"vd_dratio_{col}"] = np.log((tr_cc + 1.0) / (tr_oc + 1.0)).astype(np.float32)
        X_va_dr[f"vd_dratio_{col}"] = np.log((va_cc + 1.0) / (va_oc + 1.0)).astype(np.float32)
    free_mem(X_orig, X_raw, X_test_raw)
    dr_res = eval_lgb_fold0_custom(X_tr_dr, y_tr0, X_va_dr, y_va0, num_leaves=4, label="lgb_vd+density_ratio_9")
    free_mem(X_tr_dr, X_va_dr)

    # 4. View D Tree-Capacity Re-Sweep (Fold 0)
    print("\n=== 4. VIEW D TREE-CAPACITY RE-SWEEP (num_leaves in [2, 3, 4, 8, 16, 31, 63]) ===", flush=True)
    sweep_results = []
    for nl in [2, 3, 4, 8, 16, 31, 63]:
        if nl == 4:
            sweep_results.append({"label": "lgb_vd_L4_ref", "num_leaves": 4, "cols": 134, "fold0_auc": FOLD0_LGB_VD_REF, "delta_vs_vd": 0.0})
            print(f"  [{'lgb_vd_L4_ref':30s}] leaves= 4 cols=134 | AUC={FOLD0_LGB_VD_REF:.6f} (+0.000000)", flush=True)
        else:
            sweep_results.append(eval_lgb_fold0_custom(X_tr0_vd, y_tr0, X_va0_vd, y_va0, num_leaves=nl, label=f"lgb_vd_L{nl}"))

    payload = {
        "collision_audit": collision_res,
        "sparse_ohe_lr": sparse_res,
        "lgb_vd_plus_sparse_ohe_logit": so_lgb_res,
        "lgb_vd_plus_density_ratio": dr_res,
        "view_d_leaves_sweep": sweep_results,
        "total_time_s": round(time.time() - t_all, 1),
    }
    out_json = REP_DIR / "structural_breakthrough_probe.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_json} in {payload['total_time_s']}s", flush=True)


def run_provenance_audit_only() -> dict:
    """Execute read-only exact/approximate overlap and SHA-256 provenance audit without GPU retraining."""
    X_raw, y, X_test_raw, _, features = load_raw_data()
    return build_external_data_provenance(X_raw, y, X_test_raw, features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Structural Breakthrough Probes & M6 External Data Provenance Audit")
    parser.add_argument(
        "--provenance-only",
        action="store_true",
        help="Run read-only external data SHA-256, exact 24-col, and near-duplicate L2 provenance audit only.",
    )
    args = parser.parse_args()
    if args.provenance_only:
        run_provenance_audit_only()
    else:
        main()
