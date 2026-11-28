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
from scipy.special import logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from build_view_c import CAT_COLS_VC, add_view_c_static_features, build_view_c_fold, load_oracle_arrays
from probe_breakthrough_signals import eval_fold0_lgb
from utils import (
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_original_data,
    load_raw_data,
)

warnings.filterwarnings("ignore")

FLOAT_CODEBOOK_6 = [
    "amount_usd",
    "account_balance_usd",
    "merchant_risk_score",
    "velocity_score",
    "distance_from_home_km",
    "hours_since_last_txn",
]
INT_CODEBOOK_3 = [
    "card_age_months",
    "customer_age",
    "txn_count_last_24h",
]
EXACT_CODEBOOK_9 = FLOAT_CODEBOOK_6 + INT_CODEBOOK_3
CAT_VC_FOLD0_REF = 0.944950
LGB_VC_FOLD0_REF = 0.946768


def multismooth_woe_te(
    tr_keys: pd.Series,
    y_tr: np.ndarray,
    other_keys: list[pd.Series],
    smooth_list: list[float],
    inner_splits: int = 5,
    seed: int = SEED,
) -> dict[float, tuple[np.ndarray, list[np.ndarray]]]:
    """Compute leak-free inner-OOF centered log-odds WOE TE for multiple smooth_m values in one pass."""
    tr_vals = tr_keys.astype(str).to_numpy()
    other_vals = [s.astype(str).to_numpy() for s in other_keys]

    uniq_keys, tr_codes = np.unique(tr_vals, return_inverse=True)
    n_cats = len(uniq_keys)
    uniq_idx = pd.Index(uniq_keys)
    other_codes = [uniq_idx.get_indexer(v) for v in other_vals]
    y_f = y_tr.astype(np.float64)

    full_cnt = np.bincount(tr_codes, minlength=n_cats).astype(np.float64)
    full_pos = np.bincount(tr_codes, weights=y_f, minlength=n_cats).astype(np.float64)
    full_prior = float(np.mean(y_f))

    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    fold_parts = list(skf.split(np.zeros(len(y_tr)), y_tr))

    out: dict[float, tuple[np.ndarray, list[np.ndarray]]] = {}
    for m in smooth_list:
        tr_out = np.empty(len(y_tr), dtype=np.float32)
        for in_tr_idx, in_val_idx in fold_parts:
            c_in = tr_codes[in_tr_idx]
            y_in = y_f[in_tr_idx]
            prior_in = float(np.mean(y_in))
            prior_logit_in = float(logit(np.clip(prior_in, 1e-6, 1.0 - 1e-6)))
            tot_c = np.bincount(c_in, minlength=n_cats).astype(np.float64)
            pos_c = np.bincount(c_in, weights=y_in, minlength=n_cats).astype(np.float64)
            neg_c = tot_c - pos_c
            log_odds_c = np.log(
                np.maximum(pos_c + m * prior_in, 1e-12)
                / np.maximum(neg_c + m * (1.0 - prior_in), 1e-12)
            ) - prior_logit_in
            tr_out[in_val_idx] = log_odds_c[tr_codes[in_val_idx]].astype(np.float32)

        full_neg = full_cnt - full_pos
        full_prior_logit = float(logit(np.clip(full_prior, 1e-6, 1.0 - 1e-6)))
        full_log_odds = (
            np.log(
                np.maximum(full_pos + m * full_prior, 1e-12)
                / np.maximum(full_neg + m * (1.0 - full_prior), 1e-12)
            )
            - full_prior_logit
        ).astype(np.float32)

        others_out = []
        for oc in other_codes:
            arr = np.zeros(len(oc), dtype=np.float32)
            mask = oc >= 0
            arr[mask] = full_log_odds[oc[mask]]
            others_out.append(arr)
        out[m] = (tr_out, others_out)

    return out


def eval_fold0_catboost(
    X_tr_base: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_base: pd.DataFrame,
    y_va: np.ndarray,
    extra_tr: pd.DataFrame | None,
    extra_va: pd.DataFrame | None,
    add_float_str_cats: bool,
    depth: int,
    label: str,
) -> dict:
    """Evaluate Fold 0 CatBoost GPU with View C/D numerics + optional float-string cat_features."""
    t0 = time.time()
    X_tr = pd.concat([X_tr_base, extra_tr], axis=1) if extra_tr is not None else X_tr_base.copy()
    X_va = pd.concat([X_va_base, extra_va], axis=1) if extra_va is not None else X_va_base.copy()

    cat_cols = list(CAT_COLS_VC)
    if add_float_str_cats:
        for col in FLOAT_CODEBOOK_6:
            cname = f"{col}_str"
            X_tr[cname] = X_tr[col].astype(str)
            X_va[cname] = X_va[col].astype(str)
            cat_cols.append(cname)

    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str)
        X_va[c] = X_va[c].astype(str)

    from catboost import CatBoostClassifier  # lazy import — not available in CI

    cb_dir = REP_DIR / "catboost_info"
    cb_dir.mkdir(parents=True, exist_ok=True)
    model = CatBoostClassifier(
        iterations=10000,
        learning_rate=0.03,
        depth=depth,
        border_count=254,
        l2_leaf_reg=10.0,
        eval_metric="AUC",
        task_type="GPU",
        gpu_ram_part=0.75,
        early_stopping_rounds=250,
        train_dir=str(cb_dir),
        random_seed=SEED,
        verbose=0,
    )
    model.fit(X_tr, y_tr, cat_features=cat_cols, eval_set=(X_va, y_va))
    va_p = model.predict_proba(X_va)[:, 1]
    auc = float(roc_auc_score(y_va, va_p))
    ll = float(log_loss(y_va, np.clip(va_p, 1e-15, 1.0 - 1e-15)))
    best_it = int(model.get_best_iteration())
    elapsed = round(time.time() - t0, 1)
    free_mem(X_tr, X_va, model)
    return {
        "model": label,
        "depth": depth,
        "float_str_cats": add_float_str_cats,
        "n_cats": len(cat_cols),
        "fold0_auc": auc,
        "delta_vs_cat_vc": auc - CAT_VC_FOLD0_REF,
        "fold0_logloss": ll,
        "best_iter": best_it,
        "time_s": elapsed,
    }


def main() -> None:
    t_all = time.time()
    X_raw, y, X_test_raw, _, features = load_raw_data()
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]
    y_tr0, y_va0 = y[tr_idx], y[va_idx]

    oracle_data = load_oracle_arrays()
    tr_vc_static, _, kept_vb_cols = add_view_c_static_features(X_raw, X_test_raw, oracle_data)
    free_mem(oracle_data)

    X_tr0_base, X_va0_base, _, _ = build_view_c_fold(
        tr_vc_static.iloc[tr_idx], y_tr0, tr_vc_static.iloc[va_idx], None, kept_vb_cols, seed=SEED
    )
    X_tr0_base = X_tr0_base.reset_index(drop=True)
    X_va0_base = X_va0_base.reset_index(drop=True)
    free_mem(tr_vc_static)

    # 1. Exact raw inner-OOF TEs across m in [5, 10, 20, 50] (NO _r2 duplicates!)
    print("=== STAGE 1A: COMPUTING EXACT RAW CODEBOOK TEs (m in [5, 10, 20, 50]) ===", flush=True)
    smooth_list = [5.0, 10.0, 20.0, 50.0]
    te_tr_by_m: dict[float, dict[str, np.ndarray]] = {m: {} for m in smooth_list}
    te_va_by_m: dict[float, dict[str, np.ndarray]] = {m: {} for m in smooth_list}

    for col in EXACT_CODEBOOK_9:
        tr_s = X_raw[col].iloc[tr_idx].reset_index(drop=True)
        va_s = X_raw[col].iloc[va_idx].reset_index(drop=True)
        res_m = multismooth_woe_te(tr_s, y_tr0, [va_s], smooth_list, inner_splits=5, seed=SEED)
        for m in smooth_list:
            cname = f"vd_te_{col}_m{int(m)}"
            te_tr_by_m[m][cname] = res_m[m][0]
            te_va_by_m[m][cname] = res_m[m][1][0]

    # 2. Check exact-value overlap with external credit_card_fraud_2026.csv
    orig_data = load_original_data(features)
    overlap_stats = {}
    orig_te_tr: dict[str, np.ndarray] = {}
    orig_te_va: dict[str, np.ndarray] = {}
    high_overlap_cols = []
    if orig_data is not None:
        X_orig, y_orig = orig_data
        orig_prior = float(np.mean(y_orig))
        orig_prior_logit = float(logit(np.clip(orig_prior, 1e-6, 1.0 - 1e-6)))
        print("\n=== STAGE 1B: EXACT-VALUE OVERLAP WITH credit_card_fraud_2026.csv ===", flush=True)
        for col in EXACT_CODEBOOK_9:
            orig_str = X_orig[col].astype(str)
            tr_str = X_raw[col].astype(str)
            te_str = X_test_raw[col].astype(str)
            orig_set = set(orig_str.unique().tolist())
            tr_cov = 100.0 * float(tr_str.isin(orig_set).mean())
            te_cov = 100.0 * float(te_str.isin(orig_set).mean())
            overlap_stats[col] = {
                "orig_nunique": len(orig_set),
                "train_overlap_pct": round(tr_cov, 2),
                "test_overlap_pct": round(te_cov, 2),
            }
            print(
                f"  [{col:21s}] orig_nunique={len(orig_set):6d} | train_overlap={tr_cov:6.2f}% | test_overlap={te_cov:6.2f}%",
                flush=True,
            )
            if tr_cov > 50.0:
                high_overlap_cols.append(col)
                tmp = pd.DataFrame({"k": orig_str, "y": y_orig})
                grp = tmp.groupby("k")["y"].agg(["count", "sum"])
                pos = grp["sum"].values.astype(np.float64)
                neg = grp["count"].values.astype(np.float64) - pos
                log_odds = (
                    np.log((pos + 20.0 * orig_prior) / (neg + 20.0 * (1.0 - orig_prior)))
                    - orig_prior_logit
                )
                lmap = dict(zip(grp.index.tolist(), log_odds.astype(np.float32)))
                mapped_tr = tr_str.iloc[tr_idx].map(lmap).fillna(0.0).values.astype(np.float32)
                mapped_va = tr_str.iloc[va_idx].map(lmap).fillna(0.0).values.astype(np.float32)
                orig_te_tr[f"vd_orig_ex_te_{col}"] = mapped_tr
                orig_te_va[f"vd_orig_ex_te_{col}"] = mapped_va
        free_mem(X_orig, y_orig)

    free_mem(X_raw, X_test_raw)

    # 3. LightGBM Fold-0 Smoothing & Overlap Ablations
    print("\n=== STAGE 1C: FOLD-0 LIGHTGBM (lgb_vc) VIEW D SMOOTHING BENCHMARKS ===", flush=True)
    lgb_results = []
    configs = [
        ("VD_m5_only", pd.DataFrame(te_tr_by_m[5.0]), pd.DataFrame(te_va_by_m[5.0])),
        ("VD_m10_only", pd.DataFrame(te_tr_by_m[10.0]), pd.DataFrame(te_va_by_m[10.0])),
        ("VD_m20_only", pd.DataFrame(te_tr_by_m[20.0]), pd.DataFrame(te_va_by_m[20.0])),
        ("VD_m50_only", pd.DataFrame(te_tr_by_m[50.0]), pd.DataFrame(te_va_by_m[50.0])),
        (
            "VD_multiscale_m5_m50",
            pd.concat([pd.DataFrame(te_tr_by_m[5.0]), pd.DataFrame(te_tr_by_m[50.0])], axis=1),
            pd.concat([pd.DataFrame(te_va_by_m[5.0]), pd.DataFrame(te_va_by_m[50.0])], axis=1),
        ),
    ]

    for label, b_tr, b_va in configs:
        r = eval_fold0_lgb(X_tr0_base, y_tr0, X_va0_base, y_va0, b_tr, b_va, CAT_COLS_VC, label)
        r["delta_vs_vc"] = r["fold0_auc"] - LGB_VC_FOLD0_REF
        lgb_results.append(r)
        print(
            f"[{label:22s}] (+{r['added_cols']:2d} cols) Fold 0 AUC={r['fold0_auc']:.6f} "
            f"({r['delta_vs_vc']:+.6f} vs lgb_vc) | LL={r['fold0_logloss']:.6f} | iter={r['best_iter']} | {r['time_s']}s",
            flush=True,
        )

    best_lgb_cfg = max(lgb_results, key=lambda x: x["fold0_auc"])
    best_lgb_label = best_lgb_cfg["block"]
    best_tr_df = dict((lbl, trd) for lbl, trd, _ in configs)[best_lgb_label]
    best_va_df = dict((lbl, vad) for lbl, _, vad in configs)[best_lgb_label]

    use_orig_exact = False
    if high_overlap_cols:
        label_orig = f"{best_lgb_label}+orig_ex_gt50"
        b_tr_o = pd.concat([best_tr_df, pd.DataFrame(orig_te_tr)], axis=1)
        b_va_o = pd.concat([best_va_df, pd.DataFrame(orig_te_va)], axis=1)
        r_orig = eval_fold0_lgb(X_tr0_base, y_tr0, X_va0_base, y_va0, b_tr_o, b_va_o, CAT_COLS_VC, label_orig)
        r_orig["delta_vs_vc"] = r_orig["fold0_auc"] - LGB_VC_FOLD0_REF
        lgb_results.append(r_orig)
        use_orig_exact = r_orig["fold0_auc"] > best_lgb_cfg["fold0_auc"]
        print(
            f"[{label_orig:22s}] (+{r_orig['added_cols']:2d} cols) Fold 0 AUC={r_orig['fold0_auc']:.6f} "
            f"({r_orig['delta_vs_vc']:+.6f} vs lgb_vc) | use_orig_exact={use_orig_exact} | {r_orig['time_s']}s",
            flush=True,
        )
        if use_orig_exact:
            best_lgb_cfg = r_orig
            best_tr_df, best_va_df = b_tr_o, b_va_o

    # 4. CatBoost GPU Fold-0 Check with stringified 6 float codebooks as native cat_features
    print("\n=== STAGE 1D: FOLD-0 CATBOOST GPU NATIVE FLOAT-STRING CAT PROBE ===", flush=True)
    cat_results = []
    for depth, add_str, lbl in [
        (4, False, "Cat_VD_TE_d4"),
        (4, True, "Cat_VD_TE_FloatStr_d4"),
        (5, True, "Cat_VD_TE_FloatStr_d5"),
    ]:
        rc = eval_fold0_catboost(X_tr0_base, y_tr0, X_va0_base, y_va0, best_tr_df, best_va_df, add_str, depth, lbl)
        cat_results.append(rc)
        print(
            f"[{lbl:22s}] cats={rc['n_cats']:2d} | Fold 0 AUC={rc['fold0_auc']:.6f} "
            f"({rc['delta_vs_cat_vc']:+.6f} vs cat_vc {CAT_VC_FOLD0_REF:.6f}) | iter={rc['best_iter']} | {rc['time_s']}s",
            flush=True,
        )

    best_cat_cfg = max(cat_results, key=lambda x: x["fold0_auc"])
    payload = {
        "lgb_vc_fold0_ref": LGB_VC_FOLD0_REF,
        "cat_vc_fold0_ref": CAT_VC_FOLD0_REF,
        "overlap_stats": overlap_stats,
        "high_overlap_cols_gt50": high_overlap_cols,
        "lgb_results": lgb_results,
        "cat_results": cat_results,
        "selected_view_d_spec": {
            "winning_lgb_label": best_lgb_cfg["block"],
            "smooth_ms": [5.0, 50.0] if "multiscale" in best_lgb_cfg["block"] else [float(best_lgb_cfg["block"].split("_m")[1].split("_")[0].split("+")[0])],
            "use_orig_exact": use_orig_exact,
            "orig_exact_cols": high_overlap_cols if use_orig_exact else [],
            "cat_depth": best_cat_cfg["depth"],
            "cat_use_float_str": best_cat_cfg["float_str_cats"],
        },
        "total_time_s": round(time.time() - t_all, 1),
    }
    out_json = REP_DIR / "view_d_fold0_tuning.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_json} in {payload['total_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
