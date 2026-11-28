import json
import os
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
from scipy.special import logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from utils import (
    N_SPLITS, OOF_DIR, RAW_CAT_COLS, REP_DIR, SEED,
    free_mem, get_cv_splits, load_original_data, load_raw_data,
)

warnings.filterwarnings("ignore")

ITEM4_REF_AUC = 0.948062
ORACLE_CACHE = OOF_DIR / "orig_oracle_features.npz"
ABLATION_JSON = REP_DIR / "orig_oracle_ablation.json"


def compute_orig_priors(
    X_orig: pd.DataFrame,
    y_orig: np.ndarray,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    smooth_m: float = 20.0,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute empirical-Bayes log-odds priors strictly from original 20k dataset labels."""
    prior = float(np.mean(y_orig))
    prior_lo = float(np.log(prior / (1.0 - prior)))

    def _keys(d: pd.DataFrame) -> dict[str, pd.Series]:
        am_s = d["auth_method"].astype(str)
        mc_s = d["merchant_category"].astype(str)
        cvv_s = d["cvv_retry_count"].astype(str)
        mrs_b5 = (np.round(d["merchant_risk_score"] / 5.0) * 5.0).astype(int).astype(str)
        vel_b5 = (np.round(d["velocity_score"] / 5.0) * 5.0).astype(int).astype(str)
        return {
            "orig_te_mc": mc_s,
            "orig_te_am": am_s,
            "orig_te_age": d["customer_age"].astype(str),
            "orig_te_cvv": cvv_s,
            "orig_te_am_cvv": am_s + "_" + cvv_s,
            "orig_te_mrs_b5": mrs_b5,
            "orig_te_vel_b5": vel_b5,
        }

    k_orig = _keys(X_orig)
    k_tr = _keys(X_tr)
    k_te = _keys(X_te)
    out = {}

    for col_name in k_orig:
        s_o = k_orig[col_name]
        codes_o, uniques = pd.factorize(s_o, sort=False)
        cat_index = pd.Index(uniques)
        n_cats = len(uniques)
        y_f = y_orig.astype(np.float64)

        # Out-of-fold on orig rows so orig augmentation remains unbiased
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        orig_out = np.zeros(len(X_orig), dtype=np.float32)
        for i_tr, i_va in skf.split(np.zeros(len(X_orig)), y_orig):
            c_in = codes_o[i_tr]
            y_in = y_f[i_tr]
            p_in = float(np.mean(y_in))
            p_in_lo = float(np.log(p_in / (1.0 - p_in)))
            cnt = np.bincount(c_in, minlength=n_cats).astype(np.float64)
            pos = np.bincount(c_in, weights=y_in, minlength=n_cats).astype(np.float64)
            woe = (np.log((pos + smooth_m * p_in) / ((cnt - pos) + smooth_m * (1.0 - p_in))) - p_in_lo).astype(np.float32)
            orig_out[i_va] = woe[codes_o[i_va]]

        cnt_full = np.bincount(codes_o, minlength=n_cats).astype(np.float64)
        pos_full = np.bincount(codes_o, weights=y_f, minlength=n_cats).astype(np.float64)
        woe_full = (np.log((pos_full + smooth_m * prior) / ((cnt_full - pos_full) + smooth_m * (1.0 - prior))) - prior_lo).astype(np.float32)

        idx_tr = cat_index.get_indexer(k_tr[col_name])
        idx_te = cat_index.get_indexer(k_te[col_name])
        tr_arr = np.where(idx_tr >= 0, woe_full[np.maximum(idx_tr, 0)], 0.0).astype(np.float32)
        te_arr = np.where(idx_te >= 0, woe_full[np.maximum(idx_te, 0)], 0.0).astype(np.float32)
        out[col_name] = (orig_out, tr_arr, te_arr)

    return out


def main() -> None:
    t0 = time.time()
    X_raw, y, X_test_raw, _, features = load_raw_data()
    orig_loaded = load_original_data(features)
    if orig_loaded is None:
        raise FileNotFoundError("Original dataset credit_card_fraud_2026.csv not found!")
    X_orig, y_orig = orig_loaded
    print(f"Loaded original dataset: {X_orig.shape}, fraud_rate={y_orig.mean():.6f} ({y_orig.sum()}/{len(y_orig)})", flush=True)

    # Verify strict schema & category alignment
    for c in RAW_CAT_COLS:
        unseen = set(X_orig[c].unique()) - set(X_raw[c].unique())
        assert not unseen, f"Unseen categories in orig[{c}]: {unseen}"

    if ORACLE_CACHE.exists() and ABLATION_JSON.exists():
        print(f"[SKIP] Found cached {ORACLE_CACHE} and {ABLATION_JSON}", flush=True)
        return

    # 1. Train 5-fold LightGBM + CatBoost GPU oracle strictly on 20,000 original rows
    skf_orig = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    X_orig_lgb = X_orig.copy()
    X_tr_lgb = X_raw.copy()
    X_te_lgb = X_test_raw.copy()
    for c in RAW_CAT_COLS:
        cats = sorted(X_raw[c].unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_orig_lgb[c] = X_orig_lgb[c].astype(dt)
        X_tr_lgb[c] = X_tr_lgb[c].astype(dt)
        X_te_lgb[c] = X_te_lgb[c].astype(dt)

    orig_oof_lgb = np.zeros(len(X_orig), dtype=np.float64)
    tr_pred_lgb = np.zeros(len(X_raw), dtype=np.float64)
    te_pred_lgb = np.zeros(len(X_test_raw), dtype=np.float64)

    for f, (i_tr, i_va) in enumerate(skf_orig.split(X_orig_lgb, y_orig)):
        m = lgb.LGBMClassifier(
            objective="binary", metric="auc", n_estimators=4000, learning_rate=0.02,
            num_leaves=4, max_bin=512, min_child_samples=30, colsample_bytree=0.5,
            subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=10.0,
            n_jobs=10, random_state=SEED + f, verbose=-1,
        )
        m.fit(
            X_orig_lgb.iloc[i_tr], y_orig[i_tr],
            eval_set=[(X_orig_lgb.iloc[i_va], y_orig[i_va])],
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        orig_oof_lgb[i_va] = m.predict_proba(X_orig_lgb.iloc[i_va])[:, 1]
        tr_pred_lgb += m.predict_proba(X_tr_lgb)[:, 1] / 5.0
        te_pred_lgb += m.predict_proba(X_te_lgb)[:, 1] / 5.0
        free_mem(m)

    lgb_orig_auc = float(roc_auc_score(y_orig, orig_oof_lgb))
    lgb_tr_auc = float(roc_auc_score(y, tr_pred_lgb))
    print(f"[Orig Oracle LGBM] orig_5fold_AUC={lgb_orig_auc:.6f} | comp_train_transfer_AUC={lgb_tr_auc:.6f}", flush=True)
    free_mem(X_orig_lgb, X_tr_lgb, X_te_lgb)

    X_orig_cb = X_orig.copy()
    X_tr_cb = X_raw.copy()
    X_te_cb = X_test_raw.copy()
    for c in RAW_CAT_COLS:
        X_orig_cb[c] = X_orig_cb[c].astype(str)
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)

    cb_dir = REP_DIR / "catboost_info"
    cb_dir.mkdir(parents=True, exist_ok=True)
    orig_oof_cat = np.zeros(len(X_orig), dtype=np.float64)
    tr_pred_cat = np.zeros(len(X_raw), dtype=np.float64)
    te_pred_cat = np.zeros(len(X_test_raw), dtype=np.float64)

    for f, (i_tr, i_va) in enumerate(skf_orig.split(X_orig_cb, y_orig)):
        cb = CatBoostClassifier(
            iterations=4000, learning_rate=0.03, depth=4, border_count=254,
            l2_leaf_reg=8.0, eval_metric="AUC", task_type="GPU", gpu_ram_part=0.75,
            early_stopping_rounds=200, train_dir=str(cb_dir), random_seed=SEED + f, verbose=0,
        )
        cb.fit(X_orig_cb.iloc[i_tr], y_orig[i_tr], cat_features=RAW_CAT_COLS, eval_set=(X_orig_cb.iloc[i_va], y_orig[i_va]))
        orig_oof_cat[i_va] = cb.predict_proba(X_orig_cb.iloc[i_va])[:, 1]
        tr_pred_cat += cb.predict_proba(X_tr_cb)[:, 1] / 5.0
        te_pred_cat += cb.predict_proba(X_te_cb)[:, 1] / 5.0
        free_mem(cb)

    cat_orig_auc = float(roc_auc_score(y_orig, orig_oof_cat))
    cat_tr_auc = float(roc_auc_score(y, tr_pred_cat))
    print(f"[Orig Oracle CatB] orig_5fold_AUC={cat_orig_auc:.6f} | comp_train_transfer_AUC={cat_tr_auc:.6f}", flush=True)
    free_mem(X_orig_cb, X_tr_cb, X_te_cb)

    orig_blend_p = 0.5 * orig_oof_lgb + 0.5 * orig_oof_cat
    tr_blend_p = 0.5 * tr_pred_lgb + 0.5 * tr_pred_cat
    te_blend_p = 0.5 * te_pred_lgb + 0.5 * te_pred_cat
    blend_orig_auc = float(roc_auc_score(y_orig, orig_blend_p))
    blend_tr_auc = float(roc_auc_score(y, tr_blend_p))
    print(f"[Orig Oracle Blend] orig_5fold_AUC={blend_orig_auc:.6f} | comp_train_transfer_AUC={blend_tr_auc:.6f}", flush=True)

    def _to_logit(p: np.ndarray) -> np.ndarray:
        return logit(np.clip(p, 1e-6, 1.0 - 1e-6)).astype(np.float32)

    priors = compute_orig_priors(X_orig, y_orig, X_raw, X_test_raw)
    save_payload = {
        "orig_lgb_logit_orig": _to_logit(orig_oof_lgb),
        "orig_cat_logit_orig": _to_logit(orig_oof_cat),
        "orig_pred_logit_orig": _to_logit(orig_blend_p),
        "orig_lgb_logit_tr": _to_logit(tr_pred_lgb),
        "orig_cat_logit_tr": _to_logit(tr_pred_cat),
        "orig_pred_logit_tr": _to_logit(tr_blend_p),
        "orig_lgb_logit_te": _to_logit(te_pred_lgb),
        "orig_cat_logit_te": _to_logit(te_pred_cat),
        "orig_pred_logit_te": _to_logit(te_blend_p),
    }
    for k, (o_arr, tr_arr, te_arr) in priors.items():
        save_payload[f"{k}_orig"] = o_arr
        save_payload[f"{k}_tr"] = tr_arr
        save_payload[f"{k}_te"] = te_arr
    np.savez(ORACLE_CACHE, **save_payload)
    print(f"Saved oracle meta-features & priors to {ORACLE_CACHE}", flush=True)

    # 2. Quick 5-fold LightGBM ablation: append 20k original rows strictly to outer training folds only
    X_aug_comp = X_raw.copy()
    X_aug_orig = X_orig.copy()
    for c in RAW_CAT_COLS:
        cats = sorted(X_raw[c].unique().tolist())
        dt = pd.CategoricalDtype(categories=cats, ordered=False)
        X_aug_comp[c] = X_aug_comp[c].astype(dt)
        X_aug_orig[c] = X_aug_orig[c].astype(dt)

    splits = get_cv_splits(y)
    oof_aug = np.zeros(len(X_raw), dtype=np.float64)
    fold_aucs_aug = []
    best_iters_aug = []

    lgb_params = {
        "objective": "binary", "metric": "auc", "n_estimators": 10000, "learning_rate": 0.03,
        "num_leaves": 4, "max_bin": 1024, "min_child_samples": 150, "subsample": 0.8,
        "subsample_freq": 1, "colsample_bytree": 0.45, "reg_alpha": 1.0, "reg_lambda": 10.0,
        "n_jobs": 10, "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr_aug = pd.concat([X_aug_comp.iloc[tr_idx], X_aug_orig], axis=0, ignore_index=True)
        is_orig_flag = np.concatenate([np.zeros(len(tr_idx), dtype=np.int8), np.ones(len(X_aug_orig), dtype=np.int8)])
        X_tr_aug["is_orig"] = is_orig_flag
        y_tr_aug = np.concatenate([y[tr_idx], y_orig])

        X_va_fold = X_aug_comp.iloc[va_idx].copy()
        X_va_fold["is_orig"] = np.zeros(len(va_idx), dtype=np.int8)

        m = lgb.LGBMClassifier(**lgb_params, random_state=SEED + fold)
        m.fit(
            X_tr_aug, y_tr_aug,
            eval_set=[(X_va_fold, y[va_idx])],
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        va_p = m.predict_proba(X_va_fold)[:, 1]
        oof_aug[va_idx] = va_p
        f_auc = float(roc_auc_score(y[va_idx], va_p))
        fold_aucs_aug.append(f_auc)
        best_iters_aug.append(int(m.best_iteration_))
        print(f"[Orig_Aug_L4_b1024] Fold {fold} | AUC={f_auc:.6f} | iter={m.best_iteration_:4d}", flush=True)
        free_mem(X_tr_aug, X_va_fold, m)

    aug_oof_auc = float(roc_auc_score(y, oof_aug))
    aug_oof_ll = float(log_loss(y, np.clip(oof_aug, 1e-15, 1 - 1e-15)))
    delta_aug = aug_oof_auc - ITEM4_REF_AUC
    keep_aug = bool(aug_oof_auc > ITEM4_REF_AUC)
    print(
        f"\n=== ORIG AUGMENTATION ABLATION ===\n"
        f"Reference raw_L4_b1024_cs045 : {ITEM4_REF_AUC:.6f}\n"
        f"With 20k Orig in X_tr only   : {aug_oof_auc:.6f} ({delta_aug:+.6f}) | LogLoss={aug_oof_ll:.6f} | keep_aug={keep_aug}",
        flush=True,
    )

    if keep_aug:
        np.save(OOF_DIR / "oof_lgb_L4_orig_aug.npy", oof_aug)
        # Compute test predictions cleanly if aug won? Note: test predictions require refit or averaging above;
        # we only evaluate CV here and if keep_aug is True, trainers append orig cleanly in Item 6!

    report = {
        "orig_rows": int(len(X_orig)),
        "orig_fraud_rate": float(y_orig.mean()),
        "oracle_lgb_orig_auc": lgb_orig_auc,
        "oracle_lgb_comp_train_auc": lgb_tr_auc,
        "oracle_cat_orig_auc": cat_orig_auc,
        "oracle_cat_comp_train_auc": cat_tr_auc,
        "oracle_blend_orig_auc": blend_orig_auc,
        "oracle_blend_comp_train_auc": blend_tr_auc,
        "aug_ablation_oof_auc": aug_oof_auc,
        "aug_ablation_logloss": aug_oof_ll,
        "aug_ablation_delta_vs_item4": round(delta_aug, 6),
        "keep_orig_train_aug": keep_aug,
        "aug_fold_aucs": fold_aucs_aug,
        "aug_best_iters": best_iters_aug,
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(ABLATION_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {ABLATION_JSON}", flush=True)


if __name__ == "__main__":
    main()
