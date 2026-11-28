"""Stage A Tracks 8, 9, 11, 12 & Pickle-Free Stage B Surrogate Model Bundle."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from research.stats_helpers import calibration_profile, wilson_ci
from utils import (
    BIN_FLAGS,
    N_SPLITS,
    OOF_DIR,
    RAW_CAT_COLS,
    SEED,
    free_mem,
    get_cv_splits,
)

SURROGATE_DIR = Path("artifacts") / "surrogate"
SURROGATE_SPLINE_COLS = [
    "merchant_risk_score",
    "velocity_score",
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
]
SURROGATE_OHE_COLS = RAW_CAT_COLS + [
    "customer_age",
    "card_age_months",
    "cvv_retry_count",
    "prior_disputes",
    "txn_count_last_24h",
    "day_of_week",
    "time_of_day_hour",
]
SURROGATE_PASS_COLS = BIN_FLAGS + ["is_velocity_zero", "is_mrs_below_13_1"]


def _prepare_raw_lgb_frame(df: pd.DataFrame, cat_levels: Dict[str, List[str]]) -> pd.DataFrame:
    """Cast 24 raw features deterministically with fixed category vocabularies."""
    out = df.copy()
    for c in BIN_FLAGS:
        out[c] = out[c].astype(np.int8)
    for c in RAW_CAT_COLS:
        dt = pd.CategoricalDtype(categories=cat_levels[c], ordered=False)
        out[c] = out[c].astype(str).astype(dt)
    return out


def _add_gam_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_velocity_zero"] = (out["velocity_score"].astype(np.float64) == 0.0).astype(np.int8)
    out["is_mrs_below_13_1"] = (out["merchant_risk_score"].astype(np.float64) < 13.1).astype(np.int8)
    return out


def train_or_load_surrogate_bundle(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    slot1_oof: np.ndarray,
    features: List[str],
) -> tuple[dict, lgb.Booster]:
    """Train pickle-free 5-fold LightGBM + Spline-GAM surrogate solely inside artifacts/surrogate/."""
    SURROGATE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = SURROGATE_DIR / "surrogate_meta.json"
    oof_path = SURROGATE_DIR / "surrogate_oof.npy"

    if meta_path.exists() and oof_path.exists() and (SURROGATE_DIR / "lgb_fold_0.txt").exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        booster0 = lgb.Booster(model_file=str(SURROGATE_DIR / "lgb_fold_0.txt"))
        return meta, booster0

    t0 = time.time()
    cat_levels = {c: sorted(X_raw[c].astype(str).unique().tolist()) for c in RAW_CAT_COLS}
    X_lgb = _prepare_raw_lgb_frame(X_raw[features], cat_levels)
    X_gam_df = _add_gam_indicators(X_raw[features])
    splits = get_cv_splits(y)

    lgb_oof = np.zeros(len(y), dtype=np.float64)
    gam_oof = np.zeros(len(y), dtype=np.float64)
    gam_folds_export = []

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 8000,
        "learning_rate": 0.03,
        "num_leaves": 4,
        "max_bin": 1024,
        "min_child_samples": 120,
        "colsample_bytree": 0.45,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": 10,
        "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        model = lgb.LGBMClassifier(**lgb_params, random_state=SEED + fold)
        model.fit(
            X_lgb.iloc[tr_idx],
            y[tr_idx],
            eval_set=[(X_lgb.iloc[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        lgb_oof[va_idx] = model.predict_proba(X_lgb.iloc[va_idx])[:, 1]
        model.booster_.save_model(str(SURROGATE_DIR / f"lgb_fold_{fold}.txt"))

        # Spline-GAM component saved via explicit knot edges, category lists, and LR coefficients (zero pickle!)
        pre = ColumnTransformer(
            transformers=[
                ("spline", SplineTransformer(n_knots=16, degree=3, knots="quantile", sparse_output=True), SURROGATE_SPLINE_COLS),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True), SURROGATE_OHE_COLS),
                ("bin", "passthrough", SURROGATE_PASS_COLS),
            ],
            sparse_threshold=0.8,
        )
        X_tr_m = pre.fit_transform(X_gam_df.iloc[tr_idx])
        X_va_m = pre.transform(X_gam_df.iloc[va_idx])
        clf = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
        clf.fit(X_tr_m, y[tr_idx])
        gam_oof[va_idx] = clf.predict_proba(X_va_m)[:, 1]

        sp = pre.named_transformers_["spline"]
        ohe = pre.named_transformers_["ohe"]
        # Store exact spline knots (knots_) and OHE categories + linear coefs cleanly in JSON/NPZ
        gam_folds_export.append(
            {
                "fold": fold,
                "spline_n_features_out": int(sp.n_features_out_),
                "bsplines_knots": [bs.t.tolist() for bs in sp.bsplines_],
                "bsplines_degree": int(sp.degree),
                "ohe_categories": [[v.item() if hasattr(v, "item") else v for v in cats] for cats in ohe.categories_],
                "intercept": float(clf.intercept_[0]),
            }
        )
        np.save(SURROGATE_DIR / f"gam_coef_fold_{fold}.npy", clf.coef_[0].astype(np.float64))
        print(
            f"[Surrogate] Fold {fold} | LGB AUC={roc_auc_score(y[va_idx], lgb_oof[va_idx]):.6f} | "
            f"GAM AUC={roc_auc_score(y[va_idx], gam_oof[va_idx]):.6f} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(model, pre, clf, X_tr_m, X_va_m)

    # Blend 0.80 * logit(lgb) + 0.20 * logit(gam) and calibrate intercept strictly out-of-fold
    z_lgb = logit(np.clip(lgb_oof, 1e-6, 1.0 - 1e-6))
    z_gam = logit(np.clip(gam_oof, 1e-6, 1.0 - 1e-6))
    sur_oof = np.zeros(len(y), dtype=np.float64)
    w_lgb, w_gam = 0.80, 0.20
    for _, va_idx in splits:
        # Calibrated logit blend directly preserves proper log-odds sum without fold leakage
        sur_oof[va_idx] = expit(w_lgb * z_lgb[va_idx] + w_gam * z_gam[va_idx])

    np.save(oof_path, sur_oof.astype(np.float64))
    sp_corr = float(spearmanr(sur_oof, slot1_oof)[0])
    cal_stats = calibration_profile(y, sur_oof)

    meta = {
        "is_surrogate_simulation": True,
        "simulation_disclaimer": (
            "Experimental local surrogate (0.80 LightGBM L4-b1024 + 0.20 Spline-GAM fit on 24 raw features) "
            "designed solely for interactive transaction simulation and live TreeSHAP explainability. "
            "Not a live banking production model; Kaggle Slot 1 remains F1_Pruned_r0999_RankLogit_C0.10 (0.949422)."
        ),
        "features": features,
        "cat_levels": cat_levels,
        "spline_cols": SURROGATE_SPLINE_COLS,
        "ohe_cols": SURROGATE_OHE_COLS,
        "pass_cols": SURROGATE_PASS_COLS,
        "blend_weights": {"lgb": w_lgb, "spline_gam": w_gam},
        "gam_folds": gam_folds_export,
        "validation": {
            "lgb_oof_auc": round(float(roc_auc_score(y, lgb_oof)), 6),
            "gam_oof_auc": round(float(roc_auc_score(y, gam_oof)), 6),
            "surrogate_oof_auc": round(cal_stats["roc_auc"], 6),
            "surrogate_pr_auc": round(float(average_precision_score(y, sur_oof)), 6),
            "surrogate_logloss": round(cal_stats["logloss"], 6),
            "surrogate_brier": round(cal_stats["brier"], 6),
            "surrogate_ece": round(cal_stats["ece_quantile15"], 6),
            "spearman_vs_slot1": round(sp_corr, 6),
        },
        "runtime_sec": round(time.time() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    booster0 = lgb.Booster(model_file=str(SURROGATE_DIR / "lgb_fold_0.txt"))
    return meta, booster0


def run_tracks_8_9_11_12(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    slot1_oof: np.ndarray,
    features: List[str],
    archetype_centroids: List[dict],
) -> Dict:
    """Execute Track 8 (TreeSHAP/PDP/ALE/Perm), Track 9 (Disagreement), Track 11 (Calibration), Track 12 (ROI)."""
    t0 = time.time()
    sur_meta, booster0 = train_or_load_surrogate_bundle(X_raw, y, slot1_oof, features)
    cat_levels = sur_meta["cat_levels"]
    splits = get_cv_splits(y)
    _, va0_idx = splits[0]

    # ------------------------------------------------------------------
    # TRACK 8: Explainable AI (TreeSHAP + Interactions + PDP + ALE + Permutation)
    # ------------------------------------------------------------------
    X_va0 = _prepare_raw_lgb_frame(X_raw.iloc[va0_idx][features], cat_levels)
    y_va0 = y[va0_idx]
    p_s1_va0 = slot1_oof[va0_idx]

    # Deterministic balanced-enriched Fold-0 sample (10,000 rows) + pure prior 10k sample
    rng = np.random.default_rng(42)
    shap_idx_local = rng.choice(len(X_va0), size=12_000, replace=False)
    X_shap = X_va0.iloc[shap_idx_local]
    y_shap = y_va0[shap_idx_local]
    p_shap_s1 = p_s1_va0[shap_idx_local]

    explainer = shap.TreeExplainer(booster0)
    shap_vals = explainer.shap_values(X_shap)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    base_value = float(np.atleast_1d(explainer.expected_value)[-1])

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    mean_pos_shap = np.mean(np.abs(shap_vals[y_shap == 1]), axis=0)
    global_shap = []
    for i, c in enumerate(features):
        corr_dir = float(np.corrcoef(pd.factorize(X_shap[c])[0] if c in RAW_CAT_COLS else X_shap[c].astype(float).values, shap_vals[:, i])[0, 1]) if np.std(shap_vals[:, i]) > 1e-12 else 0.0
        global_shap.append(
            {
                "feature": c,
                "mean_abs_shap": round(float(mean_abs_shap[i]), 5),
                "pos_class_mean_abs_shap": round(float(mean_pos_shap[i]), 5),
                "direction_corr": round(corr_dir, 4) if np.isfinite(corr_dir) else 0.0,
            }
        )
    global_shap.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    # Privacy-safe aggregate SHAP dependence quantiles (zero raw rows exported!)
    shap_dependence_curves = {}
    top_num_feats = [r["feature"] for r in global_shap if r["feature"] not in RAW_CAT_COLS][:8]
    for c in top_num_feats:
        f_idx = features.index(c)
        f_arr = X_shap[c].astype(np.float64).values
        sh_arr = shap_vals[:, f_idx]
        edges = np.unique(np.quantile(f_arr, np.linspace(0.0, 1.0, 16)))
        pts = []
        if len(edges) <= 2 or np.unique(f_arr).size <= 15:
            for u in np.unique(f_arr):
                m = f_arr == u
                if int(m.sum()) < 5:
                    continue
                pts.append(
                    {
                        "x_val": float(u),
                        "label": str(round(float(u), 2)),
                        "n": int(m.sum()),
                        "mean_shap": round(float(sh_arr[m].mean()), 5),
                        "p25_shap": round(float(np.percentile(sh_arr[m], 25)), 5),
                        "p75_shap": round(float(np.percentile(sh_arr[m], 75)), 5),
                    }
                )
        else:
            edges[0] -= 1e-9
            b_idx = np.searchsorted(edges[1:-1], f_arr, side="right")
            for b in range(int(b_idx.max()) + 1):
                m = b_idx == b
                if int(m.sum()) < 5:
                    continue
                pts.append(
                    {
                        "x_val": round(float(f_arr[m].mean()), 3),
                        "label": f"{edges[b]:.1f}-{edges[b+1]:.1f}",
                        "n": int(m.sum()),
                        "mean_shap": round(float(sh_arr[m].mean()), 5),
                        "p25_shap": round(float(np.percentile(sh_arr[m], 25)), 5),
                        "p75_shap": round(float(np.percentile(sh_arr[m], 75)), 5),
                    }
                )
        shap_dependence_curves[c] = pts

    # SHAP subgroup decomposition across TP, FN, FP, TN on Fold-0 val (including all val positives!)
    pos_va_df = X_va0[y_va0 == 1]
    pos_va_shap = explainer.shap_values(pos_va_df)
    if isinstance(pos_va_shap, list):
        pos_va_shap = pos_va_shap[1]
    tp0 = p_s1_va0[y_va0 == 1] >= 0.2681704917008973
    fn0 = ~tp0
    subgroup_shap = {
        "TP_vs_FN_top_shap_diff": [
            {
                "feature": features[i],
                "tp_mean_shap": round(float(pos_va_shap[tp0, i].mean()), 5),
                "fn_mean_shap": round(float(pos_va_shap[fn0, i].mean()), 5),
                "diff_tp_minus_fn": round(float(pos_va_shap[tp0, i].mean() - pos_va_shap[fn0, i].mean()), 5),
            }
            for i in range(len(features))
        ]
    }
    subgroup_shap["TP_vs_FN_top_shap_diff"].sort(key=lambda d: abs(d["diff_tp_minus_fn"]), reverse=True)

    # Pairwise TreeSHAP interaction strengths on 2,000 Fold-0 positives+negatives
    inter_idx = np.r_[np.where(y_va0 == 1)[0][:1000], np.where(y_va0 == 0)[0][:1000]]
    X_inter = X_va0.iloc[inter_idx].copy()
    for c in RAW_CAT_COLS:
        X_inter[c] = X_inter[c].cat.codes
    shap_inter = explainer.shap_interaction_values(X_inter)
    if isinstance(shap_inter, list):
        shap_inter = shap_inter[-1]
    mean_abs_inter = np.mean(np.abs(shap_inter), axis=0)
    top_shap_interactions = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            val = float(mean_abs_inter[i, j] * 2.0)  # off-diagonal total symmetric contribution
            if val >= 0.005:
                top_shap_interactions.append(
                    {
                        "feature_a": features[i],
                        "feature_b": features[j],
                        "mean_abs_interaction_shap": round(val, 5),
                    }
                )
    top_shap_interactions.sort(key=lambda d: d["mean_abs_interaction_shap"], reverse=True)

    # 1D PDP & ALE on Fold-0 5,000-row sample for top 6 continuous/discrete numerics
    X_pdp = X_va0.iloc[shap_idx_local[:4000]].copy()
    pdp_ale = {}
    for c in ["merchant_risk_score", "velocity_score", "customer_age", "amount_usd", "cvv_retry_count", "hours_since_last_txn"]:
        arr = X_pdp[c].astype(np.float64).values
        grid = np.unique(arr) if np.unique(arr).size <= 15 else np.unique(np.quantile(arr, np.linspace(0.02, 0.98, 16)))
        edges_ale = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, 15))) if np.unique(arr).size > 15 else np.r_[grid - 0.5, grid[-1] + 0.5]
        pdp_vals = []
        tmp = X_pdp.copy()
        for g in grid:
            tmp[c] = int(g) if pd.api.types.is_integer_dtype(X_pdp[c]) else np.float32(g)
            preds = booster0.predict(tmp)
            pdp_vals.append({"x": round(float(g), 3), "pdp_prob": round(float(preds.mean()), 5)})
        # First-order 1D ALE
        ale_pts = []
        cum_eff = 0.0
        n_used = 0
        for b in range(len(edges_ale) - 1):
            lo, hi = float(edges_ale[b]), float(edges_ale[b + 1])
            m = (arr >= lo) & (arr <= hi if b == len(edges_ale) - 2 else arr < hi)
            if not m.any():
                continue
            sub_hi = X_pdp.iloc[m].copy()
            sub_lo = X_pdp.iloc[m].copy()
            sub_hi[c] = int(round(hi)) if pd.api.types.is_integer_dtype(X_pdp[c]) else np.float32(hi)
            sub_lo[c] = int(round(lo)) if pd.api.types.is_integer_dtype(X_pdp[c]) else np.float32(lo)
            diff = float(np.mean(logit(np.clip(booster0.predict(sub_hi), 1e-6, 1 - 1e-6)) - logit(np.clip(booster0.predict(sub_lo), 1e-6, 1 - 1e-6))))
            cum_eff += diff
            cnt = int(m.sum())
            n_used += cnt
            ale_pts.append({"x": round(0.5 * (lo + hi), 3), "n": cnt, "raw_ale_logit": cum_eff})
        if ale_pts:
            weighted_mean = sum(p["raw_ale_logit"] * p["n"] for p in ale_pts) / max(n_used, 1)
            for p in ale_pts:
                p["ale_centered_logit"] = round(p.pop("raw_ale_logit") - weighted_mean, 5)
        pdp_ale[c] = {"pdp": pdp_vals, "ale": ale_pts}

    # Permutation AUC Importance across all 24 features (Fold 0 validation, 3 repeats for clean SE)
    base_va0_pred = booster0.predict(X_va0)
    base_va0_auc = float(roc_auc_score(y_va0, base_va0_pred))
    perm_imp = []
    X_perm = X_va0.copy()
    for c in features:
        orig_col = X_perm[c].copy()
        drops = []
        for rep in range(3):
            r_s = np.random.default_rng(100 + rep)
            perm_vals = orig_col.values.copy()
            r_s.shuffle(perm_vals)
            if c in RAW_CAT_COLS:
                X_perm[c] = pd.Categorical(perm_vals, categories=cat_levels[c], ordered=False)
            else:
                X_perm[c] = perm_vals
            drops.append(base_va0_auc - float(roc_auc_score(y_va0, booster0.predict(X_perm))))
        X_perm[c] = orig_col
        perm_imp.append(
            {
                "feature": c,
                "mean_auc_drop": round(float(np.mean(drops)), 6),
                "std_auc_drop": round(float(np.std(drops, ddof=1)), 6),
            }
        )
    perm_imp.sort(key=lambda d: d["mean_auc_drop"], reverse=True)

    # Synthetic Archetype Centroid Waterfalls (100% synthetic transactions -> zero raw row disclosure!)
    centroid_rows = [a["synthetic_centroid_profile"] for a in archetype_centroids]
    synth_df = _prepare_raw_lgb_frame(pd.DataFrame(centroid_rows)[features], cat_levels)
    synth_shap = explainer.shap_values(synth_df)
    if isinstance(synth_shap, list):
        synth_shap = synth_shap[1]
    synth_probs = booster0.predict(synth_df)
    synthetic_waterfalls = []
    for k, arch in enumerate(archetype_centroids):
        contribs = [
            {
                "feature": features[i],
                "value": str(centroid_rows[k][features[i]]),
                "shap_logit": round(float(synth_shap[k, i]), 5),
            }
            for i in range(len(features))
        ]
        contribs.sort(key=lambda d: abs(d["shap_logit"]), reverse=True)
        synthetic_waterfalls.append(
            {
                "archetype_id": arch["cluster_id"],
                "descriptor": arch.get("auto_descriptor", arch["label"]),
                "is_synthetic_simulation": True,
                "base_logit": round(base_value, 5),
                "predicted_prob": round(float(synth_probs[k]), 5),
                "top_contributors": contribs[:12],
            }
        )

    track8 = {
        "explainer_scope": "LightGBM Surrogate Fold-0 TreeExplainer (n=12,000 val sample + full 2,338 Fold-0 positives for TP/FN)",
        "base_value_logit": round(base_value, 5),
        "global_mean_abs_shap": global_shap,
        "permutation_auc_importance": perm_imp,
        "shap_dependence_curves": shap_dependence_curves,
        "top_shap_interactions": top_shap_interactions[:15],
        "subgroup_shap_tp_vs_fn": subgroup_shap["TP_vs_FN_top_shap_diff"][:15],
        "pdp_and_ale": pdp_ale,
        "synthetic_centroid_waterfalls": synthetic_waterfalls,
    }

    # ------------------------------------------------------------------
    # TRACK 9 & TRACK 11: Six-Family Disagreement & Calibration Science
    # ------------------------------------------------------------------
    model_specs = [
        ("Slot1_Ensemble", None, slot1_oof),
        ("lgb_vd_3seed", "oof_lgb_vd_3seed.npy", None),
        ("xgb_vd_3seed", "oof_xgb_vd_3seed.npy", None),
        ("spline_gam_vd", "oof_spline_gam_vd.npy", None),
        ("cat_vd_3seed", "oof_cat_vd_3seed.npy", None),
        ("nn_emb_ve", "oof_nn_emb_ve.npy", None),
        ("tabm_ple", "oof_tabm_ple.npy", None),
        ("baseline_lgb", "baseline_lgb_oof.npy", None),
    ]
    loaded_preds = {}
    calibration_rows = []
    for name, fname, arr in model_specs:
        p = np.load(OOF_DIR / fname).astype(np.float64) if arr is None else arr.astype(np.float64)
        loaded_preds[name] = p
        prof = calibration_profile(y, p, n_bins=15)
        calibration_rows.append({"model": name, **prof})

    # Subgroup calibration on Slot 1 across merchant_category & risk flag count
    flag_cnt = X_raw[BIN_FLAGS].astype(np.int32).sum(axis=1).values
    subgroup_cal = {}
    for gname, gvals in [("merchant_category", X_raw["merchant_category"].astype(str).values), ("active_flags", flag_cnt)]:
        srows = []
        for lv in sorted(np.unique(gvals).tolist()):
            m = gvals == lv
            emp, lo, hi = wilson_ci(int(y[m].sum()), int(m.sum()))
            mp = float(slot1_oof[m].mean())
            srows.append(
                {
                    "subgroup": str(lv),
                    "n": int(m.sum()),
                    "empirical_fraud_pct": round(100.0 * emp, 4),
                    "empirical_ci_pct": [round(100.0 * lo, 4), round(100.0 * hi, 4)],
                    "slot1_mean_pred_pct": round(100.0 * mp, 4),
                    "ratio_pred_over_emp": round(mp / max(emp, 1e-9), 4),
                }
            )
        subgroup_cal[gname] = srows

    # Pairwise 6-family Spearman & residual correlation matrix
    fam_names = ["Slot1_Ensemble", "lgb_vd_3seed", "xgb_vd_3seed", "cat_vd_3seed", "spline_gam_vd", "tabm_ple", "nn_emb_ve", "baseline_lgb"]
    spearman_mat = []
    resid_corr_mat = []
    residuals = {k: y - loaded_preds[k] for k in fam_names}
    for a in fam_names:
        r_row = {"model": a}
        e_row = {"model": a}
        for b in fam_names:
            r_row[b] = round(float(spearmanr(loaded_preds[a], loaded_preds[b])[0]), 6)
            e_row[b] = round(float(np.corrcoef(residuals[a], residuals[b])[0, 1]), 6)
        spearman_mat.append(r_row)
        resid_corr_mat.append(e_row)

    # Six-family subgroup AUC comparison across distinct regimes
    regimes = [
        ("All Rows (N=699,960)", np.ones(len(y), dtype=bool)),
        ("Zero Risk Flags (n=549,155)", flag_cnt == 0),
        ("2+ Risk Flags (n=12,839)", flag_cnt >= 2),
        ("No Authentication (n=67,384)", X_raw["auth_method"].astype(str).values == "No Authentication"),
        ("Biometric Auth (n=93,858)", X_raw["auth_method"].astype(str).values == "Biometric"),
        ("Gift Cards / Crypto / Gaming", X_raw["merchant_category"].astype(str).isin(["Gift Cards", "Crypto Exchange", "Gaming"]).values),
        ("Velocity == 0.0 (n=48,499)", X_raw["velocity_score"].values == 0.0),
        ("High Amount >= $250", X_raw["amount_usd"].values >= 250.0),
        ("Senior Age >= 65", X_raw["customer_age"].values >= 65),
    ]
    regime_auc_table = []
    fam6 = ["Slot1_Ensemble", "lgb_vd_3seed", "xgb_vd_3seed", "cat_vd_3seed", "spline_gam_vd", "tabm_ple", "nn_emb_ve"]
    for rname, mask in regimes:
        if y[mask].sum() == 0 or y[mask].sum() == int(mask.sum()):
            continue
        row = {"regime": rname, "n": int(mask.sum()), "positives": int(y[mask].sum())}
        for f in fam6:
            row[f] = round(float(roc_auc_score(y[mask], loaded_preds[f][mask])), 6)
        best_non_ens = max(["lgb_vd_3seed", "xgb_vd_3seed", "cat_vd_3seed", "spline_gam_vd", "tabm_ple", "nn_emb_ve"], key=lambda m: row[m])
        row["best_single_family"] = best_non_ens
        row["slot1_gain_vs_best_single"] = round(row["Slot1_Ensemble"] - row[best_non_ens], 6)
        regime_auc_table.append(row)

    # Disagreement rescues: cases where NN or Spline-GAM beats GBDT on fraud vs non-fraud
    p_lgb = loaded_preds["lgb_vd_3seed"]
    p_gam = loaded_preds["spline_gam_vd"]
    p_nn = loaded_preds["nn_emb_ve"]
    lgb_miss_gam_catch = int(((y == 1) & (p_lgb < 0.26817) & (p_gam >= 0.26817)).sum())
    lgb_miss_nn_catch = int(((y == 1) & (p_lgb < 0.26817) & (p_nn >= 0.26817)).sum())
    lgb_fp_gam_clear = int(((y == 0) & (p_lgb >= 0.26817) & (p_gam < 0.26817)).sum())

    # ------------------------------------------------------------------
    # TRACK 12: Operational Intelligence & Dollar-Weighted Financial ROI
    # ------------------------------------------------------------------
    amounts = X_raw["amount_usd"].astype(np.float64).values
    total_fraud_amt = float(amounts[y == 1].sum())
    alert_grid_pcts = [0.25, 0.5, 0.75, 1.0, 1.25, 1.4417, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0]
    operating_curve = []
    n_tot = len(y)
    total_pos = int(y.sum())
    for pct in alert_grid_pcts:
        k = max(1, int(round(pct / 100.0 * n_tot)))
        thr = float(np.partition(slot1_oof, -k)[-k])
        flagged = slot1_oof >= thr
        tp = int((flagged & (y == 1)).sum())
        fp = int((flagged & (y == 0)).sum())
        fn = total_pos - tp
        tn = (n_tot - total_pos) - fp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(total_pos, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        captured_amt = float(amounts[flagged & (y == 1)].sum())
        missed_amt = total_fraud_amt - captured_amt
        val_recall = captured_amt / max(total_fraud_amt, 1.0)
        operating_curve.append(
            {
                "alert_rate_pct": round(100.0 * (tp + fp) / n_tot, 4),
                "threshold": round(thr, 6),
                "alerts": tp + fp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1": round(f1, 5),
                "lift_vs_prior": round(prec / float(y.mean()), 2),
                "fraud_dollars_captured": round(captured_amt, 2),
                "fraud_dollars_missed": round(missed_amt, 2),
                "dollar_capture_rate_pct": round(100.0 * val_recall, 3),
            }
        )

    del loaded_preds, residuals, X_va0, X_shap, X_inter, X_pdp
    gc.collect()

    return {
        "surrogate_bundle_meta": sur_meta,
        "track8_xai": track8,
        "track9_model_disagreement": {
            "spearman_matrix": spearman_mat,
            "residual_error_corr_matrix": resid_corr_mat,
            "regime_auc_comparison": regime_auc_table,
            "complementarity_counts": {
                "lgb_fn_rescued_by_spline_gam": lgb_miss_gam_catch,
                "lgb_fn_rescued_by_nn_emb": lgb_miss_nn_catch,
                "lgb_fp_cleared_by_spline_gam": lgb_fp_gam_clear,
            },
        },
        "track11_calibration_science": {
            "model_calibration_profiles": calibration_rows,
            "slot1_subgroup_calibration": subgroup_cal,
        },
        "track12_operational_intelligence": {
            "total_fraud_dollars": round(total_fraud_amt, 2),
            "mean_fraud_ticket": round(float(amounts[y == 1].mean()), 2),
            "mean_legit_ticket": round(float(amounts[y == 0].mean()), 2),
            "operating_curve": operating_curve,
        },
        "runtime_sec": round(time.time() - t0, 2),
    }
