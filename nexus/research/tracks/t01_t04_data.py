"""
nexus/research/tracks/t01_t04_data.py — Tracks T01, T02, T03, T04
==================================================================
Computes aggregate competition metrics cleanly without src/ or backend/:
  - T01 (`codebooks`): finite value pools, collision rate & external overlap
  - T02 (`shift`): LightGBM 5-fold adversarial shift AUCs (train vs test & ext)
  - T03 (`features`, `shap_summary`): 24-feature signal + 5-fold TreeSHAP mean(|phi|)
  - T04 (`interactions`): 66 pre-registered feature pairs on discovery/replication splits
"""
from __future__ import annotations

import gc
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from nexus.research.common.folds import (
    ALL_RAW_FEATURES,
    CATEGORICAL_COLS,
    FLAG_COLS,
    MAX_THREADS,
    NUMERIC_COLS,
    clamp01,
    r4,
    r5,
    r6,
)
from nexus.research.common.stats import K_MIN, bh_fdr, haldane_anscombe_log_or


def run_t01_codebooks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ext_df: pd.DataFrame,
) -> dict[str, Any]:
    """T01: Enumerate finite numeric codebooks and external reference overlap."""
    n_train = len(train_df)
    total_comp = n_train + len(test_df)
    rows: list[dict[str, Any]] = []
    for feat in NUMERIC_COLS:
        tr_vals = train_df[feat].to_numpy()
        te_vals = test_df[feat].to_numpy()
        ext_unique = set(np.unique(ext_df[feat].to_numpy()).tolist())
        comp_unique = np.unique(np.concatenate([tr_vals, te_vals]))
        u_cnt = int(comp_unique.size)
        coll_rate = clamp01(1.0 - (u_cnt / float(total_comp)))
        overlap_mask = np.isin(tr_vals, list(ext_unique))
        orig_ov = clamp01(float(np.mean(overlap_mask)))
        rows.append(
            {
                "n": n_train,
                "feature": feat,
                "unique_count": max(1, u_cnt),
                "collision_rate": r5(coll_rate),
                "orig_overlap": r5(orig_ov),
            }
        )
    return {"rows": rows}


def _adversarial_auc(x_a: pd.DataFrame, x_b: pd.DataFrame, *, seed: int = 42) -> float:
    combined = pd.concat([x_a, x_b], axis=0, ignore_index=True)
    for col in CATEGORICAL_COLS:
        combined[col] = combined[col].astype("category")
    y_adv = np.concatenate([np.zeros(len(x_a), dtype=np.int8), np.ones(len(x_b), dtype=np.int8)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(combined), dtype=np.float64)
    params = {
        "objective": "binary",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "max_depth": 4,
        "n_estimators": 80,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_jobs": MAX_THREADS,
        "random_state": seed,
        "verbosity": -1,
    }
    for tr_idx, va_idx in skf.split(combined, y_adv):
        clf = lgb.LGBMClassifier(**params)
        clf.fit(combined.iloc[tr_idx], y_adv[tr_idx])
        oof[va_idx] = clf.predict_proba(combined.iloc[va_idx])[:, 1]
    return float(roc_auc_score(y_adv, oof))


def run_t02_shift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ext_df: pd.DataFrame,
) -> dict[str, Any]:
    """T02: 5-fold adversarial ROC-AUC between train/test and train/external."""
    cols = list(ALL_RAW_FEATURES)
    rng = np.random.default_rng(42)
    tr_sub_idx = rng.choice(len(train_df), size=60_000, replace=False)
    te_sub_idx = rng.choice(len(test_df), size=60_000, replace=False)
    auc_tr_te = _adversarial_auc(
        train_df.iloc[tr_sub_idx][cols].reset_index(drop=True),
        test_df.iloc[te_sub_idx][cols].reset_index(drop=True),
        seed=42,
    )

    tr_ext_idx = rng.choice(len(train_df), size=20_000, replace=False)
    auc_tr_ext = _adversarial_auc(
        train_df.iloc[tr_ext_idx][cols].reset_index(drop=True),
        ext_df[cols].reset_index(drop=True),
        seed=43,
    )
    gc.collect()
    return {
        "rows": [
            {
                "n": 120_000,
                "comparison": "train_vs_test",
                "adversarial_auc": r6(auc_tr_te),
                "label": "near-random shift control",
            },
            {
                "n": 40_000,
                "comparison": "train_vs_external",
                "adversarial_auc": r6(auc_tr_ext),
                "label": "external source covariate shift",
            },
        ]
    }


def _oof_categorical_score(series: pd.Series, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    codes = series.cat.codes.to_numpy(dtype=np.int32)
    out = np.zeros(y.shape[0], dtype=np.float64)
    prior = float(np.mean(y))
    for f in range(5):
        tr = folds != f
        va = folds == f
        tr_codes = codes[tr]
        tr_y = y[tr]
        max_code = int(max(tr_codes.max(), codes[va].max())) + 1
        cnt = np.bincount(tr_codes, minlength=max_code).astype(np.float64)
        pos = np.bincount(tr_codes, weights=tr_y, minlength=max_code).astype(np.float64)
        rate = (pos + 20.0 * prior) / (cnt + 20.0)
        out[va] = rate[codes[va]]
    return out


def run_t03_features_and_shap(
    train_df: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """T03: Univariate signal across 24 raw features + 5-fold TreeSHAP magnitudes."""
    n_rows = len(train_df)
    rng = np.random.default_rng(42)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = rng.choice(np.flatnonzero(y == 0), size=50_000, replace=False)
    mi_idx = np.concatenate([pos_idx, neg_idx])

    x_encoded = np.empty((mi_idx.size, len(ALL_RAW_FEATURES)), dtype=np.float32)
    discrete_mask = np.zeros(len(ALL_RAW_FEATURES), dtype=bool)
    feat_rows: list[dict[str, Any]] = []

    for col_i, feat in enumerate(ALL_RAW_FEATURES):
        if feat in NUMERIC_COLS:
            ftype = "numeric"
            vals = train_df[feat].to_numpy(dtype=np.float64)
            auc_raw = float(roc_auc_score(y, vals))
            auc = max(auc_raw, 1.0 - auc_raw)
            x_encoded[:, col_i] = vals[mi_idx]
        elif feat in FLAG_COLS:
            ftype = "flag"
            vals = train_df[feat].to_numpy(dtype=np.float64)
            auc_raw = float(roc_auc_score(y, vals))
            auc = max(auc_raw, 1.0 - auc_raw)
            x_encoded[:, col_i] = vals[mi_idx]
            discrete_mask[col_i] = True
        else:
            ftype = "categorical"
            oof_scores = _oof_categorical_score(train_df[feat], y, folds)
            auc = float(roc_auc_score(y, oof_scores))
            x_encoded[:, col_i] = train_df[feat].cat.codes.to_numpy(dtype=np.float32)[mi_idx]
            discrete_mask[col_i] = True
        feat_rows.append({"n": n_rows, "name": feat, "type_": ftype, "univariate_auc": r4(auc), "mi": 0.0})

    mi_vals = mutual_info_classif(x_encoded, y[mi_idx], discrete_features=discrete_mask, random_state=42)
    for row, mi_v in zip(feat_rows, mi_vals, strict=True):
        row["mi"] = r5(max(0.0, float(mi_v)))
    feat_rows.sort(key=lambda r: r["univariate_auc"], reverse=True)

    # 5-fold native LightGBM TreeSHAP (pred_contrib=True on 5,000 validation rows/fold -> 25,000 OOF SHAP)
    cols = list(ALL_RAW_FEATURES)
    x_lgb = train_df[cols]
    shap_abs_accum = np.zeros(len(cols), dtype=np.float64)
    shap_samples = 0
    for f in range(5):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)
        sample_va = va_idx if va_idx.size <= 5_000 else rng.choice(va_idx, size=5_000, replace=False)
        clf = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.06,
            num_leaves=31,
            max_depth=5,
            n_estimators=120,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=MAX_THREADS,
            random_state=42 + f,
            verbosity=-1,
        )
        clf.fit(x_lgb.iloc[tr_idx], y[tr_idx])
        contrib = np.asarray(clf.predict_proba(x_lgb.iloc[sample_va], pred_contrib=True), dtype=np.float64)
        # pred_contrib returns (n, n_features + 1) with bias in last column
        shap_abs_accum += np.sum(np.abs(contrib[:, :-1]), axis=0)
        shap_samples += int(sample_va.size)

    mean_abs = shap_abs_accum / float(max(1, shap_samples))
    shap_order = sorted(
        [(cols[i], float(mean_abs[i])) for i in range(len(cols))],
        key=lambda x: x[1],
        reverse=True,
    )
    shap_rows = [
        {
            "n": shap_samples,
            "feature": fname,
            "mean_abs_shap": r5(max(0.0, val)),
            "rank": rank_i + 1,
        }
        for rank_i, (fname, val) in enumerate(shap_order)
    ]
    gc.collect()
    return {"rows": feat_rows}, {"rows": shap_rows}


def _binarize_top_feature(df: pd.DataFrame, feat: str, thresh_cache: dict[str, float]) -> np.ndarray:
    if feat in FLAG_COLS:
        return df[feat].to_numpy(dtype=np.int8) == 1
    if feat in CATEGORICAL_COLS:
        top_cat = thresh_cache[feat]
        return (df[feat].astype(str) == top_cat).to_numpy()
    med = float(thresh_cache[feat])
    if feat == "velocity_score":
        return df[feat].to_numpy(dtype=np.float64) > 0.0
    return df[feat].to_numpy(dtype=np.float64) >= med


def run_t04_interactions(
    train_df: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    features_table: dict[str, Any],
) -> dict[str, Any]:
    """T04: Evaluate 66 pre-registered pairs among top-12 features across discovery/replication folds."""
    top12 = [r["name"] for r in features_table["rows"][:12]]
    disc_mask = folds <= 2
    rep_mask = folds >= 3
    y_disc = y[disc_mask]
    y_rep = y[rep_mask]

    thresh_cache: dict[str, Any] = {}
    for feat in top12:
        if feat in FLAG_COLS:
            thresh_cache[feat] = 1
        elif feat in CATEGORICAL_COLS:
            # Highest risk category computed strictly on folds 0..2
            tmp = pd.DataFrame({"cat": train_df.loc[disc_mask, feat].astype(str), "y": y_disc})
            stats = tmp.groupby("cat")["y"].agg(["count", "mean"])
            valid_cats = stats[stats["count"] >= K_MIN]
            thresh_cache[feat] = str(valid_cats["mean"].idxmax())
        else:
            thresh_cache[feat] = float(np.median(train_df.loc[disc_mask, feat].to_numpy(dtype=np.float64)))

    disc_masks = {f: _binarize_top_feature(train_df.loc[disc_mask], f, thresh_cache) for f in top12}
    rep_masks = {f: _binarize_top_feature(train_df.loc[rep_mask], f, thresh_cache) for f in top12}

    raw_results: list[dict[str, Any]] = []
    rep_p_vals: list[float] = []
    for i in range(len(top12)):
        for j in range(i + 1, len(top12)):
            fa, fb = top12[i], top12[j]
            # Compare doubly exposed (A & B) vs remainder within the replication split folds 3-4
            ma_rep, mb_rep = rep_masks[fa], rep_masks[fb]
            both_rep = ma_rep & mb_rep
            neither_rep = ~both_rep
            cell_n = int(np.sum(both_rep))
            if cell_n < K_MIN or int(np.sum(neither_rep)) < K_MIN:
                continue

            ma_d, mb_d = disc_masks[fa], disc_masks[fb]
            both_d = ma_d & mb_d
            disc_res = haldane_anscombe_log_or(
                int(np.sum(y_disc[both_d] == 1)),
                int(np.sum(y_disc[both_d] == 0)),
                int(np.sum(y_disc[~both_d] == 1)),
                int(np.sum(y_disc[~both_d] == 0)),
            )

            rep_res = haldane_anscombe_log_or(
                int(np.sum(y_rep[both_rep] == 1)),
                int(np.sum(y_rep[both_rep] == 0)),
                int(np.sum(y_rep[neither_rep] == 1)),
                int(np.sum(y_rep[neither_rep] == 0)),
            )
            dir_match = (disc_res["log_or"] >= 0.0) == (rep_res["log_or"] >= 0.0)
            raw_results.append(
                {
                    "n": cell_n,
                    "feature_a": fa,
                    "feature_b": fb,
                    "log_odds_diff": r4(rep_res["log_or"]),
                    "dir_match": dir_match,
                    "p_rep": rep_res["p"],
                    "p_disc": disc_res["p"],
                }
            )
            rep_p_vals.append(rep_res["p"])

    q_vals = bh_fdr(rep_p_vals)
    rows: list[dict[str, Any]] = []
    for item, qv in zip(raw_results, q_vals, strict=True):
        if item["dir_match"] and qv < 0.05 and abs(item["log_odds_diff"]) >= 0.25:
            status = "Validated"
        elif qv < 0.05:
            status = "Exploratory"
        else:
            status = "Rejected"
        rows.append(
            {
                "n": item["n"],
                "feature_a": item["feature_a"],
                "feature_b": item["feature_b"],
                "status": status,
                "log_odds_diff": item["log_odds_diff"],
                "q": r5(min(1.0, max(0.0, qv))),
            }
        )
    rows.sort(key=lambda r: abs(r["log_odds_diff"]), reverse=True)
    return {"rows": rows}
