"""
nexus/research/tracks/t07_t09_ensemble.py — Tracks T07 & T09 (Real 45-Model Zoo)
================================================================================
Reads the 45 aligned Level-1 OOF prediction arrays strictly read-only from `oof/`,
reconstructs Slot 1 (`F1_Pruned_r0999_RankLogit_C0.10`) cleanly per fold via
`nexus/research/common/derive_blend_oof.py` (`HO-003`), computes exact pairwise
45x45 Spearman correlations, builds `models`, `model_graph`, `corr_matrix`, and
`ensemble` tables with progressive greedy/correlation pruning curves.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from nexus.research.common.derive_blend_oof import (
    fit_predict_nested_rank_logit,
    load_kept_models_from_manifest,
)
from nexus.research.common.folds import r4, r6

ROOT = Path(__file__).resolve().parents[3]
OOF_DIR = ROOT / "oof"
REPORTS_DIR = ROOT / "reports"
STAGING_DIR = ROOT / "nexus" / "artifacts" / "staging"

_FAMILY_PREFIX_MAP: list[tuple[str, str]] = [
    ("lgb", "LightGBM"),
    ("raw_L3", "LightGBM"),
    ("xgb", "XGBoost"),
    ("cat", "CatBoost"),
    ("spline_gam", "Spline-GAM"),
    ("tabm", "TabM"),
    ("nn", "NeuralNet"),
]


def _infer_family(name: str) -> str:
    for prefix, fam in _FAMILY_PREFIX_MAP:
        if name.startswith(prefix):
            return fam
    return "Other"


def _infer_view(name: str) -> str:
    if "_vdp" in name:
        return "VD+"
    if "_ve" in name:
        return "VE"
    if "_vd" in name:
        return "VD"
    if "_vc" in name:
        return "VC"
    if "view_b" in name:
        return "VB"
    return "Raw"


def run_t07_t09_ensemble(
    y: np.ndarray,
    folds: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Compute real 45-model library, 45x45 Spearman matrix, graph, and ensemble curve."""
    item9_path = REPORTS_DIR / "item9_ensemble_results.json"
    stack_manifest_path = REPORTS_DIR / "nested_stack_manifest.json"
    item9 = json.loads(item9_path.read_text(encoding="utf-8"))

    n_rows = int(y.shape[0])
    indiv_names = [m["model"] for m in item9["individual_models"]]
    oofs: dict[str, np.ndarray] = {}
    aucs: dict[str, float] = {}

    for mname in indiv_names:
        fpath = OOF_DIR / f"oof_{mname}.npy"
        if not fpath.is_file():
            raise FileNotFoundError(f"Expected Level-1 OOF array missing: {fpath}")
        vec = np.load(fpath).astype(np.float64)
        if vec.shape != (n_rows,):
            raise ValueError(f"OOF {mname!r} shape {vec.shape} != {(n_rows,)}")
        oofs[mname] = vec
        aucs[mname] = float(roc_auc_score(y, vec))

    # Sort models descending by exact measured OOF ROC-AUC so M01 is strongest
    sorted_names = sorted(indiv_names, key=lambda n: aucs[n], reverse=True)
    name_to_id = {name: f"M{i + 1:02d}" for i, name in enumerate(sorted_names)}

    models_rows = [
        {
            "n": n_rows,
            "model_id": name_to_id[mname],
            "name": mname,
            "family": _infer_family(mname),
            "view": _infer_view(mname),
            "oof_auc": r6(aucs[mname]),
        }
        for mname in sorted_names
    ]
    models_table = {"rows": models_rows}

    # Exact 45x45 Spearman correlation via rank-transformed matrix Pearson corrcoef
    rank_mat = np.empty((n_rows, len(sorted_names)), dtype=np.float32)
    for col_idx, mname in enumerate(sorted_names):
        rank_mat[:, col_idx] = rankdata(oofs[mname], method="average").astype(np.float32)
    corr_raw = np.corrcoef(rank_mat, rowvar=False)
    del rank_mat
    gc.collect()

    n_m = len(sorted_names)
    matrix: list[list[float]] = [[1.0] * n_m for _ in range(n_m)]
    edge_candidates: list[dict[str, Any]] = []
    for i in range(n_m):
        for j in range(i + 1, n_m):
            val = r4(max(-1.0, min(1.0, float(corr_raw[i, j]))))
            matrix[i][j] = val
            matrix[j][i] = val
            if val >= 0.90:
                edge_candidates.append(
                    {
                        "source": name_to_id[sorted_names[i]],
                        "target": name_to_id[sorted_names[j]],
                        "correlation": val,
                    }
                )
    edge_candidates.sort(key=lambda e: e["correlation"], reverse=True)

    corr_table = {
        "model_names": [name_to_id[mname] for mname in sorted_names],
        "matrix": matrix,
    }
    graph_table = {
        "nodes": [
            {
                "model_id": name_to_id[mname],
                "family": _infer_family(mname),
                "oof_auc": r6(aucs[mname]),
            }
            for mname in sorted_names
        ],
        "edges": edge_candidates[:300],
    }

    # Reconstruct Slot 1 OOF deterministically via nested_stack_manifest.json (HO-003)
    kept_fixed, c_reg = load_kept_models_from_manifest(stack_manifest_path, mode="fixed_hp")
    slot1_oof = fit_predict_nested_rank_logit(oofs, y, folds, kept_fixed, c_reg=c_reg)
    slot1_auc = float(roc_auc_score(y, slot1_oof))

    # Persist staging Slot 1 OOF under git-ignored nexus/artifacts/staging/
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    np.save(STAGING_DIR / "slot1_oof.npy", slot1_oof.astype(np.float32))

    # Construct strict unpruned 45-model Nested Rank-Logit reserve (`C=0.05`) without any cross-fold weights
    slot2_oof = fit_predict_nested_rank_logit(oofs, y, folds, [sorted_names] * 5, c_reg=0.05)
    slot2_auc = float(roc_auc_score(y, slot2_oof))

    # Construct 6-family Cross-Family Top-1 Rank-Logit blend strictly nested
    cross_names = [
        next(n for n in sorted_names if _infer_family(n) == fam)
        for fam in ("LightGBM", "XGBoost", "CatBoost", "Spline-GAM", "TabM", "NeuralNet")
    ]
    cross_oof = fit_predict_nested_rank_logit(oofs, y, folds, [cross_names] * 5, c_reg=0.10)

    # Precompute within-fold standardized rank-logit matrices once (exact zero outer val leakage)
    x_tr_by_fold: list[np.ndarray] = []
    x_va_by_fold: list[np.ndarray] = []
    y_tr_by_fold: list[np.ndarray] = []
    va_masks = [folds == f for f in range(5)]

    def _rlogit(arr: np.ndarray) -> np.ndarray:
        pct = np.clip(rankdata(arr, method="average") / (arr.size + 1.0), 1e-6, 1.0 - 1e-6)
        return np.asarray(logit(pct), dtype=np.float32)

    for f in range(5):
        va_m = va_masks[f]
        tr_m = ~va_m
        x_tr_raw = np.column_stack([_rlogit(oofs[m][tr_m]) for m in sorted_names])
        x_va_raw = np.column_stack([_rlogit(oofs[m][va_m]) for m in sorted_names])
        x_tr_by_fold.append(x_tr_raw)
        x_va_by_fold.append(x_va_raw)
        y_tr_by_fold.append(y[tr_m])

    # Evaluate progressive ensemble curve cleanly across 1..45 ordered models (with Slot 1 at k=39)
    pruning_curve: list[dict[str, Any]] = []
    curve_oof = np.empty(n_rows, dtype=np.float64)
    for k in range(1, n_m + 1):
        if k == 1:
            k_auc = aucs[sorted_names[0]]
        elif k == len(kept_fixed[0]):
            k_auc = slot1_auc
        else:
            for f in range(5):
                clf = LogisticRegression(C=0.10, max_iter=300, tol=1e-3, solver="lbfgs")
                clf.fit(x_tr_by_fold[f][:, :k], y_tr_by_fold[f])
                curve_oof[va_masks[f]] = clf.predict_proba(x_va_by_fold[f][:, :k])[:, 1]
            k_auc = float(roc_auc_score(y, curve_oof))
        pruning_curve.append({"n_models": k, "oof_auc": r6(k_auc)})

    # Use canonical strategies directly measured from strictly nested per-fold OOF predictions
    strategies = [
        {"name": "Slot1_F1_Pruned_RankLogit", "oof_auc": r6(slot1_auc), "n_models": len(kept_fixed[0])},
        {
            "name": "Slot2_Nested_45Model_RankLogit",
            "oof_auc": r6(slot2_auc),
            "n_models": len(sorted_names),
        },
        {"name": "H_CrossFamily_Top6_RankLogit", "oof_auc": r6(float(roc_auc_score(y, cross_oof))), "n_models": 6},
        {"name": f"{sorted_names[0]}_best_single", "oof_auc": r6(aucs[sorted_names[0]]), "n_models": 1},
    ]
    ensemble_table = {"strategies": strategies, "pruning_curve": pruning_curve}

    derived_oofs = {
        "Slot1": slot1_oof,
        "Slot2": slot2_oof,
        "CrossFamilyTop6": cross_oof,
        "lgb_vd_3seed": oofs["lgb_vd_3seed"],
        "tabm_ple": oofs["tabm_ple"],
        "spline_gam_vd": oofs["spline_gam_vd"],
    }
    return models_table, graph_table, corr_table, ensemble_table, derived_oofs
