"""
nexus/research/common/derive_blend_oof.py — Clean-Room Nested Rank-Logit Blender
==================================================================================
Standalone reconstructor for HO-003 (`docs/nexus/handoffs.md` & `N0_autopsy.md` §4):
reproduces Slot 1 nested Rank-Logit LR (`C=0.10`, `r_cut=0.999`) strictly from
aligned Level-1 OOF probability vectors, canonical outer folds, and the kept model
lists inside `reports/nested_stack_manifest.json` — zero imports from `src/`.

Important: Pre-freeze CI runs test this logic solely on synthetic 5-fold arrays.
Execution against competition `oof/*.npy` runs only post-freeze under Stage N2.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_CLIP_EPS = 1e-6


def rank_logit_transform(preds: np.ndarray, *, eps: float = _CLIP_EPS) -> np.ndarray:
    """Convert raw probabilities in (n,) cleanly to within-partition percentile logits."""
    arr = np.asarray(preds, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"Expected 1D prediction vector with n >= 2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Prediction vector contains NaN or Inf values")
    pct = rankdata(arr, method="average") / (arr.size + 1.0)
    pct = np.clip(pct, eps, 1.0 - eps)
    return np.asarray(logit(pct), dtype=np.float64)


def fit_predict_nested_rank_logit(
    model_oofs: Mapping[str, np.ndarray],
    y_true: np.ndarray,
    folds: np.ndarray,
    kept_models_by_fold: Sequence[Sequence[str]],
    *,
    c_reg: float = 0.10,
) -> np.ndarray:
    """Fit outer-fold Rank-Logit LR strictly on `tr_idx` and predict on `va_idx`.

    Guarantees `va_idx` target labels are completely unused when computing ranks,
    standardization moments, and logistic weights.
    """
    y = np.asarray(y_true, dtype=np.int8)
    f = np.asarray(folds, dtype=np.int32)
    n_rows = y.shape[0]
    if f.shape != (n_rows,):
        raise ValueError(f"folds shape {f.shape} must match y_true shape {(n_rows,)}")
    if not kept_models_by_fold:
        raise ValueError("kept_models_by_fold must be non-empty")

    oof_out = np.zeros(n_rows, dtype=np.float64)
    seen_mask = np.zeros(n_rows, dtype=bool)

    for fold_idx, kept_names in enumerate(kept_models_by_fold):
        if not kept_names:
            raise ValueError(f"Fold {fold_idx} has empty kept model list")
        va_mask = f == fold_idx
        tr_mask = ~va_mask
        if not np.any(va_mask) or not np.any(tr_mask):
            raise ValueError(f"Fold {fold_idx} has empty train or val partition")
        if len(np.unique(y[tr_mask])) < 2:
            raise ValueError(f"Fold {fold_idx} train partition lacks both binary classes")

        x_tr_cols = []
        x_va_cols = []
        for name in kept_names:
            if name not in model_oofs:
                raise KeyError(f"Missing Level-1 OOF array for model {name!r}")
            vec = np.asarray(model_oofs[name], dtype=np.float64)
            if vec.shape != (n_rows,):
                raise ValueError(f"Model {name!r} shape {vec.shape} != {(n_rows,)}")
            x_tr_cols.append(rank_logit_transform(vec[tr_mask]))
            x_va_cols.append(rank_logit_transform(vec[va_mask]))

        x_tr = np.column_stack(x_tr_cols)
        x_va = np.column_stack(x_va_cols)

        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        x_va_s = scaler.transform(x_va)

        clf = LogisticRegression(C=float(c_reg), max_iter=1000, solver="lbfgs")
        clf.fit(x_tr_s, y[tr_mask])
        oof_out[va_mask] = clf.predict_proba(x_va_s)[:, 1]
        seen_mask |= va_mask

    if not np.all(seen_mask):
        missing = int(np.sum(~seen_mask))
        raise ValueError(f"{missing} rows were not covered by fold indices 0..{len(kept_models_by_fold) - 1}")
    return oof_out


def load_kept_models_from_manifest(
    manifest_path: Path,
    *,
    mode: str = "fixed_hp",
) -> tuple[list[list[str]], float]:
    """Parse per-fold kept model names and C hyperparameter from nested_stack_manifest.json."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Nested stack manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    fold_manifests = data.get("fold_manifests")
    if not isinstance(fold_manifests, list) or not fold_manifests:
        raise ValueError("Manifest missing non-empty fold_manifests list")

    key = "fixed_hp_kept_models" if mode == "fixed_hp" else "tuned_kept_models"
    kept_by_fold: list[list[str]] = []
    for entry in sorted(fold_manifests, key=lambda item: int(item["fold"])):
        models = entry.get(key)
        if not isinstance(models, list) or not models:
            raise ValueError(f"Fold entry missing non-empty {key!r}")
        kept_by_fold.append([str(m) for m in models])

    fixed_cfg = data.get("strict_fixed_hp_nested", {})
    c_reg = float(fixed_cfg.get("C", 0.10))
    return kept_by_fold, c_reg
