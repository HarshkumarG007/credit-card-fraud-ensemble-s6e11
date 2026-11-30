"""
nexus/research/common/stats.py — Clean-Room Statistical & Epistemic Primitives
================================================================================
Standalone statistical routines for Stage N2 research tracks (zero imports from
competition `src/` or legacy `backend/`). Enforces K_MIN = 50 privacy/support
gating, BH-FDR multiplicity control, Hanley-McNeil AUC SEs, stratified bootstrap
confidence intervals, Haldane-Anscombe log-odds ratios, and Cohen's h effect sizes.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

K_MIN: int = 50
_NORM_SQRT2 = math.sqrt(2.0)


def _normal_two_sided_p(z: float) -> float:
    """Exact two-sided p-value from a standard normal z-statistic."""
    if not math.isfinite(z):
        raise ValueError(f"z-statistic must be finite, got {z!r}")
    return float(math.erfc(abs(z) / _NORM_SQRT2))


def bh_fdr(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg step-up FDR q-values with monotonicity clamping."""
    vals = [float(p) for p in p_values]
    m = len(vals)
    if m == 0:
        return []
    for i, p in enumerate(vals):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"p_values[{i}] must lie in [0, 1], got {p!r}")

    indexed = sorted(enumerate(vals), key=lambda item: item[1])
    raw_q = [0.0] * m
    prev_q = 1.0
    for rank_minus_1 in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_minus_1]
        rank = rank_minus_1 + 1
        candidate = min(1.0, (p * m) / rank)
        prev_q = min(prev_q, candidate)
        raw_q[orig_idx] = prev_q
    return [float(q) for q in raw_q]


def hanley_mcneil_auc_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) closed-form standard error for ROC-AUC."""
    if not math.isfinite(auc) or auc <= 0.0 or auc >= 1.0:
        raise ValueError(f"auc must lie strictly in (0, 1), got {auc!r}")
    if n_pos < 1 or n_neg < 1:
        raise ValueError(f"n_pos and n_neg must be >= 1, got ({n_pos}, {n_neg})")

    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    num = (
        auc * (1.0 - auc)
        + (n_pos - 1) * (q1 - auc * auc)
        + (n_neg - 1) * (q2 - auc * auc)
    )
    se_sq = max(0.0, num / (n_pos * n_neg))
    return float(math.sqrt(se_sq))


def hanley_mcneil_auc_ci(
    auc: float,
    n_pos: int,
    n_neg: int,
    z_alpha: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Return (se, ci_low, ci_high) clamped cleanly to [0.0, 1.0]."""
    se = hanley_mcneil_auc_se(auc, n_pos, n_neg)
    lo = max(0.0, auc - z_alpha * se)
    hi = min(1.0, auc + z_alpha * se)
    return float(se), float(lo), float(hi)


def stratified_bootstrap_auc_ci(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Deterministic stratified bootstrap ROC-AUC summary: (point, se, ci_low, ci_high)."""
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")

    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape[0] != s.shape[0]:
        raise ValueError("y_true and y_score must be aligned 1D arrays")
    if not np.all(np.isfinite(s)):
        raise ValueError("y_score contains non-finite entries")

    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if pos_idx.size == 0 or neg_idx.size == 0 or (pos_idx.size + neg_idx.size) != y.size:
        raise ValueError("y_true must be binary (0/1) with both classes present")

    point = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n_pos = pos_idx.size
    n_neg = neg_idx.size
    boot = np.empty(n_boot, dtype=np.float64)
    y_boot = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])

    for b in range(n_boot):
        p_draw = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        n_draw = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        s_boot = np.concatenate([s[p_draw], s[n_draw]])
        boot[b] = float(roc_auc_score(y_boot, s_boot))

    se = float(np.std(boot, ddof=1))
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return point, se, lo, hi


def haldane_anscombe_log_or(
    exposed_pos: int,
    exposed_neg: int,
    unexposed_pos: int,
    unexposed_neg: int,
) -> dict[str, float]:
    """Haldane-Anscombe continuity-corrected 2x2 log-odds ratio, SE, z, and p-value."""
    counts = (exposed_pos, exposed_neg, unexposed_pos, unexposed_neg)
    if any(c < 0 for c in counts):
        raise ValueError(f"2x2 cell counts must be non-negative, got {counts!r}")

    a = exposed_pos + 0.5
    b = exposed_neg + 0.5
    c = unexposed_pos + 0.5
    d = unexposed_neg + 0.5

    log_or = math.log((a * d) / (b * c))
    se = math.sqrt((1.0 / a) + (1.0 / b) + (1.0 / c) + (1.0 / d))
    z_stat = log_or / se
    p_value = _normal_two_sided_p(z_stat)
    return {
        "log_or": float(log_or),
        "se": float(se),
        "z": float(z_stat),
        "p": float(p_value),
    }


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h arcsine difference effect size between two proportions in [0, 1]."""
    for label, val in (("p1", p1), ("p2", p2)):
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"{label} must lie in [0, 1], got {val!r}")
    return float(2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2)))


def k_anonymize_cells(
    rows: Iterable[dict[str, Any]],
    *,
    n_key: str = "n",
    k_min: int = K_MIN,
) -> tuple[list[dict[str, Any]], int]:
    """Filter aggregate cell rows to retain only those meeting `n >= k_min`."""
    if k_min < 1:
        raise ValueError(f"k_min must be >= 1, got {k_min}")
    kept: list[dict[str, Any]] = []
    suppressed = 0
    for row in rows:
        n_val = row.get(n_key)
        if not isinstance(n_val, int) or isinstance(n_val, bool):
            raise TypeError(f"Cell row field {n_key!r} must be int, got {n_val!r}")
        if n_val >= k_min:
            kept.append(dict(row))
        else:
            suppressed += 1
    return kept, suppressed
