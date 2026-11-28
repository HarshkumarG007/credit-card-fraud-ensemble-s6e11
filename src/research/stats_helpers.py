"""Statistical, distance, calibration, and confidence-interval primitives for deep excavation."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2_contingency, ks_2samp, mannwhitneyu, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Return (proportion, ci_low, ci_high) using the exact Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return float(p), max(0.0, float(center - half)), min(1.0, float(center + half))


def shannon_entropy_bits(values: np.ndarray, bins: int | None = None) -> float:
    """Compute discrete or quantile-binned Shannon entropy in bits."""
    arr = np.asarray(values)
    if bins is None:
        _, counts = np.unique(arr, return_counts=True)
    else:
        qs = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, bins + 1)))
        if len(qs) <= 2:
            _, counts = np.unique(arr, return_counts=True)
        else:
            idx = np.searchsorted(qs[1:-1], arr, side="right")
            _, counts = np.unique(idx, return_counts=True)
    probs = counts[counts > 0] / float(counts.sum())
    return float(-np.sum(probs * np.log2(probs)))


def herfindahl_concentration(values: np.ndarray) -> float:
    """Compute HHI = sum(p_i^2) measuring discrete codebook concentration."""
    _, counts = np.unique(values, return_counts=True)
    probs = counts / float(counts.sum())
    return float(np.sum(probs * probs))


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 20, eps: float = 1e-6) -> float:
    """Compute symmetric-safe Population Stability Index using reference quantile edges."""
    ref_arr = np.asarray(ref, dtype=np.float64)
    cur_arr = np.asarray(cur, dtype=np.float64)
    edges = np.unique(np.quantile(ref_arr, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) <= 2:
        # Low-cardinality discrete fallback
        vals = np.union1d(np.unique(ref_arr), np.unique(cur_arr))
        r_p = np.array([(ref_arr == v).mean() for v in vals], dtype=np.float64)
        c_p = np.array([(cur_arr == v).mean() for v in vals], dtype=np.float64)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        r_cnt, _ = np.histogram(ref_arr, bins=edges)
        c_cnt, _ = np.histogram(cur_arr, bins=edges)
        r_p = r_cnt / float(len(ref_arr))
        c_p = c_cnt / float(len(cur_arr))
    r_p = np.clip(r_p, eps, None)
    c_p = np.clip(c_p, eps, None)
    r_p /= r_p.sum()
    c_p /= c_p.sum()
    return float(np.sum((c_p - r_p) * np.log(c_p / r_p)))


def jensen_shannon_divergence_aligned(
    a: np.ndarray, b: np.ndarray, is_categorical: bool = False, n_bins: int = 32
) -> float:
    """Compute bounded Jensen-Shannon divergence (base-2, in [0, 1]) between two 1D samples."""
    if is_categorical:
        ua, ca = np.unique(a, return_counts=True)
        ub, cb = np.unique(b, return_counts=True)
        levels = np.union1d(ua, ub)
        ma = dict(zip(ua.tolist(), ca.tolist()))
        mb = dict(zip(ub.tolist(), cb.tolist()))
        p = np.array([ma.get(k, 0) for k in levels], dtype=np.float64)
        q = np.array([mb.get(k, 0) for k in levels], dtype=np.float64)
    else:
        a_f = np.asarray(a, dtype=np.float64)
        b_f = np.asarray(b, dtype=np.float64)
        if np.unique(a_f).size <= 25 and np.unique(b_f).size <= 25:
            return jensen_shannon_divergence_aligned(a_f, b_f, is_categorical=True)
        comb = np.concatenate([a_f, b_f])
        edges = np.unique(np.quantile(comb, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) <= 2:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        p, _ = np.histogram(a_f, bins=edges)
        q, _ = np.histogram(b_f, bins=edges)
        p = p.astype(np.float64)
        q = q.astype(np.float64)

    p = p / max(p.sum(), 1.0)
    q = q / max(q.sum(), 1.0)
    m = 0.5 * (p + q)
    mask_p = (p > 0) & (m > 0)
    mask_q = (q > 0) & (m > 0)
    kl_pm = float(np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p])))
    kl_qm = float(np.sum(q[mask_q] * np.log2(q[mask_q] / m[mask_q])))
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def total_variation_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Total Variation Distance in [0, 1] for discrete/categorical distributions."""
    ua, ca = np.unique(a, return_counts=True)
    ub, cb = np.unique(b, return_counts=True)
    levels = np.union1d(ua, ub)
    ma = dict(zip(ua.tolist(), (ca / ca.sum()).tolist()))
    mb = dict(zip(ub.tolist(), (cb / cb.sum()).tolist()))
    return float(0.5 * sum(abs(ma.get(k, 0.0) - mb.get(k, 0.0)) for k in levels))


def cramers_v_and_chi2(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, int]:
    """Compute Chi-square test, p-value, bias-corrected Cramer's V, and dof."""
    # Factorize cleanly via numpy/pandas mapping
    _, x_idx = np.unique(x, return_inverse=True)
    _, y_idx = np.unique(y, return_inverse=True)
    nx = int(x_idx.max()) + 1
    ny = int(y_idx.max()) + 1
    flat = x_idx * ny + y_idx
    table = np.bincount(flat, minlength=nx * ny).reshape(nx, ny)
    # Drop empty rows/cols if any
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0, 1.0, 0.0, 0
    chi2, p, dof, _ = chi2_contingency(table, correction=False)
    n = float(table.sum())
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(n - 1.0, 1.0))
    rcorr = r - ((r - 1) ** 2) / max(n - 1.0, 1.0)
    kcorr = k - ((k - 1) ** 2) / max(n - 1.0, 1.0)
    denom = min(kcorr - 1.0, rcorr - 1.0)
    v = math.sqrt(phi2corr / denom) if denom > 0.0 else 0.0
    return float(chi2), float(p), float(v), int(dof)


def mann_whitney_rank_biserial(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Compute Mann-Whitney U, two-sided p-value, and rank-biserial correlation r = 2U/(na*nb) - 1."""
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    res = mannwhitneyu(a_f, b_f, alternative="two-sided", method="asymptotic")
    na, nb = len(a_f), len(b_f)
    r_rb = float((2.0 * float(res.statistic)) / (na * nb) - 1.0)
    return float(res.statistic), float(res.pvalue), r_rb


def benjamini_hochberg(p_values: Iterable[float]) -> list[float]:
    """Apply Benjamini-Hochberg FDR adjustment preserving original order."""
    p = np.asarray(list(p_values), dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    # Enforce monotonicity backwards
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty_like(adj)
    out[order] = adj
    return [float(v) for v in out]


def numeric_orig_vs_synth_metrics(orig_col: np.ndarray, synth_col: np.ndarray) -> dict:
    """Compute comprehensive numeric drift metrics (Wasserstein, JSD, KS, PSI, Overlap)."""
    o = np.asarray(orig_col, dtype=np.float64)
    s = np.asarray(synth_col, dtype=np.float64)
    wd = float(wasserstein_distance(o, s))
    std_s = max(float(np.std(s)), 1e-12)
    ks_res = ks_2samp(o, s)
    jsd = jensen_shannon_divergence_aligned(o, s, is_categorical=False, n_bins=32)
    psi = compute_psi(s, o, n_bins=20)
    u_o = set(np.unique(o).tolist())
    s_in_o = float(np.mean(np.isin(s, list(u_o))))
    return {
        "wasserstein": wd,
        "norm_wasserstein_std": wd / std_s,
        "jsd_bits": jsd,
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "psi": psi,
        "synth_in_orig_exact_pct": round(100.0 * s_in_o, 3),
        "orig_mean": float(np.mean(o)),
        "synth_mean": float(np.mean(s)),
        "orig_std": float(np.std(o)),
        "synth_std": float(np.std(s)),
    }


def calibration_profile(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 15) -> dict:
    """Compute ECE, MCE, Brier, Brier Skill Score, LogLoss, logistic calibration slope/intercept, and reliability bins."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(y_pred, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    base = float(y.mean())
    brier = float(brier_score_loss(y, p))
    brier_clim = base * (1.0 - base)
    bss = float(1.0 - brier / brier_clim) if brier_clim > 0 else 0.0
    ll = float(log_loss(y, p))
    auc = float(roc_auc_score(y, p))

    # Quantile reliability bins give balanced statistical resolution under 1.67% prior
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0] = -np.inf
    edges[-1] = np.inf
    bin_ids = np.searchsorted(edges[1:-1], p, side="right")
    n_tot = float(len(y))
    ece = 0.0
    mce = 0.0
    bins_out = []
    for b in range(int(bin_ids.max()) + 1):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        pos = int(y[mask].sum())
        mean_p = float(p[mask].mean())
        emp_rate, ci_lo, ci_hi = wilson_ci(pos, cnt)
        diff = abs(mean_p - emp_rate)
        ece += (cnt / n_tot) * diff
        mce = max(mce, diff)
        bins_out.append(
            {
                "bin": b,
                "n": cnt,
                "positives": pos,
                "mean_pred": mean_p,
                "empirical_rate": emp_rate,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "abs_error": float(diff),
            }
        )

    # Cox logistic calibration intercept & slope: y ~ intercept + slope * logit(p)
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
    lr.fit(z, y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])

    return {
        "roc_auc": auc,
        "brier": brier,
        "brier_skill_score": bss,
        "logloss": ll,
        "pred_mean": float(p.mean()),
        "ece_quantile15": float(ece),
        "mce_quantile15": float(mce),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "reliability_bins": bins_out,
    }
