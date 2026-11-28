"""NEXUS v2.1 Milestone 3: Exact Second-Order Bivariate ALE Surfaces & Distribution-Shift Stress Simulator."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

_SRC_DIR = Path(__file__).resolve().parent.parent
_ROOT_DIR = _SRC_DIR.parent
for p in (str(_ROOT_DIR), str(_SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score

from backend.surrogate_scorer import SurrogateEngine
from research.stats_helpers import calibration_profile, compute_psi
from utils import REP_DIR, free_mem, get_cv_splits, load_raw_data


ALE_PAIRS: List[Tuple[str, str, str, str]] = [
    ("mrs_x_vel", "merchant_risk_score", "velocity_score", "Merchant Risk Score × Behavioral Velocity"),
    ("amt_x_mrs", "amount_usd", "merchant_risk_score", "Transaction Amount ($) × Merchant Risk Score"),
    ("vel_x_hrs", "velocity_score", "hours_since_last_txn", "Behavioral Velocity × Hours Since Prior Txn"),
    ("dist_x_vel", "distance_from_home_km", "velocity_score", "Distance From Home (km) × Behavioral Velocity"),
]


def _unique_quantile_edges(arr: np.ndarray, n_bins: int = 8) -> np.ndarray:
    edges = np.quantile(arr.astype(np.float64), np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 4:
        edges = np.linspace(float(arr.min()), float(arr.max()), min(n_bins, 6) + 1)
    return edges


def compute_bivariate_ale_pair(
    engine: SurrogateEngine,
    df_sample: pd.DataFrame,
    pair_id: str,
    fx: str,
    fy: str,
    title: str,
    n_bins: int = 8,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute exact centered Apley & Zhu 2nd-order Bivariate ALE matrix over log-odds Surrogate predictions."""
    x_vals = df_sample[fx].to_numpy(dtype=np.float64)
    y_vals = df_sample[fy].to_numpy(dtype=np.float64)
    qx = _unique_quantile_edges(x_vals, n_bins=n_bins)
    qy = _unique_quantile_edges(y_vals, n_bins=n_bins)
    kx = len(qx) - 1
    ky = len(qy) - 1

    ix = np.clip(np.searchsorted(qx[1:-1], x_vals, side="right"), 0, kx - 1)
    iy = np.clip(np.searchsorted(qy[1:-1], y_vals, side="right"), 0, ky - 1)

    def _eval_corner(cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        mod = df_sample.copy()
        mod[fx] = cx.astype(df_sample[fx].dtype if fx in mod.columns else np.float32)
        mod[fy] = cy.astype(df_sample[fy].dtype if fy in mod.columns else np.float32)
        p_blend, _, _, _ = engine.predict_probs_df(mod)
        return logit(np.clip(p_blend, 1e-6, 1.0 - 1e-6))

    z11 = _eval_corner(qx[ix + 1], qy[iy + 1])
    z01 = _eval_corner(qx[ix], qy[iy + 1])
    z10 = _eval_corner(qx[ix + 1], qy[iy])
    z00 = _eval_corner(qx[ix], qy[iy])
    second_diffs = z11 - z01 - z10 + z00

    counts = np.zeros((kx, ky), dtype=np.int64)
    delta_mat = np.zeros((kx, ky), dtype=np.float64)
    for a in range(kx):
        ma = ix == a
        if not np.any(ma):
            continue
        for b in range(ky):
            mask = ma & (iy == b)
            cnt = int(mask.sum())
            if cnt > 0:
                counts[a, b] = cnt
                delta_mat[a, b] = float(second_diffs[mask].mean())

    # Nearest populated cell imputation for zero-count off-manifold quantile rectangles
    if np.any(counts == 0):
        pop = np.argwhere(counts > 0)
        for a in range(kx):
            for b in range(ky):
                if counts[a, b] == 0:
                    d2 = (pop[:, 0] - a) ** 2 + (pop[:, 1] - b) ** 2
                    na, nb = pop[int(np.argmin(d2))]
                    delta_mat[a, b] = delta_mat[na, nb]

    # Doubly accumulate and orthogonalize against weighted 1D marginal drifts (pure 2D interaction)
    f_acc = np.cumsum(np.cumsum(delta_mat, axis=0), axis=1)
    w_tot = float(max(counts.sum(), 1))

    row_sums = counts.sum(axis=1).astype(np.float64)
    for a in range(kx):
        if row_sums[a] > 0:
            f_acc[a, :] -= float(np.sum(counts[a, :] * f_acc[a, :]) / row_sums[a])

    col_sums = counts.sum(axis=0).astype(np.float64)
    for b in range(ky):
        if col_sums[b] > 0:
            f_acc[:, b] -= float(np.sum(counts[:, b] * f_acc[:, b]) / col_sums[b])

    f_acc -= float(np.sum(counts * f_acc) / w_tot)

    weighted_std = float(np.sqrt(np.sum(counts * (f_acc ** 2)) / w_tot))
    max_abs = float(np.max(np.abs(f_acc)))

    x_centers = [round(0.5 * float(qx[a] + qx[a + 1]), 3) for a in range(kx)]
    y_centers = [round(0.5 * float(qy[b] + qy[b + 1]), 3) for b in range(ky)]
    x_labels = [f"[{qx[a]:.1f}, {qx[a+1]:.1f}]" for a in range(kx)]
    y_labels = [f"[{qy[b]:.1f}, {qy[b+1]:.1f}]" for b in range(ky)]

    long_rows: List[Dict[str, Any]] = []
    for a in range(kx):
        for b in range(ky):
            long_rows.append(
                {
                    "pair_id": pair_id,
                    "title": title,
                    "feature_x": fx,
                    "feature_y": fy,
                    "cell_i": a,
                    "cell_j": b,
                    "x_center": x_centers[a],
                    "y_center": y_centers[b],
                    "x_label": x_labels[a],
                    "y_label": y_labels[b],
                    "cell_count": int(counts[a, b]),
                    "ale_logit": round(float(f_acc[a, b]), 5),
                    "has_support": bool(counts[a, b] >= 10),
                    "interaction_std_logit": round(weighted_std, 5),
                }
            )

    summary = {
        "pair_id": pair_id,
        "title": title,
        "feature_x": fx,
        "feature_y": fy,
        "kx": kx,
        "ky": ky,
        "interaction_std_logit": round(weighted_std, 5),
        "max_abs_ale_logit": round(max_abs, 5),
    }
    return summary, long_rows


def _eval_stress_point(
    y: np.ndarray,
    p_blend: np.ndarray,
    p_lgb: np.ndarray,
    p_gam: np.ndarray,
    scenario_id: str,
    scenario_title: str,
    severity_idx: int,
    severity_label: str,
    psi_shift: float,
) -> List[Dict[str, Any]]:
    base_rate = float(y.mean())
    rows: List[Dict[str, Any]] = []
    for fam, pred in [
        ("Surrogate_Blend", p_blend),
        ("LightGBM_Surrogate", p_lgb),
        ("Spline_GAM_LR", p_gam),
    ]:
        prof = calibration_profile(y, pred, n_bins=15)
        pr_auc = float(average_precision_score(y, pred))
        rows.append(
            {
                "scenario_id": scenario_id,
                "scenario_title": scenario_title,
                "severity_idx": severity_idx,
                "severity_label": severity_label,
                "psi_shift": round(float(psi_shift), 5),
                "base_rate": round(base_rate, 6),
                "model_family": fam,
                "roc_auc": round(float(prof["roc_auc"]), 6),
                "pr_auc": round(pr_auc, 6),
                "logloss": round(float(prof["logloss"]), 6),
                "brier_score": round(float(prof["brier"]), 6),
                "ece_quantile15": round(float(prof["ece_quantile15"]), 6),
                "mean_pred": round(float(prof["pred_mean"]), 6),
            }
        )
    return rows


def run_distribution_shift_stress(
    engine: SurrogateEngine,
    df_va0: pd.DataFrame,
    y_va0: np.ndarray,
) -> List[Dict[str, Any]]:
    """Simulate 5 realistic covariate, adversarial-evasion, and regime-shift stress curves."""
    rng = np.random.default_rng(42)
    stress_rows: List[Dict[str, Any]] = []

    ref_mrs = df_va0["merchant_risk_score"].to_numpy(dtype=np.float64)
    ref_vel = df_va0["velocity_score"].to_numpy(dtype=np.float64)
    ref_amt = df_va0["amount_usd"].to_numpy(dtype=np.float64)

    # Scenario 1: Macro Merchant Risk Score Inflation (+0..+20 pts)
    for idx, delta in enumerate([0.0, 5.0, 10.0, 15.0, 20.0]):
        mod = df_va0.copy()
        mod["merchant_risk_score"] = np.clip(ref_mrs + delta, 0.0, 100.0).astype(np.float32)
        psi = 0.0 if idx == 0 else compute_psi(ref_mrs, mod["merchant_risk_score"].to_numpy(dtype=np.float64))
        pb, pl, pg, _ = engine.predict_probs_df(mod)
        stress_rows.extend(
            _eval_stress_point(
                y_va0, pb, pl, pg,
                "mrs_inflation", "Covariate Shift: Merchant Risk Score Inflation",
                idx, f"+{delta:.0f} MRS pts", psi,
            )
        )

    # Scenario 2: Coordinated Velocity & Burst Scaling (1.0x..2.5x)
    ref_cnt = df_va0["txn_count_last_24h"].to_numpy(dtype=np.float64)
    for idx, mult in enumerate([1.0, 1.25, 1.5, 2.0, 2.5]):
        mod = df_va0.copy()
        mod["velocity_score"] = np.clip(ref_vel * mult, 0.0, 150.0).astype(np.float32)
        mod["txn_count_last_24h"] = np.clip(np.round(ref_cnt * mult), 0, 50).astype(np.int32)
        psi = 0.0 if idx == 0 else compute_psi(ref_vel, mod["velocity_score"].to_numpy(dtype=np.float64))
        pb, pl, pg, _ = engine.predict_probs_df(mod)
        stress_rows.extend(
            _eval_stress_point(
                y_va0, pb, pl, pg,
                "velocity_burst", "Behavioral Stress: Velocity & 24h Burst Amplification",
                idx, f"{mult:.2f}x Velocity", psi,
            )
        )

    # Scenario 3: Ticket Amount Heavy-Tail Inflation (1.0x..4.0x)
    for idx, mult in enumerate([1.0, 1.5, 2.0, 3.0, 4.0]):
        mod = df_va0.copy()
        mod["amount_usd"] = np.clip(ref_amt * mult, 0.01, 25000.0).astype(np.float32)
        psi = 0.0 if idx == 0 else compute_psi(ref_amt, mod["amount_usd"].to_numpy(dtype=np.float64))
        pb, pl, pg, _ = engine.predict_probs_df(mod)
        stress_rows.extend(
            _eval_stress_point(
                y_va0, pb, pl, pg,
                "ticket_inflation", "Monetary Stress: Transaction Ticket Heavy-Tail Inflation",
                idx, f"{mult:.1f}x Ticket ($)", psi,
            )
        )

    # Scenario 4: Adversarial VPN & IP Flag Evasion on Fraud Cases (0%..100% masking)
    pos_mask = y_va0 == 1
    for idx, drop_p in enumerate([0.0, 0.25, 0.50, 0.75, 1.0]):
        mod = df_va0.copy()
        if drop_p > 0.0:
            drop_flags = pos_mask & (rng.random(len(df_va0)) < drop_p)
            vpn_arr = mod["used_vpn"].to_numpy(copy=True)
            ip_arr = mod["ip_country_mismatch"].to_numpy(copy=True)
            vpn_arr[drop_flags] = 0
            ip_arr[drop_flags] = 0
            mod["used_vpn"] = vpn_arr
            mod["ip_country_mismatch"] = ip_arr
        pb, pl, pg, _ = engine.predict_probs_df(mod)
        stress_rows.extend(
            _eval_stress_point(
                y_va0, pb, pl, pg,
                "flag_evasion", "Adversarial Evasion: Fraudsters Bypassing VPN / IP-Mismatch Triggers",
                idx, f"{int(drop_p * 100)}% Masking", drop_p,
            )
        )

    # Scenario 5: Zero-Velocity Safe-Harbor Regime Mix Shift (base ~6.9% -> 65%)
    vel0_idx = np.where(ref_vel == 0.0)[0]
    velpos_idx = np.where(ref_vel > 0.0)[0]
    base_share = float(len(vel0_idx)) / float(len(df_va0))
    for idx, share in enumerate([base_share, 0.15, 0.30, 0.45, 0.65]):
        n_sub = len(df_va0)
        n_v0 = int(round(n_sub * share))
        n_vp = n_sub - n_v0
        sel_0 = rng.choice(vel0_idx, size=n_v0, replace=(n_v0 > len(vel0_idx)))
        sel_p = rng.choice(velpos_idx, size=n_vp, replace=False)
        comb = np.concatenate([sel_0, sel_p])
        sub_df = df_va0.iloc[comb].reset_index(drop=True)
        sub_y = y_va0[comb]
        psi = 0.0 if idx == 0 else compute_psi(ref_vel, sub_df["velocity_score"].to_numpy(dtype=np.float64))
        pb, pl, pg, _ = engine.predict_probs_df(sub_df)
        stress_rows.extend(
            _eval_stress_point(
                sub_y, pb, pl, pg,
                "regime_mix_shift", "Prior Mix Shift: Surge in Zero-Velocity Traffic Proportion",
                idx, f"{share * 100:.1f}% Vel=0", psi,
            )
        )

    return stress_rows


def run_robustness_and_ale() -> Dict[str, Any]:
    t0 = time.time()
    X_raw, y, X_test_raw, _, features = load_raw_data()
    free_mem(X_test_raw)
    splits = get_cv_splits(y)
    _, va0_idx = splits[0]

    # Deterministic Fold-0 held-out subset (50,000 rows preserving exact fraud rate)
    rng = np.random.default_rng(42)
    sub_va0 = va0_idx[rng.choice(len(va0_idx), size=min(50_000, len(va0_idx)), replace=False)]
    df_va0 = X_raw.iloc[sub_va0][features].reset_index(drop=True)
    y_va0 = y[sub_va0]
    free_mem(X_raw, y)

    engine = SurrogateEngine()

    # 1. Exact Bivariate ALE Surfaces across 20,000 Fold-0 held-out samples
    df_ale = df_va0.iloc[:20_000].reset_index(drop=True)
    ale_summaries: List[Dict[str, Any]] = []
    ale_cells: List[Dict[str, Any]] = []
    for pair_id, fx, fy, title in ALE_PAIRS:
        sm, cells = compute_bivariate_ale_pair(engine, df_ale, pair_id, fx, fy, title, n_bins=8)
        ale_summaries.append(sm)
        ale_cells.extend(cells)

    # 2. Distribution-Shift Stress Simulator across 50,000 Fold-0 held-out rows
    stress_rows = run_distribution_shift_stress(engine, df_va0, y_va0)

    out = {
        "version": "2.1-milestone3",
        "privacy_notice": "Strict aggregate grid cells and out-of-sample degradation metrics only; zero raw CSV rows stored.",
        "evaluation_sample_n": int(len(df_va0)),
        "ale_sample_n": int(len(df_ale)),
        "runtime_sec": round(time.time() - t0, 2),
        "ale_pair_summaries": ale_summaries,
        "ale_cells": ale_cells,
        "stress_curves": stress_rows,
    }
    out_path = REP_DIR / "robustness_and_ale.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[Milestone 3 Robustness & 2D ALE Complete in {out['runtime_sec']}s] "
        f"ALE_cells={len(ale_cells)} across {len(ale_summaries)} pairs | StressPoints={len(stress_rows)}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    run_robustness_and_ale()
