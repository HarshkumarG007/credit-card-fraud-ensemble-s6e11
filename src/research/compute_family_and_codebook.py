"""NEXUS v2.1 Milestone 5: Codebook Point-Mass Inspector & Six-Family Rescue/Conflict Matrix."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_imbalanced import reconstruct_slot1_oof
from research.stats_helpers import herfindahl_concentration, wilson_ci
from utils import (
    OOF_DIR,
    REP_DIR,
    free_mem,
    get_cv_splits,
    get_ram_used_gb,
    load_original_data,
    load_raw_data,
)

CODEBOOK_INSPECT_FEATURES: List[str] = [
    "amount_usd",
    "account_balance_usd",
    "merchant_risk_score",
    "velocity_score",
    "distance_from_home_km",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "cvv_retry_count",
    "prior_disputes",
]

MIN_PRIVACY_SUPPORT = 50
TOP_POINT_MASSES_PER_FEATURE = 20

FAMILY_SPECS: List[Tuple[str, str, str | None]] = [
    ("Slot1_Ensemble", "Meta-Ensemble (6-Family)", None),
    ("LightGBM", "lgb_vd_3seed", "oof_lgb_vd_3seed.npy"),
    ("XGBoost", "xgb_vd_3seed", "oof_xgb_vd_3seed.npy"),
    ("CatBoost", "cat_vd_3seed", "oof_cat_vd_3seed.npy"),
    ("Spline-GAM", "spline_gam_vd", "oof_spline_gam_vd.npy"),
    ("TabM-PLE", "tabm_ple", "oof_tabm_ple.npy"),
    ("Neural-Emb", "nn_emb_ve", "oof_nn_emb_ve.npy"),
]

QUEUE_REGIMES: List[Tuple[str, str, float]] = [
    ("top_1_44_pct", "F1-Optimal Queue (Top 1.4417% / 10,092 alerts)", 0.014417),
    ("top_1_00_pct", "High-Precision Queue (Top 1.000% / 7,000 alerts)", 0.010000),
]


def _bh_fdr(p_values: List[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.clip(np.asarray(p_values, dtype=np.float64), 0.0, 1.0)
    order = np.argsort(arr)
    sorted_p = arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = sorted_p * m / ranks
    # Enforce monotonicity backwards from largest p-value to smallest
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = monotone_q
    return [float(x) for x in out]


def _classify_point_mass_tag(
    exact_value: float,
    fraud_rate_pct: float,
    base_rate_pct: float,
    orig_share_pct: float | None,
    train_share_pct: float,
    q_val: float,
) -> str:
    if abs(exact_value) < 1e-9 and fraud_rate_pct <= 0.30:
        return "Exact Zero Safe-Harbor"
    if orig_share_pct is not None and orig_share_pct > 0 and train_share_pct / max(orig_share_pct, 1e-6) >= 1.5 and q_val < 0.01:
        return "Synth Pool Amplified Spike"
    cents = round((exact_value - np.floor(exact_value)) * 100.0)
    if cents == 0 and abs(exact_value) >= 1.0 and abs(fraud_rate_pct - base_rate_pct) >= 0.35 and q_val < 0.05:
        return "Canonical Integer Anchor"
    if cents == 99 and q_val < 0.05:
        return ".99 Retail Pricing Anchor"
    if fraud_rate_pct >= base_rate_pct * 2.0 and q_val < 0.01:
        return "High-Risk Spike"
    if fraud_rate_pct <= base_rate_pct * 0.5 and q_val < 0.01:
        return "Low-Risk Harbor Spike"
    return "Neutral Codebook Point-Mass"


def compute_codebook_point_masses(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    X_orig: pd.DataFrame | None,
    y_orig: np.ndarray | None,
) -> Dict[str, Any]:
    """Audit finite codebook collisions and exact point-mass risk regimes across 700k synth & 20k orig."""
    n_train = len(X_raw)
    n_pos_total = int(y.sum())
    base_rate = float(n_pos_total / n_train)
    base_rate_pct = 100.0 * base_rate
    n_orig = len(X_orig) if X_orig is not None else 0

    feature_summaries: List[Dict[str, Any]] = []
    point_masses: List[Dict[str, Any]] = []
    raw_p_values: List[float] = []

    for col in CODEBOOK_INSPECT_FEATURES:
        vals = X_raw[col].astype(np.float64).to_numpy()
        uniq_vals, counts = np.unique(vals, return_counts=True)
        order = np.argsort(-counts)
        uniq_sorted = uniq_vals[order]
        cnt_sorted = counts[order]

        uniq_train = int(uniq_vals.size)
        collision_pct = 100.0 * (1.0 - uniq_train / float(n_train))
        hhi = herfindahl_concentration(vals)
        top1_share = 100.0 * float(cnt_sorted[0]) / float(n_train)
        top10_share = 100.0 * float(cnt_sorted[:10].sum()) / float(n_train)
        top20_share = 100.0 * float(cnt_sorted[:20].sum()) / float(n_train)

        # Decimal / zero / integer structure
        frac = np.abs(vals - np.round(vals))
        exact_int_pct = 100.0 * float(np.mean(frac < 1e-6))
        cents = np.round((vals - np.floor(vals)) * 100.0).astype(np.int32)
        round_00_pct = 100.0 * float(np.mean(cents == 0))
        ending_99_pct = 100.0 * float(np.mean(cents == 99))
        zero_pct = 100.0 * float(np.mean(vals == 0.0))

        orig_unique = 0
        synth_in_orig_pct = None
        orig_count_map: Dict[float, Tuple[int, int]] = {}
        if X_orig is not None and y_orig is not None:
            ovals = X_orig[col].astype(np.float64).to_numpy()
            o_uniq, o_cnt = np.unique(ovals, return_counts=True)
            orig_unique = int(o_uniq.size)
            synth_in_orig_pct = round(100.0 * float(np.mean(np.isin(vals, o_uniq))), 4)
            # Precompute exact match counts & fraud counts cleanly for candidate point masses
            o_set = set(o_uniq.tolist())
        else:
            ovals = None
            o_set = set()

        feature_summaries.append(
            {
                "feature": col,
                "train_unique": uniq_train,
                "orig_unique": orig_unique,
                "codebook_collision_pct": round(collision_pct, 4),
                "hhi_concentration": round(hhi, 6),
                "top1_value": round(float(uniq_sorted[0]), 4),
                "top1_share_pct": round(top1_share, 4),
                "top10_cumulative_share_pct": round(top10_share, 4),
                "top20_cumulative_share_pct": round(top20_share, 4),
                "exact_integer_share_pct": round(exact_int_pct, 4),
                "round_00_cents_share_pct": round(round_00_pct, 4),
                "ending_99_cents_share_pct": round(ending_99_pct, 4),
                "zero_value_share_pct": round(zero_pct, 4),
                "synth_in_orig_exact_pct": synth_in_orig_pct,
            }
        )

        # Extract top 20 frequent canonical values respecting MIN_PRIVACY_SUPPORT >= 50
        rank_i = 0
        for val_f, cnt_i in zip(uniq_sorted[:TOP_POINT_MASSES_PER_FEATURE], cnt_sorted[:TOP_POINT_MASSES_PER_FEATURE]):
            cnt = int(cnt_i)
            if cnt < MIN_PRIVACY_SUPPORT:
                continue
            rank_i += 1
            val_scalar = float(val_f)
            mask = np.isclose(vals, val_scalar, atol=1e-7)
            k_pos = int(y[mask].sum())
            rate, ci_lo, ci_hi = wilson_ci(k_pos, cnt)

            # 2x2 chi-squared test vs complement (aggregate cell counts)
            k_rest = n_pos_total - k_pos
            n_rest = n_train - cnt
            table = np.array([[k_pos, max(cnt - k_pos, 0)], [k_rest, max(n_rest - k_rest, 0)]], dtype=np.int64)
            try:
                _, p_chi, _, _ = chi2_contingency(table, correction=False)
                p_val = float(p_chi)
            except ValueError:
                p_val = 1.0

            if ovals is not None and y_orig is not None and val_scalar in o_set:
                om = np.isclose(ovals, val_scalar, atol=1e-7)
                ocnt = int(om.sum())
                opos = int(y_orig[om].sum())
                orig_count_map[val_scalar] = (ocnt, opos)
                oshare = 100.0 * ocnt / float(n_orig)
                orate = 100.0 * (opos / float(ocnt)) if ocnt > 0 else 0.0
            else:
                ocnt = 0
                oshare = 0.0
                orate = 0.0

            train_share = 100.0 * cnt / float(n_train)
            val_label = (
                f"{int(round(val_scalar))}"
                if abs(val_scalar - round(val_scalar)) < 1e-6
                else f"{val_scalar:.2f}"
            )
            raw_p_values.append(p_val)
            point_masses.append(
                {
                    "feature": col,
                    "rank_idx": rank_i,
                    "exact_value": round(val_scalar, 4),
                    "value_label": val_label,
                    "train_count": cnt,
                    "train_share_pct": round(train_share, 4),
                    "fraud_count": k_pos,
                    "fraud_rate_pct": round(100.0 * rate, 4),
                    "wilson_ci_low_pct": round(100.0 * ci_lo, 4),
                    "wilson_ci_high_pct": round(100.0 * ci_hi, 4),
                    "lift_vs_base": round(rate / max(base_rate, 1e-9), 3),
                    "chi2_p_value": p_val,
                    "fdr_q_value": p_val,  # Updated globally below via BH-FDR
                    "orig_count": ocnt,
                    "orig_share_pct": round(oshare, 4),
                    "orig_fraud_rate_pct": round(orate, 4),
                    "synth_to_orig_share_ratio": round(train_share / max(oshare, 1e-6), 3) if ocnt > 0 else None,
                    "point_mass_tag": "",
                }
            )

    q_vals = _bh_fdr(raw_p_values)
    for row, q_v in zip(point_masses, q_vals):
        row["fdr_q_value"] = q_v
        row["point_mass_tag"] = _classify_point_mass_tag(
            exact_value=row["exact_value"],
            fraud_rate_pct=row["fraud_rate_pct"],
            base_rate_pct=base_rate_pct,
            orig_share_pct=row["orig_share_pct"] if row["orig_count"] > 0 else None,
            train_share_pct=row["train_share_pct"],
            q_val=q_v,
        )

    return {
        "base_rate_pct": round(base_rate_pct, 4),
        "n_train": n_train,
        "n_orig": n_orig,
        "min_privacy_support": MIN_PRIVACY_SUPPORT,
        "fdr_method": "Benjamini-Hochberg",
        "feature_summaries": feature_summaries,
        "point_masses": point_masses,
    }


def compute_six_family_rescue_matrix(y: np.ndarray, splits: list) -> Dict[str, Any]:
    """Compute exact 7x7 directional TP rescue, FP clearing, residual corr & rank-blend synergy across 700k rows."""
    n = len(y)
    y_bool = y == 1
    total_pos = int(y_bool.sum())

    preds: Dict[str, np.ndarray] = {}
    ranks: Dict[str, np.ndarray] = {}
    resids: Dict[str, np.ndarray] = {}
    single_aucs: Dict[str, float] = {}
    single_praucs: Dict[str, float] = {}

    for label, _, fname in FAMILY_SPECS:
        arr = reconstruct_slot1_oof(y, splits) if fname is None else np.load(OOF_DIR / fname).astype(np.float64)
        preds[label] = arr
        ranks[label] = rankdata(arr, method="average") / (float(n) + 1.0)
        resids[label] = y.astype(np.float64) - arr
        single_aucs[label] = float(roc_auc_score(y, arr))
        single_praucs[label] = float(average_precision_score(y, arr))

    labels = [f[0] for f in FAMILY_SPECS]
    k_models = len(labels)

    # Precompute symmetric correlation matrices once across 699,960 rows
    rank_mat = np.vstack([ranks[lbl] for lbl in labels])
    spearman_mat = np.corrcoef(rank_mat)
    resid_mat = np.vstack([resids[lbl] for lbl in labels])
    resid_corr_mat = np.corrcoef(resid_mat)

    blend_gain_bps: Dict[Tuple[int, int], float] = {}
    for i in range(k_models):
        for j in range(i, k_models):
            if i == j:
                blend_gain_bps[(i, j)] = 0.0
                continue
            r_mix = 0.5 * (rank_mat[i] + rank_mat[j])
            mix_auc = float(roc_auc_score(y, r_mix))
            best_pair_single = max(single_aucs[labels[i]], single_aucs[labels[j]])
            gain = round((mix_auc - best_pair_single) * 10000.0, 4)
            blend_gain_bps[(i, j)] = gain
            blend_gain_bps[(j, i)] = gain

    matrix_rows: List[Dict[str, Any]] = []
    coverage_rows: List[Dict[str, Any]] = []

    base_family_labels = [f[0] for f in FAMILY_SPECS if f[0] != "Slot1_Ensemble"]

    for reg_id, reg_title, rate in QUEUE_REGIMES:
        k_alerts = int(round(rate * n))
        flagged_masks: Dict[str, np.ndarray] = {}
        for lbl in labels:
            idx_top = np.argsort(-preds[lbl], kind="mergesort")[:k_alerts]
            m = np.zeros(n, dtype=bool)
            m[idx_top] = True
            flagged_masks[lbl] = m

        # Base 6-family consensus / unique rescue counts (excluding Slot1_Ensemble so complementarity is pure)
        base_flag_stack = np.vstack([flagged_masks[lbl] for lbl in base_family_labels])  # (6, n)
        tp_votes = np.sum(base_flag_stack[:, y_bool], axis=0)  # (total_pos,) votes out of 6
        caught_by_all_six = int(np.sum(tp_votes == 6))
        caught_by_any_six = int(np.sum(tp_votes >= 1))
        missed_by_all_six = int(total_pos - caught_by_any_six)

        lgb_flagged = flagged_masks["LightGBM"]
        for lbl in base_family_labels:
            fm = flagged_masks[lbl]
            tp_m = fm & y_bool
            fp_m = fm & (~y_bool)
            tp_cnt = int(tp_m.sum())
            fp_cnt = int(fp_m.sum())
            # Caught ONLY by this single base family (vote count == 1 and flagged by this family)
            other_votes = np.sum([flagged_masks[o][y_bool] for o in base_family_labels if o != lbl], axis=0)
            solo_tp = int(np.sum(fm[y_bool] & (other_votes == 0)))
            rescued_lgb = int(np.sum(y_bool & (~lgb_flagged) & fm))
            cleared_lgb_fp = int(np.sum((~y_bool) & lgb_flagged & (~fm)))

            coverage_rows.append(
                {
                    "regime": reg_id,
                    "regime_title": reg_title,
                    "queue_alerts": k_alerts,
                    "family": lbl,
                    "oof_roc_auc": round(single_aucs[lbl], 6),
                    "oof_pr_auc": round(single_praucs[lbl], 6),
                    "tp_count": tp_cnt,
                    "fp_count": fp_cnt,
                    "recall_pct": round(100.0 * tp_cnt / float(total_pos), 3),
                    "precision_pct": round(100.0 * tp_cnt / float(k_alerts), 3),
                    "unique_solo_rescues": solo_tp,
                    "rescued_vs_lgb": rescued_lgb,
                    "cleared_fp_vs_lgb": cleared_lgb_fp,
                    "caught_by_all_six": caught_by_all_six,
                    "caught_by_any_six": caught_by_any_six,
                    "missed_by_all_six": missed_by_all_six,
                }
            )

        # Full 7x7 directional rescue / clearing / conflict matrix
        for i, anchor in enumerate(labels):
            am = flagged_masks[anchor]
            a_tp_m = am & y_bool
            a_fp_m = am & (~y_bool)
            a_tp = int(a_tp_m.sum())
            a_fn = total_pos - a_tp
            for j, chall in enumerate(labels):
                cm = flagged_masks[chall]
                c_tp_m = cm & y_bool
                both_tp = int(np.sum(a_tp_m & c_tp_m))
                anchor_rescued = int(np.sum((~am) & cm & y_bool))
                chall_rescued = int(np.sum(am & (~cm) & y_bool))
                anchor_fp_cleared = int(np.sum(a_fp_m & (~cm)))
                both_alerts = int(np.sum(am & cm))
                union_alerts = int(np.sum(am | cm))
                union_tp = both_tp + anchor_rescued + chall_rescued

                matrix_rows.append(
                    {
                        "regime": reg_id,
                        "regime_title": reg_title,
                        "queue_alerts": k_alerts,
                        "anchor_family": anchor,
                        "challenger_family": chall,
                        "anchor_tp": a_tp,
                        "challenger_tp": int(c_tp_m.sum()),
                        "both_tp": both_tp,
                        "anchor_fn_rescued": anchor_rescued,
                        "challenger_fn_rescued": chall_rescued,
                        "anchor_fp_cleared": anchor_fp_cleared,
                        "rescue_rate_of_anchor_fn_pct": round(100.0 * anchor_rescued / max(a_fn, 1), 3),
                        "union_recall_pct": round(100.0 * union_tp / float(total_pos), 3),
                        "jaccard_alert_overlap_pct": round(100.0 * both_alerts / max(union_alerts, 1), 3),
                        "spearman_r": round(float(spearman_mat[i, j]), 6),
                        "residual_error_corr": round(float(resid_corr_mat[i, j]), 6),
                        "rank_blend_50_50_auc_delta_bps": blend_gain_bps[(i, j)],
                    }
                )

    free_mem(rank_mat, resid_mat, *preds.values(), *ranks.values(), *resids.values())
    return {
        "total_rows": n,
        "total_positives": total_pos,
        "regimes": [{"regime": r[0], "title": r[1], "rate": r[2], "queue_alerts": int(round(r[2] * n))} for r in QUEUE_REGIMES],
        "coverage_summary": coverage_rows,
        "matrix_cells": matrix_rows,
    }


def generate_family_and_codebook_report(out_path: Path = REP_DIR / "family_and_codebook.json") -> Dict[str, Any]:
    """Compute real 700k Codebook Point-Mass Audit + Six-Family Rescue/Conflict Matrix and save atomically."""
    t0 = time.time()
    X_raw, y, _, _, features = load_raw_data()
    splits = get_cv_splits(y)
    orig_bundle = load_original_data(features)
    X_orig, y_orig = orig_bundle if orig_bundle is not None else (None, None)

    codebook = compute_codebook_point_masses(X_raw, y, X_orig, y_orig)
    free_mem(X_raw, X_orig, y_orig)

    rescue = compute_six_family_rescue_matrix(y, splits)
    free_mem(y)

    payload: Dict[str, Any] = {
        "version": "2.1-milestone5",
        "privacy_notice": (
            f"Aggregate statistics only (minimum point-mass support >= {MIN_PRIVACY_SUPPORT} transactions); "
            "zero raw transaction rows or IDs exposed."
        ),
        "runtime_sec": round(time.time() - t0, 2),
        "ram_used_gb": round(get_ram_used_gb(), 2),
        "codebook": codebook,
        "family_rescue": rescue,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    return payload


def main() -> None:
    res = generate_family_and_codebook_report()
    print(
        f"[NEXUS Milestone 5 Computed in {res['runtime_sec']}s | RAM {res['ram_used_gb']} GiB] "
        f"Codebook point-masses: {len(res['codebook']['point_masses'])} | "
        f"Family rescue cells: {len(res['family_rescue']['matrix_cells'])}"
    )


if __name__ == "__main__":
    main()
