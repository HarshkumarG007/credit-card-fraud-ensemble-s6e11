"""NEXUS v2.1 Milestone 2: Empirical Counterfactual Stability, Minimality & Surrogate Approximation Error Validation."""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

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
from scipy.stats import pearsonr, spearmanr

from backend.recourse_solver import (
    AUTH_SECURITY_RANK,
    HARD_IMMUTABLE_FEATURES,
    solve_counterfactual_recourse,
)
from backend.schemas import CounterfactualRecourseRequest, TransactionSimulationInput
from backend.surrogate_scorer import SurrogateEngine
from evaluate_imbalanced import reconstruct_slot1_oof
from research.stats_helpers import wilson_ci
from utils import BIN_FLAGS, REP_DIR, free_mem, get_cv_splits, load_raw_data

SURROGATE_OOF_PATH = _ROOT_DIR / "artifacts" / "surrogate" / "surrogate_oof.npy"
F1_OPT_THR = 0.26817
TOP_1_THR = 0.37622
TOP_5_THR = 0.06137


def _row_to_tx_input(row: pd.Series) -> TransactionSimulationInput:
    """Convert read-only feature series strictly in memory into Pydantic TransactionSimulationInput."""
    return TransactionSimulationInput(
        amount_usd=float(row["amount_usd"]),
        hours_since_last_txn=float(row["hours_since_last_txn"]),
        txn_count_last_24h=int(row["txn_count_last_24h"]),
        distance_from_home_km=float(row["distance_from_home_km"]),
        card_age_months=int(row["card_age_months"]),
        customer_age=int(row["customer_age"]),
        account_balance_usd=float(row["account_balance_usd"]),
        cvv_retry_count=int(row["cvv_retry_count"]),
        velocity_score=float(row["velocity_score"]),
        time_of_day_hour=int(row["time_of_day_hour"]),
        day_of_week=int(row["day_of_week"]),
        merchant_risk_score=float(row["merchant_risk_score"]),
        prior_disputes=int(row["prior_disputes"]),
        merchant_category=str(row["merchant_category"]),
        card_type=str(row["card_type"]),
        auth_method=str(row["auth_method"]),
        channel=str(row["channel"]),
        device_type=str(row["device_type"]),
        is_foreign_transaction=bool(row["is_foreign_transaction"]),
        is_new_merchant=bool(row["is_new_merchant"]),
        used_vpn=bool(row["used_vpn"]),
        ip_country_mismatch=bool(row["ip_country_mismatch"]),
        billing_shipping_mismatch=bool(row["billing_shipping_mismatch"]),
        is_ai_generated_scam_attempt=bool(row["is_ai_generated_scam_attempt"]),
    )


def _compute_surrogate_vs_slot1_audit(
    y: np.ndarray, slot1: np.ndarray, surr: np.ndarray
) -> Dict[str, Any]:
    """Audit full 699,960-row approximation fidelity, discordance matrix & safety buffer."""
    diff = surr - slot1
    abs_diff = np.abs(diff)
    sp_r = float(spearmanr(surr, slot1).statistic)
    pe_r = float(pearsonr(surr, slot1).statistic)

    discordance_table: List[Dict[str, Any]] = []
    for label, thr in [
        ("top_5_pct", TOP_5_THR),
        ("f1_optimal", F1_OPT_THR),
        ("top_1_pct", TOP_1_THR),
    ]:
        s_flag = surr >= thr
        e_flag = slot1 >= thr
        both_clear = int(np.sum(~s_flag & ~e_flag))
        false_clear = int(np.sum(~s_flag & e_flag))  # Surrogate < thr while Slot1 >= thr
        false_alert = int(np.sum(s_flag & ~e_flag))  # Surrogate >= thr while Slot1 < thr
        both_alert = int(np.sum(s_flag & e_flag))
        surr_clear_total = max(both_clear + false_clear, 1)
        discordance_table.append(
            {
                "threshold_name": label,
                "threshold": thr,
                "overall_agreement_pct": round(100.0 * (both_clear + both_alert) / len(y), 4),
                "surr_below_slot1_above_count": false_clear,
                "false_clear_risk_pct": round(100.0 * false_clear / surr_clear_total, 4),
                "surr_above_slot1_below_count": false_alert,
                "both_flagged_count": both_alert,
            }
        )

    bin_edges = [0.0, 0.03, TOP_5_THR, 0.12, 0.18, 0.22, F1_OPT_THR, TOP_1_THR, 0.60, 1.01]
    bins_out: List[Dict[str, Any]] = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (surr >= lo) & (surr < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        exc_f1 = int((slot1[mask] >= F1_OPT_THR).sum())
        _, ci_lo, ci_hi = wilson_ci(exc_f1, cnt)
        bins_out.append(
            {
                "bin_idx": i,
                "bin_label": f"[{lo:.3f}, {min(hi, 1.0):.3f})",
                "prob_low": round(lo, 6),
                "prob_high": round(hi, 6),
                "n": cnt,
                "mean_surrogate": round(float(surr[mask].mean()), 6),
                "mean_slot1": round(float(slot1[mask].mean()), 6),
                "mae": round(float(abs_diff[mask].mean()), 6),
                "p90_abs_err": round(float(np.quantile(abs_diff[mask], 0.90)), 6),
                "slot1_exceeds_f1_pct": round(100.0 * exc_f1 / cnt, 4),
                "slot1_exceeds_f1_ci_low_pct": round(100.0 * ci_lo, 4),
                "slot1_exceeds_f1_ci_high_pct": round(100.0 * ci_hi, 4),
                "slot1_exceeds_top1_pct": round(100.0 * float((slot1[mask] >= TOP_1_THR).mean()), 4),
            }
        )

    # Empirical conservative buffer for F1-Optimal: find tightest bin edge c < 0.26817 keeping local P(Slot1 >= 0.26817) <= 5% & <= 10%
    grid = np.linspace(0.05, F1_OPT_THR, 220)
    tau_safe_local_5pct = 0.14
    tau_safe_local_10pct = 0.18
    for c in grid:
        band = (surr >= max(0.0, c - 0.015)) & (surr <= c + 0.015)
        if int(band.sum()) >= 50:
            risk = float((slot1[band] >= F1_OPT_THR).mean())
            if risk <= 0.05:
                tau_safe_local_5pct = round(float(c), 4)
            if risk <= 0.10:
                tau_safe_local_10pct = round(float(c), 4)

    return {
        "n_oof_rows": int(len(y)),
        "spearman_rho": round(sp_r, 6),
        "pearson_r": round(pe_r, 6),
        "mae": round(float(abs_diff.mean()), 6),
        "rmse": round(float(np.sqrt(np.mean(diff * diff))), 6),
        "mean_signed_bias": round(float(diff.mean()), 6),
        "p95_abs_diff": round(float(np.quantile(abs_diff, 0.95)), 6),
        "p99_abs_diff": round(float(np.quantile(abs_diff, 0.99)), 6),
        "threshold_discordance": discordance_table,
        "approximation_bins": bins_out,
        "calibrated_safety_buffers": {
            "f1_nominal_target": F1_OPT_THR,
            "local_boundary_10pct_discordance_target": tau_safe_local_10pct,
            "local_boundary_5pct_discordance_target": tau_safe_local_5pct,
        },
    }


def _jitter_continuous(tx: TransactionSimulationInput, rel_sigma: float, rng: np.random.Generator) -> TransactionSimulationInput:
    """Apply zero-mean bounded relative Gaussian jitter cleanly over continuous behavioral numerics."""
    raw = tx.model_dump()
    bounds = {
        "amount_usd": (0.01, 25000.0, 2),
        "hours_since_last_txn": (0.0, 500.0, 2),
        "distance_from_home_km": (0.0, 5000.0, 2),
        "account_balance_usd": (0.0, 500000.0, 2),
        "velocity_score": (0.0, 150.0, 2),
        "merchant_risk_score": (0.0, 100.0, 2),
    }
    for col, (lo, hi, nd) in bounds.items():
        val = float(raw[col])
        scale = max(abs(val), 1.0) * rel_sigma
        noisy = float(np.clip(val + rng.normal(0.0, scale), lo, hi))
        raw[col] = round(noisy, nd)
    return TransactionSimulationInput(**raw)


def _evaluate_policy_cohort(
    engine: SurrogateEngine,
    cohort: List[TransactionSimulationInput],
    policy_name: str,
    target_prob: float,
    max_changes: int,
    allow_amount_reduction: bool,
    compute_perturbation_stability: bool = False,
) -> Dict[str, Any]:
    """Run constrained counterfactual solver across a stratified high-risk cohort and collect aggregate metrics."""
    n_total = len(cohort)
    feasible_edits: List[int] = []
    feasible_costs: List[float] = []
    feasible_drops: List[float] = []
    fold_stds: List[float] = []
    unanimous_5of5 = 0
    margin_safe_cnt = 0
    immutable_violations = 0
    security_downgrades = 0
    action_counts: Counter[str] = Counter()
    remediated_feasible_pairs: List[tuple[TransactionSimulationInput, TransactionSimulationInput, set[str]]] = []

    for tx in cohort:
        req = CounterfactualRecourseRequest(
            transaction=tx,
            target_probability=target_prob,
            max_changes=max_changes,
            allow_amount_reduction=allow_amount_reduction,
        )
        res = solve_counterfactual_recourse(engine, req)
        if not res.candidates:
            continue

        top = res.candidates[0]
        # Independent safety invariant audit on every generated recourse path
        base_raw = tx.model_dump()
        rem_raw = top.remediated_transaction.model_dump()
        for imm in HARD_IMMUTABLE_FEATURES:
            if rem_raw[imm] != base_raw[imm]:
                immutable_violations += 1
        if AUTH_SECURITY_RANK[str(rem_raw["auth_method"])] < AUTH_SECURITY_RANK[str(base_raw["auth_method"])]:
            security_downgrades += 1

        if res.achieved and top.crosses_target:
            feasible_edits.append(top.n_changes)
            feasible_costs.append(top.normalized_cost)
            feasible_drops.append(top.probability_drop)
            fold_stds.append(top.fold_std)
            if top.folds_below_target == 5:
                unanimous_5of5 += 1
            if top.conservative_margin_safe:
                margin_safe_cnt += 1
            feat_set = set()
            for chg in top.changes:
                action_counts[chg.feature] += 1
                feat_set.add(chg.feature)
            remediated_feasible_pairs.append((tx, top.remediated_transaction, feat_set))

    n_feas = len(feasible_edits)
    feas_pct, ci_lo, ci_hi = wilson_ci(n_feas, n_total)

    stability_out: Dict[str, Any] = {}
    if compute_perturbation_stability and remediated_feasible_pairs:
        rng = np.random.default_rng(42)
        for sigma_lbl, sigma in [("rel_sigma_2pct", 0.02), ("rel_sigma_5pct", 0.05), ("rel_sigma_10pct", 0.10)]:
            noisy_rem = [_jitter_continuous(rem, sigma, rng) for _, rem, _ in remediated_feasible_pairs]
            preds = engine.score_probabilities_batch(noisy_rem)
            preserved = sum(1 for p, _ in preds if p < target_prob)
            stability_out[sigma_lbl] = {
                "n_tested": len(noisy_rem),
                "threshold_preserved_count": preserved,
                "threshold_preservation_pct": round(100.0 * preserved / len(noisy_rem), 2),
                "mean_noisy_prob": round(float(np.mean([p for p, _ in preds])), 6),
            }

        # Re-solve sensitivity on 30 high-risk rows under sigma=0.05 to measure Top-1 action-set Jaccard stability
        jaccards: List[float] = []
        for orig_tx, _, orig_feats in remediated_feasible_pairs[:30]:
            noisy_tx = _jitter_continuous(orig_tx, 0.05, rng)
            n_res = solve_counterfactual_recourse(
                engine,
                CounterfactualRecourseRequest(
                    transaction=noisy_tx,
                    target_probability=target_prob,
                    max_changes=max_changes,
                    allow_amount_reduction=allow_amount_reduction,
                ),
            )
            if n_res.achieved and n_res.candidates:
                n_feats = {c.feature for c in n_res.candidates[0].changes}
                union = orig_feats | n_feats
                jaccards.append(len(orig_feats & n_feats) / len(union) if union else 1.0)
        stability_out["resolve_action_jaccard_sigma5pct"] = round(float(np.mean(jaccards)) if jaccards else 0.0, 4)

    return {
        "policy_name": policy_name,
        "target_probability": target_prob,
        "max_changes": max_changes,
        "allow_amount_reduction": allow_amount_reduction,
        "n_cohort": n_total,
        "n_feasible": n_feas,
        "feasibility_pct": round(100.0 * feas_pct, 2),
        "feasibility_ci_low_pct": round(100.0 * ci_lo, 2),
        "feasibility_ci_high_pct": round(100.0 * ci_hi, 2),
        "mean_edits": round(float(np.mean(feasible_edits)), 3) if feasible_edits else None,
        "median_edits": round(float(np.median(feasible_edits)), 2) if feasible_edits else None,
        "mean_cost": round(float(np.mean(feasible_costs)), 4) if feasible_costs else None,
        "mean_prob_drop": round(float(np.mean(feasible_drops)), 4) if feasible_drops else None,
        "mean_interfold_std": round(float(np.mean(fold_stds)), 5) if fold_stds else None,
        "unanimous_5of5_folds_pct": round(100.0 * unanimous_5of5 / max(n_feas, 1), 2),
        "conservative_margin_safe_pct": round(100.0 * margin_safe_cnt / max(n_feas, 1), 2),
        "immutable_violations": immutable_violations,
        "security_downgrades": security_downgrades,
        "action_frequencies": [{"feature": f, "count": cnt, "share_pct": round(100.0 * cnt / max(n_feas, 1), 2)} for f, cnt in action_counts.most_common()],
        "stability": stability_out,
    }


def run_counterfactual_validation() -> Dict[str, Any]:
    t0 = time.time()
    X_raw, y, X_test_raw, _, _ = load_raw_data()
    free_mem(X_test_raw)
    splits = get_cv_splits(y)
    slot1_oof = reconstruct_slot1_oof(y, splits)
    surr_oof = np.load(SURROGATE_OOF_PATH).astype(np.float64)

    approx_audit = _compute_surrogate_vs_slot1_audit(y, slot1_oof, surr_oof)

    # Sample n=140 candidate rows via surr_oof strata, then filter strictly to genuine SurrogateEngine >= 0.26817
    rng = np.random.default_rng(42)
    strata = [
        (0.30, 0.45, 35),
        (0.45, 0.70, 35),
        (0.70, 0.90, 35),
        (0.90, 1.01, 35),
    ]
    sampled_idx: List[int] = []
    for lo, hi, take in strata:
        pool = np.where((surr_oof >= lo) & (surr_oof < hi))[0]
        chosen = rng.choice(pool, size=min(take, len(pool)), replace=False)
        sampled_idx.extend(chosen.tolist())

    cohort_df = X_raw.iloc[sampled_idx].copy()
    free_mem(X_raw, slot1_oof, surr_oof, y)

    engine = SurrogateEngine()
    raw_inputs = [_row_to_tx_input(cohort_df.iloc[i]) for i in range(len(cohort_df))]
    free_mem(cohort_df)
    live_probs = engine.score_probabilities_batch(raw_inputs)
    cohort_inputs: List[TransactionSimulationInput] = [
        tx for tx, (lp, _) in zip(raw_inputs, live_probs) if lp >= F1_OPT_THR
    ][:120]
    safe_buf_5pct = approx_audit["calibrated_safety_buffers"]["local_boundary_5pct_discordance_target"]

    policies = [
        _evaluate_policy_cohort(engine, cohort_inputs, "Default Operational (F1-Opt <=3 edits)", F1_OPT_THR, 3, True, compute_perturbation_stability=True),
        _evaluate_policy_cohort(engine, cohort_inputs, "Ticket-Locked Policy (amount_usd fixed)", F1_OPT_THR, 3, False, compute_perturbation_stability=False),
        _evaluate_policy_cohort(engine, cohort_inputs, "Expanded Budget (F1-Opt <=4 edits)", F1_OPT_THR, 4, True, compute_perturbation_stability=False),
        _evaluate_policy_cohort(engine, cohort_inputs, f"Conservative Safety Buffer (<{safe_buf_5pct:.3f})", safe_buf_5pct, 3, True, compute_perturbation_stability=True),
    ]

    # Validate the 4 public Fraud Archetype synthetic centroids cleanly from fraud_archetypes.parquet
    arch_pq = _ROOT_DIR / "artifacts" / "parquet" / "fraud_archetypes.parquet"
    arch_rows = pd.read_parquet(arch_pq).to_dict(orient="records")
    archetype_checks: List[Dict[str, Any]] = []
    for arch in arch_rows:
        centroid_dict = json.loads(str(arch["synthetic_centroid_json"]))
        cen_tx = TransactionSimulationInput(**centroid_dict)
        cf = solve_counterfactual_recourse(
            engine,
            CounterfactualRecourseRequest(transaction=cen_tx, target_probability=F1_OPT_THR, max_changes=3, allow_amount_reduction=True),
        )
        top = cf.candidates[0] if cf.candidates else None
        archetype_checks.append(
            {
                "cluster_id": int(arch["cluster_id"]),
                "descriptor": str(arch["descriptor"]),
                "baseline_prob": cf.baseline.blended_probability,
                "achieved": cf.achieved,
                "best_edits": top.n_changes if top else 0,
                "best_resulting_prob": top.resulting_probability if top else cf.baseline.blended_probability,
                "folds_below_target": top.folds_below_target if top else 0,
                "fold_std": top.fold_std if top else 0.0,
                "recommended_features": [c.feature for c in top.changes] if top else [],
            }
        )

    report = {
        "validation_version": "2.1-milestone2",
        "privacy_notice": "Aggregate validation metrics only; zero raw training rows retained.",
        "runtime_sec": round(time.time() - t0, 2),
        "surrogate_vs_slot1": approx_audit,
        "policy_benchmarks": policies,
        "default_stability": policies[0]["stability"],
        "default_action_frequencies": policies[0]["action_frequencies"],
        "archetype_centroid_recourse": archetype_checks,
        "safety_audit": {
            "total_immutable_violations": sum(p["immutable_violations"] for p in policies),
            "total_security_downgrades": sum(p["security_downgrades"] for p in policies),
        },
    }
    out_path = REP_DIR / "counterfactual_validation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[Milestone 2 Counterfactual Validation Complete in {report['runtime_sec']}s] "
        f"Feasibility={policies[0]['feasibility_pct']}% | SafeBuffer={safe_buf_5pct} | "
        f"Unanimous5of5={policies[0]['unanimous_5of5_folds_pct']}% | "
        f"SecurityViolations={report['safety_audit']['total_security_downgrades']}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    run_counterfactual_validation()
