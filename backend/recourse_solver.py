"""Constrained Counterfactual Recourse Solver over NEXUS LightGBM + Spline-GAM Surrogate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from backend.schemas import (
    CounterfactualCandidate,
    CounterfactualChange,
    CounterfactualRecourseRequest,
    CounterfactualRecourseResponse,
    TransactionSimulationInput,
)
from backend.surrogate_scorer import SurrogateEngine

HARD_IMMUTABLE_FEATURES: Tuple[str, ...] = (
    "customer_age",
    "card_age_months",
    "prior_disputes",
    "is_ai_generated_scam_attempt",
)

AUTH_SECURITY_RANK: Dict[str, int] = {
    "No Authentication": 0,
    "PIN": 1,
    "OTP": 2,
    "3D Secure": 3,
    "Biometric": 4,
}

SECURITY_POLICY_NOTICE = (
    "Monotonic security policy active: recourse strictly steps up or preserves authentication posture "
    "(never downgrades auth_method), preserves demographic/account history (customer_age, card_age_months, "
    "prior_disputes), and never alters or recommends evading is_ai_generated_scam_attempt flags."
)

SYNTHETIC_RECOURSE_NOTICE = (
    "[Synthetic Simulation] Proposed changes are computed exclusively via the 0.948053 OOF ROC-AUC "
    "LightGBM + Spline-GAM surrogate for operational recourse sensitivity exploration—never guaranteed "
    "real-world fraud approval outcomes."
)

EPISTEMIC_COUNTERFACTUAL_WARNING = (
    "Crossing the surrogate operating threshold identifies minimal input sensitivity under an "
    "approximate 0.80 LightGBM + 0.20 Spline-GAM surrogate (0.948053 OOF AUC vs 0.949422 Slot 1). "
    "It is NOT a causal real-world intervention guarantee and remains subject to cross-fold dispersion "
    "and surrogate-vs-ensemble approximation residuals."
)


@dataclass(frozen=True)
class _EditOption:
    feature: str
    to_value: Any
    cost: float
    policy_category: str
    rationale: str


def _generate_valid_edits(
    base_raw: Dict[str, Any],
    locked: FrozenSet[str],
    allow_amount_reduction: bool,
) -> List[_EditOption]:
    """Generate domain-valid, security-monotonic actionable candidate feature edits."""
    options: List[_EditOption] = []

    # 1. Authentication step-up ONLY (monotonic increase in SECURITY_RANK)
    if "auth_method" not in locked:
        cur_auth = str(base_raw["auth_method"])
        cur_rank = AUTH_SECURITY_RANK.get(cur_auth, 0)
        for cand_auth, cost, msg in [
            ("Biometric", 0.22, "Require strong device biometric verification"),
            ("3D Secure", 0.25, "Trigger 3D Secure cryptographic challenge"),
            ("OTP", 0.28, "Require one-time passcode step-up challenge"),
        ]:
            if AUTH_SECURITY_RANK[cand_auth] > cur_rank:
                options.append(_EditOption("auth_method", cand_auth, cost, "Verification Step-Up", msg))

    # 2. Network & verification hygiene remediation
    if "used_vpn" not in locked and bool(base_raw["used_vpn"]):
        options.append(
            _EditOption(
                "used_vpn",
                False,
                0.24,
                "Network Verification",
                "Require non-anonymized network session (disable VPN exit node)",
            )
        )
    if "ip_country_mismatch" not in locked and bool(base_raw["ip_country_mismatch"]):
        options.append(
            _EditOption(
                "ip_country_mismatch",
                False,
                0.28,
                "Geo Alignment",
                "Verify issuer billing country matches IP geolocation",
            )
        )
    if "billing_shipping_mismatch" not in locked and bool(base_raw["billing_shipping_mismatch"]):
        options.append(
            _EditOption(
                "billing_shipping_mismatch",
                False,
                0.26,
                "Address Verification",
                "Ship to registered AVS-verified billing address",
            )
        )
    if "is_new_merchant" not in locked and bool(base_raw["is_new_merchant"]):
        options.append(
            _EditOption(
                "is_new_merchant",
                False,
                0.32,
                "Merchant Familiarity",
                "Route spend through previously established merchant relationship",
            )
        )
    if "is_foreign_transaction" not in locked and bool(base_raw["is_foreign_transaction"]):
        options.append(
            _EditOption(
                "is_foreign_transaction",
                False,
                0.42,
                "Cross-Border Policy",
                "Settle in domestic currency / home region",
            )
        )

    # 3. CVV retry & cooling-off velocity decay
    cur_cvv = int(base_raw["cvv_retry_count"])
    if "cvv_retry_count" not in locked and cur_cvv > 0:
        options.append(
            _EditOption(
                "cvv_retry_count",
                0,
                0.18 + 0.04 * cur_cvv,
                "Input Accuracy",
                "Accurate single-attempt CVV entry (no repeated failed tries)",
            )
        )

    cur_vel = float(base_raw["velocity_score"])
    if "velocity_score" not in locked and cur_vel > 0.0:
        for val, frac_cost, lbl in [
            (0.0, 0.42, "Full cool-down to zero-velocity steady regime"),
            (round(cur_vel * 0.35, 1), 0.28, "Allow velocity decay via session spacing"),
        ]:
            if val < cur_vel - 1e-6:
                options.append(_EditOption("velocity_score", val, frac_cost, "Velocity Cooling", lbl))

    cur_hrs = float(base_raw["hours_since_last_txn"])
    if "hours_since_last_txn" not in locked and cur_hrs < 24.0:
        for target_h, cost in [(12.0, 0.24), (24.0, 0.34)]:
            if target_h > cur_hrs + 0.5:
                options.append(
                    _EditOption(
                        "hours_since_last_txn",
                        target_h,
                        cost,
                        "Cooling-Off Window",
                        f"Defer attempt {target_h:.0f}h after prior activity",
                    )
                )

    cur_cnt24 = int(base_raw["txn_count_last_24h"])
    if "txn_count_last_24h" not in locked and cur_cnt24 > 1:
        options.append(
            _EditOption(
                "txn_count_last_24h",
                1,
                0.30,
                "Frequency Cadence",
                "Spread repeat purchases beyond 24-hour burst window",
            )
        )

    # 4. Merchant risk tier & ticket splitting / reduction
    cur_mrs = float(base_raw["merchant_risk_score"])
    if "merchant_risk_score" not in locked and cur_mrs > 12.5:
        for val, cost, lbl in [
            (12.5, 0.48, "Verified low-risk merchant safe-harbor tier (<13.1)"),
            (round(max(13.5, cur_mrs * 0.5), 1), 0.30, "Select lower-risk verified merchant profile"),
        ]:
            if val < cur_mrs - 0.5:
                options.append(_EditOption("merchant_risk_score", val, cost, "Merchant Screening", lbl))

    cur_dist = float(base_raw["distance_from_home_km"])
    if "distance_from_home_km" not in locked and cur_dist > 8.0:
        target_d = round(min(5.0, cur_dist * 0.25), 1)
        options.append(
            _EditOption(
                "distance_from_home_km",
                target_d,
                0.36,
                "Geo Proximity",
                f"Complete transaction closer to verified home location ({target_d:.1f} km)",
            )
        )

    cur_amt = float(base_raw["amount_usd"])
    if allow_amount_reduction and "amount_usd" not in locked and cur_amt > 25.0:
        for ratio, cost in [(0.5, 0.28), (0.25, 0.40)]:
            new_amt = round(max(15.0, cur_amt * ratio), 2)
            if new_amt < cur_amt - 1.0:
                options.append(
                    _EditOption(
                        "amount_usd",
                        new_amt,
                        cost,
                        "Ticket Sizing",
                        f"Reduce or split transaction amount to ${new_amt:.2f}",
                    )
                )

    return options


def _eval_fast_batch(engine: SurrogateEngine, txs: List[TransactionSimulationInput]) -> List[Tuple[float, str]]:
    """Evaluate fast vectorized surrogate probabilities + tiers, falling back to single mock scoring."""
    batch_fn = getattr(engine, "score_probabilities_batch", None)
    if callable(batch_fn):
        return batch_fn(txs)
    fast_fn = getattr(engine, "score_probability", None)
    if callable(fast_fn):
        return [fast_fn(tx) for tx in txs]
    out: List[Tuple[float, str]] = []
    for tx in txs:
        res = engine.score(tx)
        out.append((float(res.blended_probability), str(res.risk_tier)))
    return out


def _eval_fold_stats(engine: SurrogateEngine, tx: TransactionSimulationInput, target: float) -> Tuple[float, float, float, int]:
    """Compute per-fold spread metrics across all 5 surrogate ensemble folds."""
    fold_fn = getattr(engine, "score_fold_probabilities", None)
    if callable(fold_fn):
        probs = [float(p) for p in fold_fn(tx)]
    else:
        res = engine.score(tx)
        probs = [float(res.blended_probability)]
    mean_p = sum(probs) / len(probs)
    var = sum((p - mean_p) ** 2 for p in probs) / len(probs)
    return (
        round(math.sqrt(max(var, 0.0)), 6),
        round(min(probs), 6),
        round(max(probs), 6),
        sum(1 for p in probs if p < target),
    )


def solve_counterfactual_recourse(
    engine: SurrogateEngine,
    req: CounterfactualRecourseRequest,
    discordance_lookup: Optional[Callable[[float, float], Optional[float]]] = None,
) -> CounterfactualRecourseResponse:
    """Find minimal feasible counterfactual paths with fold uncertainty & approximation-risk diagnostics."""
    base_tx = req.transaction
    base_raw = base_tx.model_dump()
    base_score = engine.score(base_tx)

    locked = set(HARD_IMMUTABLE_FEATURES) | set(req.locked_features)
    if not req.allow_amount_reduction:
        locked.add("amount_usd")
    immutable_list = sorted(locked)

    if base_score.blended_probability < req.target_probability:
        return CounterfactualRecourseResponse(
            is_surrogate_simulation=True,
            simulation_notice=SYNTHETIC_RECOURSE_NOTICE,
            epistemic_warning=EPISTEMIC_COUNTERFACTUAL_WARNING,
            security_policy_enforced=SECURITY_POLICY_NOTICE,
            immutable_features=immutable_list,
            target_probability=req.target_probability,
            already_below_threshold=True,
            achieved=True,
            baseline=base_score,
            candidates=[],
        )

    options = _generate_valid_edits(base_raw, frozenset(locked), req.allow_amount_reduction)
    if not options:
        return CounterfactualRecourseResponse(
            is_surrogate_simulation=True,
            simulation_notice=SYNTHETIC_RECOURSE_NOTICE,
            epistemic_warning=EPISTEMIC_COUNTERFACTUAL_WARNING,
            security_policy_enforced=SECURITY_POLICY_NOTICE,
            immutable_features=immutable_list,
            target_probability=req.target_probability,
            already_below_threshold=False,
            achieved=False,
            baseline=base_score,
            candidates=[],
        )

    score_cache: Dict[Tuple[Tuple[str, Any], ...], Tuple[float, str]] = {}

    def _build_tx(edits: Tuple[_EditOption, ...]) -> Tuple[Tuple[Tuple[str, Any], ...], TransactionSimulationInput]:
        key = tuple(sorted((e.feature, e.to_value) for e in edits))
        mutated = dict(base_raw)
        for e in edits:
            mutated[e.feature] = e.to_value
        return key, TransactionSimulationInput(**mutated)

    def _eval_batch_edits(edits_list: List[Tuple[_EditOption, ...]]) -> List[Tuple[float, str, TransactionSimulationInput]]:
        keys_and_txs = [_build_tx(ed) for ed in edits_list]
        missing_idx = [i for i, (k, _) in enumerate(keys_and_txs) if k not in score_cache]
        if missing_idx:
            batch_txs = [keys_and_txs[i][1] for i in missing_idx]
            preds = _eval_fast_batch(engine, batch_txs)
            for idx_pos, pred in zip(missing_idx, preds):
                score_cache[keys_and_txs[idx_pos][0]] = pred
        return [(score_cache[k][0], score_cache[k][1], tx) for k, tx in keys_and_txs]

    # Depth-1 vectorized batch evaluation
    single_edits = [(opt,) for opt in options]
    single_preds = _eval_batch_edits(single_edits)
    single_results: List[Tuple[Tuple[_EditOption, ...], float, str, float]] = []
    for (opt,), (prob, tier, _) in zip(single_edits, single_preds):
        if base_score.blended_probability - prob > 1e-4:
            single_results.append(((opt,), prob, tier, opt.cost))

    single_results.sort(key=lambda r: (r[1], r[3]))
    beam_singles = [r[0][0] for r in single_results[:10]]
    all_evaluated: List[Tuple[Tuple[_EditOption, ...], float, str, float]] = list(single_results)
    seen_sets: set[Tuple[Tuple[str, Any], ...]] = {
        tuple(sorted((e.feature, e.to_value) for e in r[0])) for r in single_results
    }

    # Beam expansion up to max_changes using vectorized depth batches
    frontier = [r for r in single_results if r[1] >= req.target_probability][:7]
    for _depth in range(2, req.max_changes + 1):
        cand_edits: List[Tuple[_EditOption, ...]] = []
        cand_meta: List[Tuple[float, float]] = []
        for edits_so_far, prev_prob, _prev_tier, prev_cost in frontier:
            used_feats = {e.feature for e in edits_so_far}
            for opt in beam_singles:
                if opt.feature in used_feats:
                    continue
                new_edits = edits_so_far + (opt,)
                key = tuple(sorted((e.feature, e.to_value) for e in new_edits))
                if key in seen_sets:
                    continue
                seen_sets.add(key)
                cand_edits.append(new_edits)
                cand_meta.append((prev_prob, round(prev_cost + opt.cost, 4)))
        if not cand_edits:
            break
        batch_preds = _eval_batch_edits(cand_edits)
        next_frontier: List[Tuple[Tuple[_EditOption, ...], float, str, float]] = []
        for new_edits, (prev_prob, new_cost), (prob, tier, _) in zip(cand_edits, cand_meta, batch_preds):
            item = (new_edits, prob, tier, new_cost)
            all_evaluated.append(item)
            if prob < prev_prob - 1e-4:
                next_frontier.append(item)
        next_frontier.sort(key=lambda r: (r[1], r[3]))
        frontier = [r for r in next_frontier if r[1] >= req.target_probability][:6]
        if not frontier:
            break

    feasible = [r for r in all_evaluated if r[1] < req.target_probability]
    feasible.sort(key=lambda r: (len(r[0]), r[3], r[1]))

    achieved = len(feasible) > 0
    if achieved:
        chosen: List[Tuple[Tuple[_EditOption, ...], float, str, float]] = []
        used_first_feat: set[str] = set()
        for item in feasible:
            if item[0][0].feature not in used_first_feat:
                chosen.append(item)
                used_first_feat.add(item[0][0].feature)
            if len(chosen) >= 3:
                break
        if len(chosen) < 3:
            for item in feasible:
                if item not in chosen:
                    chosen.append(item)
                if len(chosen) >= 3:
                    break
    else:
        all_evaluated.sort(key=lambda r: (r[1], len(r[0]), r[3]))
        chosen = all_evaluated[:2]

    candidates: List[CounterfactualCandidate] = []
    for idx, (edits, _final_prob, _final_tier, total_cost) in enumerate(chosen, start=1):
        step_txs: List[TransactionSimulationInput] = []
        step_from_vals: List[str] = []
        cum_mutated = dict(base_raw)
        for e in edits:
            step_from_vals.append(str(cum_mutated[e.feature]))
            cum_mutated[e.feature] = e.to_value
            step_txs.append(TransactionSimulationInput(**cum_mutated))

        step_preds = _eval_fast_batch(engine, step_txs)
        step_changes: List[CounterfactualChange] = []
        for e, from_val, (step_prob, _step_tier) in zip(edits, step_from_vals, step_preds):
            step_changes.append(
                CounterfactualChange(
                    feature=e.feature,
                    from_value=from_val,
                    to_value=str(e.to_value),
                    step_blended_probability=round(float(step_prob), 6),
                    policy_category=e.policy_category,
                    action_rationale=e.rationale,
                )
            )

        remediated_tx = step_txs[-1]
        final_prob, final_tier = step_preds[-1]
        fold_std, fold_min, fold_max, folds_below = _eval_fold_stats(engine, remediated_tx, req.target_probability)
        disc_risk = discordance_lookup(float(final_prob), float(req.target_probability)) if discordance_lookup else None
        is_margin_safe = bool(
            final_prob < req.target_probability
            and folds_below == 5
            and (final_prob + 1.96 * fold_std) < req.target_probability
            and (disc_risk is None or disc_risk <= 5.0)
        )

        candidates.append(
            CounterfactualCandidate(
                rank=idx,
                n_changes=len(step_changes),
                normalized_cost=round(float(total_cost), 4),
                resulting_probability=round(float(final_prob), 6),
                probability_drop=round(float(base_score.blended_probability - final_prob), 6),
                resulting_tier=final_tier,
                crosses_target=bool(final_prob < req.target_probability),
                fold_std=fold_std,
                fold_min_prob=fold_min,
                fold_max_prob=fold_max,
                folds_below_target=folds_below,
                slot1_discordance_risk_pct=disc_risk,
                conservative_margin_safe=is_margin_safe,
                changes=step_changes,
                remediated_transaction=remediated_tx,
            )
        )

    return CounterfactualRecourseResponse(
        is_surrogate_simulation=True,
        simulation_notice=SYNTHETIC_RECOURSE_NOTICE,
        epistemic_warning=EPISTEMIC_COUNTERFACTUAL_WARNING,
        security_policy_enforced=SECURITY_POLICY_NOTICE,
        immutable_features=immutable_list,
        target_probability=req.target_probability,
        already_below_threshold=False,
        achieved=achieved,
        baseline=base_score,
        candidates=candidates,
    )
