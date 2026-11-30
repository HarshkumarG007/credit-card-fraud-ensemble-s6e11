"""NEXUS v2.1 Research Autopsy Normalizer: unifies heterogeneous experiment JSON reports into typed autopsy records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

EMPIRICAL_SEED_NOISE_FLOOR = 0.000073


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _add_record(
    rows: List[Dict[str, Any]],
    *,
    source_file: str,
    track_stage: str,
    experiment_name: str,
    hypothesis: str,
    change_summary: str,
    eval_scope: str,
    baseline_ref: str,
    baseline_auc: float,
    candidate_auc: float,
    metric_delta: float,
    candidate_logloss: float | None,
    n_cols: int | None,
    runtime_sec: float | None,
    linked_test_id: str,
    linked_discovery_id: str,
    decision: str,
    decision_cause: str,
    top_signals: Any,
) -> None:
    idx = len(rows) + 1
    rows.append(
        {
            "experiment_id": f"EXP-{idx:02d}",
            "source_file": source_file,
            "track_stage": track_stage,
            "experiment_name": experiment_name,
            "hypothesis": hypothesis,
            "change_summary": change_summary,
            "eval_scope": eval_scope,
            "baseline_ref": baseline_ref,
            "baseline_auc": round(float(baseline_auc), 6),
            "candidate_auc": round(float(candidate_auc), 6),
            "metric_delta": round(float(metric_delta), 6),
            "candidate_logloss": round(float(candidate_logloss), 6) if candidate_logloss is not None else None,
            "n_cols": int(n_cols) if n_cols is not None else None,
            "runtime_sec": round(float(runtime_sec), 2) if runtime_sec is not None else None,
            "linked_test_id": linked_test_id,
            "linked_discovery_id": linked_discovery_id,
            "decision": decision,
            "decision_cause": decision_cause,
            "top_signals_json": json.dumps(top_signals),
        }
    )


def build_experiments_autopsy_rows(rep_dir: Path) -> List[Dict[str, Any]]:
    """Parse all controlled ablation and exploratory probe JSON artifacts into unified typed autopsy records."""
    rows: List[Dict[str, Any]] = []

    # 1. Item-3 Cumulative Feature Engineering Group Ablations (reports/fe_ablation_results.json)
    fe_path = rep_dir / "fe_ablation_results.json"
    if fe_path.exists():
        fe_list: List[Dict[str, Any]] = _load_json(fe_path)
        fe_base = float(fe_list[0]["oof_auc"])
        fe_meta = {
            "raw_leaves5": (
                "Constrained tree depth (num_leaves=5) on raw 24 features establishes clean 5-fold baseline.",
                "Baseline",
                "Reference anchor (0.947318 OOF ROC-AUC); stronger than raw_leaves7 and raw_leaves11.",
                "DISC-08",
            ),
            "raw_leaves7": (
                "Increasing leaves from 5 to 7 captures higher-order fraud interactions on raw 24 columns.",
                "Rejected",
                "Negative delta (-0.000137 OOF): higher leaf variance overfits sparse synthetic cells.",
                "DISC-08",
            ),
            "raw_leaves11": (
                "Deepening trees to num_leaves=11 improves non-linear separation across interaction regimes.",
                "Rejected",
                "Clear degradation (-0.000412 OOF): confirms low effective interaction order of synthetic DGP.",
                "DISC-08",
            ),
            "+GroupA_ratios_cutoffs": (
                "Adding 24 domain ratio & threshold cutoff features (Group A) improves GBDT split efficiency.",
                "Rejected",
                "Harmful (-0.000157 OOF across 48 cols): manual ratios add collinear noise over dense splits.",
                "DISC-05",
            ),
            "+GroupB_risk_interactions": (
                "Adding 19 hand-crafted Group B flag/risk product terms captures multi-flag synergies.",
                "Rejected",
                "Worst FE delta (-0.000371 OOF): flag risk accumulates nearly additively in log-odds (Haldane GLMs).",
                "DISC-05",
            ),
            "+GroupC_within_cat_stats": (
                "Adding Group C within-category z-scores & percentile ranks reduces cross-category scale bias.",
                "Rejected",
                "Still below raw_leaves5 (-0.000239 OOF across 78 cols); synthetic conditional marginals stay weak.",
                "",
            ),
            "+GroupD_synth_residuals": (
                "Injecting Group D synthetic residual deviations amplifies localized fraud anomalies.",
                "Rejected",
                "No incremental gain (-0.000239 OOF across 81 cols); fails to recover above raw baseline.",
                "",
            ),
            "+GroupE1_freq": (
                "Value frequency encoding across numeric codebooks captures discrete pool rarity.",
                "Superseded",
                "Recovers toward baseline (-0.000025 OOF) relative to Groups A-D, but dilution from 91 cols remains.",
                "DISC-01",
            ),
            "+GroupE2_oof_woe_te": (
                "Strict fold-safe OOF WoE target encoding + frequency priors lifts 5-fold discrimination.",
                "Superseded",
                "Positive gain (+0.000127 OOF, 0.947445), superseded by pruning noisy Groups A-D.",
                "DISC-01",
            ),
            "raw+A+B+E2_no_CDE1": (
                "Keeping Group A+B alongside WoE TE outperforms Group E2 on raw features alone.",
                "Rejected",
                "Group A+B noise erases E2 gain (-0.000126 OOF vs raw_leaves5; -0.000267 vs raw+E2_only).",
                "DISC-05",
            ),
            "raw+E2_only": (
                "Pairing raw 24 features with strict fold-safe Group E2 WoE/TE alone achieves clean lift.",
                "Adopted",
                "Best compact FE gain (+0.000141 OOF -> 0.947458 across 38 cols); motivated pruned View C/D.",
                "DISC-01",
            ),
        }
        for item in fe_list:
            name = str(item["name"])
            auc = float(item["oof_auc"])
            hyp, dec, cause, disc = fe_meta.get(
                name,
                (
                    f"Evaluate FE block '{name}' on 5-fold stratified CV.",
                    "Adopted" if auc > fe_base else "Rejected",
                    "Evaluated cumulatively under locked 5-fold CV.",
                    "",
                ),
            )
            _add_record(
                rows,
                source_file="fe_ablation_results.json",
                track_stage="FE Group Ablation",
                experiment_name=name,
                hypothesis=hyp,
                change_summary=f"{item['n_cols']} total features ({item['n_cols'] - 24:+d} vs raw 24)",
                eval_scope="5fold_oof",
                baseline_ref="raw_leaves5",
                baseline_auc=fe_base,
                candidate_auc=auc,
                metric_delta=auc - fe_base,
                candidate_logloss=None,
                n_cols=item.get("n_cols"),
                runtime_sec=item.get("time_s"),
                linked_test_id="ST-09" if "GroupB" in name or "A+B" in name else "",
                linked_discovery_id=disc,
                decision=dec,
                decision_cause=cause,
                top_signals={"fold_aucs": item.get("fold_aucs", [])},
            )

    # 2. Item-4 Structural Capacity & Histogram Resolution Ablations (reports/item4_ablation_results.json)
    i4_path = rep_dir / "item4_ablation_results.json"
    anchor_path = rep_dir / "anchor_lgb_metrics.json"
    if i4_path.exists():
        i4_list: List[Dict[str, Any]] = _load_json(i4_path)
        anchor_auc = float(_load_json(anchor_path)["oof_auc"]) if anchor_path.exists() else 0.947509
        for item in i4_list:
            name = str(item["name"])
            auc = float(item["oof_auc"])
            delta = float(item["delta_vs_anchor"])
            if name == "raw_L4_b1024_cs045":
                dec = "Adopted"
                cause = "Highest structural lift (+0.000553 OOF -> 0.948062): max_bin=1024 prevents quantized codebook boundaries from merging."
                disc = "DISC-01"
            elif name == "raw_L2_b1024_cs05":
                dec = "Rejected"
                cause = "Pure depth-1 stumps (num_leaves=2) underfit pairwise conditional splits (-0.000346 OOF)."
                disc = "DISC-05"
            elif delta < 0:
                dec = "Rejected"
                cause = f"Trails locked anchor by {delta:+.6f} OOF ({item['max_bin']} bins, num_leaves={item['num_leaves']})."
                disc = ""
            else:
                dec = "Superseded"
                cause = f"Strong positive lift ({delta:+.6f} OOF), surpassed by raw_L4_b1024_cs045."
                disc = "DISC-01"
            _add_record(
                rows,
                source_file="item4_ablation_results.json",
                track_stage="Tree Capacity & Histogram Resolution",
                experiment_name=name,
                hypothesis=f"Fine histogram splitting (max_bin={item['max_bin']}, num_leaves={item['num_leaves']}, colsample={item['colsample_bytree']}) on '{item['variant']}' improves codebook boundary splits.",
                change_summary=f"variant={item['variant']}, max_bin={item['max_bin']}, num_leaves={item['num_leaves']}, colsample={item['colsample_bytree']}",
                eval_scope="5fold_oof",
                baseline_ref="lgb_raw_e2_leaves5",
                baseline_auc=anchor_auc,
                candidate_auc=auc,
                metric_delta=delta,
                candidate_logloss=item.get("oof_logloss"),
                n_cols=item.get("n_cols"),
                runtime_sec=item.get("time_s"),
                linked_test_id="",
                linked_discovery_id=disc,
                decision=dec,
                decision_cause=cause,
                top_signals={"best_iters": item.get("best_iters", []), "fold_aucs": item.get("fold_aucs", [])},
            )

    # 3. Original-Data Append Rejection & Zero-Shot Oracle Transfer (reports/orig_oracle_ablation.json & orig_oracle_v2_metrics.json)
    orig1_path = rep_dir / "orig_oracle_ablation.json"
    if orig1_path.exists():
        o1 = _load_json(orig1_path)
        item4_ref = float(o1["aug_ablation_oof_auc"]) - float(o1["aug_ablation_delta_vs_item4"])
        _add_record(
            rows,
            source_file="orig_oracle_ablation.json",
            track_stage="Original-vs-Synthetic DGP Audit",
            experiment_name="aug_orig_20k_append",
            hypothesis="Appending 20,000 external original transactions directly inside training folds boosts 5-fold competition CV.",
            change_summary="+20,000 original rows appended inside training folds (fraud rate 1.695%)",
            eval_scope="5fold_oof",
            baseline_ref="raw_L4_b1024_cs045",
            baseline_auc=item4_ref,
            candidate_auc=float(o1["aug_ablation_oof_auc"]),
            metric_delta=float(o1["aug_ablation_delta_vs_item4"]),
            candidate_logloss=o1.get("aug_ablation_logloss"),
            n_cols=24,
            runtime_sec=o1.get("runtime_sec"),
            linked_test_id="ST-08",
            linked_discovery_id="DISC-03",
            decision="Rejected",
            decision_cause="Appending raw original rows degraded OOF by -0.000220 due to copula Frobenius divergence (0.22047) and balance-bin target shift.",
            top_signals={"aug_fold_aucs": o1.get("aug_fold_aucs", []), "keep_orig_train_aug": o1.get("keep_orig_train_aug")},
        )
        _add_record(
            rows,
            source_file="orig_oracle_ablation.json",
            track_stage="Original-vs-Synthetic DGP Audit",
            experiment_name="orig_oracle_v1_zero_shot_transfer",
            hypothesis="An ensemble trained solely on the 20,000 original dataset transfers strong cross-domain fraud ranking onto competition train.",
            change_summary="Zero-shot LGB+CatBoost oracle trained on 20k original dataset -> evaluated on 699,960 comp rows",
            eval_scope="cross_domain_transfer",
            baseline_ref="random_chance_0.50",
            baseline_auc=float(o1["oracle_blend_orig_auc"]),
            candidate_auc=float(o1["oracle_blend_comp_train_auc"]),
            metric_delta=float(o1["oracle_blend_comp_train_auc"]) - float(o1["oracle_blend_orig_auc"]),
            candidate_logloss=None,
            n_cols=24,
            runtime_sec=o1.get("runtime_sec"),
            linked_test_id="ST-08",
            linked_discovery_id="DISC-03",
            decision="Adopted",
            decision_cause="Cross-domain zero-shot meta-logit transfers 0.933442 AUC on competition train without contamination (used as prior feature, not raw row append).",
            top_signals={
                "oracle_lgb_orig_auc": o1.get("oracle_lgb_orig_auc"),
                "oracle_lgb_comp_train_auc": o1.get("oracle_lgb_comp_train_auc"),
                "oracle_cat_comp_train_auc": o1.get("oracle_cat_comp_train_auc"),
            },
        )

    orig2_path = rep_dir / "orig_oracle_v2_metrics.json"
    if orig2_path.exists():
        o2 = _load_json(orig2_path)
        v1_ref = float(o2["v1_comp_blend_auc_ref"])
        for key, label, dec, cause in [
            ("orig_lgb_stump", "Orig Stump LGB Transfer", "Adopted", "Stump LightGBM transfers cleanest across DGP shift (+0.000347 -> 0.933789 comp AUC)."),
            ("orig_cat_d2", "Orig CatBoost d2 Transfer", "Superseded", "Depth-2 CatBoost transfers well (0.932100) but trails LGB stump on shifted continuous tails."),
            ("orig_spline_gam", "Orig Spline-GAM Transfer", "Failed alternative", "Unregularized B-spline knots extrapolate poorly under domain shift (-0.010094 vs v1 oracle)."),
            ("orig_v2_blend", "Orig v2 Combined Blend Transfer", "Rejected", "Blending weak Spline-GAM pulls overall zero-shot transfer below v1 (-0.000530)."),
        ]:
            blk = o2[key]
            _add_record(
                rows,
                source_file="orig_oracle_v2_metrics.json",
                track_stage="Original-vs-Synthetic DGP Audit",
                experiment_name=f"{key}_transfer",
                hypothesis=f"Test zero-shot cross-domain transfer stability for {label}.",
                change_summary=label,
                eval_scope="cross_domain_transfer",
                baseline_ref="orig_oracle_v1_blend",
                baseline_auc=v1_ref,
                candidate_auc=float(blk["comp_transfer_auc"]),
                metric_delta=float(blk["delta_vs_v1"]),
                candidate_logloss=None,
                n_cols=24,
                runtime_sec=o2.get("runtime_sec"),
                linked_test_id="ST-08",
                linked_discovery_id="DISC-03",
                decision=dec,
                decision_cause=cause,
                top_signals={"orig_auc": blk.get("orig_auc")},
            )

    # 4. Fold-0 Breakthrough Signal Probes (reports/fold0_breakthrough_probe.json)
    f0_path = rep_dir / "fold0_breakthrough_probe.json"
    if f0_path.exists():
        f0_list: List[Dict[str, Any]] = _load_json(f0_path)
        f0_base = float(f0_list[0]["fold0_auc"])
        f0_notes = {
            "Base_ViewC_lgb_vc": ("Baseline View-C LightGBM Fold-0 reference before experimental signal blocks.", "Baseline", "Fold-0 reference (0.946768) for isolated signal blocks.", ""),
            "Block_A_ID_RowOrder": ("Row order & ID lag/lead differences encode sequential burst fraud.", "Rejected", "Negative delta (-0.000110): confirms competition row IDs carry pure random permutation noise.", "DISC-02"),
            "Block_B_Orig_kNN_Exact": ("Exact-match kNN density log-ratios from 20k original rows isolate synthetic fraud neighborhoods.", "Rejected", "Strongest harmful overfitting trap (-0.000340) despite 9.03% in-tree split share.", "DISC-03"),
            "Block_C_PseudoFingerprints": ("Pseudo-entity fingerprinting across age/category/channel isolates repeat fraudsters.", "Rejected", "Degrades Fold-0 AUC (-0.000152) because transactions lack persistent entity IDs.", "DISC-07"),
            "Block_D_3Way_4Way_TE": ("3-way and 4-way target encodings uncover hidden multi-feature fraud pockets.", "Rejected", "Severe sparsity overfitting (-0.000363) despite attracting high in-sample gain.", "DISC-05"),
            "Block_E_Kinematic_Ratios": ("Kinematic ratio constructs (impossible travel speed, CVV-risk products) aid tree splits.", "Rejected", "Negative delta (-0.000208): redundant with axis-aligned tree splits on base risk variables.", "DISC-05"),
        }
        for item in f0_list:
            blk = str(item["block"])
            hyp, dec, cause, disc = f0_notes.get(blk, (f"Probe {blk} on Fold-0.", "Rejected", "Negative Fold-0 delta.", ""))
            _add_record(
                rows,
                source_file="fold0_breakthrough_probe.json",
                track_stage="Fold-0 Exploratory Signal Probes",
                experiment_name=blk,
                hypothesis=hyp,
                change_summary=f"+{item['added_cols']} candidate columns on Fold-0 View-C",
                eval_scope="fold0_probe",
                baseline_ref="Base_ViewC_lgb_vc",
                baseline_auc=f0_base,
                candidate_auc=float(item["fold0_auc"]),
                metric_delta=float(item["delta_vs_base"]),
                candidate_logloss=item.get("fold0_logloss"),
                n_cols=item.get("added_cols"),
                runtime_sec=item.get("time_s"),
                linked_test_id="ST-02" if "RowOrder" in blk else "",
                linked_discovery_id=disc,
                decision=dec,
                decision_cause=cause,
                top_signals={"top_added_gain_pct": item.get("top_added_gain_pct", []), "best_iter": item.get("best_iter")},
            )

    # 5. Structural Breakthrough Probe (reports/structural_breakthrough_probe.json)
    sb_path = rep_dir / "structural_breakthrough_probe.json"
    if sb_path.exists():
        sb = _load_json(sb_path)
        s_ohe = sb["sparse_ohe_lr"]
        _add_record(
            rows,
            source_file="structural_breakthrough_probe.json",
            track_stage="Linear & Structural Architecture Probes",
            experiment_name="sparse_ohe_lr",
            hypothesis="Pure sparse One-Hot logistic regression over finite codebooks can match or rival tree ensembles cleanly.",
            change_summary=f"Linear L2 logistic regression on sparse OHE codebooks (best_c={s_ohe['best_c']}, crosses={s_ohe['use_crosses']})",
            eval_scope="5fold_oof",
            baseline_ref="baseline_lgb_raw24",
            baseline_auc=0.945729,
            candidate_auc=float(s_ohe["full_oof_auc"]),
            metric_delta=float(s_ohe["full_oof_auc"]) - 0.945729,
            candidate_logloss=s_ohe.get("full_oof_logloss"),
            n_cols=None,
            runtime_sec=None,
            linked_test_id="",
            linked_discovery_id="DISC-01",
            decision="Failed alternative",
            decision_cause="Standalone sparse OHE LR reaches 0.937965 OOF (-776 bps vs raw LGB baseline) and was excluded from OOF pool (saved_to_oof=false).",
            top_signals={"fold0_c_sweep": s_ohe.get("fold0_c_sweep", {}), "collision_audit": sb.get("collision_audit", {})},
        )
        vd_f0_ref = 0.947597
        for key, hyp, dec, cause in [
            (
                "lgb_vd_plus_sparse_ohe_logit",
                "Stacking out-of-fold sparse OHE logit inside LightGBM View-D sharpens additive probability estimates.",
                "Rejected",
                "Hurts Fold-0 View-D by -0.000327; sparse linear logit leaks early greedy splits away from B-spline/GBDT diversity.",
            ),
            (
                "lgb_vd_plus_density_ratio",
                "Adding 9 density-ratio features stabilizes tail calibration on rare codebook values.",
                "Rejected",
                "Slight negative Fold-0 delta (-0.000058); high-smoothing View-D TE already captures empirical density.",
            ),
        ]:
            blk = sb[key]
            _add_record(
                rows,
                source_file="structural_breakthrough_probe.json",
                track_stage="Linear & Structural Architecture Probes",
                experiment_name=blk["label"],
                hypothesis=hyp,
                change_summary=f"{blk['cols']} cols, num_leaves={blk['num_leaves']}",
                eval_scope="fold0_probe",
                baseline_ref="lgb_vd_L4_ref",
                baseline_auc=vd_f0_ref,
                candidate_auc=float(blk["fold0_auc"]),
                metric_delta=float(blk["delta_vs_vd"]),
                candidate_logloss=blk.get("logloss"),
                n_cols=blk.get("cols"),
                runtime_sec=blk.get("time_s"),
                linked_test_id="",
                linked_discovery_id="DISC-08",
                decision=dec,
                decision_cause=cause,
                top_signals={"best_iter": blk.get("best_iter")},
            )

        for sw in sb.get("view_d_leaves_sweep", []):
            delta = float(sw["delta_vs_vd"])
            nl = int(sw["num_leaves"])
            if sw["label"] == "lgb_vd_L4_ref":
                dec, cause = "Baseline", "Locked View-D L4 reference (0.947597 Fold-0)."
            elif sw["label"] == "lgb_vd_L3":
                dec, cause = "Adopted", "Leaf-3 shallow constraint yields +0.000185 Fold-0 lift (motivated full 5-fold lgb_L3_vd)."
            else:
                dec, cause = "Rejected", f"Leaf budget num_leaves={nl} degrades Fold-0 View-D ({delta:+.6f})."
            _add_record(
                rows,
                source_file="structural_breakthrough_probe.json",
                track_stage="Linear & Structural Architecture Probes",
                experiment_name=str(sw["label"]),
                hypothesis=f"Evaluate LightGBM View-D complexity at num_leaves={nl}.",
                change_summary=f"View-D 134 cols, num_leaves={nl}",
                eval_scope="fold0_probe",
                baseline_ref="lgb_vd_L4_ref",
                baseline_auc=vd_f0_ref,
                candidate_auc=float(sw["fold0_auc"]),
                metric_delta=delta,
                candidate_logloss=sw.get("logloss"),
                n_cols=sw.get("cols"),
                runtime_sec=sw.get("time_s"),
                linked_test_id="",
                linked_discovery_id="DISC-08",
                decision=dec,
                decision_cause=cause,
                top_signals={"best_iter": sw.get("best_iter")},
            )

    # 6. Exact Numerical Codebook TE + Fold-0 View-D Tuning (view_d_fold0_tuning.json & error_and_exact_te_probe.json)
    et_path = rep_dir / "error_and_exact_te_probe.json"
    if et_path.exists():
        et = _load_json(et_path)
        ex = et["exact_num_te_probe"]
        _add_record(
            rows,
            source_file="error_and_exact_te_probe.json",
            track_stage="Codebook Exact-Value TE Discovery",
            experiment_name=str(ex["block"]),
            hypothesis="Treating finite-codebook numeric columns as categorical keys inside fold-safe TE unlocks +0.0007+ lift.",
            change_summary=f"+{ex['added_cols']} exact numerical codebook TE + freq features",
            eval_scope="fold0_probe",
            baseline_ref="Base_ViewC_lgb_vc",
            baseline_auc=float(ex["base_fold0_ref"]),
            candidate_auc=float(ex["fold0_auc"]),
            metric_delta=float(ex["delta_vs_base"]),
            candidate_logloss=ex.get("fold0_logloss"),
            n_cols=ex.get("added_cols"),
            runtime_sec=ex.get("time_s"),
            linked_test_id="ST-05",
            linked_discovery_id="DISC-01",
            decision="Adopted",
            decision_cause="Breakthrough Fold-0 gain (+0.000775 AUC -> 0.947543) from discrete codebook modes like customer_age==70 and merchant_risk_score spikes.",
            top_signals={"top_added_gain_pct": ex.get("top_added_gain_pct", []), "best_iter": ex.get("best_iter")},
        )

    vd_path = rep_dir / "view_d_fold0_tuning.json"
    if vd_path.exists():
        vd = _load_json(vd_path)
        lgb_ref = float(vd["lgb_vc_fold0_ref"])
        win_lbl = str(vd["selected_view_d_spec"]["winning_lgb_label"])
        for blk in vd["lgb_results"]:
            lbl = str(blk["block"])
            delta = float(blk["delta_vs_vc"])
            dec = "Adopted" if lbl == win_lbl else ("Superseded" if delta > 0 else "Rejected")
            cause = (
                "Selected optimal smoothing m=10.0 (+0.000829 Fold-0 over View-C) across 9 high-overlap >50% codebook numerics."
                if dec == "Adopted"
                else f"Fold-0 delta {delta:+.6f} vs View-C; eclipsed by VD_m10_only."
            )
            _add_record(
                rows,
                source_file="view_d_fold0_tuning.json",
                track_stage="View-D Exact TE Smoothing & Orig Gate",
                experiment_name=lbl,
                hypothesis=f"Optimize Bayesian m-smoothing prior and orig-data mixing on high-overlap codebooks ({lbl}).",
                change_summary=f"+{blk['added_cols']} View-D exact-TE columns",
                eval_scope="fold0_probe",
                baseline_ref="lgb_vc_fold0_ref",
                baseline_auc=lgb_ref,
                candidate_auc=float(blk["fold0_auc"]),
                metric_delta=delta,
                candidate_logloss=blk.get("fold0_logloss"),
                n_cols=blk.get("added_cols"),
                runtime_sec=blk.get("time_s"),
                linked_test_id="",
                linked_discovery_id="DISC-01",
                decision=dec,
                decision_cause=cause,
                top_signals={"top_added_gain_pct": blk.get("top_added_gain_pct", []), "best_iter": blk.get("best_iter")},
            )

        cat_ref = float(vd["cat_vc_fold0_ref"])
        for cblk in vd["cat_results"]:
            name = str(cblk["model"])
            delta = float(cblk["delta_vs_cat_vc"])
            dec = "Adopted" if not bool(cblk["float_str_cats"]) and delta > 0 else "Rejected"
            cause = (
                "Depth-4 CatBoost with numeric View-D TEs only (+0.001076 Fold-0)."
                if dec == "Adopted"
                else f"Converting floats to raw string cats triggered rapid overfitting (best_iter={cblk['best_iter']}, delta={delta:+.6f})."
            )
            _add_record(
                rows,
                source_file="view_d_fold0_tuning.json",
                track_stage="View-D Exact TE Smoothing & Orig Gate",
                experiment_name=name,
                hypothesis="Evaluate string-hashed categorical numerics inside native ordered CatBoost target statistics.",
                change_summary=f"depth={cblk['depth']}, float_str_cats={cblk['float_str_cats']}, n_cats={cblk['n_cats']}",
                eval_scope="fold0_probe",
                baseline_ref="cat_vc_fold0_ref",
                baseline_auc=cat_ref,
                candidate_auc=float(cblk["fold0_auc"]),
                metric_delta=delta,
                candidate_logloss=cblk.get("fold0_logloss"),
                n_cols=None,
                runtime_sec=cblk.get("time_s"),
                linked_test_id="",
                linked_discovery_id="DISC-08",
                decision=dec,
                decision_cause=cause,
                top_signals={"best_iter": cblk.get("best_iter")},
            )

    # 7. View-D+ Codebook x Flag TE2 & Spline-GAM Knots/Interactions (reports/view_d_plus_probe.json)
    vdp_path = rep_dir / "view_d_plus_probe.json"
    if vdp_path.exists():
        vdp = _load_json(vdp_path)
        lgb_vd_ref = float(vdp["lgb_vd_f0_ref"])
        spl_vd_ref = float(vdp["spline_vd_f0_ref"])
        for k, hyp, dec, cause in [
            ("block1", "Discretized frequency & View-D+ codebook counts refine LightGBM probability tails.", "Superseded", "Small Fold-0 lift (+0.000025); retained inside View-D+ diversity pool."),
            ("block2", "2-way Codebook x Binary-Flag target encoding pairs sharpen multi-flag fraud pockets.", "Rejected", "Negative Fold-0 delta (-0.000276): high-cardinality conditional flag TEs overfit sparse fraud strata."),
            ("block1_plus_2", "Combining View-D+ frequency counts with Codebook x Flag TE2 yields additive synergy.", "Rejected", "Compounded overfitting (-0.000386 Fold-0 vs View-D); TE2 block rejected."),
        ]:
            blk = vdp[k]
            _add_record(
                rows,
                source_file="view_d_plus_probe.json",
                track_stage="View-D+ Interactions & Spline Tuning",
                experiment_name=str(blk["label"]),
                hypothesis=hyp,
                change_summary=f"+{blk['added_cols']} View-D+ probe columns",
                eval_scope="fold0_probe",
                baseline_ref="lgb_vd_f0_ref",
                baseline_auc=lgb_vd_ref,
                candidate_auc=float(blk["fold0_auc"]),
                metric_delta=float(blk["delta_vs_vd"]),
                candidate_logloss=blk.get("fold0_logloss"),
                n_cols=blk.get("added_cols"),
                runtime_sec=blk.get("time_s"),
                linked_test_id="",
                linked_discovery_id="DISC-05" if "block2" in k else "",
                decision=dec,
                decision_cause=cause,
                top_signals={"top_new_gain_pct": blk.get("top_new_gain_pct", [])},
            )
        for sw in vdp.get("block3_spline", []):
            delta = float(sw["delta_vs_spline_vd"])
            lbl = f"spline_k{sw['n_knots']}_C{sw['C']}_prod{int(bool(sw['pairwise_prod']))}"
            dec = "Adopted" if delta >= 0.00021 else ("Superseded" if delta > 0 else "Rejected")
            cause = (
                f"Expanded C / pairwise log-odds spline boost ({delta:+.6f} Fold-0 -> inspired spline_gam_vd_v2)."
                if delta > 0
                else f"Excess spline knots without regularization hurt Fold-0 ({delta:+.6f})."
            )
            _add_record(
                rows,
                source_file="view_d_plus_probe.json",
                track_stage="View-D+ Interactions & Spline Tuning",
                experiment_name=lbl,
                hypothesis="Tune B-spline knot density, L2 regularization C, and pairwise flag products in generalized additive LR.",
                change_summary=f"n_knots={sw['n_knots']}, C={sw['C']}, pairwise_prod={sw['pairwise_prod']}, dim={sw['dim']}",
                eval_scope="fold0_probe",
                baseline_ref="spline_vd_f0_ref",
                baseline_auc=spl_vd_ref,
                candidate_auc=float(sw["fold0_auc"]),
                metric_delta=delta,
                candidate_logloss=sw.get("logloss"),
                n_cols=sw.get("dim"),
                runtime_sec=sw.get("time_s"),
                linked_test_id="",
                linked_discovery_id="DISC-08",
                decision=dec,
                decision_cause=cause,
                top_signals={"dim": sw["dim"], "pairwise_prod": sw["pairwise_prod"]},
            )

    return rows


def build_error_subgroups_audit(rep_dir: Path) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Extract residual logloss summary and top-20 high-error subgroup buckets from error_and_exact_te_probe.json."""
    et_path = rep_dir / "error_and_exact_te_probe.json"
    if not et_path.exists():
        return {}, []
    ra = _load_json(et_path)["residual_audit"]
    summary = {
        "overall_mean_ll": round(float(ra["overall_mean_ll"]), 6),
        "pos_mean_ll": round(float(ra["pos_mean_ll"]), 6),
        "neg_mean_ll": round(float(ra["neg_mean_ll"]), 6),
        "pos_loss_share_pct": round(float(ra["pos_loss_share_pct"]), 3),
    }
    buckets: List[Dict[str, Any]] = []
    for idx, row in enumerate(ra.get("top_20_error_subgroups", []), start=1):
        buckets.append(
            {
                "rank": idx,
                "feature": str(row["feature"]),
                "bucket": str(row["bucket"]),
                "n": int(row["n"]),
                "fraud_rate": round(float(row["fraud_rate"]), 6),
                "mean_pred": round(float(row["mean_pred"]), 6),
                "mean_ll": round(float(row["mean_ll"]), 6),
                "loss_sum": round(float(row["loss_sum"]), 4),
                "loss_ratio_vs_global": round(float(row["loss_ratio_vs_global"]), 4),
                "loss_share_pct": round(float(row["loss_share_pct"]), 4),
            }
        )
    return summary, buckets


def _resolve_model_oof_file(oof_dir: Path, key: str) -> Path:
    """Resolve candidate/baseline key to existing read-only OOF .npy array."""
    if key == "baseline_lgb":
        return oof_dir / "baseline_lgb_oof.npy"
    return oof_dir / f"oof_{key}.npy"


def build_experiment_statistical_audit(
    rep_dir: Path,
    oof_dir: Path,
    data_dir: Path,
) -> Dict[str, Any]:
    """Audit 5-fold progression pairs with paired t-tests, 95% CIs, BH-FDR, and noise-floor classification."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    from evaluate_imbalanced import reconstruct_slot1_oof
    from research.stats_helpers import benjamini_hochberg, paired_fold_delta_summary
    from utils import SEED, get_cv_splits

    train = pd.read_csv(data_dir / "train.csv", usecols=["id", "is_fraud"])
    y = train["is_fraud"].astype(np.int32).values
    splits = get_cv_splits(y)

    pairs = [
        ("E01_Shallow_Tuning", "lgb_L4_b1024", "baseline_lgb", "Track 0-1", "Raw tuned L4 b1024 vs starter baseline"),
        ("E02_ViewB_Features", "lgb_view_b", "lgb_L4_b1024", "View B", "View B oracle+quantiles vs tuned raw L4"),
        ("E03_ViewC_Features", "lgb_vc", "lgb_view_b", "View C", "View C pruned+groupby vs View B"),
        ("E04_ViewD_CodebookTE", "lgb_vd", "lgb_vc", "View D", "View D exact codebook TE (m=10) vs View C"),
        ("E05_ViewDPlus_Ablation", "lgb_vdp", "lgb_vd", "View D+", "View D+ extra counts vs View D on LightGBM"),
        ("E06_ViewE_LGB_Transfer", "lgb_ve", "lgb_vd", "View E", "View E orig v2 + 2-way TE vs View D on LightGBM"),
        ("E07_LGB_3Seed_Bag", "lgb_vd_3seed", "lgb_vd", "Multi-Seed", "3-seed logit bag vs single seed LightGBM View D"),
        ("E08_XGB_ViewD_3Seed", "xgb_vd_3seed", "xgb_lg4_vc", "Multi-Seed", "XGBoost View D 3-seed vs View C"),
        ("E09_Cat_ViewD_3Seed", "cat_vd_3seed", "cat_vc", "Multi-Seed", "CatBoost View D 3-seed vs View C"),
        ("E10_Cat_ViewE_vs_ViewD", "cat_ve_3seed", "cat_vd_3seed", "View E", "CatBoost View E 3-seed vs View D 3-seed"),
        ("E11_SplineGAM_Upgrade", "spline_gam_vd_v2", "spline_gam", "Spline-GAM", "Spline-GAM View D v2 vs raw Spline-GAM"),
        ("E12_Spline_ViewE", "spline_gam_ve", "spline_gam_vd_v2", "View E", "Spline-GAM View E vs View D v2"),
        ("E13_TabM_PLE_vs_PLR", "tabm_ple", "tabm_plr", "TabM", "TabM piecewise-linear PLE vs PLR"),
        ("E14_EntityResMLP_ViewE", "nn_emb_ve", "nn", "Neural", "EntityGatedResMLP View E + Brent vs raw MLP"),
        ("E15_Slot1_Stacking", "Slot1_Ensemble", "lgb_vd_3seed", "Stacking", "Slot 1 Rank-Logit (39 models) vs lgb_vd_3seed"),
    ]

    slot1_oof = reconstruct_slot1_oof(y, splits)
    oof_cache: Dict[str, np.ndarray] = {"Slot1_Ensemble": slot1_oof}

    def _get_oof(name: str) -> np.ndarray:
        if name not in oof_cache:
            oof_cache[name] = np.load(_resolve_model_oof_file(oof_dir, name)).astype(np.float64)
        return oof_cache[name]

    records: List[Dict[str, Any]] = []
    p_values: List[float] = []
    for pair_id, cand, base, stage, desc in pairs:
        p_c = _get_oof(cand)
        p_b = _get_oof(base)
        c_folds = [float(roc_auc_score(y[va], p_c[va])) for _, va in splits]
        b_folds = [float(roc_auc_score(y[va], p_b[va])) for _, va in splits]
        stats = paired_fold_delta_summary(c_folds, b_folds, seed=SEED)
        full_delta = float(roc_auc_score(y, p_c)) - float(roc_auc_score(y, p_b))
        p_values.append(stats["p_value"])
        records.append(
            {
                "comparison_id": pair_id,
                "stage": stage,
                "candidate": cand,
                "baseline": base,
                "description": desc,
                "full_oof_delta_auc": round(full_delta, 6),
                "mean_fold_delta_auc": round(stats["mean_delta"], 6),
                "std_fold_delta_auc": round(stats["std_delta"], 6),
                "fold_wins": f"{stats['wins']}/{stats['n_folds']}",
                "t_stat": round(stats["t_stat"], 4),
                "p_value": stats["p_value"],
                "t_ci_95": [round(x, 6) for x in stats["t_ci_95"]],
                "boot_ci_95": [round(x, 6) for x in stats["boot_ci_95"]],
                "exceeds_seed_noise_floor": abs(stats["mean_delta"]) >= EMPIRICAL_SEED_NOISE_FLOOR,
            }
        )

    q_values = benjamini_hochberg(p_values)
    for rec, qv in zip(records, q_values):
        rec["fdr_q_value"] = qv
        rec["fdr_significant_05"] = bool(qv < 0.05)

    autopsy_rows = build_experiments_autopsy_rows(rep_dir)
    scope_breakdown: Dict[str, int] = {}
    for r in autopsy_rows:
        sc = str(r["eval_scope"])
        scope_breakdown[sc] = scope_breakdown.get(sc, 0) + 1

    payload = {
        "audit_version": "2.2-M6",
        "empirical_seed_noise_floor_ref": EMPIRICAL_SEED_NOISE_FLOOR,
        "noise_floor_limitation": (
            "epsilon=0.000073 represents observed View-C 3-seed std across LGB/XGB/Cat, NOT a formal hypothesis-test threshold. "
            "Paired fold t-tests, 95% Student-t/bootstrap CIs, and Benjamini-Hochberg FDR are reported below across 15 progression comparisons, "
            "while single-fold Fold-0 probes remain explicitly classified as non-confirmatory."
        ),
        "autopsy_eval_scope_counts": scope_breakdown,
        "fold0_exploratory_disclaimer": (
            f"{scope_breakdown.get('fold0_probe', 0)} Fold-0 probes in experiments_autopsy are single-split screening checks only "
            "(no cross-fold variance or FDR validity claimed)."
        ),
        "fdr_method": "Benjamini-Hochberg",
        "n_paired_comparisons": len(records),
        "comparisons": records,
    }
    out_path = rep_dir / "experiment_statistical_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[M6 ML-04 Audit] Evaluated {len(records)} 5-fold progression pairs with BH-FDR & 95% CIs -> {out_path}", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NEXUS Experiment Autopsy & M6 Statistical Uncertainty Audit")
    parser.add_argument("--audit-uncertainty", action="store_true", help="Write reports/experiment_statistical_audit.json")
    args = parser.parse_args()
    if args.audit_uncertainty:
        import sys
        _SRC = Path(__file__).resolve().parent.parent
        if str(_SRC) not in sys.path:
            sys.path.insert(0, str(_SRC))
        from utils import DATA_DIR, OOF_DIR, REP_DIR
        build_experiment_statistical_audit(REP_DIR, OOF_DIR, DATA_DIR)
