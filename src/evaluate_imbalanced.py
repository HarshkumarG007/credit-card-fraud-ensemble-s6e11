import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import numpy as np
import pandas as pd
import math
from scipy.special import logit
from scipy.stats import rankdata, t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from research.stats_helpers import calibration_profile, paired_fold_delta_summary
from utils import DATA_DIR, OOF_DIR, REP_DIR, SEED, get_cv_splits

warnings.filterwarnings("ignore")


def evaluate_binary_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    base_rate: float,
    inclusive: bool = True,
) -> dict:
    """Compute Precision, Recall, F1, alert count, lift, and confusion matrix at one threshold."""
    preds = (y_score >= threshold) if inclusive else (y_score > threshold)
    preds_i = preds.astype(np.int32)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, preds_i, labels=[0, 1]).ravel()]
    alert_count = tp + fp
    pos_count = tp + fn
    prec = float(tp / alert_count) if alert_count > 0 else 0.0
    rec = float(tp / pos_count) if pos_count > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    lift = float(prec / base_rate) if base_rate > 0.0 else 0.0
    return {
        "threshold": float(threshold),
        "alert_count": alert_count,
        "alert_rate_pct": round(100.0 * alert_count / len(y_true), 4),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "lift_vs_prior": lift,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_imbalanced_predictions(
    name: str, y_true: np.ndarray, y_score: np.ndarray
) -> dict:
    """Compute ROC-AUC, PR-AUC, Brier Score, LogLoss, and Top-K% / F1-optimal operating metrics."""
    y_f = y_true.astype(np.int32)
    p = np.clip(y_score.astype(np.float64), 1e-15, 1.0 - 1e-15)
    base_rate = float(y_f.mean())

    roc_auc = float(roc_auc_score(y_f, p))
    pr_auc = float(average_precision_score(y_f, p))
    brier = float(brier_score_loss(y_f, p))
    ll = float(log_loss(y_f, p))

    # F1-optimal operating point over PR curve thresholds
    prec_arr, rec_arr, thr_arr = precision_recall_curve(y_f, p)
    denom = prec_arr[:-1] + rec_arr[:-1]
    f1_arr = np.where(denom > 0.0, 2.0 * prec_arr[:-1] * rec_arr[:-1] / np.maximum(denom, 1e-12), 0.0)
    best_f1_idx = int(np.argmax(f1_arr))
    f1_opt_thr = float(thr_arr[best_f1_idx])

    thresholds = {}
    n = len(y_f)
    for label, frac in [("top_1_pct", 0.01), ("top_2_pct", 0.02), ("top_5_pct", 0.05)]:
        k = max(1, int(round(frac * n)))
        thr = float(np.partition(p, -k)[-k])
        thresholds[label] = evaluate_binary_threshold(y_f, p, thr, base_rate, inclusive=True)
    thresholds["f1_optimal"] = evaluate_binary_threshold(y_f, p, f1_opt_thr, base_rate, inclusive=True)

    return {
        "model": name,
        "n_samples": int(n),
        "n_positives": int(y_f.sum()),
        "base_rate": base_rate,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "pr_auc_lift_vs_random": float(pr_auc / base_rate),
        "brier_score": brier,
        "logloss": ll,
        "pred_mean": float(p.mean()),
        "thresholds": thresholds,
    }


def _fold_summary_stats(values: list[float]) -> dict:
    """Summarize fold-level distribution with mean, sample std, min, max, and 95% Student-t CI."""
    arr = np.asarray(values, dtype=np.float64)
    k = len(arr)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if k > 1 else 0.0
    if k > 1 and std_v > 0.0:
        half = float(student_t.ppf(0.975, df=k - 1)) * (std_v / math.sqrt(k))
    else:
        half = 0.0
    return {
        "mean": mean_v,
        "std": std_v,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "t_ci_95": [mean_v - half, mean_v + half],
    }


def evaluate_fold_calibration_and_discrimination(
    name: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    splits: list,
    *,
    calibration_fit_scope: str,
    n_bins: int = 15,
) -> dict:
    """Separate discrimination (ROC/PR-AUC) from probability quality (Brier/LogLoss/ECE) across folds."""
    y_i = np.asarray(y_true, dtype=np.int32)
    p_all = np.clip(np.asarray(y_score, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    pooled_cal = calibration_profile(y_i, p_all, n_bins=n_bins)

    fold_records: list[dict] = []
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        y_va = y_i[va_idx]
        p_va = p_all[va_idx]
        cal_f = calibration_profile(y_va, p_va, n_bins=n_bins)
        pr_auc_f = float(average_precision_score(y_va, p_va))
        fold_records.append(
            {
                "fold": f_idx,
                "n_tr": int(len(tr_idx)),
                "n_va": int(len(va_idx)),
                "pos_rate": float(y_va.mean()),
                "pred_mean": cal_f["pred_mean"],
                "roc_auc": cal_f["roc_auc"],
                "pr_auc": pr_auc_f,
                "brier": cal_f["brier"],
                "logloss": cal_f["logloss"],
                "ece_quantile15": cal_f["ece_quantile15"],
                "mce_quantile15": cal_f["mce_quantile15"],
                "ece_fixed15": cal_f["ece_fixed15"],
                "mce_fixed15": cal_f["mce_fixed15"],
                "cal_slope": cal_f["cal_slope"],
                "cal_intercept": cal_f["cal_intercept"],
            }
        )

    metric_keys = (
        "roc_auc",
        "pr_auc",
        "brier",
        "logloss",
        "ece_quantile15",
        "ece_fixed15",
        "cal_slope",
        "cal_intercept",
    )
    fold_summary = {
        k: _fold_summary_stats([fr[k] for fr in fold_records])
        for k in metric_keys
    }

    return {
        "model": name,
        "calibration_fit_scope": calibration_fit_scope,
        "discrimination": {
            "pooled_roc_auc": pooled_cal["roc_auc"],
            "pooled_pr_auc": float(average_precision_score(y_i, p_all)),
            "fold_roc_auc_summary": fold_summary["roc_auc"],
            "fold_pr_auc_summary": fold_summary["pr_auc"],
        },
        "probability_quality": {
            "pooled_brier": pooled_cal["brier"],
            "pooled_brier_skill_score": pooled_cal["brier_skill_score"],
            "pooled_logloss": pooled_cal["logloss"],
            "fold_brier_summary": fold_summary["brier"],
            "fold_logloss_summary": fold_summary["logloss"],
        },
        "calibration_metrics": {
            "pooled_ece_quantile15": pooled_cal["ece_quantile15"],
            "pooled_mce_quantile15": pooled_cal["mce_quantile15"],
            "pooled_ece_fixed15": pooled_cal["ece_fixed15"],
            "pooled_mce_fixed15": pooled_cal["mce_fixed15"],
            "pooled_cal_slope": pooled_cal["cal_slope"],
            "pooled_cal_intercept": pooled_cal["cal_intercept"],
            "fold_ece_quantile15_summary": fold_summary["ece_quantile15"],
            "fold_ece_fixed15_summary": fold_summary["ece_fixed15"],
            "fold_cal_slope_summary": fold_summary["cal_slope"],
            "fold_cal_intercept_summary": fold_summary["cal_intercept"],
        },
        "fold_records": fold_records,
        "quantile_reliability_bins": pooled_cal["reliability_bins"],
        "fixed_reliability_bins": pooled_cal["fixed_reliability_bins"],
    }


def reconstruct_slot1_oof(y: np.ndarray, splits: list) -> np.ndarray:
    """Deterministically reconstruct Slot 1 nested-CV OOF predictions (F1_Pruned_r0999_RankLogit_C0.10)."""
    results_path = REP_DIR / "item9_ensemble_results.json"
    with open(results_path) as f:
        ens_meta = json.load(f)

    kept_models = list(ens_meta["dedup_cutoffs"]["r0999"]["kept"])
    expected_strat = [
        s for s in ens_meta["ensemble_strategies"] if s["strategy"] == "F1_Pruned_r0999_RankLogit_C0.10"
    ][0]

    oof_mat = np.column_stack(
        [np.load(OOF_DIR / f"oof_{m}.npy").astype(np.float64) for m in kept_models]
    )
    oof_slot1 = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in splits:
        rl_tr = logit(
            np.clip(
                np.column_stack([rankdata(oof_mat[tr_idx, j]) / (len(tr_idx) + 1.0) for j in range(len(kept_models))]),
                1e-6,
                1.0 - 1e-6,
            )
        )
        rl_va = logit(
            np.clip(
                np.column_stack([rankdata(oof_mat[va_idx, j]) / (len(va_idx) + 1.0) for j in range(len(kept_models))]),
                1e-6,
                1.0 - 1e-6,
            )
        )
        lr = LogisticRegression(C=0.10, max_iter=1000)
        lr.fit(rl_tr, y[tr_idx])
        oof_slot1[va_idx] = lr.predict_proba(rl_va)[:, 1]

    auc_chk = float(roc_auc_score(y, oof_slot1))
    ll_chk = float(log_loss(y, np.clip(oof_slot1, 1e-15, 1.0 - 1e-15)))
    assert abs(auc_chk - float(expected_strat["nested_oof_auc"])) < 1e-12, (
        f"Slot 1 reconstruction mismatch: {auc_chk} vs {expected_strat['nested_oof_auc']}"
    )
    assert abs(ll_chk - float(expected_strat["nested_logloss"])) < 1e-12, (
        f"Slot 1 LogLoss mismatch: {ll_chk} vs {expected_strat['nested_logloss']}"
    )
    return oof_slot1


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=["id", "is_fraud"])
    y = train["is_fraud"].astype(np.int32).values
    splits = get_cv_splits(y)

    slot1_oof = reconstruct_slot1_oof(y, splits)
    lgb_3seed_oof = np.load(OOF_DIR / "oof_lgb_vd_3seed.npy").astype(np.float64)

    res_slot1 = evaluate_imbalanced_predictions("F1_Pruned_r0999_RankLogit_C0.10", y, slot1_oof)
    res_single = evaluate_imbalanced_predictions("lgb_vd_3seed", y, lgb_3seed_oof)

    cal_slot1 = evaluate_fold_calibration_and_discrimination(
        "F1_Pruned_r0999_RankLogit_C0.10",
        y,
        slot1_oof,
        splits,
        calibration_fit_scope="LR meta-weights fit strictly on outer tr_idx; rankdata scaled per-partition predictors (no va_idx labels).",
    )
    cal_single = evaluate_fold_calibration_and_discrimination(
        "lgb_vd_3seed",
        y,
        lgb_3seed_oof,
        splits,
        calibration_fit_scope="Equal logit-mean across 3 View-D LightGBM seeds fit on tr_idx (va_idx used for tree early stopping).",
    )
    res_slot1["calibration_audit"] = cal_slot1["calibration_metrics"]
    res_single["calibration_audit"] = cal_single["calibration_metrics"]

    calibration_models = {
        "slot1_ensemble": cal_slot1,
        "best_single_model": cal_single,
    }
    surr_oof_path = OOF_DIR.parent / "artifacts" / "surrogate" / "surrogate_oof.npy"
    if surr_oof_path.exists():
        surr_oof = np.load(surr_oof_path).astype(np.float64)
        calibration_models["surrogate_model"] = evaluate_fold_calibration_and_discrimination(
            "surrogate_0.80lgb_0.20gam",
            y,
            surr_oof,
            splits,
            calibration_fit_scope="0.80*logit(LGB_folds) + 0.20*logit(SplineGAM_folds) fit per tr_idx (zero global calibration fit).",
        )

    for res in (res_slot1, res_single):
        print(
            f"\n=== [{res['model']}] ===\n"
            f"  ROC-AUC={res['roc_auc']:.6f} | PR-AUC={res['pr_auc']:.6f} ({res['pr_auc_lift_vs_random']:.1f}x prior) | "
            f"Brier={res['brier_score']:.6f} | LogLoss={res['logloss']:.6f} | "
            f"ECEq15={res['calibration_audit']['pooled_ece_quantile15']:.6f} | "
            f"ECEf15={res['calibration_audit']['pooled_ece_fixed15']:.6f} | mean={res['pred_mean']:.6f}",
            flush=True,
        )
        for tname, td in res["thresholds"].items():
            print(
                f"  [{tname:10s}] thr={td['threshold']:.5f} | alerts={td['alert_count']:5d} ({td['alert_rate_pct']:5.2f}%) | "
                f"P={td['precision']:.4f} | R={td['recall']:.4f} | F1={td['f1']:.4f} | "
                f"lift={td['lift_vs_prior']:5.2f}x | CM=[[{td['tn']},{td['fp']}],[{td['fn']},{td['tp']}]]",
                flush=True,
            )

    paired_slot1_vs_single = {
        "roc_auc": paired_fold_delta_summary(
            [r["roc_auc"] for r in cal_slot1["fold_records"]],
            [r["roc_auc"] for r in cal_single["fold_records"]],
            seed=SEED,
        ),
        "brier": paired_fold_delta_summary(
            [r["brier"] for r in cal_slot1["fold_records"]],
            [r["brier"] for r in cal_single["fold_records"]],
            seed=SEED,
        ),
        "logloss": paired_fold_delta_summary(
            [r["logloss"] for r in cal_slot1["fold_records"]],
            [r["logloss"] for r in cal_single["fold_records"]],
            seed=SEED,
        ),
    }

    payload = {
        "protocol_version": "2.2-M6",
        "slot1_ensemble": res_slot1,
        "best_single_model": res_single,
        "calibration_comparison": calibration_models,
        "paired_slot1_vs_best_single": paired_slot1_vs_single,
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = REP_DIR / "final_imbalanced_diagnostics.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_path} in {payload['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
