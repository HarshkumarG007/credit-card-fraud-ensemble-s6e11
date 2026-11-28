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
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from utils import DATA_DIR, OOF_DIR, REP_DIR, get_cv_splits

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

    for res in (res_slot1, res_single):
        print(
            f"\n=== [{res['model']}] ===\n"
            f"  ROC-AUC={res['roc_auc']:.6f} | PR-AUC={res['pr_auc']:.6f} ({res['pr_auc_lift_vs_random']:.1f}x prior) | "
            f"Brier={res['brier_score']:.6f} | LogLoss={res['logloss']:.6f} | mean={res['pred_mean']:.6f}",
            flush=True,
        )
        for tname, td in res["thresholds"].items():
            print(
                f"  [{tname:10s}] thr={td['threshold']:.5f} | alerts={td['alert_count']:5d} ({td['alert_rate_pct']:5.2f}%) | "
                f"P={td['precision']:.4f} | R={td['recall']:.4f} | F1={td['f1']:.4f} | "
                f"lift={td['lift_vs_prior']:5.2f}x | CM=[[{td['tn']},{td['fp']}],[{td['fn']},{td['tp']}]]",
                flush=True,
            )

    payload = {
        "slot1_ensemble": res_slot1,
        "best_single_model": res_single,
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = REP_DIR / "final_imbalanced_diagnostics.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_path} in {payload['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
