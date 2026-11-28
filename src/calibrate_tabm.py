import json
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score

from utils import OOF_DIR, REP_DIR, get_cv_splits, load_raw_data

warnings.filterwarnings("ignore")

RAW_DIR = OOF_DIR / "raw_kaggle"

MODEL_SPECS = [
    ("tabm_ple", "oof_tabm.npy", "pred_tabm.npy"),
    ("tabm_plr", "oof_tabm_plr_raw.npy", "pred_tabm_plr_raw.npy"),
]


def archive_raw_files() -> None:
    """Move raw uncalibrated TabM files from oof/ to oof/raw_kaggle/ and remove stale calibrated outputs."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for _, raw_oof_name, raw_pred_name in MODEL_SPECS:
        for fname in (raw_oof_name, raw_pred_name):
            src = OOF_DIR / fname
            dst = RAW_DIR / fname
            if src.exists():
                if dst.exists():
                    src.unlink()
                else:
                    shutil.move(str(src), str(dst))
                print(f"[Archive] Moved {fname} -> {dst}", flush=True)

    # Remove stale inflated tabm_plr arrays before regenerating leak-free brentq calibration
    for stale_name in ("oof_tabm_plr.npy", "pred_tabm_plr.npy", "oof_tabm_ple.npy", "pred_tabm_ple.npy"):
        stale = OOF_DIR / stale_name
        if stale.exists():
            stale.unlink()


def brentq_shift_only(z_vec: np.ndarray, target_mean: float) -> tuple[np.ndarray, float]:
    """Solve scalar logit shift delta s.t. mean(expit(z + delta)) == target_mean (no target labels used)."""
    delta = float(
        brentq(lambda d: float(expit(np.clip(z_vec + d, -25.0, 25.0)).mean()) - target_mean, -15.0, 15.0)
    )
    return expit(np.clip(z_vec + delta, -25.0, 25.0)), delta


def calibrate_pair(
    raw_oof: np.ndarray,
    raw_pred: np.ndarray,
    y: np.ndarray,
    splits: list,
    name: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run leak-free per-fold calibration comparing direct logit+brentq vs rank-logit+brentq."""
    global_mean = float(y.mean())
    raw_oof64 = raw_oof.astype(np.float64)
    raw_pred64 = raw_pred.astype(np.float64)

    # Diagnostic A: Direct z = logit(p) + brentq (no per-fold rank/scale alignment)
    z_p = logit(np.clip(raw_oof64, 1e-6, 1.0 - 1e-6))
    cal_zp = np.zeros_like(raw_oof64)
    for tr_idx, va_idx in splits:
        cal_zp[va_idx], _ = brentq_shift_only(z_p[va_idx], float(y[tr_idx].mean()))

    # Method B: Per-fold rank-logit + brentq intercept shift (aligns fold scales AND fixes mean == target)
    cal_oof = np.zeros_like(raw_oof64)
    fold_deltas = []
    fold_aucs = []
    fold_means = []
    for tr_idx, va_idx in splits:
        target = float(y[tr_idx].mean())
        u_va = rankdata(raw_oof64[va_idx]) / (len(va_idx) + 1.0)
        z_va = logit(np.clip(u_va, 1e-6, 1.0 - 1e-6))
        probs_va, delta_f = brentq_shift_only(z_va, target)
        cal_oof[va_idx] = probs_va
        fold_deltas.append(delta_f)
        fold_aucs.append(float(roc_auc_score(y[va_idx], probs_va)))
        fold_means.append(float(probs_va.mean()))

    u_te = rankdata(raw_pred64) / (len(raw_pred64) + 1.0)
    z_te = logit(np.clip(u_te, 1e-6, 1.0 - 1e-6))
    cal_pred, delta_te = brentq_shift_only(z_te, global_mean)

    assert np.isfinite(cal_oof).all() and np.isfinite(cal_pred).all(), f"Non-finite in calibrated {name}"

    raw_auc = float(roc_auc_score(y, raw_oof64))
    raw_ll = float(log_loss(y, np.clip(raw_oof64, 1e-15, 1.0 - 1e-15)))
    zp_auc = float(roc_auc_score(y, cal_zp))
    zp_ll = float(log_loss(y, np.clip(cal_zp, 1e-15, 1.0 - 1e-15)))
    cal_auc = float(roc_auc_score(y, cal_oof))
    cal_ll = float(log_loss(y, np.clip(cal_oof, 1e-15, 1.0 - 1e-15)))

    print(
        f"[{name}] Raw          | AUC={raw_auc:.6f} | LL={raw_ll:.6f} | mean={raw_oof64.mean():.5f}\n"
        f"[{name}] z_p+brentq   | AUC={zp_auc:.6f} | LL={zp_ll:.6f} | mean={cal_zp.mean():.5f}\n"
        f"[{name}] rank+brentq  | AUC={cal_auc:.6f} | LL={cal_ll:.6f} | mean={cal_oof.mean():.5f} | "
        f"test_mean={cal_pred.mean():.5f} | fold_means={[round(m, 5) for m in fold_means]}",
        flush=True,
    )

    metrics = {
        "model": name,
        "raw_auc": raw_auc,
        "raw_logloss": raw_ll,
        "raw_mean": float(raw_oof64.mean()),
        "zp_brentq_auc": zp_auc,
        "zp_brentq_logloss": zp_ll,
        "cal_auc": cal_auc,
        "cal_logloss": cal_ll,
        "cal_oof_mean": float(cal_oof.mean()),
        "cal_test_mean": float(cal_pred.mean()),
        "fold_aucs": fold_aucs,
        "fold_means": fold_means,
        "fold_deltas": fold_deltas,
        "test_delta": delta_te,
    }
    return cal_oof, cal_pred, metrics


def main() -> None:
    t0 = time.time()
    archive_raw_files()
    _, y, _, _, _ = load_raw_data()
    splits = get_cv_splits(y)

    report = {}
    for out_name, raw_oof_fname, raw_pred_fname in MODEL_SPECS:
        raw_oof_p = RAW_DIR / raw_oof_fname
        raw_pred_p = RAW_DIR / raw_pred_fname
        assert raw_oof_p.exists() and raw_pred_p.exists(), f"Missing raw files for {out_name} in {RAW_DIR}"
        raw_oof = np.load(raw_oof_p)
        raw_pred = np.load(raw_pred_p)
        cal_oof, cal_pred, metrics = calibrate_pair(raw_oof, raw_pred, y, splits, out_name)
        np.save(OOF_DIR / f"oof_{out_name}.npy", cal_oof)
        np.save(OOF_DIR / f"pred_{out_name}.npy", cal_pred)
        report[out_name] = metrics

    with open(REP_DIR / "tabm_calibration_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved calibrated oof/oof_tabm_*.npy & reports/tabm_calibration_metrics.json in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
