import json
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score

from utils import (
    DATA_DIR, N_SPLITS, OOF_DIR, REP_DIR, SEED, SUB_DIR,
    get_cv_splits, validate_submission,
)

warnings.filterwarnings("ignore")

MIN_RANK_AUC = 0.9450


def assign_model_family(name: str) -> str | None:
    """Map model identifier to one of the distinct structural families."""
    if name.startswith("lgb") or "raw_L" in name:
        return "lightgbm"
    if name.startswith("xgb"):
        return "xgboost"
    if name.startswith("cat"):
        return "catboost"
    if name.startswith("spline"):
        return "spline_gam"
    if name.startswith("tabm"):
        return "tabm"
    if name.startswith("nn_emb"):
        return "nn_emb"
    return None


def fast_auc(y_true: np.ndarray, y_score: np.ndarray, n_pos: int, n_neg: int) -> float:
    """Fast continuous Mann-Whitney ROC-AUC for inner optimizer loops."""
    order = np.argsort(y_score, kind="quicksort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos_sum = ranks[y_true == 1].sum()
    return float((pos_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def optimize_nonneg_auc_weights(
    X_mat: np.ndarray, y: np.ndarray, seed: int = 42, warm_w: np.ndarray = None
) -> np.ndarray:
    """Find non-negative normalized weights maximizing ROC-AUC via warm Dirichlet + Nelder-Mead."""
    m = X_mat.shape[1]
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        s = w.sum()
        if s <= 1e-12:
            return 1.0
        w = w / s
        return -fast_auc(y, X_mat @ w, n_pos, n_neg)

    best_w = np.ones(m, dtype=np.float64) / m
    best_val = loss_fn(best_w)

    indiv_aucs = np.array([fast_auc(y, X_mat[:, j], n_pos, n_neg) for j in range(m)])
    top_w = np.maximum(indiv_aucs - indiv_aucs.min(), 0.0)
    candidates = [best_w]
    if top_w.sum() > 0:
        candidates.append(top_w / top_w.sum())
    top_idx = np.argsort(indiv_aucs)[::-1]
    w_top3 = np.zeros(m, dtype=np.float64)
    k = min(3, m)
    w_top3[top_idx[:k]] = np.array([0.5, 0.3, 0.2][:k]) / np.sum([0.5, 0.3, 0.2][:k])
    candidates.append(w_top3)
    if warm_w is not None and warm_w.sum() > 0:
        candidates.append(warm_w / warm_w.sum())

    rng = np.random.default_rng(seed)
    for _ in range(50):
        candidates.append(rng.dirichlet(np.full(m, 0.7)))

    for x0 in candidates:
        val = loss_fn(x0)
        if val < best_val:
            best_val = val
            best_w = x0 / x0.sum()

    for start in [best_w, w_top3]:
        res = minimize(loss_fn, start, method="Nelder-Mead", options={"maxfev": 180, "xatol": 1e-3, "fatol": 1e-6})
        w_cand = np.maximum(res.x, 0.0)
        if w_cand.sum() > 1e-12:
            w_cand /= w_cand.sum()
            val = loss_fn(w_cand)
            if val < best_val:
                best_val = val
                best_w = w_cand

    return best_w


def optimize_nonneg_logit_slsqp(L_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit convex non-negative weights + intercept minimizing LogLoss via exact-gradient SLSQP."""
    m = L_tr.shape[1]
    n_inv = 1.0 / float(len(y_tr))
    y_f = y_tr.astype(np.float64, copy=False)

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:m]
        b = params[m]
        z = np.clip(L_tr @ w + b, -20.0, 20.0)
        p = expit(z)
        loss = float((np.logaddexp(0.0, z) - y_f * z).mean())
        diff = (p - y_f) * n_inv
        grad_w = L_tr.T @ diff
        grad_b = float(diff.sum())
        return loss, np.append(grad_w, grad_b)

    x0 = np.concatenate([np.ones(m) / m, [0.0]])
    bounds = [(0.0, None)] * m + [(-10.0, 10.0)]
    res = minimize(obj_and_grad, x0, method="SLSQP", jac=True, bounds=bounds, options={"maxiter": 300, "ftol": 1e-8})
    w = np.maximum(res.x[:m], 0.0)
    b = float(res.x[m])
    return w, b


def optimize_caruana_forward_auc(
    RL_tr: np.ndarray, y_tr: np.ndarray, n_steps: int = 50
) -> np.ndarray:
    """Caruana (2004) 50-step forward greedy selection maximizing ROC-AUC in rank-logit space."""
    X32 = RL_tr.astype(np.float32, copy=False)
    m = X32.shape[1]
    y_bool = y_tr == 1
    n_pos = int(y_bool.sum())
    n_neg = len(y_tr) - n_pos

    counts = np.zeros(m, dtype=np.float64)
    step1_aucs = [fast_auc(y_bool, X32[:, j], n_pos, n_neg) for j in range(m)]
    best_j = int(np.argmax(step1_aucs))
    counts[best_j] += 1.0
    running_sum = X32[:, best_j].copy()

    for _ in range(1, n_steps):
        cand_aucs = [fast_auc(y_bool, running_sum + X32[:, j], n_pos, n_neg) for j in range(m)]
        best_j = int(np.argmax(cand_aucs))
        counts[best_j] += 1.0
        running_sum += X32[:, best_j]

    return counts / float(n_steps)


def brentq_shift_only(z_vec: np.ndarray, target_mean: float) -> np.ndarray:
    """Shift logits by scalar delta so mean(expit(z + delta)) == target_mean (no val labels)."""
    delta = float(
        brentq(
            lambda d: float(expit(np.clip(z_vec + d, -25.0, 25.0)).mean()) - target_mean,
            -15.0,
            15.0,
        )
    )
    return expit(np.clip(z_vec + delta, -25.0, 25.0))


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=["id", "is_fraud"])
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y = train["is_fraud"].astype(np.int32).values
    splits = get_cv_splits(y)

    oof_files = sorted(OOF_DIR.glob("oof_*.npy"))
    models = []
    oof_dict = {}
    pred_dict = {}
    indiv_rows = []

    for oof_path in oof_files:
        name = oof_path.stem[len("oof_"):]
        pred_path = OOF_DIR / f"pred_{name}.npy"
        if not pred_path.exists():
            print(f"[WARN] Missing test prediction file for {name}, skipping.", flush=True)
            continue
        oof_arr = np.load(oof_path).astype(np.float64)
        pred_arr = np.load(pred_path).astype(np.float64)
        assert len(oof_arr) == len(y), f"OOF length mismatch for {name}: {len(oof_arr)}"
        assert len(pred_arr) == len(test), f"Test pred length mismatch for {name}: {len(pred_arr)}"
        assert np.isfinite(oof_arr).all() and np.isfinite(pred_arr).all(), f"Non-finite values in {name}"
        auc = float(roc_auc_score(y, oof_arr))
        ll = float(log_loss(y, np.clip(oof_arr, 1e-15, 1 - 1e-15)))
        models.append(name)
        oof_dict[name] = oof_arr
        pred_dict[name] = pred_arr
        indiv_rows.append({"model": name, "oof_auc": auc, "oof_logloss": ll})

    indiv_df = pd.DataFrame(indiv_rows).sort_values("oof_auc", ascending=False)
    print("\n=== INDIVIDUAL 5-FOLD MODEL BENCHMARKS ===", flush=True)
    print(indiv_df.to_string(index=False), flush=True)

    OOF_P = np.column_stack([oof_dict[m] for m in models])
    TEST_P = np.column_stack([pred_dict[m] for m in models])

    OOF_L = logit(np.clip(OOF_P, 1e-6, 1.0 - 1e-6))
    TEST_L = logit(np.clip(TEST_P, 1e-6, 1.0 - 1e-6))

    rank_mask = np.array([float(roc_auc_score(y, oof_dict[m])) >= MIN_RANK_AUC for m in models])
    rank_models = [m for m, keep in zip(models, rank_mask) if keep]
    excluded_models = [m for m, keep in zip(models, rank_mask) if not keep]
    print(f"\nRank-blend filter (>= {MIN_RANK_AUC:.4f} OOF AUC): keeping {len(rank_models)} models, excluding {excluded_models}", flush=True)

    OOF_P_rank = OOF_P[:, rank_mask]
    TEST_P_rank = TEST_P[:, rank_mask]
    OOF_R = np.column_stack([rankdata(OOF_P_rank[:, j]) / (len(OOF_P_rank) + 1.0) for j in range(len(rank_models))])
    TEST_R = np.column_stack([rankdata(TEST_P_rank[:, j]) / (len(TEST_P_rank) + 1.0) for j in range(len(rank_models))])
    TEST_RL_all = logit(np.clip(
        np.column_stack([rankdata(TEST_P[:, j]) / (len(TEST_P) + 1.0) for j in range(len(models))]),
        1e-6, 1.0 - 1e-6,
    ))
    TEST_RL_rank = logit(np.clip(TEST_R, 1e-6, 1.0 - 1e-6))

    # Precompute fold-specific Rank-Logit matrices once so E, F, G run fast
    fold_RL_tr, fold_RL_va = [], []
    for tr_idx, va_idx in splits:
        rl_tr = logit(np.clip(
            np.column_stack([rankdata(OOF_P[tr_idx, j]) / (len(tr_idx) + 1.0) for j in range(len(models))]),
            1e-6, 1.0 - 1e-6,
        ))
        rl_va = logit(np.clip(
            np.column_stack([rankdata(OOF_P[va_idx, j]) / (len(va_idx) + 1.0) for j in range(len(models))]),
            1e-6, 1.0 - 1e-6,
        ))
        fold_RL_tr.append(rl_tr)
        fold_RL_va.append(rl_va)

    # Pairwise Spearman rank correlation & high-correlation (> 0.9985) check
    corr_mat = np.zeros((len(models), len(models)), dtype=np.float64)
    high_corr_pairs = []
    for i in range(len(models)):
        for j in range(i, len(models)):
            r, _ = spearmanr(OOF_P[:, i], OOF_P[:, j])
            corr_mat[i, j] = corr_mat[j, i] = r
            if i < j and r > 0.9985:
                high_corr_pairs.append({"model_a": models[i], "model_b": models[j], "spearman_r": round(float(r), 6)})
    corr_df = pd.DataFrame(corr_mat, index=models, columns=models).round(4)
    corr_df.to_csv(REP_DIR / "oof_rank_correlations.csv")
    print(f"\nHigh-correlation pairs (Spearman > 0.9985): {len(high_corr_pairs)}", flush=True)
    for pair in sorted(high_corr_pairs, key=lambda x: x["spearman_r"], reverse=True):
        print(f"  [HIGH CORR] {pair['model_a']} <-> {pair['model_b']}: r={pair['spearman_r']:.6f}", flush=True)

    best_single_auc = float(indiv_df["oof_auc"].iloc[0])
    strategies = []

    # A: Equal Rank Average (>= 0.9450)
    nested_A_oof = OOF_R.mean(axis=1)
    nested_A_test = TEST_R.mean(axis=1)
    auc_A = float(roc_auc_score(y, nested_A_oof))
    strategies.append({
        "strategy": f"A_Equal_Rank_ge_{MIN_RANK_AUC}", "model_list": rank_models, "nonneg": True,
        "nested_oof_auc": auc_A, "delta_vs_best_single": auc_A - best_single_auc,
        "oof": nested_A_oof, "test": nested_A_test, "weights": np.ones(len(rank_models)) / len(rank_models),
    })
    print(f"[Ensemble] Strategy A  (Equal Rank >= {MIN_RANK_AUC})       AUC={auc_A:.6f}", flush=True)

    # B: Nested-CV L2 LogisticRegression on Raw OOF Logits
    nested_B_oof = np.zeros(len(y), dtype=np.float64)
    nested_B_test = np.zeros(len(test), dtype=np.float64)
    weights_B = []
    for tr_idx, va_idx in splits:
        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(OOF_L[tr_idx], y[tr_idx])
        nested_B_oof[va_idx] = lr.predict_proba(OOF_L[va_idx])[:, 1]
        nested_B_test += lr.predict_proba(TEST_L)[:, 1] / N_SPLITS
        weights_B.append(lr.coef_[0])
    auc_B = float(roc_auc_score(y, nested_B_oof))
    ll_B = float(log_loss(y, np.clip(nested_B_oof, 1e-15, 1 - 1e-15)))
    strategies.append({
        "strategy": "B_Nested_Logit_LogisticReg_C1.0", "model_list": models, "nonneg": False,
        "nested_oof_auc": auc_B, "nested_logloss": ll_B, "delta_vs_best_single": auc_B - best_single_auc,
        "oof": nested_B_oof, "test": nested_B_test, "weights": np.mean(weights_B, axis=0),
    })
    print(f"[Ensemble] Strategy B  (Logit LR C=1.0)            AUC={auc_B:.6f}", flush=True)

    # E & F: Nested-CV Rank-Logit Logistic Regression (C=1.0 and StrongReg C in [0.01, 0.05, 0.1])
    for tag, c_val in [
        ("E_Nested_RankLogit_LR_C1.0", 1.0),
        ("F1_Nested_RankLogit_LR_C0.10", 0.10),
        ("F2_Nested_RankLogit_LR_C0.05", 0.05),
        ("F3_Nested_RankLogit_LR_C0.01", 0.01),
    ]:
        oof_m = np.zeros(len(y), dtype=np.float64)
        test_m = np.zeros(len(test), dtype=np.float64)
        ws = []
        for f_idx, (tr_idx, va_idx) in enumerate(splits):
            lr_m = LogisticRegression(C=c_val, max_iter=1000)
            lr_m.fit(fold_RL_tr[f_idx], y[tr_idx])
            oof_m[va_idx] = lr_m.predict_proba(fold_RL_va[f_idx])[:, 1]
            test_m += lr_m.predict_proba(TEST_RL_all)[:, 1] / N_SPLITS
            ws.append(lr_m.coef_[0])
        auc_m = float(roc_auc_score(y, oof_m))
        ll_m = float(log_loss(y, np.clip(oof_m, 1e-15, 1 - 1e-15)))
        strategies.append({
            "strategy": tag, "model_list": models, "nonneg": False,
            "nested_oof_auc": auc_m, "nested_logloss": ll_m, "delta_vs_best_single": auc_m - best_single_auc,
            "oof": oof_m, "test": test_m, "weights": np.mean(ws, axis=0),
        })
        print(f"[Ensemble] Strategy {tag:30s} AUC={auc_m:.6f}", flush=True)

    # Collinearity-pruned nested-CV sweep across cutoffs r <= 0.999, 0.997, 0.995
    model_to_idx = {m: i for i, m in enumerate(models)}
    dedup_cutoffs_meta = {}
    for r_cut, r_tag in [(0.999, "r0999"), (0.997, "r0997"), (0.995, "r0995")]:
        d_idxs: list[int] = []
        d_dropped: list[str] = []
        for m_name in indiv_df["model"].tolist():
            idx_cand = model_to_idx[m_name]
            if any(corr_mat[idx_cand, k] > r_cut for k in d_idxs):
                d_dropped.append(m_name)
            else:
                d_idxs.append(idx_cand)
        d_models = [models[i] for i in d_idxs]
        dedup_cutoffs_meta[r_tag] = {"cutoff": r_cut, "kept": d_models, "dropped_clones": d_dropped}
        print(
            f"[Dedup r<={r_cut:.3f}] Kept {len(d_models)}/{len(models)} models; pruned clones={d_dropped}",
            flush=True,
        )

        for tag, c_val in [
            (f"E_Pruned_{r_tag}_RankLogit_C1.0", 1.0),
            (f"F1_Pruned_{r_tag}_RankLogit_C0.10", 0.10),
            (f"F2_Pruned_{r_tag}_RankLogit_C0.05", 0.05),
        ]:
            oof_p9 = np.zeros(len(y), dtype=np.float64)
            test_p9 = np.zeros(len(test), dtype=np.float64)
            ws_p9 = []
            for f_idx, (tr_idx, va_idx) in enumerate(splits):
                lr_p = LogisticRegression(C=c_val, max_iter=1000)
                lr_p.fit(fold_RL_tr[f_idx][:, d_idxs], y[tr_idx])
                oof_p9[va_idx] = lr_p.predict_proba(fold_RL_va[f_idx][:, d_idxs])[:, 1]
                test_p9 += lr_p.predict_proba(TEST_RL_all[:, d_idxs])[:, 1] / N_SPLITS
                ws_p9.append(lr_p.coef_[0])
            auc_p9 = float(roc_auc_score(y, oof_p9))
            ll_p9 = float(log_loss(y, np.clip(oof_p9, 1e-15, 1.0 - 1e-15)))
            strategies.append({
                "strategy": tag, "model_list": d_models, "nonneg": False,
                "nested_oof_auc": auc_p9, "nested_logloss": ll_p9, "delta_vs_best_single": auc_p9 - best_single_auc,
                "oof": oof_p9, "test": test_p9, "weights": np.mean(ws_p9, axis=0),
            })
            print(f"[Ensemble] Strategy {tag:34s} AUC={auc_p9:.6f}", flush=True)

        d_rank_idxs = [i for i in d_idxs if rank_mask[i]]
        d_rank_models = [models[i] for i in d_rank_idxs]
        oof_G2p = np.zeros(len(y), dtype=np.float64)
        test_G2p = np.zeros(len(test), dtype=np.float64)
        ws_G2p = []
        for f_idx, (tr_idx, va_idx) in enumerate(splits):
            w, b = optimize_nonneg_logit_slsqp(fold_RL_tr[f_idx][:, d_rank_idxs], y[tr_idx])
            oof_G2p[va_idx] = expit(np.clip(fold_RL_va[f_idx][:, d_rank_idxs] @ w + b, -20.0, 20.0))
            test_G2p += expit(np.clip(TEST_RL_all[:, d_rank_idxs] @ w + b, -20.0, 20.0)) / N_SPLITS
            ws_G2p.append(w / max(w.sum(), 1e-12))
        auc_G2p = float(roc_auc_score(y, oof_G2p))
        ll_G2p = float(log_loss(y, np.clip(oof_G2p, 1e-15, 1.0 - 1e-15)))
        g2p_tag = f"G2_Pruned_{r_tag}_RankLogit_NonNeg_ge_{MIN_RANK_AUC}"
        strategies.append({
            "strategy": g2p_tag, "model_list": d_rank_models, "nonneg": True, "ge945": True,
            "nested_oof_auc": auc_G2p, "nested_logloss": ll_G2p, "delta_vs_best_single": auc_G2p - best_single_auc,
            "oof": oof_G2p, "test": test_G2p, "weights": np.mean(ws_G2p, axis=0),
        })
        print(f"[Ensemble] Strategy {g2p_tag:34s} AUC={auc_G2p:.6f}", flush=True)

    # G1 & G2: Nested-CV Non-Negative SLSQP in Rank-Logit Space (All & >= 0.9450)
    oof_G1 = np.zeros(len(y), dtype=np.float64)
    test_G1 = np.zeros(len(test), dtype=np.float64)
    weights_G1 = []
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        w, b = optimize_nonneg_logit_slsqp(fold_RL_tr[f_idx], y[tr_idx])
        oof_G1[va_idx] = expit(np.clip(fold_RL_va[f_idx] @ w + b, -20.0, 20.0))
        test_G1 += expit(np.clip(TEST_RL_all @ w + b, -20.0, 20.0)) / N_SPLITS
        weights_G1.append(w / max(w.sum(), 1e-12))
    auc_G1 = float(roc_auc_score(y, oof_G1))
    ll_G1 = float(log_loss(y, np.clip(oof_G1, 1e-15, 1 - 1e-15)))
    strategies.append({
        "strategy": "G1_Nested_RankLogit_NonNeg_All", "model_list": models, "nonneg": True, "ge945": False,
        "nested_oof_auc": auc_G1, "nested_logloss": ll_G1, "delta_vs_best_single": auc_G1 - best_single_auc,
        "oof": oof_G1, "test": test_G1, "weights": np.mean(weights_G1, axis=0),
    })
    print(f"[Ensemble] Strategy G1 (RankLogit NonNeg All)      AUC={auc_G1:.6f}", flush=True)

    oof_G2 = np.zeros(len(y), dtype=np.float64)
    test_G2 = np.zeros(len(test), dtype=np.float64)
    weights_G2 = []
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        w, b = optimize_nonneg_logit_slsqp(fold_RL_tr[f_idx][:, rank_mask], y[tr_idx])
        oof_G2[va_idx] = expit(np.clip(fold_RL_va[f_idx][:, rank_mask] @ w + b, -20.0, 20.0))
        test_G2 += expit(np.clip(TEST_RL_rank @ w + b, -20.0, 20.0)) / N_SPLITS
        weights_G2.append(w / max(w.sum(), 1e-12))
    auc_G2 = float(roc_auc_score(y, oof_G2))
    ll_G2 = float(log_loss(y, np.clip(oof_G2, 1e-15, 1 - 1e-15)))
    strategies.append({
        "strategy": f"G2_Nested_RankLogit_NonNeg_ge_{MIN_RANK_AUC}", "model_list": rank_models, "nonneg": True, "ge945": True,
        "nested_oof_auc": auc_G2, "nested_logloss": ll_G2, "delta_vs_best_single": auc_G2 - best_single_auc,
        "oof": oof_G2, "test": test_G2, "weights": np.mean(weights_G2, axis=0),
    })
    print(f"[Ensemble] Strategy G2 (RankLogit NonNeg >=0.945)  AUC={auc_G2:.6f}", flush=True)

    # G3: Nested-CV Non-Negative Ridge in Rank-Logit Space (>= 0.9450)
    oof_G3 = np.zeros(len(y), dtype=np.float64)
    test_G3 = np.zeros(len(test), dtype=np.float64)
    weights_G3 = []
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        rd = Ridge(alpha=100.0, positive=True)
        rd.fit(fold_RL_tr[f_idx][:, rank_mask], y[tr_idx])
        oof_G3[va_idx] = np.clip(rd.predict(fold_RL_va[f_idx][:, rank_mask]), 0.0, 1.0)
        test_G3 += np.clip(rd.predict(TEST_RL_rank), 0.0, 1.0) / N_SPLITS
        weights_G3.append(rd.coef_ / max(rd.coef_.sum(), 1e-12))
    auc_G3 = float(roc_auc_score(y, oof_G3))
    strategies.append({
        "strategy": f"G3_Nested_RankLogit_RidgePos_ge_{MIN_RANK_AUC}", "model_list": rank_models, "nonneg": True, "ge945": True,
        "nested_oof_auc": auc_G3, "delta_vs_best_single": auc_G3 - best_single_auc,
        "oof": oof_G3, "test": test_G3, "weights": np.mean(weights_G3, axis=0),
    })
    print(f"[Ensemble] Strategy G3 (RankLogit Ridge+ >=0.945)  AUC={auc_G3:.6f}", flush=True)

    # C1: Nested-CV Non-Negative SLSQP (LogLoss) on Raw OOF Logits
    nested_C1_oof = np.zeros(len(y), dtype=np.float64)
    nested_C1_test = np.zeros(len(test), dtype=np.float64)
    weights_C1 = []
    for tr_idx, va_idx in splits:
        w, b = optimize_nonneg_logit_slsqp(OOF_L[tr_idx], y[tr_idx])
        nested_C1_oof[va_idx] = expit(np.clip(OOF_L[va_idx] @ w + b, -20.0, 20.0))
        nested_C1_test += expit(np.clip(TEST_L @ w + b, -20.0, 20.0)) / N_SPLITS
        weights_C1.append(w / max(w.sum(), 1e-12))
    auc_C1 = float(roc_auc_score(y, nested_C1_oof))
    ll_C1 = float(log_loss(y, np.clip(nested_C1_oof, 1e-15, 1 - 1e-15)))
    strategies.append({
        "strategy": "C1_Nested_Logit_SLSQP_LogLoss", "model_list": models, "nonneg": True, "ge945": False,
        "nested_oof_auc": auc_C1, "nested_logloss": ll_C1, "delta_vs_best_single": auc_C1 - best_single_auc,
        "oof": nested_C1_oof, "test": nested_C1_test, "weights": np.mean(weights_C1, axis=0),
    })
    print(f"[Ensemble] Strategy C1 (Logit SLSQP LogLoss)       AUC={auc_C1:.6f}", flush=True)

    # D: Nested-CV Non-Negative Nelder-Mead on Ranks (>= 0.9450)
    nested_D_oof = np.zeros(len(y), dtype=np.float64)
    nested_D_test = np.zeros(len(test), dtype=np.float64)
    weights_D = []
    c1_rank_warm = [w[rank_mask] / max(w[rank_mask].sum(), 1e-12) for w in weights_C1]
    for fold, (tr_idx, va_idx) in enumerate(splits):
        R_tr = np.column_stack([rankdata(OOF_P_rank[tr_idx, j]) / (len(tr_idx) + 1.0) for j in range(len(rank_models))])
        R_va = np.column_stack([rankdata(OOF_P_rank[va_idx, j]) / (len(va_idx) + 1.0) for j in range(len(rank_models))])
        w = optimize_nonneg_auc_weights(R_tr, y[tr_idx], seed=SEED + 100 + fold, warm_w=c1_rank_warm[fold])
        nested_D_oof[va_idx] = R_va @ w
        nested_D_test += (TEST_R @ w) / N_SPLITS
        weights_D.append(w)
    auc_D = float(roc_auc_score(y, nested_D_oof))
    strategies.append({
        "strategy": f"D_Nested_Rank_NM_AUC_ge_{MIN_RANK_AUC}", "model_list": rank_models, "nonneg": True, "ge945": True,
        "nested_oof_auc": auc_D, "delta_vs_best_single": auc_D - best_single_auc,
        "oof": nested_D_oof, "test": nested_D_test, "weights": np.mean(weights_D, axis=0),
    })
    print(f"[Ensemble] Strategy D  (Rank NM AUC >=0.945)       AUC={auc_D:.6f}", flush=True)

    # H: Cross-Family Top-1 Non-Negative Rank-Logit Blend (LightGBM, XGBoost, CatBoost, Spline-GAM, TabM, NN-Emb)
    family_order = ["lightgbm", "xgboost", "catboost", "spline_gam", "tabm", "nn_emb"]
    family_candidates: dict[str, list[int]] = {fam: [] for fam in family_order}
    for idx_m, m_name in enumerate(models):
        fam = assign_model_family(m_name)
        if fam is not None and float(roc_auc_score(y, oof_dict[m_name])) >= MIN_RANK_AUC:
            family_candidates[fam].append(idx_m)

    active_families = [fam for fam in family_order if family_candidates[fam]]
    oof_H = np.zeros(len(y), dtype=np.float64)
    test_H = np.zeros(len(test), dtype=np.float64)
    weights_H_map: dict[str, float] = {}
    selected_H_folds: list[list[str]] = []

    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        y_tr_f = y[tr_idx]
        n_pos_f = int((y_tr_f == 1).sum())
        n_neg_f = len(y_tr_f) - n_pos_f
        sel_idxs = []
        sel_names = []
        for fam in active_families:
            best_j = max(
                family_candidates[fam],
                key=lambda j: fast_auc(y_tr_f, OOF_P[tr_idx, j], n_pos_f, n_neg_f),
            )
            sel_idxs.append(best_j)
            sel_names.append(models[best_j])
        selected_H_folds.append(sel_names)
        w_h, b_h = optimize_nonneg_logit_slsqp(fold_RL_tr[f_idx][:, sel_idxs], y_tr_f)
        w_norm = w_h / max(w_h.sum(), 1e-12)
        for m_name, w_val in zip(sel_names, w_norm):
            weights_H_map[m_name] = weights_H_map.get(m_name, 0.0) + float(w_val) / N_SPLITS
        oof_H[va_idx] = expit(np.clip(fold_RL_va[f_idx][:, sel_idxs] @ w_h + b_h, -20.0, 20.0))
        test_H += expit(np.clip(TEST_RL_all[:, sel_idxs] @ w_h + b_h, -20.0, 20.0)) / N_SPLITS

    auc_H = float(roc_auc_score(y, oof_H))
    ll_H = float(log_loss(y, np.clip(oof_H, 1e-15, 1.0 - 1e-15)))
    h_models = list(weights_H_map.keys())
    h_weights = np.array([weights_H_map[m] for m in h_models], dtype=np.float64)
    strategies.append({
        "strategy": "H_Nested_CrossFamily_Top1_RankLogit_NonNeg", "model_list": h_models, "nonneg": True, "ge945": True,
        "nested_oof_auc": auc_H, "nested_logloss": ll_H, "delta_vs_best_single": auc_H - best_single_auc,
        "oof": oof_H, "test": test_H, "weights": h_weights, "fold_selections": selected_H_folds,
    })
    print(f"[Ensemble] Strategy H  (Cross-Family Top-1 NonNeg) AUC={auc_H:.6f} | LogLoss={ll_H:.6f} | selected={h_models}", flush=True)

    # I: Nested Forward Greedy Selection (Caruana, 50 steps, non-negative) maximizing ROC-AUC in Rank-Logit space
    oof_I = np.zeros(len(y), dtype=np.float64)
    z_test_I = np.zeros(len(test), dtype=np.float64)
    weights_I = []
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        w_c = optimize_caruana_forward_auc(fold_RL_tr[f_idx], y[tr_idx], n_steps=50)
        z_va_c = fold_RL_va[f_idx] @ w_c
        oof_I[va_idx] = brentq_shift_only(z_va_c, float(y[tr_idx].mean()))
        z_test_I += (TEST_RL_all @ w_c) / N_SPLITS
        weights_I.append(w_c)
    test_I = brentq_shift_only(z_test_I, float(y.mean()))
    mean_w_I = np.mean(weights_I, axis=0)
    auc_I = float(roc_auc_score(y, oof_I))
    ll_I = float(log_loss(y, np.clip(oof_I, 1e-15, 1.0 - 1e-15)))
    i_ge945 = all(rank_mask[idx] for idx, w in enumerate(mean_w_I) if w > 0.0)
    strategies.append({
        "strategy": "I_Nested_Caruana50_RankLogit_NonNeg", "model_list": models, "nonneg": True, "ge945": i_ge945,
        "nested_oof_auc": auc_I, "nested_logloss": ll_I, "delta_vs_best_single": auc_I - best_single_auc,
        "oof": oof_I, "test": test_I, "weights": mean_w_I,
    })
    nonzero_I = [(m, round(float(w), 4)) for m, w in zip(models, mean_w_I) if w > 0.0]
    print(f"[Ensemble] Strategy I  (Caruana 50-Step NonNeg)    AUC={auc_I:.6f} | LogLoss={ll_I:.6f} | active={len(nonzero_I)}/{len(models)} | ge945={i_ge945}", flush=True)

    strategies_sorted = sorted(strategies, key=lambda s: s["nested_oof_auc"], reverse=True)
    print("\n=== STRICT NESTED-CV ENSEMBLE COMPARISON ===", flush=True)
    for s in strategies_sorted:
        ll_str = f" | LogLoss={s['nested_logloss']:.6f}" if "nested_logloss" in s else ""
        print(f"  {s['strategy']:44s} | Nested OOF AUC={s['nested_oof_auc']:.6f} ({s['delta_vs_best_single']:+.6f} vs best single){ll_str}", flush=True)

    # Print weights for Pruned & Unpruned E, F, G2, H, and Caruana I
    for key_prefix in ("E_Pruned", "E_Nested", "F1_Pruned", "F1_Nested", "G2_Pruned", "G2_Nested", "H_Nested", "I_Nested"):
        match = [s for s in strategies_sorted if s["strategy"].startswith(key_prefix)]
        if match:
            sm = match[0]
            print(f"\nWeights [{sm['strategy']}] (AUC={sm['nested_oof_auc']:.6f}):", flush=True)
            for m, w in zip(sm["model_list"], sm["weights"]):
                print(f"  {m:24s}: {w:+.5f}", flush=True)

    best_ens = strategies_sorted[0]
    sub_main_vals = np.clip(best_ens["test"], 0.0, 1.0)
    sub_main = pd.DataFrame({"id": test["id"], "is_fraud": sub_main_vals})
    validate_submission(sub_main, sample_sub, SUB_DIR / "submission.csv")

    nonneg_ge945 = [s for s in strategies_sorted if s.get("nonneg") and s.get("ge945", False)]
    best_nonneg = nonneg_ge945[0]
    sub_rank_vals = np.clip(best_nonneg["test"], 0.0, 1.0)
    sub_rank = pd.DataFrame({"id": test["id"], "is_fraud": sub_rank_vals})
    validate_submission(sub_rank, sample_sub, SUB_DIR / "submission_rank_blend.csv")

    sub_safe_vals = np.clip(test_H, 0.0, 1.0)
    sub_safe = pd.DataFrame({"id": test["id"], "is_fraud": sub_safe_vals})
    validate_submission(sub_safe, sample_sub, SUB_DIR / "submission_safe_blend.csv")

    slot1_slot2_r, _ = spearmanr(sub_main_vals, sub_rank_vals)
    slot1_safe_r, _ = spearmanr(sub_main_vals, sub_safe_vals)
    print(
        f"\n[Submission Concordance] Slot 1 ({best_ens['strategy']}) vs Slot 2 ({best_nonneg['strategy']}): "
        f"Spearman r={slot1_slot2_r:.6f} ({'> 0.990 OK' if slot1_slot2_r > 0.990 else 'WARNING <= 0.990'}) | "
        f"Slot 1 vs Safe Blend (H): r={slot1_safe_r:.6f}",
        flush=True,
    )

    out_json = {
        "individual_models": indiv_rows,
        "best_single_model": indiv_df.iloc[0].to_dict(),
        "high_corr_pairs_gt_0_9985": high_corr_pairs,
        "dedup_cutoffs": dedup_cutoffs_meta,
        "rank_blend_filter": {"min_oof_auc": MIN_RANK_AUC, "kept": rank_models, "excluded": excluded_models},
        "slot1_strategy": best_ens["strategy"],
        "slot2_strategy": best_nonneg["strategy"],
        "slot1_vs_slot2_spearman": float(slot1_slot2_r),
        "slot1_vs_safe_blend_spearman": float(slot1_safe_r),
        "ensemble_strategies": [
            {
                "strategy": s["strategy"],
                "nested_oof_auc": s["nested_oof_auc"],
                "nested_logloss": s.get("nested_logloss"),
                "delta_vs_best_single": s["delta_vs_best_single"],
                "mean_weights": {m: round(float(w), 5) for m, w in zip(s["model_list"], s["weights"])},
                **({"fold_selections": s["fold_selections"]} if "fold_selections" in s else {}),
            }
            for s in strategies_sorted
        ],
    }
    for fname in ("item5_ensemble_results.json", "item7_ensemble_results.json", "item8_ensemble_results.json", "item9_ensemble_results.json"):
        with open(REP_DIR / fname, "w") as f:
            json.dump(out_json, f, indent=2)
    print("Saved reports/item5..item9_ensemble_results.json", flush=True)


if __name__ == "__main__":
    main()
