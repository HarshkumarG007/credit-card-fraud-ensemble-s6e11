import copy
import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")

import torch

torch.set_num_threads(10)
torch.set_num_interop_threads(2)

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch.nn as nn
import torch.nn.functional as F

from build_view_e import (
    CAT_COLS_VE,
    add_view_e_static_features,
    build_view_e_fold,
    load_oracle_arrays,
    load_oracle_v2_arrays,
)
from utils import (
    N_SPLITS,
    OOF_DIR,
    REP_DIR,
    SEED,
    free_mem,
    get_cv_splits,
    load_raw_data,
    oof_exists,
)

warnings.filterwarnings("ignore")

EMB_DISCRETE_CODEBOOKS = [
    "customer_age",
    "card_age_months",
    "txn_count_last_24h",
    "velocity_score",
    "merchant_risk_score",
    "hours_since_last_txn",
    "distance_from_home_km",
    "cvv_retry_count",
    "prior_disputes",
    "day_of_week",
    "time_of_day_hour",
]

LOG1P_NUMS = {
    "amount_usd",
    "account_balance_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "velocity_score",
    "txn_rate_per_hour",
    "merchant_velocity_interaction",
}


class GatedResBlock(nn.Module):
    """Pre-norm SwiGLU-style gated residual MLP block."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w_val = nn.Linear(dim, dim)
        self.w_gate = nn.Linear(dim, dim)
        self.w_out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.w_gate(h)) * self.w_val(h)
        return x + self.drop(self.w_out(self.drop(gated)))


class EntityGatedResMLP(nn.Module):
    """Entity-Embedding + Gated Residual MLP with direct linear skip on standardized View E numerics."""

    def __init__(
        self,
        num_dim: int,
        cat_dims: list[tuple[int, int]],
        hidden_dim: int = 192,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(card, emb_dim) for card, emb_dim in cat_dims]
        )
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=0.05)

        emb_total = sum(e for _, e in cat_dims)
        self.emb_drop = nn.Dropout(0.15)
        self.in_proj = nn.Sequential(
            nn.Linear(num_dim + emb_total, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.block1 = GatedResBlock(hidden_dim, dropout=dropout)
        self.block2 = GatedResBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        self.linear_skip = nn.Linear(num_dim, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        emb_cat = self.emb_drop(torch.cat(embs, dim=1))
        h = self.in_proj(torch.cat([x_num, emb_cat], dim=1))
        h = self.block1(h)
        h = self.block2(h)
        return (self.head(h) + self.linear_skip(x_num)).squeeze(1)


def encode_codebook_embeddings(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    emb_cols: list[str],
    min_freq_high: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Build leak-free embedding vocabularies strictly on tr_df with frequency pruning on rare codebooks."""
    tr_arr = np.zeros((len(tr_df), len(emb_cols)), dtype=np.int64)
    va_arr = np.zeros((len(va_df), len(emb_cols)), dtype=np.int64)
    te_arr = np.zeros((len(te_df), len(emb_cols)), dtype=np.int64)
    cat_dims: list[tuple[int, int]] = []

    for i, col in enumerate(emb_cols):
        tr_vals = tr_df[col].astype(str).to_numpy()
        va_vals = va_df[col].astype(str).to_numpy()
        te_vals = te_df[col].astype(str).to_numpy()

        uniq, counts = np.unique(tr_vals, return_counts=True)
        min_f = min_freq_high if len(uniq) > 100 else 1
        kept = uniq[counts >= min_f]
        vocab_idx = pd.Index(kept)

        # Shift by +1 so 0 is shared unknown / rare-tail bucket
        tr_c = vocab_idx.get_indexer(tr_vals) + 1
        va_c = vocab_idx.get_indexer(va_vals) + 1
        te_c = vocab_idx.get_indexer(te_vals) + 1

        tr_arr[:, i] = np.where(tr_c > 0, tr_c, 0)
        va_arr[:, i] = np.where(va_c > 0, va_c, 0)
        te_arr[:, i] = np.where(te_c > 0, te_c, 0)

        card = len(kept) + 1
        emb_dim = min(16, max(4, int(round(card ** 0.45))))
        cat_dims.append((card, emb_dim))

    return tr_arr, va_arr, te_arr, cat_dims


def prepare_scaled_numerics(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    num_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-stabilize skewed non-negative columns and standardize strictly on tr_df."""
    tr_m = tr_df[num_cols].to_numpy(dtype=np.float32, copy=True)
    va_m = va_df[num_cols].to_numpy(dtype=np.float32, copy=True)
    te_m = te_df[num_cols].to_numpy(dtype=np.float32, copy=True)

    for j, col in enumerate(num_cols):
        if col in LOG1P_NUMS:
            tr_m[:, j] = np.log1p(np.maximum(tr_m[:, j], 0.0))
            va_m[:, j] = np.log1p(np.maximum(va_m[:, j], 0.0))
            te_m[:, j] = np.log1p(np.maximum(te_m[:, j], 0.0))

    scaler = StandardScaler()
    tr_m = np.clip(scaler.fit_transform(tr_m), -10.0, 10.0).astype(np.float32)
    va_m = np.clip(scaler.transform(va_m), -10.0, 10.0).astype(np.float32)
    te_m = np.clip(scaler.transform(te_m), -10.0, 10.0).astype(np.float32)
    return tr_m, va_m, te_m


@torch.no_grad()
def predict_batches(
    model: nn.Module,
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    use_amp: bool,
    batch_size: int = 8192,
) -> np.ndarray:
    """Run batched inference in eval mode and return float64 probabilities."""
    model.eval()
    preds = []
    for i in range(0, len(x_num), batch_size):
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x_num[i : i + batch_size], x_cat[i : i + batch_size])
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float64)


def brentq_shift_only(z_vec: np.ndarray, target_mean: float) -> tuple[np.ndarray, float]:
    """Solve scalar logit shift delta s.t. mean(expit(z + delta)) == target_mean (no val labels)."""
    delta = float(
        brentq(
            lambda d: float(expit(np.clip(z_vec + d, -25.0, 25.0)).mean()) - target_mean,
            -15.0,
            15.0,
        )
    )
    return expit(np.clip(z_vec + delta, -25.0, 25.0)), delta


def main() -> None:
    model_name = "nn_emb_ve"
    X_raw, y, X_test_raw, _, _ = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(
        f"[{model_name}] Device={device} | AMP={use_amp} | CPU threads={torch.get_num_threads()}",
        flush=True,
    )

    oracle_data = load_oracle_arrays()
    oracle_v2_data = load_oracle_v2_arrays()
    tr_static, te_static, kept_vb_cols = add_view_e_static_features(
        X_raw, X_test_raw, oracle_data, oracle_v2_data
    )
    free_mem(X_raw, X_test_raw, oracle_data, oracle_v2_data)

    splits = get_cv_splits(y)
    raw_oof = np.zeros(len(tr_static), dtype=np.float64)
    raw_test_pred = np.zeros(len(te_static), dtype=np.float64)
    cal_oof = np.zeros(len(tr_static), dtype=np.float64)
    raw_fold_aucs = []
    cal_fold_means = []
    best_epochs = []

    emb_cols = list(CAT_COLS_VE) + EMB_DISCRETE_CODEBOOKS
    epochs = 18
    batch_size = 4096
    patience = 4

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)
        if use_amp:
            torch.cuda.manual_seed_all(SEED + fold)

        X_tr, X_va, X_te, _ = build_view_e_fold(
            tr_static.iloc[tr_idx],
            y[tr_idx],
            tr_static.iloc[va_idx],
            te_static,
            kept_vb_cols,
            seed=SEED + fold,
        )

        num_cols = [c for c in X_tr.columns if c not in CAT_COLS_VE]
        num_tr_np, num_va_np, num_te_np = prepare_scaled_numerics(
            X_tr, X_va, X_te, num_cols
        )
        cat_tr_np, cat_va_np, cat_te_np, cat_dims = encode_codebook_embeddings(
            X_tr, X_va, X_te, emb_cols, min_freq_high=5
        )
        free_mem(X_tr, X_va, X_te)

        X_num_tr = torch.from_numpy(num_tr_np).to(device)
        X_num_va = torch.from_numpy(num_va_np).to(device)
        X_num_te = torch.from_numpy(num_te_np).to(device)
        X_cat_tr = torch.from_numpy(cat_tr_np).to(device)
        X_cat_va = torch.from_numpy(cat_va_np).to(device)
        X_cat_te = torch.from_numpy(cat_te_np).to(device)
        y_tr_t = torch.from_numpy(y[tr_idx].astype(np.float32)).to(device)
        y_va_np = y[va_idx]

        model = EntityGatedResMLP(
            num_dim=num_tr_np.shape[1],
            cat_dims=cat_dims,
            hidden_dim=192,
            dropout=0.25,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = -1.0
        best_state = None
        best_ep = 0
        no_imp = 0
        n_tr = len(X_num_tr)

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(X_num_tr[idx], X_cat_tr[idx])
                    loss = criterion(logits, y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            va_p = predict_batches(model, X_num_va, X_cat_va, use_amp=use_amp)
            va_auc = float(roc_auc_score(y_va_np, va_p))
            if va_auc > best_auc + 1e-6:
                best_auc = va_auc
                best_state = copy.deepcopy(model.state_dict())
                best_ep = ep
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        model.load_state_dict(best_state)
        va_p = predict_batches(model, X_num_va, X_cat_va, use_amp=use_amp)
        te_p = predict_batches(model, X_num_te, X_cat_te, use_amp=use_amp)

        raw_oof[va_idx] = va_p
        raw_test_pred += te_p / N_SPLITS
        raw_fold_aucs.append(best_auc)
        best_epochs.append(best_ep)

        # Leak-free per-fold rank-logit + brentq calibration targeting train-fold prior
        u_va = rankdata(va_p) / (len(va_p) + 1.0)
        z_va = logit(np.clip(u_va, 1e-6, 1.0 - 1e-6))
        cal_va, _ = brentq_shift_only(z_va, float(y[tr_idx].mean()))
        cal_oof[va_idx] = cal_va
        cal_fold_means.append(float(cal_va.mean()))

        print(
            f"[{model_name}] Fold {fold} | raw_AUC={best_auc:.6f} | best_ep={best_ep:2d} | "
            f"emb_total={sum(e for _, e in cat_dims)} | {time.time() - ft0:.1f}s",
            flush=True,
        )
        free_mem(
            num_tr_np, num_va_np, num_te_np, cat_tr_np, cat_va_np, cat_te_np,
            X_num_tr, X_num_va, X_num_te, X_cat_tr, X_cat_va, X_cat_te,
            y_tr_t, model, best_state, optimizer, scaler,
        )
        if use_amp:
            torch.cuda.empty_cache()

    u_te = rankdata(raw_test_pred) / (len(raw_test_pred) + 1.0)
    z_te = logit(np.clip(u_te, 1e-6, 1.0 - 1e-6))
    cal_test_pred, te_delta = brentq_shift_only(z_te, float(y.mean()))

    raw_auc = float(roc_auc_score(y, raw_oof))
    raw_ll = float(log_loss(y, np.clip(raw_oof, 1e-15, 1.0 - 1e-15)))
    cal_auc = float(roc_auc_score(y, cal_oof))
    cal_ll = float(log_loss(y, np.clip(cal_oof, 1e-15, 1.0 - 1e-15)))

    raw_dir = OOF_DIR / "raw_local"
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.save(raw_dir / f"oof_{model_name}_raw.npy", raw_oof)
    np.save(raw_dir / f"pred_{model_name}_raw.npy", raw_test_pred)

    np.save(OOF_DIR / f"oof_{model_name}.npy", cal_oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", cal_test_pred)
    elapsed = round(time.time() - t0, 1)

    print(
        f"=== [{model_name}] raw_OOF_AUC={raw_auc:.6f} (LL={raw_ll:.6f}) -> "
        f"cal_OOF_AUC={cal_auc:.6f} (LL={cal_ll:.6f}, mean={cal_oof.mean():.5f}) | {elapsed}s ===",
        flush=True,
    )

    with open(REP_DIR / f"{model_name}_metrics.json", "w") as f:
        json.dump(
            {
                "model": model_name,
                "device": str(device),
                "amp": use_amp,
                "raw_oof_auc": raw_auc,
                "raw_oof_logloss": raw_ll,
                "oof_auc": cal_auc,
                "oof_logloss": cal_ll,
                "cal_oof_mean": float(cal_oof.mean()),
                "cal_test_mean": float(cal_test_pred.mean()),
                "cal_fold_means": cal_fold_means,
                "test_brentq_delta": te_delta,
                "raw_fold_aucs": raw_fold_aucs,
                "best_epochs": best_epochs,
                "time_s": elapsed,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
