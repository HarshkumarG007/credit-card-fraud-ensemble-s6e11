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
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import QuantileTransformer
import torch.nn as nn

from utils import (
    BIN_FLAGS, N_SPLITS, OOF_DIR, RAW_CAT_COLS, REP_DIR, SEED,
    free_mem, get_cv_splits, load_raw_data, oof_exists,
)

warnings.filterwarnings("ignore")


class ResBlock(nn.Module):
    """Pre-norm residual SiLU block for tabular embeddings."""

    def __init__(self, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabularResNet(nn.Module):
    """Compact Tabular ResNet/MLP with entity embeddings and quantile-scaled numerics."""

    def __init__(self, num_dim: int, cat_dims: list[tuple[int, int]], hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(card, emb_dim) for card, emb_dim in cat_dims])
        emb_total = sum(e for _, e in cat_dims)
        self.in_proj = nn.Sequential(
            nn.Linear(num_dim + emb_total, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = ResBlock(hidden_dim, dropout=dropout)
        self.block2 = ResBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=1)
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(h).squeeze(1)


def encode_categoricals_fold(
    tr_df: pd.DataFrame, va_df: pd.DataFrame, te_df: pd.DataFrame, cat_cols: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Map categories strictly from tr_df (0 reserved for unknown) and compute embedding sizes."""
    tr_arr = np.zeros((len(tr_df), len(cat_cols)), dtype=np.int64)
    va_arr = np.zeros((len(va_df), len(cat_cols)), dtype=np.int64)
    te_arr = np.zeros((len(te_df), len(cat_cols)), dtype=np.int64)
    cat_dims = []

    for i, col in enumerate(cat_cols):
        uniques = pd.Index(tr_df[col].unique())
        # Shift known codes by +1 so 0 is strictly unseen fallback
        tr_idx = uniques.get_indexer(tr_df[col]) + 1
        va_idx = uniques.get_indexer(va_df[col]) + 1
        te_idx = uniques.get_indexer(te_df[col]) + 1
        tr_arr[:, i] = np.where(tr_idx > 0, tr_idx, 0)
        va_arr[:, i] = np.where(va_idx > 0, va_idx, 0)
        te_arr[:, i] = np.where(te_idx > 0, te_idx, 0)
        card = len(uniques) + 1
        emb_dim = min(16, max(4, (card + 1) // 2))
        cat_dims.append((card, emb_dim))

    return tr_arr, va_arr, te_arr, cat_dims


@torch.no_grad()
def predict_batches(model: nn.Module, x_num: torch.Tensor, x_cat: torch.Tensor, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(x_num), batch_size):
        logits = model(x_num[i:i + batch_size], x_cat[i:i + batch_size])
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    model_name = "nn"
    X_raw, y, X_test_raw, _, features = load_raw_data()

    if oof_exists(model_name):
        oof = np.load(OOF_DIR / f"oof_{model_name}.npy")
        auc = float(roc_auc_score(y, oof))
        print(f"[SKIP] {model_name} already exists | OOF AUC={auc:.6f}", flush=True)
        return

    t0 = time.time()
    for df in (X_raw, X_test_raw):
        df["is_velocity_zero"] = (df["velocity_score"] == 0).astype(np.float32)
        df["is_mrs_below_13_1"] = (df["merchant_risk_score"] < 13.1).astype(np.float32)

    cont_cols = [
        "merchant_risk_score", "velocity_score", "amount_usd", "hours_since_last_txn",
        "distance_from_home_km", "account_balance_usd", "customer_age", "card_age_months",
        "txn_count_last_24h", "cvv_retry_count", "prior_disputes", "day_of_week", "time_of_day_hour",
    ]
    bin_cols = BIN_FLAGS + ["is_velocity_zero", "is_mrs_below_13_1"]
    emb_cat_cols = RAW_CAT_COLS + [
        "customer_age", "card_age_months", "cvv_retry_count",
        "prior_disputes", "txn_count_last_24h", "day_of_week", "time_of_day_hour",
    ]

    splits = get_cv_splits(y)
    oof = np.zeros(len(X_raw), dtype=np.float64)
    test_pred = np.zeros(len(X_test_raw), dtype=np.float64)
    fold_aucs = []
    best_epochs = []

    epochs = 20
    batch_size = 4096
    patience = 4

    for fold, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.time()
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED + fold)
        num_tr = qt.fit_transform(X_raw.iloc[tr_idx][cont_cols].values).astype(np.float32)
        num_va = qt.transform(X_raw.iloc[va_idx][cont_cols].values).astype(np.float32)
        num_te = qt.transform(X_test_raw[cont_cols].values).astype(np.float32)

        bin_tr = X_raw.iloc[tr_idx][bin_cols].values.astype(np.float32)
        bin_va = X_raw.iloc[va_idx][bin_cols].values.astype(np.float32)
        bin_te = X_test_raw[bin_cols].values.astype(np.float32)

        X_num_tr = torch.from_numpy(np.hstack([num_tr, bin_tr]))
        X_num_va = torch.from_numpy(np.hstack([num_va, bin_va]))
        X_num_te = torch.from_numpy(np.hstack([num_te, bin_te]))

        cat_tr_np, cat_va_np, cat_te_np, cat_dims = encode_categoricals_fold(
            X_raw.iloc[tr_idx], X_raw.iloc[va_idx], X_test_raw, emb_cat_cols
        )
        X_cat_tr = torch.from_numpy(cat_tr_np)
        X_cat_va = torch.from_numpy(cat_va_np)
        X_cat_te = torch.from_numpy(cat_te_np)
        y_tr_t = torch.from_numpy(y[tr_idx].astype(np.float32))
        y_va_np = y[va_idx]

        model = TabularResNet(num_dim=X_num_tr.shape[1], cat_dims=cat_dims, hidden_dim=256, dropout=0.2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = -1.0
        best_state = None
        best_ep = 0
        no_imp = 0
        n_tr = len(X_num_tr)

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr)
            for i in range(0, n_tr, batch_size):
                idx = perm[i:i + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = model(X_num_tr[idx], X_cat_tr[idx])
                loss = criterion(logits, y_tr_t[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

            va_p = predict_batches(model, X_num_va, X_cat_va)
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
        va_p = predict_batches(model, X_num_va, X_cat_va)
        te_p = predict_batches(model, X_num_te, X_cat_te)
        oof[va_idx] = va_p
        test_pred += te_p / N_SPLITS
        fold_aucs.append(best_auc)
        best_epochs.append(best_ep)
        print(
            f"[{model_name}] Fold {fold} | AUC={best_auc:.6f} | best_epoch={best_ep:2d} | {time.time()-ft0:.1f}s",
            flush=True,
        )
        free_mem(
            qt, num_tr, num_va, num_te, bin_tr, bin_va, bin_te,
            X_num_tr, X_num_va, X_num_te, cat_tr_np, cat_va_np, cat_te_np,
            X_cat_tr, X_cat_va, X_cat_te, y_tr_t, model, best_state, optimizer,
        )

    full_auc = float(roc_auc_score(y, oof))
    full_ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
    np.save(OOF_DIR / f"oof_{model_name}.npy", oof)
    np.save(OOF_DIR / f"pred_{model_name}.npy", test_pred)
    elapsed = round(time.time() - t0, 1)
    print(f"=== [{model_name}] Full OOF AUC={full_auc:.6f} | LogLoss={full_ll:.6f} | {elapsed}s ===", flush=True)

    with open(REP_DIR / "nn_metrics.json", "w") as f:
        json.dump({
            "model": model_name,
            "oof_auc": full_auc,
            "oof_logloss": full_ll,
            "fold_aucs": fold_aucs,
            "best_epochs": best_epochs,
            "time_s": elapsed,
        }, f, indent=2)


if __name__ == "__main__":
    main()
