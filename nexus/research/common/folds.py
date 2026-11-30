"""
nexus/research/common/folds.py — Read-Only Competition Loader & Precision Helpers
=================================================================================
Reads `playground-series-s6e11/` CSVs strictly read-only with bounded threads
(`<= 10`), compact `float32`/`int32` types (`< 11.5 GiB` RAM ceiling), canonical
5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits,
and precision-safe JSON serialization complying with `export_gate.py` (`v1.2.0`).

Never imports `src.*` or `backend.*`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "playground-series-s6e11"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
EXTERNAL_CSV = DATA_DIR / "External" / "credit_card_fraud_2026.csv"

CATEGORICAL_COLS: tuple[str, ...] = (
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
)

FLAG_COLS: tuple[str, ...] = (
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
)

NUMERIC_COLS: tuple[str, ...] = (
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
)

ALL_RAW_FEATURES: tuple[str, ...] = NUMERIC_COLS + CATEGORICAL_COLS + FLAG_COLS
MAX_THREADS = 10


def enforce_resource_limits() -> None:
    """Cap native BLAS / OpenMP / loky thread pools at 10 per AGENTS.md §3."""
    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        os.environ[env_key] = str(MAX_THREADS)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def r6(val: float) -> float:
    """Round strictly to <= 6 decimal places while clamping < 1e-6 magnitudes to 0.0."""
    x = float(val)
    if not math.isfinite(x):
        return 0.0
    rounded = round(x, 6)
    return 0.0 if abs(rounded) < 1e-6 else rounded


def r5(val: float) -> float:
    x = float(val)
    if not math.isfinite(x):
        return 0.0
    rounded = round(x, 5)
    return 0.0 if abs(rounded) < 1e-5 else rounded


def r4(val: float) -> float:
    x = float(val)
    if not math.isfinite(x):
        return 0.0
    rounded = round(x, 4)
    return 0.0 if abs(rounded) < 1e-4 else rounded


def clamp01(val: float) -> float:
    return r6(max(0.0, min(1.0, float(val))))


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _downcast_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].astype(np.float32)
    for col in FLAG_COLS:
        if col in df.columns:
            df[col] = df[col].astype(np.int8)
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")
    if "is_fraud" in df.columns:
        df["is_fraud"] = df["is_fraud"].astype(np.int8)
    return df


def load_competition_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read train, test, and external reference CSVs strictly read-only."""
    enforce_resource_limits()
    for p in (TRAIN_CSV, TEST_CSV, EXTERNAL_CSV):
        if not p.is_file():
            raise FileNotFoundError(f"Missing read-only competition file: {p}")

    train_df = _downcast_df(pd.read_csv(TRAIN_CSV))
    test_df = _downcast_df(pd.read_csv(TEST_CSV))
    ext_df = _downcast_df(pd.read_csv(EXTERNAL_CSV))
    gc.collect()
    return train_df, test_df, ext_df


def get_canonical_folds(y: np.ndarray) -> np.ndarray:
    """Return canonical 5-fold stratified assignment (StratifiedKFold(5, shuffle=True, random_state=42))."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.empty(y.shape[0], dtype=np.int32)
    dummy = np.zeros(y.shape[0], dtype=np.int8)
    for fold_idx, (_, va_idx) in enumerate(skf.split(dummy, y)):
        folds[va_idx] = fold_idx
    return folds
