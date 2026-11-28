import ctypes
import gc
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

try:
    import psutil
except ImportError:
    psutil = None

SEED = 42
N_SPLITS = 5

DATA_DIR = Path("playground-series-s6e11")
OOF_DIR = Path("oof")
SUB_DIR = Path("submissions")
REP_DIR = Path("reports")

RAW_CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BIN_FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

for _d in (OOF_DIR, SUB_DIR, REP_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def get_ram_used_gb() -> float:
    """Return current system RAM used in GiB."""
    if psutil is not None:
        return float(psutil.virtual_memory().used / (1024.0 ** 3))

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return float((stat.ullTotalPhys - stat.ullAvailPhys) / (1024.0 ** 3))


def load_raw_data() -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, List[str]]:
    """Load competition CSVs with immediate float32/int8/int32 downcasting."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    features = [c for c in test.columns if c != "id"]
    y = train["is_fraud"].astype(np.int32).values

    X_raw = train[features].copy()
    X_test_raw = test[features].copy()
    del train, test
    gc.collect()

    for df in (X_raw, X_test_raw):
        for c in BIN_FLAGS:
            df[c] = df[c].astype(np.int8)
        for c in features:
            if c not in RAW_CAT_COLS and c not in BIN_FLAGS:
                if pd.api.types.is_float_dtype(df[c]):
                    df[c] = df[c].astype(np.float32)
                elif pd.api.types.is_integer_dtype(df[c]):
                    df[c] = df[c].astype(np.int32)

    return X_raw, y, X_test_raw, sample_sub, features


def find_original_data_path() -> Path | None:
    """Locate credit_card_fraud_2026.csv without modifying playground-series-s6e11/."""
    candidates = [
        Path("external/credit_card_fraud_2026.csv"),
        DATA_DIR / "External" / "credit_card_fraud_2026.csv",
        DATA_DIR / "external" / "credit_card_fraud_2026.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_original_data(features: List[str]) -> Tuple[pd.DataFrame, np.ndarray] | None:
    """Load original 20k dataset read-only with exact schema alignment to competition features."""
    orig_path = find_original_data_path()
    if orig_path is None:
        return None
    orig = pd.read_csv(orig_path)
    y_orig = orig["is_fraud"].astype(np.int32).values
    X_orig = orig[features].copy()
    del orig
    gc.collect()

    for c in BIN_FLAGS:
        X_orig[c] = X_orig[c].astype(np.int8)
    for c in features:
        if c not in RAW_CAT_COLS and c not in BIN_FLAGS:
            if pd.api.types.is_float_dtype(X_orig[c]):
                X_orig[c] = X_orig[c].astype(np.float32)
            elif pd.api.types.is_integer_dtype(X_orig[c]):
                X_orig[c] = X_orig[c].astype(np.int32)
    return X_orig, y_orig


def get_cv_splits(y: np.ndarray, n_splits: int = N_SPLITS, seed: int = SEED):
    """Return canonical StratifiedKFold splits shared across all models."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def oof_exists(model_name: str) -> bool:
    """Return True when both OOF and test predictions exist for resume safety."""
    return (OOF_DIR / f"oof_{model_name}.npy").exists() and (OOF_DIR / f"pred_{model_name}.npy").exists()


def validate_submission(sub_df: pd.DataFrame, sample_sub: pd.DataFrame, path: Path) -> None:
    """Validate submission schema, ID alignment, finiteness, and [0, 1] probability bounds."""
    assert list(sub_df.columns) == ["id", "is_fraud"], f"Invalid columns: {list(sub_df.columns)}"
    assert len(sub_df) == len(sample_sub), f"Row count mismatch: {len(sub_df)} vs {len(sample_sub)}"
    assert sub_df["id"].equals(sample_sub["id"]), "ID alignment mismatch against sample_submission.csv!"
    assert not sub_df["is_fraud"].isna().any(), "NaNs found in predictions!"
    vals = sub_df["is_fraud"].values
    assert np.isfinite(vals).all(), "Non-finite values found in predictions!"
    assert (vals >= 0.0).all() and (vals <= 1.0).all(), "Predictions outside [0.0, 1.0]!"
    sub_df.to_csv(path, index=False)
    print(
        f"Validated & saved submission: {path} | rows={len(sub_df)} | "
        f"mean={vals.mean():.6f} | min={vals.min():.6f} | max={vals.max():.6f}",
        flush=True,
    )


def free_mem(*objs) -> None:
    """Drop references and force garbage collection between folds/models."""
    for o in objs:
        del o
    gc.collect()
