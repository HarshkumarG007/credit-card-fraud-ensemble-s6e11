import ast
import inspect
import json
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import baseline  # noqa: E402
from features import _smoothed_woe_te  # noqa: E402
from utils import (  # noqa: E402
    DATA_DIR,
    OOF_DIR,
    RAW_CAT_COLS,
    REP_DIR,
    SUB_DIR,
    validate_submission,
)


@pytest.fixture(scope="module")
def raw_comp_frames():
    """Load competition CSV headers, shapes, IDs, and labels cleanly read-only."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    return train, test, sample_sub


@pytest.mark.requires_kaggle_data
def test_raw_dataset_schema_and_counts(raw_comp_frames) -> None:
    train, test, sample_sub = raw_comp_frames
    assert train.shape == (699960, 26)
    assert test.shape == (299984, 25)
    assert sample_sub.shape == (299984, 2)
    assert not train.isna().any().any()
    assert not test.isna().any().any()
    assert train["id"].is_unique and test["id"].is_unique
    assert set(train["id"]).isdisjoint(set(test["id"]))
    assert test["id"].equals(sample_sub["id"])
    assert set(train["is_fraud"].unique()) == {0, 1}
    for col in RAW_CAT_COLS:
        assert set(test[col].unique()).issubset(set(train[col].unique()))


@pytest.mark.requires_kaggle_data
def test_submissions_schema_alignment_and_bounds(raw_comp_frames, tmp_path: Path) -> None:
    _, _, sample_sub = raw_comp_frames
    sub_files = [
        SUB_DIR / "submission.csv",
        SUB_DIR / "submission_rank_blend.csv",
        SUB_DIR / "submission_safe_blend.csv",
    ]
    for path in sub_files:
        assert path.exists(), f"Missing submission file: {path}"
        df = pd.read_csv(path)
        assert list(df.columns) == ["id", "is_fraud"]
        assert len(df) == 299984
        assert df["id"].equals(sample_sub["id"])
        vals = df["is_fraud"].values
        assert np.isfinite(vals).all()
        assert (vals >= 0.0).all() and (vals <= 1.0).all()
        assert float(np.std(vals)) > 0.05
        assert int(df["is_fraud"].nunique()) > 10000

    # Verify validate_submission catches schema corruption cleanly
    bad_df = sample_sub.copy()
    bad_df["is_fraud"] = 1.5
    with pytest.raises(AssertionError):
        validate_submission(bad_df, sample_sub, tmp_path / "bad.csv")


def test_baseline_uses_shared_validate_submission_and_clean_artifacts() -> None:
    src_text = inspect.getsource(baseline)
    assert "def validate_submission(" not in src_text
    assert baseline.validate_submission is validate_submission
    assert not (ROOT_DIR / "catboost_info").exists()
    assert not (OOF_DIR / "baseline_lgb_metrics.json").exists()
    assert (REP_DIR / "baseline_metrics.json").exists()


@pytest.mark.requires_kaggle_data
def test_slot1_vs_slot2_concordance() -> None:
    s1 = pd.read_csv(SUB_DIR / "submission.csv")["is_fraud"].values
    s2 = pd.read_csv(SUB_DIR / "submission_rank_blend.csv")["is_fraud"].values
    r, _ = spearmanr(s1, s2)
    assert float(r) > 0.990, f"Low Slot 1 vs Slot 2 Spearman concordance: {r:.6f}"


def _make_subsample_fixture(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Create fast balanced fixture preserving discrete codebooks and oracle schema."""
    features = [c for c in test.columns if c != "id"]
    pos_df = train[train["is_fraud"] == 1].head(240)
    neg_df = train[train["is_fraud"] == 0].head(960)
    tr_va = pd.concat([pos_df, neg_df], axis=0, ignore_index=True)
    y_sub = tr_va["is_fraud"].astype(np.int32).values
    X_raw_sub = tr_va[features].copy()
    X_test_sub = test[features].head(300).copy()

    n_sub = len(X_raw_sub)
    n_te = len(X_test_sub)
    rng = np.random.default_rng(42)
    oracle_v1 = {}
    for k in (
        "orig_lgb_logit", "orig_cat_logit", "orig_pred_logit",
        "orig_te_mc", "orig_te_am", "orig_te_age", "orig_te_cvv",
        "orig_te_am_cvv", "orig_te_mrs_b5", "orig_te_vel_b5",
    ):
        oracle_v1[f"{k}_tr"] = rng.normal(0.0, 0.5, size=n_sub).astype(np.float32)
        oracle_v1[f"{k}_te"] = rng.normal(0.0, 0.5, size=n_te).astype(np.float32)

    oracle_v2 = {}
    for k in ("orig_stump_logit", "orig_gam_logit", "orig_v2_blend_logit"):
        oracle_v2[f"{k}_tr"] = rng.normal(0.0, 0.5, size=n_sub).astype(np.float32)
        oracle_v2[f"{k}_te"] = rng.normal(0.0, 0.5, size=n_te).astype(np.float32)

    return X_raw_sub, y_sub, X_test_sub, oracle_v1, oracle_v2


@pytest.mark.requires_kaggle_data
def test_view_d_and_view_e_zero_leakage_fixture(raw_comp_frames) -> None:
    # Heavy imports deferred here — build_view_d/e chain into catboost which is not in CI
    from build_view_d import (  # noqa: E402
        CAT_COLS_VD,
        add_view_d_static_features,
        build_view_d_fold,
    )
    from build_view_e import (  # noqa: E402
        CAT_COLS_VE,
        add_view_e_static_features,
        build_view_e_fold,
    )
    train, test, _ = raw_comp_frames
    X_raw_sub, y_sub, X_te_sub, oracle_v1, oracle_v2 = _make_subsample_fixture(train, test)

    tr_idx = np.arange(0, 900)
    va_idx = np.arange(900, 1200)
    perm = np.random.default_rng(777).permutation(len(va_idx))
    inv_perm = np.argsort(perm)

    # View D check (134 cols)
    tr_d, te_d, kept_d = add_view_d_static_features(X_raw_sub, X_te_sub, oracle_v1)
    Xd_tr1, Xd_va1, Xd_te1, vd_te_cols = build_view_d_fold(
        tr_d.iloc[tr_idx], y_sub[tr_idx], tr_d.iloc[va_idx], te_d, kept_d, seed=42
    )
    Xd_tr2, Xd_va2_perm, _, _ = build_view_d_fold(
        tr_d.iloc[tr_idx], y_sub[tr_idx], tr_d.iloc[va_idx].iloc[perm], None, kept_d, seed=42
    )
    Xd_va1_r = Xd_va1.reset_index(drop=True)
    Xd_va2 = Xd_va2_perm.iloc[inv_perm].reset_index(drop=True)
    assert Xd_tr1.shape[1] == 134
    chk_d = vd_te_cols + [c for c in Xd_tr1.columns if "_q32" in c or "_q64" in c]
    assert max(float(np.max(np.abs(Xd_tr1[c].values - Xd_tr2[c].values))) for c in chk_d) == 0.0
    assert max(float(np.max(np.abs(Xd_va1_r[c].values - Xd_va2[c].values))) for c in chk_d) == 0.0
    for c in [col for col in Xd_tr1.columns if col not in CAT_COLS_VD]:
        assert np.isfinite(Xd_tr1[c].values).all() and np.isfinite(Xd_te1[c].values).all()

    # View E check (143 cols)
    tr_e, te_e, kept_e = add_view_e_static_features(X_raw_sub, X_te_sub, oracle_v1, oracle_v2)
    Xe_tr1, Xe_va1, Xe_te1, ve_te_cols = build_view_e_fold(
        tr_e.iloc[tr_idx], y_sub[tr_idx], tr_e.iloc[va_idx], te_e, kept_e, seed=42
    )
    Xe_tr2, Xe_va2_perm, _, _ = build_view_e_fold(
        tr_e.iloc[tr_idx], y_sub[tr_idx], tr_e.iloc[va_idx].iloc[perm], None, kept_e, seed=42
    )
    Xe_va1_r = Xe_va1.reset_index(drop=True)
    Xe_va2 = Xe_va2_perm.iloc[inv_perm].reset_index(drop=True)
    assert Xe_tr1.shape[1] == 143
    chk_e = ve_te_cols + [c for c in Xe_tr1.columns if "_q32" in c or "_q64" in c]
    assert max(float(np.max(np.abs(Xe_tr1[c].values - Xe_tr2[c].values))) for c in chk_e) == 0.0
    assert max(float(np.max(np.abs(Xe_va1_r[c].values - Xe_va2[c].values))) for c in chk_e) == 0.0
    for c in [col for col in Xe_tr1.columns if col not in CAT_COLS_VE]:
        assert np.isfinite(Xe_tr1[c].values).all() and np.isfinite(Xe_te1[c].values).all()


def test_smoothed_woe_te_label_shuffle_null() -> None:
    rng = np.random.default_rng(123)
    keys = pd.Series(rng.choice(["a", "b", "c", "d", "e"], size=5000))
    y_perm = rng.permutation(np.r_[np.ones(250, dtype=np.int32), np.zeros(4750, dtype=np.int32)])
    tr_te, _ = _smoothed_woe_te(keys, y_perm, [], smooth_m=20.0, inner_splits=5, seed=42)
    assert float(np.std(tr_te)) < 0.35


def test_core_woe_te_permutation_invariance_synthetic() -> None:
    """CI-safe zero-leakage test verifying _smoothed_woe_te invariance under val permutation."""
    rng = np.random.default_rng(42)
    tr_keys = pd.Series(rng.choice([f"k_{i}" for i in range(40)], size=2000))
    va_keys = pd.Series(rng.choice([f"k_{i}" for i in range(45)], size=600))
    te_keys = pd.Series(rng.choice([f"k_{i}" for i in range(45)], size=400))
    y_tr = (rng.random(2000) < 0.05).astype(np.int32)

    perm = rng.permutation(len(va_keys))
    inv_perm = np.argsort(perm)

    tr1, oth1 = _smoothed_woe_te(tr_keys, y_tr, [va_keys, te_keys], smooth_m=15.0, inner_splits=5, seed=42)
    tr2, oth2 = _smoothed_woe_te(tr_keys, y_tr, [va_keys.iloc[perm].reset_index(drop=True)], smooth_m=15.0, inner_splits=5, seed=42)
    assert float(np.max(np.abs(tr1 - tr2))) == 0.0
    assert float(np.max(np.abs(oth1[0] - oth2[0][inv_perm]))) == 0.0
    assert np.isfinite(tr1).all() and np.isfinite(oth1[0]).all() and np.isfinite(oth1[1]).all()


def test_imbalanced_diagnostics_artifact_sanity() -> None:
    diag_path = REP_DIR / "final_imbalanced_diagnostics.json"
    assert diag_path.exists(), f"Missing {diag_path}; run src/evaluate_imbalanced.py first."
    with open(diag_path) as f:
        diag = json.load(f)

    s1 = diag["slot1_ensemble"]
    single = diag["best_single_model"]
    assert s1["roc_auc"] > single["roc_auc"] > 0.945729
    assert s1["pr_auc"] > single["pr_auc"] > 10.0 * s1["base_rate"]
    assert s1["brier_score"] < single["brier_score"] < 0.015
    for model_blk in (s1, single):
        for thr_blk in model_blk["thresholds"].values():
            cm_sum = thr_blk["tn"] + thr_blk["fp"] + thr_blk["fn"] + thr_blk["tp"]
            assert cm_sum == 699960
            assert 0.0 <= thr_blk["precision"] <= 1.0
            assert 0.0 <= thr_blk["recall"] <= 1.0


def test_kaggle_notebook_structure_and_syntax() -> None:
    nb_path = ROOT_DIR / "notebooks" / "s6e11_final_pipeline.ipynb"
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    with open(nb_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 5
    full_src = "\n".join(c.source for c in code_cells)
    for cell in code_cells:
        ast.parse(cell.source)
    assert "/kaggle/input/playground-series-s6e11" in full_src
    assert "credit_card_fraud_2026.csv" in full_src
    assert "validate_submission" in full_src
