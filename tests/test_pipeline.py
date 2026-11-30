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

from sklearn.model_selection import StratifiedKFold

import baseline  # noqa: E402
from ensemble import run_strict_nested_stacking_protocol  # noqa: E402
from features import _smoothed_woe_te  # noqa: E402
from research.stats_helpers import calibration_profile, paired_fold_delta_summary  # noqa: E402
from research.track_data_synth import compute_exact_24col_duplicates  # noqa: E402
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


def test_strict_nested_stacking_val_label_isolation_synthetic() -> None:
    """Prove outer validation labels cannot influence universe filter, Spearman dedup, HPs, or weights."""
    rng = np.random.default_rng(42)
    n = 600
    y = np.r_[np.ones(45, dtype=np.int32), np.zeros(n - 45, dtype=np.int32)]
    rng.shuffle(y)
    signal = np.where(y == 1, 0.72, 0.08)
    m0 = np.clip(signal + rng.normal(0.0, 0.06, n), 1e-4, 1 - 1e-4)
    m1 = np.clip(m0 + rng.normal(0.0, 0.002, n), 1e-4, 1 - 1e-4)
    m2 = np.clip(signal + rng.normal(0.0, 0.08, n), 1e-4, 1 - 1e-4)
    m3 = np.clip(rng.uniform(0.01, 0.5, n), 1e-4, 1 - 1e-4)
    oof_mat = np.column_stack([m0, m1, m2, m3])
    names = ["strong_a", "near_clone", "diverse_b", "noise_c"]
    splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(np.zeros(n), y))

    man1, pred_tuned_1, pred_fixed_1 = run_strict_nested_stacking_protocol(
        oof_mat,
        y,
        names,
        splits,
        r_cuts=(0.995, 0.98),
        c_grid=(0.05, 0.25),
        fixed_r_cut=0.995,
        fixed_c=0.10,
        min_rank_auc=0.70,
        inner_splits=2,
        seed=42,
    )

    # Corrupt validation labels strictly inside outer fold 0
    y_corrupt = y.copy()
    va0 = splits[0][1]
    y_corrupt[va0] = 1 - y_corrupt[va0]
    man2, pred_tuned_2, pred_fixed_2 = run_strict_nested_stacking_protocol(
        oof_mat,
        y_corrupt,
        names,
        splits,
        r_cuts=(0.995, 0.98),
        c_grid=(0.05, 0.25),
        fixed_r_cut=0.995,
        fixed_c=0.10,
        min_rank_auc=0.70,
        inner_splits=2,
        seed=42,
    )

    f0_1, f0_2 = man1["fold_manifests"][0], man2["fold_manifests"][0]
    assert f0_1["inner_selected_r_cut"] == f0_2["inner_selected_r_cut"]
    assert f0_1["inner_selected_C"] == f0_2["inner_selected_C"]
    assert f0_1["tuned_kept_models"] == f0_2["tuned_kept_models"]
    assert f0_1["top_fold_weights"] == f0_2["top_fold_weights"]
    assert float(np.max(np.abs(pred_tuned_1[va0] - pred_tuned_2[va0]))) == 0.0
    assert float(np.max(np.abs(pred_fixed_1[va0] - pred_fixed_2[va0]))) == 0.0


def test_dynamic_exact_duplicate_detection_synthetic() -> None:
    """Verify ML-02 duplicate checker detects actual duplicates instead of returning hardcoded zeros."""
    X_tr = pd.DataFrame({"a": [1.0, 2.0, 1.0, 3.0, 1.0], "b": ["x", "y", "x", "z", "x"]})
    X_te = pd.DataFrame({"a": [1.0, 9.0, 1.0, 2.0], "b": ["x", "q", "x", "y"]})
    dups = compute_exact_24col_duplicates(X_tr, X_te, ["a", "b"])
    assert dups["exact_24col_dups_train"] == 2
    assert dups["exact_24col_dups_test"] == 1
    assert dups["exact_24col_test_in_train"] == 3


def test_calibration_profile_separation_quantile_vs_fixed() -> None:
    """Verify quantile & fixed-width ECE/Brier detect miscalibration while rank AUC stays monotone-invariant."""
    rng = np.random.default_rng(7)
    n = 4000
    z = rng.normal(-3.5, 1.5, size=n)
    p_true = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p_true).astype(np.int32)
    p_miscal = 1.0 / (1.0 + np.exp(-(z + 2.0)))

    cal_good = calibration_profile(y, p_true, n_bins=15)
    cal_bad = calibration_profile(y, p_miscal, n_bins=15)
    assert abs(cal_good["roc_auc"] - cal_bad["roc_auc"]) < 1e-10
    assert cal_bad["ece_quantile15"] > cal_good["ece_quantile15"] * 5.0
    assert cal_bad["ece_fixed15"] > cal_good["ece_fixed15"] * 5.0
    assert cal_bad["brier"] > cal_good["brier"]
    assert abs(cal_bad["cal_intercept"]) > abs(cal_good["cal_intercept"]) + 1.0


def test_m6_manifests_and_statistical_audit_artifacts() -> None:
    """Verify committed M6 provenance, nested stacking, calibration separation, and BH-FDR manifests."""
    paired = paired_fold_delta_summary([0.91, 0.92, 0.93, 0.90, 0.94], [0.90, 0.91, 0.92, 0.89, 0.93])
    assert paired["wins"] == 5 and paired["mean_delta"] > 0.0 and paired["t_ci_95"][0] > 0.0

    nested_man = json.loads((REP_DIR / "nested_stack_manifest.json").read_text(encoding="utf-8"))
    assert nested_man["protocol_version"] == "2.2-M6-strict-nested"
    assert len(nested_man["fold_manifests"]) == 5
    assert 0.9490 < nested_man["strict_tuned_nested"]["oof_roc_auc"] < 0.9500
    assert 0.9490 < nested_man["strict_fixed_hp_nested"]["oof_roc_auc"] < 0.9500

    prov = json.loads((REP_DIR / "external_data_provenance.json").read_text(encoding="utf-8"))
    assert prov["record_overlap_audit"]["dup24_train_in_orig"] == 0
    assert prov["record_overlap_audit"]["dup24_test_in_orig"] == 0
    assert len(prov["external_dataset"]["sha256"]) == 64
    assert len(prov["competition_datasets"]["train_csv"]["sha256"]) == 64

    diag = json.loads((REP_DIR / "final_imbalanced_diagnostics.json").read_text(encoding="utf-8"))
    cal_cmp = diag["calibration_comparison"]
    assert cal_cmp["slot1_ensemble"]["calibration_metrics"]["pooled_ece_fixed15"] > 0.0
    assert len(cal_cmp["slot1_ensemble"]["fold_records"]) == 5

    exp_audit = json.loads((REP_DIR / "experiment_statistical_audit.json").read_text(encoding="utf-8"))
    assert exp_audit["n_paired_comparisons"] >= 10
    assert exp_audit["autopsy_eval_scope_counts"]["fold0_probe"] >= 1
    for rec in exp_audit["comparisons"]:
        assert 0.0 <= rec["p_value"] <= 1.0
        assert 0.0 <= rec["fdr_q_value"] <= 1.0
