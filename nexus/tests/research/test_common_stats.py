"""
nexus/tests/research/test_common_stats.py — Clean-Room N2 Math & Registry Tests
==============================================================================
Verifies all N2 statistical primitives (`stats.py`), nested rank-logit OOF
reconstructor (`derive_blend_oof.py`), and pre-registered `hypotheses.yaml`
purely on synthetic / offline inputs (zero competition CSV or OOF access).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from nexus.research.common.derive_blend_oof import (
    fit_predict_nested_rank_logit,
    load_kept_models_from_manifest,
    rank_logit_transform,
)
from nexus.research.common.stats import (
    K_MIN,
    bh_fdr,
    cohens_h,
    haldane_anscombe_log_or,
    hanley_mcneil_auc_ci,
    hanley_mcneil_auc_se,
    k_anonymize_cells,
    stratified_bootstrap_auc_ci,
)

ROOT = Path(__file__).resolve().parents[3]


def test_bh_fdr_monotonic_and_validates_bounds():
    raw = [0.001, 0.04, 0.03, 0.25, 0.0005]
    q = bh_fdr(raw)
    assert len(q) == len(raw)
    # Sorted by p should give non-decreasing q
    pairs = sorted(zip(raw, q), key=lambda x: x[0])
    for i in range(len(pairs) - 1):
        assert pairs[i][1] <= pairs[i + 1][1] + 1e-12
    assert all(0.0 <= val <= 1.0 for val in q)
    assert bh_fdr([]) == []

    with pytest.raises(ValueError):
        bh_fdr([0.5, -0.01])
    with pytest.raises(ValueError):
        bh_fdr([float("nan")])


def test_hanley_mcneil_and_cohens_h_and_haldane():
    se = hanley_mcneil_auc_se(0.94, n_pos=1000, n_neg=50000)
    assert 0.0 < se < 0.01
    se2, lo, hi = hanley_mcneil_auc_ci(0.94, n_pos=1000, n_neg=50000)
    assert se == pytest.approx(se2)
    assert lo < 0.94 < hi

    # Zero-cell continuity stability in Haldane-Anscombe
    res = haldane_anscombe_log_or(0, 100, 10, 90)
    assert res["log_or"] < 0.0
    assert res["se"] > 0.0
    assert 0.0 < res["p"] <= 1.0

    # Cohen's h antisymmetry and sign
    h_pos = cohens_h(0.08, 0.01)
    h_neg = cohens_h(0.01, 0.08)
    assert h_pos > 0.0
    assert h_pos == pytest.approx(-h_neg)


def test_stratified_bootstrap_auc_ci_deterministic_and_bounded():
    rng = np.random.default_rng(7)
    y = np.array([0] * 450 + [1] * 50, dtype=np.int8)
    scores = np.clip(0.15 + 0.55 * y + rng.normal(0.0, 0.12, size=500), 1e-4, 1 - 1e-4)

    p1, se1, lo1, hi1 = stratified_bootstrap_auc_ci(y, scores, n_boot=40, seed=42)
    p2, se2, lo2, hi2 = stratified_bootstrap_auc_ci(y, scores, n_boot=40, seed=42)
    assert (p1, se1, lo1, hi1) == (p2, se2, lo2, hi2)
    assert 0.5 < lo1 <= p1 <= hi1 <= 1.0
    assert se1 > 0.0


def test_k_anonymize_cells_enforces_k50():
    rows = [{"cell": "a", "n": 49}, {"cell": "b", "n": 50}, {"cell": "c", "n": 120}]
    kept, dropped = k_anonymize_cells(rows)
    assert K_MIN == 50
    assert dropped == 1
    assert [r["cell"] for r in kept] == ["b", "c"]

    with pytest.raises((TypeError, ValueError)):
        k_anonymize_cells([{"n": True}])


def test_derive_blend_oof_synthetic_zero_val_leakage():
    rng = np.random.default_rng(123)
    n = 500
    y = np.array(([0] * 9 + [1]) * 50, dtype=np.int8)
    folds = (np.arange(n, dtype=np.int32) // 10) % 5
    base_signal = y.astype(np.float64) * 2.5 - 1.25
    m1 = 1.0 / (1.0 + np.exp(-(base_signal + rng.normal(0.0, 0.6, n))))
    m2 = 1.0 / (1.0 + np.exp(-(base_signal * 0.8 + rng.normal(0.0, 0.7, n))))
    oofs = {"m1": m1, "m2": m2}
    kept = [["m1", "m2"]] * 5

    p_ref = fit_predict_nested_rank_logit(oofs, y, folds, kept, c_reg=0.10)
    # Corrupting fold-0 validation labels must produce IDENTICAL fold-0 validation predictions
    y_flipped_f0 = y.copy()
    f0_mask = folds == 0
    y_flipped_f0[f0_mask] = 1 - y_flipped_f0[f0_mask]
    p_flipped = fit_predict_nested_rank_logit(oofs, y_flipped_f0, folds, kept, c_reg=0.10)

    assert np.max(np.abs(p_ref[f0_mask] - p_flipped[f0_mask])) == 0.0
    assert np.all((p_ref > 0.0) & (p_ref < 1.0))

    with pytest.raises(ValueError):
        rank_logit_transform(np.array([0.2, float("nan")]))


def test_load_kept_models_from_synthetic_manifest(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "strict_fixed_hp_nested": {"C": 0.15},
                "fold_manifests": [
                    {"fold": 1, "fixed_hp_kept_models": ["m_b", "m_a"]},
                    {"fold": 0, "fixed_hp_kept_models": ["m_a", "m_b"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    kept, c_reg = load_kept_models_from_manifest(manifest, mode="fixed_hp")
    assert c_reg == pytest.approx(0.15)
    assert kept == [["m_a", "m_b"], ["m_b", "m_a"]]


def test_hypotheses_yaml_covers_all_12_tracks_and_kmin():
    data = yaml.safe_load((ROOT / "nexus" / "research" / "hypotheses.yaml").read_text(encoding="utf-8"))
    proto = data["protocol"]
    assert proto["alpha"] == 0.05
    assert proto["fdr_method"] == "benjamini_hochberg"
    assert proto["k_min"] >= 50
    tracks = data["tracks"]
    assert len(tracks) == 12
    assert {t["track"] for t in tracks} == {f"T{i:02d}" for i in range(1, 13)}
    assert {t["discovery_id"] for t in tracks} == {f"D{i:03d}" for i in range(1, 13)}
    for entry in tracks:
        assert re.match(r"^T\d{2}$", entry["track"])
        assert entry["min_folds_required"] >= 4
