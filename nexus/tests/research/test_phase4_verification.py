"""
nexus/tests/research/test_phase4_verification.py — Phase 4 Unit Tests (CI-Safe)
==============================================================================
Verifies calibration helpers (ECE/MCE, logistic calibration slope/intercept),
metric delta classification, and dynamic release-gate evaluation without requiring
competition CSV or 699k-row OOF matrices.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nexus.research.phase4_summary import build_release_gates, load_phase4_verification
from nexus.research.verify_reproducibility import (
    _classify_delta,
    _compare_metric,
    compute_calibration_slope_intercept,
    compute_ece_bins,
    compute_partition_metrics,
)


def test_calibration_and_partition_metrics_synthetic():
    rng = np.random.default_rng(42)
    z = rng.normal(0.0, 1.5, size=2000)
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.uniform(0.0, 1.0, size=2000) < p).astype(np.int8)

    metrics = compute_partition_metrics(y, p)
    assert metrics["n_samples"] == 2000
    assert 0.70 < metrics["roc_auc"] < 0.90
    assert 0.0 <= metrics["ece_quantile15"] < 0.05
    assert 0.0 <= metrics["ece_fixed15"] < 0.05
    assert 0.75 < metrics["cal_slope"] < 1.30
    assert abs(metrics["cal_intercept"]) < 0.25

    ece_q, mce_q = compute_ece_bins(y, p, n_bins=10, strategy="quantile")
    ece_u, mce_u = compute_ece_bins(y, p, n_bins=10, strategy="uniform")
    slope, intercept = compute_calibration_slope_intercept(y, p)
    assert 0.0 <= ece_q <= mce_q <= 1.0
    assert 0.0 <= ece_u <= mce_u <= 1.0
    assert 0.75 < slope < 1.30
    assert abs(intercept) < 0.25


def test_delta_classification_boundaries():
    assert _classify_delta(0.0) == "EXACT_MATCH"
    assert _classify_delta(5e-7) == "EXACT_MATCH"
    assert _classify_delta(2e-5) == "ROUNDING_DELTA"
    assert _classify_delta(1e-3) == "DISCREPANCY_RECORDED"

    comp = _compare_metric("SURROGATE_LGBM_GAM", "spearman", "report.json", 0.98333, 0.982247, "Diff")
    assert comp["status"] == "DISCREPANCY_RECORDED"
    assert comp["abs_delta"] > 0.001


def test_phase4_summary_fails_closed_when_missing(tmp_path: Path):
    payload = load_phase4_verification(tmp_path)
    assert payload["verification_version"] == "4.0"
    assert payload["option"] == "A1_NO_RETRAINING"
    assert payload["data_status"] == "UNAVAILABLE"
    assert payload["artifacts_present"] == {
        "reproducibility_audit": False,
        "benchmark_phase4": False,
    }
    assert payload["reproducibility"] is None
    assert payload["benchmarks"] is None
    gates = {g["gate_id"]: g for g in payload["release_gates"]}
    assert gates["scientific_integrity"]["status"] == "UNAVAILABLE"
    assert gates["inference_integrity"]["status"] == "UNAVAILABLE"
    assert gates["cleanroom_memory"]["status"] == "UNAVAILABLE"
    assert gates["deployment"]["status"] == "PENDING_PHASE6"


def test_phase4_summary_and_release_gates_dynamic(tmp_path: Path):
    repro = {
        "audit_version": "4B-1.0",
        "generated_at": "2026-12-01T00:00:00Z",
        "dataset_rows_verified": 699960,
        "dataset_positives_verified": 11689,
        "cv_scheme": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "runtime_sec": 12.0,
        "models": {
            "Slot1_F1_Pruned_RankLogit": {
                "pooled": {"roc_auc": 0.949421, "pr_auc": 0.526762, "logloss": 0.044626, "brier_score": 0.010798, "ece_quantile15": 0.000426},
                "uncertainty": {"roc_auc_bootstrap_ci95": [0.9474, 0.9513]},
                "folds": [],
            }
        },
        "surrogate_concordance": {"spearman_rho_vs_slot1": 0.98333},
        "exact_match_count": 30,
        "rounding_delta_count": 5,
        "discrepancy_count": 1,
        "discrepancies": [{"model_id": "SURROGATE_LGBM_GAM", "metric": "spearman_rho_vs_slot1", "computed": 0.98333, "reported": 0.982247, "abs_delta": 0.00108, "status": "DISCREPANCY_RECORDED", "source_report": "surrogate_meta.json", "note": "Different kept-model list."}],
        "limitations": ["Option A1"],
    }
    bench = {
        "benchmark_version": "4C-4D-1.0",
        "generated_at": "2026-12-01T00:05:00Z",
        "environment": {"platform": "linux", "python_version": "3.13"},
        "clean_room_api": {
            "startup_idle_rss_mb": 160.0,
            "cold_first_score_rss_mb": 162.0,
            "peak_concurrent_rss_mb": 168.0,
            "warm_sequential_score_latency": {"p95_ms": 1.8},
            "concurrent_burst": {"unexpected_errors_count": 0, "status_counts": {"200": 128, "503": 32}},
            "free_tier_note": "Well below 512 MiB.",
        },
        "workbench_api": {
            "startup_idle_rss_mb": 269.0,
            "cold_first_score_rss_mb": 305.0,
            "peak_concurrent_rss_mb": 371.93,
            "rss_retention_after_cold_mb": 64.94,
            "warm_sequential_score_latency": {"p95_ms": 53.4},
            "concurrent_burst": {"unexpected_errors_count": 0, "status_counts": {"200": 140, "503": 20}},
            "free_tier_note": "Below 512 MiB on test host.",
        },
        "mode_a_readiness": {
            "mode_a_status": "DISABLED_OPTION_A1",
            "checkpoints_present": False,
            "checkpoint_files_found": [],
            "silent_fallback_permitted": False,
            "slot1_kept_models_count": 38,
            "outer_folds": 5,
            "fold_estimators_required_for_mode_a": 190,
            "architecture_requirements": ["Req 1"],
            "blocking_gates": ["Gate 1"],
        },
    }
    (tmp_path / "reproducibility_audit.json").write_text(json.dumps(repro), encoding="utf-8")
    (tmp_path / "benchmark_phase4.json").write_text(json.dumps(bench), encoding="utf-8")

    payload = load_phase4_verification(tmp_path)
    assert payload["data_status"] == "DERIVED"
    assert payload["reproducibility"]["total_checks"] == 36
    assert payload["mode_a_readiness"]["mode_a_status"] == "DISABLED_OPTION_A1"
    gates = {g["gate_id"]: g for g in payload["release_gates"]}
    assert gates["scientific_integrity"]["status"] == "PASS"
    assert gates["cleanroom_memory"]["status"] == "PASS"
    assert gates["workbench_memory"]["status"] == "CONDITIONAL"
    assert gates["linux_containers"]["status"] == "CONDITIONAL"
    assert gates["deployment"]["status"] == "PENDING_PHASE6"

    # Simulate Phase 5 verified Linux --memory=512m cgroup run upgrading workbench_memory to PASS
    p5 = {
        "linux_512m_docker_verification": {
            "status": "PASS",
            "cleanroom_api": {"cgroup_memory_peak_mb": 90.0, "post_burst_app_rss_mb": 148.5},
            "workbench_api": {
                "oom_killed": False,
                "cgroup_memory_peak_mb": 208.47,
                "post_burst_app_rss_mb": 294.49,
                "burst_unexpected_errors": 0,
            },
        }
    }
    p5_gates = {g["gate_id"]: g for g in build_release_gates(repro, bench, p5)}
    assert p5_gates["workbench_memory"]["status"] == "PASS"
    assert p5_gates["linux_containers"]["status"] == "PASS"

    # Simulate OOM failure threshold cleanly (> 512 MiB)
    bench["workbench_api"]["peak_concurrent_rss_mb"] = 528.0
    fail_gates = {g["gate_id"]: g for g in build_release_gates(repro, bench)}
    assert fail_gates["workbench_memory"]["status"] == "FAIL"
