"""
nexus/api/app/v2/quality.py — Live Computed Bundle & Batch Data Quality Validator
==================================================================================
Executes real DuckDB / artifact consistency checks on the active bundle and computes
missingness, duplicates, schema mismatches, bounds violations, and PSI drift on
caller-submitted batches without inventing metrics or masking historical baselines.
"""
from __future__ import annotations

import json
import math
from typing import Any

from ..bundle_loader import BundleStore
from .provenance import RegistryContext
from .schemas import V2FeatureQualitySummary, V2QualityCheckItem


def compute_live_quality_checks(
    store: BundleStore,
    reg_ctx: RegistryContext,
) -> tuple[list[V2QualityCheckItem], dict[str, Any]]:
    verification = reg_ctx.verify_bundle_artifacts(store)
    checks: list[V2QualityCheckItem] = []

    integrity_status = verification["integrity"]
    checks.append(
        V2QualityCheckItem(
            check_id="LIVE_SHA256_ARTIFACTS",
            scope="clean_room_bundle",
            status="PASS" if integrity_status == "VERIFIED" else ("WARN" if integrity_status == "STALE" else "FAIL"),
            metric_value=f"{verification['verified_count']}/{len(verification['checks'])} verified",
            threshold="100% matching SHA-256 digests",
            sample_count=len(verification["checks"]),
            detail=(
                f"corrupted={verification['corrupted_count']}, missing={verification['missing_count']}, "
                f"stale={verification['is_stale']}"
            ),
            is_live_computation=True,
        )
    )

    k_tables = ("uncertainty_tbl", "models_tbl", "features_tbl", "codebooks_tbl", "terrain_tbl", "hard_segments_tbl", "operating_tbl", "calibration_tbl")
    min_cell_n = min(
        int(store.query_dicts(f"SELECT COALESCE(MIN(n), 0) AS mn FROM {tbl}")[0]["mn"])
        for tbl in k_tables
    )
    checks.append(
        V2QualityCheckItem(
            check_id="LIVE_K_ANONYMITY_SUPPORT",
            scope="aggregate_cell_tables",
            status="PASS" if min_cell_n >= 50 else "FAIL",
            metric_value=min_cell_n,
            threshold="min(n) >= 50",
            sample_count=len(k_tables),
            detail="Computed dynamically across DuckDB cell tables via SELECT MIN(n).",
            is_live_computation=True,
        )
    )

    feat_stats = store.query_dicts(
        "SELECT COUNT(*)::INT AS n_feat, "
        "SUM(CASE WHEN univariate_auc IS NULL OR isnan(univariate_auc) THEN 1 ELSE 0 END)::INT AS bad_auc "
        "FROM features_tbl"
    )[0]
    n_feat = int(feat_stats["n_feat"])
    bad_auc = int(feat_stats["bad_auc"])
    checks.append(
        V2QualityCheckItem(
            check_id="LIVE_FEATURE_SCHEMA_COMPLETENESS",
            scope="features_tbl",
            status="PASS" if n_feat == 24 and bad_auc == 0 else "WARN",
            metric_value=f"{n_feat} features / {bad_auc} invalid",
            threshold="24 features, 0 null/non-finite",
            sample_count=n_feat,
            detail="Computed over features_tbl via DuckDB SQL.",
            is_live_computation=True,
        )
    )

    cal_bounds = store.query_dicts(
        "SELECT COUNT(*)::INT AS total_rows, "
        "SUM(CASE WHEN mean_pred < 0 OR mean_pred > 1 OR observed_rate < 0 OR observed_rate > 1 THEN 1 ELSE 0 END)::INT AS out_of_bounds "
        "FROM calibration_tbl"
    )[0]
    bad_cal = int(cal_bounds["out_of_bounds"])
    checks.append(
        V2QualityCheckItem(
            check_id="LIVE_CALIBRATION_PROBABILITY_BOUNDS",
            scope="calibration_tbl",
            status="PASS" if bad_cal == 0 else "FAIL",
            metric_value=bad_cal,
            threshold="0 rows outside [0, 1]",
            sample_count=int(cal_bounds["total_rows"]),
            detail="Computed live over calibration reliability curves.",
            is_live_computation=True,
        )
    )

    sim_features = len(store.simulator_bins)
    checks.append(
        V2QualityCheckItem(
            check_id="LIVE_SIMULATOR_BIN_COVERAGE",
            scope="simulator_tbl",
            status="PASS" if sim_features > 0 else "FAIL",
            metric_value=sim_features,
            threshold=">= 1 raw feature with contiguous bins",
            sample_count=sim_features,
            detail="Number of features registered in loaded simulator bin lookup.",
            is_live_computation=True,
        )
    )

    feature_coverage = {
        "features_in_bundle": n_feat,
        "simulator_bin_features": sim_features,
        "reference_features": sorted(store.simulator_bins.keys()),
    }
    return checks, feature_coverage


def _compute_psi(expected_counts: list[int], actual_counts: list[int]) -> float | None:
    tot_exp = sum(expected_counts)
    tot_act = sum(actual_counts)
    if tot_exp <= 0 or tot_act <= 0 or len(expected_counts) != len(actual_counts):
        return None
    eps = 1e-4
    psi = 0.0
    for ec, ac in zip(expected_counts, actual_counts, strict=True):
        pe = max(eps, ec / tot_exp)
        pa = max(eps, ac / tot_act)
        psi += (pa - pe) * math.log(pa / pe)
    return round(float(psi), 6)


def validate_batch_records(
    records: list[dict[str, Any]],
    store: BundleStore,
) -> dict[str, Any]:
    ref_bins = store.simulator_bins
    known_names = sorted(ref_bins.keys())
    all_keys: set[str] = set()
    for rec in records:
        all_keys.update(rec.keys())

    unknown_features = sorted(k for k in all_keys if k not in ref_bins)
    known_matched = sorted(k for k in all_keys if k in ref_bins)

    seen_rows: set[str] = set()
    duplicate_count = 0
    for rec in records:
        canonical = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        if canonical in seen_rows:
            duplicate_count += 1
        else:
            seen_rows.add(canonical)

    n_rows = len(records)
    summaries: list[V2FeatureQualitySummary] = []
    for feat in known_matched:
        bins = ref_bins[feat]
        exp_min = float(bins[0]["bin_low"])
        exp_max = float(bins[-1]["bin_high"])
        expected_counts = [int(b.get("n", 0)) for b in bins]
        actual_counts = [0 for _ in bins]

        present = 0
        missing = 0
        type_err = 0
        oor = 0
        numeric_vals: list[float] = []

        for rec in records:
            if feat not in rec or rec[feat] is None:
                missing += 1
                continue
            val = rec[feat]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                type_err += 1
                continue
            fval = float(val)
            if not math.isfinite(fval):
                type_err += 1
                continue
            present += 1
            numeric_vals.append(fval)
            if fval < exp_min or fval > exp_max:
                oor += 1
                continue
            for b_idx, b in enumerate(bins):
                lo = float(b["bin_low"])
                hi = float(b["bin_high"])
                in_right = fval <= hi if b_idx == len(bins) - 1 else fval < hi
                if fval >= lo and in_right:
                    actual_counts[b_idx] += 1
                    break

        psi = _compute_psi(expected_counts, actual_counts) if present > 0 else None
        if psi is None:
            drift_status = "UNAVAILABLE"
        elif n_rows < 50:
            drift_status = "LOW_SAMPLE_SIZE"
        elif psi >= 0.25:
            drift_status = "HIGH_DRIFT"
        elif psi >= 0.1:
            drift_status = "MODERATE_DRIFT"
        else:
            drift_status = "STABLE"

        summaries.append(
            V2FeatureQualitySummary(
                feature=feat,
                present_count=present,
                missing_count=missing,
                missing_rate=round(missing / n_rows, 4),
                type_mismatch_count=type_err,
                out_of_range_count=oor,
                observed_min=min(numeric_vals) if numeric_vals else None,
                observed_max=max(numeric_vals) if numeric_vals else None,
                expected_min=exp_min,
                expected_max=exp_max,
                psi_vs_reference_bins=psi,
                drift_status=drift_status,
            )
        )

    sample_warning = (
        f"Submitted batch has n={n_rows} (< 50); PSI drift estimates carry high sampling variance."
        if n_rows < 50
        else None
    )
    return {
        "record_count": n_rows,
        "exact_duplicate_rows": duplicate_count,
        "known_features_matched": len(known_matched),
        "unknown_features": unknown_features,
        "sample_size_warning": sample_warning,
        "features": summaries,
        "reference_count": len(known_names),
    }
