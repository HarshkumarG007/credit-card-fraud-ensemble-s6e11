"""Automated 12-Track Deep Excavation & Research Engine for Playground Series S6E11."""

from __future__ import annotations

import gc
import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "10")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "10")

import numpy as np
import psutil

from evaluate_imbalanced import reconstruct_slot1_oof
from research.plot_and_store import build_sqlite_workbench_db, generate_excavation_figures
from research.statistical_discovery import run_track10_statistical_discovery
from research.track_archetypes_forensics import run_tracks_5_to_7
from research.track_data_synth import run_tracks_1_to_4
from research.track_xai_calibration import run_tracks_8_9_11_12
from utils import (
    REP_DIR,
    free_mem,
    get_cv_splits,
    get_ram_used_gb,
    load_original_data,
    load_raw_data,
)

warnings.filterwarnings("ignore")


def _proc_rss_gb() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 3))


def main() -> None:
    """Execute all 12 research tracks strictly read-only over competition CSVs and existing OOFs."""
    t0 = time.time()
    print(f"[Deep Excavation] Starting | proc_rss={_proc_rss_gb():.2f} GiB | sys_used={get_ram_used_gb():.2f} GiB", flush=True)

    X_raw, y, X_test_raw, _, features = load_raw_data()
    orig_loaded = load_original_data(features)
    if orig_loaded is None:
        raise FileNotFoundError("Original dataset credit_card_fraud_2026.csv not found!")
    X_orig, y_orig = orig_loaded
    n_test = len(X_test_raw)
    print(
        f"[Loaded] train={X_raw.shape}, test={X_test_raw.shape}, orig={X_orig.shape}, "
        f"proc_rss={_proc_rss_gb():.2f} GiB",
        flush=True,
    )

    print("\n=== STAGE A-1: TRACKS 1–4 (Forensics, Distributions, Orig-vs-Synth, Dependence) ===", flush=True)
    res_1_4 = run_tracks_1_to_4(X_raw, y, X_test_raw, X_orig, y_orig, features)
    free_mem(X_test_raw)
    gc.collect()
    print(f"Tracks 1–4 complete in {res_1_4['runtime_sec']}s | proc_rss={_proc_rss_gb():.2f} GiB", flush=True)

    splits = get_cv_splits(y)
    slot1_oof = reconstruct_slot1_oof(y, splits)

    print("\n=== STAGE A-2: TRACKS 5–7 (Archetypes, Interactions, Slot 1 Error & Conflict Forensics) ===", flush=True)
    res_5_7 = run_tracks_5_to_7(X_raw, y, slot1_oof, features)
    print(f"Tracks 5–7 complete in {res_5_7['runtime_sec']}s | proc_rss={_proc_rss_gb():.2f} GiB", flush=True)

    print("\n=== STAGE A-3: TRACKS 8, 9, 11, 12 + SURROGATE (TreeSHAP/ALE, Disagreement, Calibration, ROI) ===", flush=True)
    res_8_12 = run_tracks_8_9_11_12(
        X_raw, y, slot1_oof, features, res_5_7["track5_fraud_archetypes"]["archetypes"]
    )
    print(f"Tracks 8–12 complete in {res_8_12['runtime_sec']}s | proc_rss={_proc_rss_gb():.2f} GiB", flush=True)

    print("\n=== STAGE A-4: TRACK 10 (Formal Hypothesis Battery, FDR & Discovery Registry) ===", flush=True)
    stats_tests, registry = run_track10_statistical_discovery(
        X_raw, y, n_test, X_orig, y_orig, slot1_oof, res_1_4, res_5_7, res_8_12
    )

    deep_payload = {
        "schema_version": "1.0",
        "dataset": "playground-series-s6e11",
        "ram_peak_guardrail_gb": 11.5,
        "privacy_notice": "Strict aggregate research outputs only; zero raw competition CSV rows included.",
        **res_1_4,
        **res_5_7,
        **res_8_12,
        "total_runtime_sec": round(time.time() - t0, 2),
    }

    (REP_DIR / "deep_excavation.json").write_text(json.dumps(deep_payload, indent=2), encoding="utf-8")
    (REP_DIR / "statistical_tests.json").write_text(json.dumps(stats_tests, indent=2), encoding="utf-8")
    (REP_DIR / "discovery_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print("[Saved] reports/deep_excavation.json, statistical_tests.json, discovery_registry.json", flush=True)

    print("\n=== STAGE A-5: PUBLICATION VISUALIZATIONS & SQLITE WORKBENCH STORE ===", flush=True)
    figs = generate_excavation_figures(deep_payload, stats_tests, registry)
    ens_res = json.loads((REP_DIR / "item9_ensemble_results.json").read_text(encoding="utf-8"))
    imb_diag = json.loads((REP_DIR / "final_imbalanced_diagnostics.json").read_text(encoding="utf-8"))
    db_path = build_sqlite_workbench_db(deep_payload, stats_tests, registry, ens_res, imb_diag)
    print(f"[Saved] {len(figs)} figures in assets/ & SQLite DB -> {db_path}", flush=True)

    free_mem(X_raw, X_orig, y_orig, slot1_oof)
    gc.collect()

    print("\n=== STAGE A-6: NEXUS PARQUET / DUCKDB OLAP CUBES & 3D SPATIAL EMBEDDINGS ===", flush=True)
    from research.nexus_olap import run_phase02_nexus_upgrade
    run_phase02_nexus_upgrade()
    print(f"\n[Deep Excavation COMPLETE] Total elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
