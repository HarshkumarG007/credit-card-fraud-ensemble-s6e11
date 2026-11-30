"""
nexus/research/benchmark_phase4.py — Phase 4C/4D Resource Benchmarking & Mode A Audit
====================================================================================
Starts each single-worker Uvicorn FastAPI service on 127.0.0.1 cleanly (Clean-Room API
`nexus.api.app.main:app` and Workbench API `backend.main:app` when local artifacts exist),
measures OS process RSS via `psutil` at:
  1. Idle startup right after /api/v2/health
  2. First cold inference call (/api/v2/score valid mode)
  3. High-frequency polling (every 25 ms) throughout a sustained concurrent request burst
     (mixed analytical + governance + scoring + counterfactual + FULL_ENSEMBLE 503 requests)
  4. Post-burst settled RSS after cooldown (leakage / memory-retention check)

Also runs Phase 4D Mode A readiness audit verifying zero fabricated Level-1 ensemble checkpoints
on disk under Option A1 and computing honest 512 MiB Free-tier safety verdicts.
"""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[2]
REAL_BUNDLE = ROOT / "nexus" / "artifacts" / "bundle"
REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts"
OOF_DIR = ROOT / "oof"
REGISTRY_DIR = ROOT / "nexus" / "registry"

RENDER_FREE_MIB = 512.0
FREE_TIER_SAFE_THRESHOLD_MIB = 412.0  # Keep >= 100 MiB headroom below 512 MiB container cap


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout_s: float = 35.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
        time.sleep(0.2)
    raise TimeoutError(f"Service at {url} did not become ready in {timeout_s}s: {last_err}")


def _tree_rss_mb(pid: int) -> float:
    """Measure RSS (MiB) of a process plus any child processes cleanly."""
    try:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return round(total / (1024.0 * 1024.0), 2)
    except psutil.Error:
        return 0.0


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    val = sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
    return round(float(val), 2)


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"count": 0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    s = sorted(samples_ms)
    return {
        "count": len(s),
        "min_ms": round(s[0], 2),
        "p50_ms": _pct(s, 0.50),
        "p95_ms": _pct(s, 0.95),
        "p99_ms": _pct(s, 0.99),
        "max_ms": round(s[-1], 2),
        "mean_ms": round(sum(s) / len(s), 2),
    }


def _classify_memory_verdict(peak_rss_mb: float) -> tuple[str, float, str]:
    margin_mb = round(RENDER_FREE_MIB - peak_rss_mb, 2)
    if peak_rss_mb <= FREE_TIER_SAFE_THRESHOLD_MIB:
        return (
            "ELIGIBLE_WITH_HEADROOM",
            margin_mb,
            f"Peak RSS {peak_rss_mb:.2f} MiB leaves {margin_mb:.2f} MiB (> 100 MiB safety margin) under 512 MiB ceiling.",
        )
    if peak_rss_mb < RENDER_FREE_MIB:
        return (
            "CONDITIONAL_TIGHT_MARGIN",
            margin_mb,
            f"Peak RSS {peak_rss_mb:.2f} MiB sits under 512 MiB but leaves only {margin_mb:.2f} MiB (< 100 MiB margin) before OS/container overhead; NOT approved for Render Free without memory-cap stress gating.",
        )
    return (
        "EXCEEDS_512MB_CEILING",
        margin_mb,
        f"Peak RSS {peak_rss_mb:.2f} MiB exceeds nominal 512 MiB Free-tier ceiling (delta {margin_mb:.2f} MiB).",
    )


def _sample_clean_room_payload() -> dict[str, Any]:
    return {"mode": "ADDITIVE_BINNED_GAM", "features": {"amount_usd": 450.0, "velocity_score": 32.0}}


def _sample_workbench_tx() -> dict[str, Any]:
    return {
        "amount_usd": 265.0,
        "hours_since_last_txn": 1.8,
        "txn_count_last_24h": 6,
        "distance_from_home_km": 28.5,
        "card_age_months": 46,
        "customer_age": 68,
        "account_balance_usd": 1120.0,
        "cvv_retry_count": 2,
        "velocity_score": 34.0,
        "time_of_day_hour": 14,
        "day_of_week": 2,
        "merchant_risk_score": 68.0,
        "prior_disputes": 1,
        "merchant_category": "Gift Cards",
        "card_type": "Visa",
        "auth_method": "No Authentication",
        "channel": "Online",
        "device_type": "Android Phone",
        "is_foreign_transaction": True,
        "is_new_merchant": True,
        "used_vpn": True,
        "ip_country_mismatch": True,
        "billing_shipping_mismatch": False,
        "is_ai_generated_scam_attempt": False,
    }


def benchmark_service(
    *,
    service_id: str,
    uvicorn_app: str,
    extra_env: dict[str, str],
    concurrency: int = 8,
    concurrent_requests: int = 160,
    warm_sequential_requests: int = 40,
) -> dict[str, Any]:
    """Launch target ASGI app cleanly and measure cold/warm/concurrent RSS + latencies."""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(extra_env)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            uvicorn_app,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            "1",
            "--log-level",
            "error",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        t_boot0 = time.perf_counter()
        _wait_ready(f"{base_url}/api/v2/health", timeout_s=45.0)
        startup_ready_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)
        startup_idle_rss_mb = _tree_rss_mb(proc.pid)

        is_workbench = service_id == "workbench_api"
        valid_score_body = (
            {"mode": "SURROGATE_LGBM_GAM", "transaction": _sample_workbench_tx()}
            if is_workbench
            else _sample_clean_room_payload()
        )
        unavail_body = (
            {"mode": "FULL_ENSEMBLE", "transaction": _sample_workbench_tx()}
            if is_workbench
            else {"mode": "FULL_ENSEMBLE", "features": {"amount_usd": 120.0}}
        )

        # 1. Cold first inference probe (triggers lazy surrogate/cache allocations if present)
        with httpx.Client(base_url=base_url, timeout=30.0) as client:
            t0 = time.perf_counter()
            cold_score_res = client.post("/api/v2/score", json=valid_score_body)
            cold_score_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            assert cold_score_res.status_code == 200, (
                f"{service_id} cold /api/v2/score failed: {cold_score_res.status_code} {cold_score_res.text}"
            )
            cold_score_rss_mb = _tree_rss_mb(proc.pid)

            # Verify FULL_ENSEMBLE 503 contract explicitly
            t503 = time.perf_counter()
            r503 = client.post("/api/v2/score", json=unavail_body)
            fail503_ms = round((time.perf_counter() - t503) * 1000.0, 2)
            assert r503.status_code == 503, f"Expected 503 for FULL_ENSEMBLE on {service_id}, got {r503.status_code}"

            # 2. Warm sequential scoring latency distribution
            warm_score_latencies: list[float] = []
            for _ in range(warm_sequential_requests):
                ts = time.perf_counter()
                r = client.post("/api/v2/score", json=valid_score_body)
                warm_score_latencies.append((time.perf_counter() - ts) * 1000.0)
                assert r.status_code == 200, f"Warm score returned {r.status_code}"

        # 3. Sustained multi-thread concurrent burst while sampling RSS every 25 ms
        rss_samples: list[float] = [cold_score_rss_mb]
        stop_evt = threading.Event()

        def _poll_rss() -> None:
            while not stop_evt.is_set():
                val = _tree_rss_mb(proc.pid)
                if val > 0:
                    rss_samples.append(val)
                stop_evt.wait(0.025)

        sampler = threading.Thread(target=_poll_rss, daemon=True)
        sampler.start()

        all_latencies: list[float] = []
        concurrent_score_latencies: list[float] = []
        status_counts: dict[str, int] = {}
        unexpected_errors: list[str] = []
        wb_sweep_payload = {"items": [_sample_workbench_tx() for _ in range(5)], "labels": [f"s{i}" for i in range(5)]}
        wb_cf_payload = {
            "transaction": _sample_workbench_tx(),
            "target_probability": 0.26817,
            "max_changes": 3,
            "allow_amount_reduction": True,
        }

        def _worker_task(idx: int) -> tuple[str, float, int, str]:
            with httpx.Client(base_url=base_url, timeout=30.0) as c:
                mod = idx % (8 if is_workbench else 5)
                ts = time.perf_counter()
                if mod in (0, 1):
                    r = c.post("/api/v2/score", json=valid_score_body)
                    expected = 200
                    kind = "score_valid"
                elif mod == 2:
                    r = c.post("/api/v2/score", json=unavail_body)
                    expected = 503
                    kind = "score_full_503"
                elif mod == 3:
                    r = c.get("/api/v2/governance/model-cards")
                    expected = 200
                    kind = "governance_cards"
                elif mod == 4:
                    r = c.get("/api/v2/governance/data-quality")
                    expected = 200
                    kind = "governance_quality"
                elif mod == 5:
                    r = c.post("/api/score/sweep", json=wb_sweep_payload)
                    expected = 200
                    kind = "workbench_sweep_5"
                elif mod == 6:
                    r = c.post("/api/counterfactual", json=wb_cf_payload)
                    expected = 200
                    kind = "workbench_counterfactual"
                else:
                    r = c.get("/api/spatial")
                    expected = 200
                    kind = "workbench_spatial"
                dt = (time.perf_counter() - ts) * 1000.0
                err = "" if r.status_code == expected else f"{kind}: HTTP {r.status_code} (expected {expected})"
                return kind, dt, r.status_code, err

        burst_t0 = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                for kind, dt, st, err in pool.map(_worker_task, range(concurrent_requests)):
                    all_latencies.append(dt)
                    if kind == "score_valid":
                        concurrent_score_latencies.append(dt)
                    status_counts[str(st)] = status_counts.get(str(st), 0) + 1
                    if err:
                        unexpected_errors.append(err)
        finally:
            stop_evt.set()
            sampler.join(timeout=2.0)

        burst_duration_s = round(time.perf_counter() - burst_t0, 2)
        time.sleep(1.0)
        settled_rss_mb = _tree_rss_mb(proc.pid)

        peak_concurrent_rss_mb = max(rss_samples) if rss_samples else settled_rss_mb
        verdict, margin_mb, verdict_note = _classify_memory_verdict(peak_concurrent_rss_mb)

        return {
            "service_id": service_id,
            "uvicorn_app": uvicorn_app,
            "workers": 1,
            "startup_ready_ms": startup_ready_ms,
            "startup_idle_rss_mb": startup_idle_rss_mb,
            "cold_first_score_ms": cold_score_ms,
            "cold_first_score_rss_mb": cold_score_rss_mb,
            "full_ensemble_503_probe_ms": fail503_ms,
            "peak_concurrent_rss_mb": peak_concurrent_rss_mb,
            "settled_post_burst_rss_mb": settled_rss_mb,
            "rss_retention_after_cold_mb": round(settled_rss_mb - cold_score_rss_mb, 2),
            "render_free_ceiling_mb": RENDER_FREE_MIB,
            "headroom_under_512_mb": margin_mb,
            "free_tier_verdict": verdict,
            "free_tier_note": verdict_note,
            "warm_sequential_score_latency": _latency_stats(warm_score_latencies),
            "concurrent_burst": {
                "concurrency": concurrency,
                "total_requests": concurrent_requests,
                "duration_sec": burst_duration_s,
                "throughput_rps": round(concurrent_requests / max(0.01, burst_duration_s), 2),
                "status_counts": status_counts,
                "unexpected_errors_count": len(unexpected_errors),
                "unexpected_errors_sample": unexpected_errors[:5],
                "all_endpoints_latency": _latency_stats(all_latencies),
                "score_valid_latency": _latency_stats(concurrent_score_latencies),
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def audit_mode_a_readiness() -> dict[str, Any]:
    """Inspect repository artifacts for serialized Mode A Level-1 ensemble checkpoints."""
    checkpoint_exts = (".cbm", ".ubj", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx")
    found_checkpoints: list[str] = []
    for scan_dir in (OOF_DIR, ARTIFACTS_DIR, ROOT / "nexus"):
        if not scan_dir.is_dir():
            continue
        for p in scan_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in checkpoint_exts:
                found_checkpoints.append(p.relative_to(ROOT).as_posix())

    stack = json.loads((REPORTS_DIR / "nested_stack_manifest.json").read_text(encoding="utf-8"))
    f0 = stack["fold_manifests"][0]
    kept_models = list(f0["fixed_hp_kept_models"])
    n_folds = int(stack.get("n_outer_folds", 5))
    estimators_needed = len(kept_models) * n_folds

    return {
        "mode_a_status": "DISABLED_OPTION_A1",
        "checkpoints_present": len(found_checkpoints) > 0,
        "checkpoint_files_found": found_checkpoints,
        "silent_fallback_permitted": False,
        "slot1_kept_models_count": len(kept_models),
        "outer_folds": n_folds,
        "fold_estimators_required_for_mode_a": estimators_needed,
        "architecture_requirements": [
            f"{len(kept_models)} Level-1 base models x {n_folds} folds = {estimators_needed} fold estimators across LightGBM, CatBoost, XGBoost, Spline-GAM, Entity-Embedding SwiGLU PyTorch NN, and TabM.",
            "Frozen fold-isolated feature transforms for Views B, C, D, D+, and E (including out-of-fold quantile binning & discrete codebook WOE).",
            "In-memory runtime footprint of multi-framework GBDT + PyTorch stack exceeds 512 MiB Free-tier ceiling.",
        ],
        "blocking_gates": [
            "No serialized Level-1 weights exist in oof/ or artifacts/ (Option A1 keeps FULL_ENSEMBLE strictly disabled).",
            "Single-transaction inference path would require deterministic feature-pipeline replay from raw 24-column inputs to View B-E representations without label leakage.",
            "End-to-end Mode A outputs would require fold-by-fold parity checks matching stored OOF vectors before enabling.",
            "Container RSS peak under concurrency would require validation against high-RAM hosting profile (> 512 MiB) or selective slimmed ensemble.",
        ],
    }


def main() -> int:
    clean_room_res = benchmark_service(
        service_id="nexus_cleanroom_api",
        uvicorn_app="nexus.api.app.main:app",
        extra_env={
            "NEXUS_BUNDLE_DIR": str(REAL_BUNDLE),
            "NEXUS_STRICT_STARTUP": "1",
            "NEXUS_REQUIRE_REAL_DATA": "1",
            "NEXUS_RATE_LIMIT_PER_MIN": "600",
        },
        concurrency=8,
        concurrent_requests=160,
        warm_sequential_requests=40,
    )
    print(
        f"[Clean-Room] startup={clean_room_res['startup_idle_rss_mb']} MiB | "
        f"peak={clean_room_res['peak_concurrent_rss_mb']} MiB | "
        f"p95={clean_room_res['warm_sequential_score_latency']['p95_ms']} ms | "
        f"verdict={clean_room_res['free_tier_verdict']}"
    )

    wb_available = (ARTIFACTS_DIR / "surrogate" / "surrogate_meta.json").is_file() and (
        ROOT / "backend" / "data" / "workbench.duckdb"
    ).is_file()
    workbench_res: dict[str, Any] | None = None
    if wb_available:
        workbench_res = benchmark_service(
            service_id="workbench_api",
            uvicorn_app="backend.main:app",
            extra_env={
                "NEXUS_RATE_LIMIT_PER_MIN": "600",
            },
            concurrency=8,
            concurrent_requests=160,
            warm_sequential_requests=40,
        )
        print(
            f"[Workbench] startup={workbench_res['startup_idle_rss_mb']} MiB | "
            f"cold_score={workbench_res['cold_first_score_rss_mb']} MiB | "
            f"peak={workbench_res['peak_concurrent_rss_mb']} MiB | "
            f"p95={workbench_res['warm_sequential_score_latency']['p95_ms']} ms | "
            f"verdict={workbench_res['free_tier_verdict']}"
        )

    mode_a = audit_mode_a_readiness()
    payload = {
        "benchmark_version": "4C-4D-1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "option": "A1_NO_RETRAINING",
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "host_ram_total_gb": round(psutil.virtual_memory().total / (1024.0**3), 2),
        },
        "clean_room_api": clean_room_res,
        "workbench_api": workbench_res,
        "mode_a_readiness": mode_a,
    }
    out = REGISTRY_DIR / "benchmark_phase4.json"
    out.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
