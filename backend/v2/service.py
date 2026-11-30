"""
backend/v2/service.py — Workbench Provenance, SHA-256 Verification, Governance & Quality Service
================================================================================================
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend import db as wb_db
from backend.schemas import TRANSACTION_FEATURE_NAMES, TransactionSimulationInput

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PROVENANCE_MANIFEST = ARTIFACTS_DIR / "provenance.json"
REGISTRY_PATH = ROOT_DIR / "nexus" / "registry" / "registry.json"
SURROGATE_DIR = ARTIFACTS_DIR / "surrogate"
SURROGATE_OOF_PATH = SURROGATE_DIR / "surrogate_oof.npy"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_iso_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def process_rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore

        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except (ImportError, OSError):
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
        except (OSError, AttributeError, ValueError):
            return None
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            pages = int(statm.read_text(encoding="utf-8").split()[1])
            return round((pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0), 2)
        except (OSError, ValueError, IndexError):
            return None
    return None


def load_registry() -> Dict[str, Any]:
    if not REGISTRY_PATH.is_file():
        return {}
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def load_provenance_manifest(manifest_path: Optional[Path] = None) -> tuple[Dict[str, Any], Optional[str]]:
    target = manifest_path or PROVENANCE_MANIFEST
    if not target.is_file():
        return {}, None
    raw = target.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


_VERIFY_CACHE_LOCK = threading.Lock()
_VERIFY_CACHE: Dict[str, Any] = {"fingerprint": None, "result": None}


def _stat_fingerprint(entries: List[Dict[str, Any]], manifest_hash: Optional[str], stale_after_hours: Optional[float]) -> tuple[Any, ...]:
    items = []
    for item in entries:
        rel = str(item["path"])
        fpath = ROOT_DIR / rel
        if fpath.is_file():
            st = fpath.stat()
            items.append((rel, int(st.st_size), int(st.st_mtime_ns)))
        else:
            items.append((rel, -1, -1))
    return (manifest_hash, stale_after_hours, tuple(items))


def verify_runtime_artifacts(
    *,
    manifest_path: Optional[Path] = None,
    stale_after_hours: Optional[float] = None,
    force_hash: bool = True,
) -> Dict[str, Any]:
    manifest, manifest_hash = load_provenance_manifest(manifest_path)
    registry = load_registry()
    if stale_after_hours is None:
        env_stale = os.environ.get("NEXUS_STALE_AFTER_HOURS", "").strip()
        if env_stale:
            try:
                stale_after_hours = float(env_stale)
            except ValueError:
                stale_after_hours = None

    entries = [*manifest.get("workbench_artifacts", []), *manifest.get("clean_room_artifacts", [])]
    if not force_hash and manifest_path is None:
        fp = _stat_fingerprint(entries, manifest_hash, stale_after_hours)
        with _VERIFY_CACHE_LOCK:
            if _VERIFY_CACHE["fingerprint"] == fp and _VERIFY_CACHE["result"] is not None:
                return _VERIFY_CACHE["result"]

    is_stale = False
    stale_reason: Optional[str] = None
    if manifest:
        gen_dt = _parse_iso_utc(manifest.get("generated_at"))
        if stale_after_hours is not None and gen_dt is not None:
            age_h = (datetime.now(timezone.utc) - gen_dt).total_seconds() / 3600.0
            if age_h > stale_after_hours:
                is_stale = True
                stale_reason = (
                    f"Workbench artifact manifest age ({age_h:.2f}h) exceeds NEXUS_STALE_AFTER_HOURS={stale_after_hours}."
                )
        reg_sha = registry.get("clean_room_bundle_manifest_sha256")
        if not is_stale and reg_sha and manifest.get("clean_room_bundle_manifest_sha256") != reg_sha:
            is_stale = True
            stale_reason = "Clean-room bundle hash inside provenance.json differs from pinned registry.json."
    elif stale_after_hours is not None:
        is_stale = True
        stale_reason = "Workbench provenance.json manifest is missing."

    checks: List[Dict[str, Any]] = []
    for item in entries:
        rel = str(item["path"])
        fpath = ROOT_DIR / rel
        expected = item.get("sha256")
        if not fpath.is_file():
            checks.append(
                {
                    "path": rel,
                    "group": item.get("group", "artifact"),
                    "expected_sha256": expected,
                    "actual_sha256": None,
                    "bytes": None,
                    "rows": item.get("rows"),
                    "status": "MISSING",
                    "modified_at": item.get("modified_at"),
                    "description": item.get("description", ""),
                }
            )
            continue
        actual = _sha256_file(fpath)
        status = "CORRUPTED" if (expected and actual != expected) else ("STALE" if is_stale else "VERIFIED")
        checks.append(
            {
                "path": rel,
                "group": item.get("group", "artifact"),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "bytes": int(fpath.stat().st_size),
                "rows": item.get("rows"),
                "status": status,
                "modified_at": datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).isoformat(),
                "description": item.get("description", ""),
            }
        )

    if not entries:
        integrity = "CORRUPTED" if not Path(wb_db.DUCKDB_PATH).is_file() else ("STALE" if is_stale else "VERIFIED")
    else:
        corrupted = sum(1 for c in checks if c["status"] == "CORRUPTED")
        missing = sum(1 for c in checks if c["status"] == "MISSING")
        integrity = "CORRUPTED" if (corrupted > 0 or missing > 0) else ("STALE" if is_stale else "VERIFIED")

    verified_cnt = sum(1 for c in checks if c["status"] in ("VERIFIED", "STALE"))
    corrupted_cnt = sum(1 for c in checks if c["status"] == "CORRUPTED")
    missing_cnt = sum(1 for c in checks if c["status"] == "MISSING")

    out = {
        "manifest": manifest,
        "manifest_hash": manifest_hash or (registry.get("clean_room_bundle_manifest_sha256") or "unverified"),
        "registry": registry,
        "checks": checks,
        "verified_count": verified_cnt,
        "corrupted_count": corrupted_cnt,
        "missing_count": missing_cnt,
        "is_stale": is_stale,
        "stale_reason": stale_reason,
        "integrity": integrity,
    }
    if manifest_path is None:
        fp = _stat_fingerprint(entries, manifest_hash, stale_after_hours)
        with _VERIFY_CACHE_LOCK:
            _VERIFY_CACHE["fingerprint"] = fp
            _VERIFY_CACHE["result"] = out
    return out


def capabilities_summary(surrogate_ready: bool, is_stale: bool, stale_reason: Optional[str]) -> List[Dict[str, Any]]:
    return [
        {
            "mode": "SURROGATE_LGBM_GAM",
            "available": surrogate_ready,
            "data_status": "UNAVAILABLE" if not surrogate_ready else ("STALE" if is_stale else "SIMULATED"),
            "oof_roc_auc": 0.948053,
            "reason": (
                stale_reason
                or "Available via pickle-free 5-fold LightGBM + B-Spline GAM + TreeSHAP runtime."
                if surrogate_ready
                else "Surrogate runtime files (artifacts/surrogate/) missing on disk."
            ),
        },
        {
            "mode": "FULL_ENSEMBLE",
            "available": False,
            "data_status": "UNAVAILABLE",
            "oof_roc_auc": 0.949422,
            "reason": (
                "Level-1 model checkpoints (.cbm/.ubj/.pt) are not serialized on disk; "
                "requests specifying mode='FULL_ENSEMBLE' fail closed with HTTP 503 MODEL_MODE_UNAVAILABLE."
            ),
        },
    ]


def build_provenance_envelope(
    ver: Dict[str, Any],
    *,
    source: str,
    default_status: str = "DERIVED",
    model_version: str = "nexus-v2.2-workbench",
    sample_count: Optional[int] = 699960,
    limitations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    is_stale = bool(ver["is_stale"])
    if default_status == "UNAVAILABLE":
        status = "UNAVAILABLE"
    elif is_stale and default_status not in ("SIMULATED",):
        status = "STALE"
    else:
        status = default_status
    lims = list(limitations or [])
    if ver["stale_reason"]:
        lims.append(str(ver["stale_reason"]))
    return {
        "data_status": status,
        "is_mock": False,
        "is_stale": is_stale,
        "stale_reason": ver["stale_reason"],
        "dataset_version": str(ver["manifest"].get("dataset_version", ver["registry"].get("dataset_version", "s6e11-v1"))),
        "model_version": model_version,
        "artifact_hash": str(ver["manifest_hash"]),
        "manifest_version": str(ver["manifest"].get("manifest_version", "2.2.0")),
        "source": source,
        "sample_count": sample_count,
        "generated_at": ver["manifest"].get("generated_at") or ver["registry"].get("clean_room_bundle_generated_at"),
        "limitations": lims,
    }


def compute_live_quality_checks(ver: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    integrity = ver["integrity"]
    total_files = len(ver["checks"])
    checks.append(
        {
            "check_id": "LIVE_ARTIFACT_SHA256_VERIFICATION",
            "scope": "artifacts/ + clean_room_bundle",
            "status": "PASS" if integrity == "VERIFIED" and total_files > 0 else ("WARN" if integrity == "STALE" else "FAIL"),
            "metric_value": f"{ver['verified_count']}/{total_files} verified" if total_files else "provenance.json missing",
            "threshold": "100% SHA-256 parity",
            "sample_count": total_files,
            "detail": f"corrupted={ver['corrupted_count']}, missing={ver['missing_count']}, stale={ver['is_stale']}",
            "is_live_computation": True,
        }
    )

    duckdb_available = Path(wb_db.DUCKDB_PATH).is_file()
    if duckdb_available:
        row_stat = wb_db._query_dicts(
            "SELECT COALESCE(SUM(row_count), 0) AS total_rows, MIN(row_count) AS min_rows FROM olap_segment_cubes"
        )[0]
        total_olap = int(row_stat["total_rows"] or 0)
        checks.append(
            {
                "check_id": "LIVE_DUCKDB_OLAP_ROW_CONSERVATION",
                "scope": "workbench.duckdb#olap_segment_cubes",
                "status": "PASS" if total_olap == 699960 else "WARN",
                "metric_value": total_olap,
                "threshold": "== 699960 training rows",
                "sample_count": total_olap,
                "detail": f"Min cube row support = {int(row_stat['min_rows'] or 0)} (computed via live DuckDB SQL).",
                "is_live_computation": True,
            }
        )

        null_mod = int(
            wb_db._query_dicts(
                "SELECT COUNT(*) AS bad FROM models_registry WHERE oof_auc IS NULL OR isnan(oof_auc) OR family IS NULL"
            )[0]["bad"]
        )
        checks.append(
            {
                "check_id": "LIVE_DUCKDB_MODELS_INTEGRITY",
                "scope": "workbench.duckdb#models_registry",
                "status": "PASS" if null_mod == 0 else "FAIL",
                "metric_value": null_mod,
                "threshold": "0 NULL/NaN model metrics",
                "sample_count": 45,
                "detail": "Computed live across all 45 registered Level-1 models in DuckDB.",
                "is_live_computation": True,
            }
        )
    else:
        checks.append(
            {
                "check_id": "LIVE_DUCKDB_OLAP_ROW_CONSERVATION",
                "scope": "workbench.duckdb",
                "status": "FAIL",
                "metric_value": "MISSING",
                "threshold": "DuckDB store online",
                "sample_count": 0,
                "detail": "workbench.duckdb file missing on disk.",
                "is_live_computation": True,
            }
        )

    if SURROGATE_OOF_PATH.is_file():
        oof_arr = np.load(SURROGATE_OOF_PATH, mmap_mode="r")
        n_oof = int(oof_arr.shape[0])
        non_finite = int(np.sum(~np.isfinite(oof_arr)))
        out_unit = int(np.sum((oof_arr < 0.0) | (oof_arr > 1.0)))
        checks.append(
            {
                "check_id": "LIVE_SURROGATE_OOF_ARRAY_FINITE",
                "scope": "artifacts/surrogate/surrogate_oof.npy",
                "status": "PASS" if (n_oof == 699960 and non_finite == 0 and out_unit == 0) else "FAIL",
                "metric_value": f"n={n_oof}, non_finite={non_finite}, out_of_bounds={out_unit}",
                "threshold": "699960 finite probabilities in [0, 1]",
                "sample_count": n_oof,
                "detail": "Memory-mapped NumPy scan of deployed surrogate OOF array.",
                "is_live_computation": True,
            }
        )

    return {
        "live_checks": checks,
        "historical_benchmarks": ver["registry"].get("historical_data_quality", {}),
        "feature_coverage": {
            "expected_raw_features": 24,
            "feature_names": sorted(TRANSACTION_FEATURE_NAMES),
        },
    }


def _compute_psi(expected_counts: List[int], actual_counts: List[int]) -> Optional[float]:
    tot_e = sum(expected_counts)
    tot_a = sum(actual_counts)
    if tot_e <= 0 or tot_a <= 0 or len(expected_counts) != len(actual_counts):
        return None
    eps = 1e-4
    psi = 0.0
    for ec, ac in zip(expected_counts, actual_counts, strict=True):
        pe = max(eps, ec / tot_e)
        pa = max(eps, ac / tot_a)
        psi += (pa - pe) * math.log(pa / pe)
    return round(float(psi), 6)


def validate_workbench_batch(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_keys: set[str] = set()
    for r in records:
        all_keys.update(r.keys())

    known = sorted(k for k in all_keys if k in TRANSACTION_FEATURE_NAMES)
    unknown = sorted(k for k in all_keys if k not in TRANSACTION_FEATURE_NAMES)

    seen: set[str] = set()
    duplicates = 0
    for rec in records:
        canon = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        if canon in seen:
            duplicates += 1
        else:
            seen.add(canon)

    ref_sim_path = ROOT_DIR / "nexus" / "artifacts" / "bundle" / "simulator.json"
    ref_bins_by_feat: Dict[str, List[Dict[str, Any]]] = {}
    if ref_sim_path.is_file():
        for row in json.loads(ref_sim_path.read_text(encoding="utf-8")).get("rows", []):
            ref_bins_by_feat.setdefault(str(row["feature"]), []).append(row)
        for blist in ref_bins_by_feat.values():
            blist.sort(key=lambda b: int(b["bin_index"]))

    feature_summaries: List[Dict[str, Any]] = []
    n_rows = len(records)
    for feat in known:
        f_info = TransactionSimulationInput.model_fields.get(feat)
        exp_min: Optional[float] = None
        exp_max: Optional[float] = None
        if f_info is not None:
            for m in f_info.metadata:
                if hasattr(m, "ge"):
                    exp_min = float(m.ge)
                if hasattr(m, "le"):
                    exp_max = float(m.le)

        ref_bins = ref_bins_by_feat.get(feat, [])
        actual_counts = [0 for _ in ref_bins]
        present = 0
        missing = 0
        type_err = 0
        oor = 0
        vals: List[float] = []
        for rec in records:
            if feat not in rec or rec[feat] is None:
                missing += 1
                continue
            v = rec[feat]
            if isinstance(v, (bool, str)):
                present += 1
                continue
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                present += 1
                fval = float(v)
                vals.append(fval)
                if (exp_min is not None and fval < exp_min) or (exp_max is not None and fval > exp_max):
                    oor += 1
                    continue
                for b_idx, b in enumerate(ref_bins):
                    lo = float(b["bin_low"])
                    hi = float(b["bin_high"])
                    in_right = fval <= hi if b_idx == len(ref_bins) - 1 else fval < hi
                    if fval >= lo and in_right:
                        actual_counts[b_idx] += 1
                        break
            else:
                type_err += 1
        psi = (
            _compute_psi([int(b.get("n", 0)) for b in ref_bins], actual_counts)
            if (ref_bins and vals)
            else None
        )
        feature_summaries.append(
            {
                "feature": feat,
                "present_count": present,
                "missing_count": missing,
                "missing_rate": round(missing / n_rows, 4),
                "type_mismatch_count": type_err,
                "out_of_range_count": oor,
                "observed_min": min(vals) if vals else None,
                "observed_max": max(vals) if vals else None,
                "expected_min": exp_min,
                "expected_max": exp_max,
                "psi_vs_reference_bins": psi,
                "drift_status": "LOW_SAMPLE_SIZE" if n_rows < 50 else ("STABLE" if psi is None or psi < 0.1 else "DRIFT_DETECTED"),
            }
        )

    return {
        "record_count": n_rows,
        "exact_duplicate_rows": duplicates,
        "known_features_matched": len(known),
        "unknown_features": unknown,
        "sample_size_warning": f"Submitted batch has n={n_rows} (< 50); drift stats carry high variance." if n_rows < 50 else None,
        "features": feature_summaries,
    }
