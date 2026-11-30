"""
nexus/api/app/v2/provenance.py — Artifact Registry, SHA-256 Verification & Provenance Builder
=============================================================================================
Verifies on-disk bundle files against SHA-256 manifests at runtime, detects MISSING,
CORRUPTED, and STALE states, and builds per-response ProvenanceEnvelope records.
"""
from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from nexus.research.export_gate import load_json_strict

from ..bundle_loader import BundleStore
from ..settings import ROOT, Settings
from .schemas import (
    DataStatusLiteral,
    ProvenanceEnvelope,
    V2ArtifactCheckItem,
    V2CapabilityStatus,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


logger = logging.getLogger("nexus.api.v2.provenance")


def process_rss_mb() -> float | None:
    """Measure current process resident set size (MiB) without hard dependency requirements."""
    try:
        import psutil  # type: ignore

        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except (ImportError, OSError):
        logger.debug("psutil unavailable for RSS lookup; using OS fallback")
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


class RegistryContext:
    """Holds verified governance registry JSON and live SHA-256 verification helpers."""

    def __init__(self, registry_dir: Path, stale_after_hours: float | None = None) -> None:
        self.registry_dir = Path(registry_dir)
        self.stale_after_hours = stale_after_hours
        self.registry: dict[str, Any] = {}
        self.registry_hash: str | None = None
        self.registry_error: str | None = None
        self._load()

    def _load(self) -> None:
        reg_file = self.registry_dir / "registry.json"
        if not reg_file.is_file():
            self.registry_error = f"Registry file missing at {reg_file}"
            return
        try:
            raw = reg_file.read_bytes()
            self.registry_hash = hashlib.sha256(raw).hexdigest()
            self.registry = load_json_strict(raw.decode("utf-8"))
        except (OSError, ValueError) as exc:
            self.registry_error = f"Failed to load registry.json: {exc}"
            self.registry = {}

    def evaluate_staleness(self, store: BundleStore) -> tuple[bool, str | None]:
        if store.is_mock:
            return False, None
        pinned_hash = self.registry.get("clean_room_bundle_manifest_sha256")
        if pinned_hash and store.manifest_hash != pinned_hash:
            return True, "Loaded bundle manifest SHA-256 differs from pinned governance registry."
        if self.stale_after_hours is not None:
            gen_dt = _parse_iso_utc(str(store.manifest.get("generated_at", "")))
            if gen_dt is None:
                return True, "Bundle manifest lacks valid ISO-8601 generated_at timestamp."
            age = datetime.now(timezone.utc) - gen_dt
            if age > timedelta(hours=float(self.stale_after_hours)):
                return (
                    True,
                    f"Bundle age ({age.total_seconds() / 3600.0:.2f}h) exceeds NEXUS_STALE_AFTER_HOURS={self.stale_after_hours}.",
                )
        return False, None

    def verify_bundle_artifacts(self, store: BundleStore) -> dict[str, Any]:
        is_stale, stale_reason = self.evaluate_staleness(store)
        checks: list[V2ArtifactCheckItem] = []

        manifest_path = store.bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            checks.append(
                V2ArtifactCheckItem(
                    path="manifest.json",
                    group="clean_room_bundle",
                    expected_sha256=store.manifest_hash,
                    actual_sha256=None,
                    status="MISSING",
                    description="Primary bundle manifest",
                )
            )
        else:
            actual_manifest = _sha256_file(manifest_path)
            m_status = "CORRUPTED" if actual_manifest != store.manifest_hash else ("STALE" if is_stale else "VERIFIED")
            checks.append(
                V2ArtifactCheckItem(
                    path=f"{store.bundle_dir.name}/manifest.json",
                    group="clean_room_bundle",
                    expected_sha256=store.manifest_hash,
                    actual_sha256=actual_manifest,
                    bytes=int(manifest_path.stat().st_size),
                    rows=len(store.manifest.get("tables", [])),
                    status=m_status,  # type: ignore[arg-type]
                    modified_at=str(store.manifest.get("generated_at")),
                    description="Primary bundle manifest",
                )
            )

        for meta in store.manifest.get("tables", []):
            rel = str(meta["path"])
            fpath = store.bundle_dir / rel
            if not fpath.is_file():
                checks.append(
                    V2ArtifactCheckItem(
                        path=rel,
                        group="clean_room_bundle",
                        expected_sha256=str(meta["sha256"]),
                        actual_sha256=None,
                        rows=int(meta["rows"]),
                        status="MISSING",
                        description=f"Bundle table ({meta['kind']})",
                    )
                )
                continue
            actual = _sha256_file(fpath)
            expected = str(meta["sha256"])
            t_status = "CORRUPTED" if actual != expected else ("STALE" if is_stale else "VERIFIED")
            checks.append(
                V2ArtifactCheckItem(
                    path=rel,
                    group="clean_room_bundle",
                    expected_sha256=expected,
                    actual_sha256=actual,
                    bytes=int(fpath.stat().st_size),
                    rows=int(meta["rows"]),
                    status=t_status,  # type: ignore[arg-type]
                    modified_at=datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).isoformat(),
                    description=f"Bundle table ({meta['kind']})",
                )
            )

        reg_file = self.registry_dir / "registry.json"
        if not reg_file.is_file():
            checks.append(
                V2ArtifactCheckItem(
                    path="nexus/registry/registry.json",
                    group="governance_registry",
                    expected_sha256=self.registry_hash,
                    actual_sha256=None,
                    status="MISSING",
                    description="Model governance & quality baseline registry",
                )
            )
        else:
            actual_reg = _sha256_file(reg_file)
            r_status = "CORRUPTED" if (self.registry_hash and actual_reg != self.registry_hash) else "VERIFIED"
            checks.append(
                V2ArtifactCheckItem(
                    path="nexus/registry/registry.json",
                    group="governance_registry",
                    expected_sha256=self.registry_hash,
                    actual_sha256=actual_reg,
                    bytes=int(reg_file.stat().st_size),
                    rows=len(self.registry.get("model_cards", [])),
                    status=r_status,  # type: ignore[arg-type]
                    modified_at=datetime.fromtimestamp(reg_file.stat().st_mtime, tz=timezone.utc).isoformat(),
                    description="Model governance & quality baseline registry",
                )
            )

        corrupted = sum(1 for c in checks if c.status == "CORRUPTED")
        missing = sum(1 for c in checks if c.status == "MISSING")
        verified = sum(1 for c in checks if c.status in ("VERIFIED", "STALE"))
        integrity = "CORRUPTED" if (corrupted > 0 or missing > 0) else ("STALE" if is_stale else "VERIFIED")
        return {
            "checks": checks,
            "verified_count": verified,
            "corrupted_count": corrupted,
            "missing_count": missing,
            "is_stale": is_stale,
            "stale_reason": stale_reason,
            "integrity": integrity,
        }

    def capabilities(self, store: BundleStore) -> list[V2CapabilityStatus]:
        is_stale, stale_reason = self.evaluate_staleness(store)
        gam_auc = float(store.get_table("simulator")["surrogate_oof_auc"])
        sim_status: DataStatusLiteral = "DEMO" if store.is_mock else ("STALE" if is_stale else "SIMULATED")
        has_workbench_surrogate = (ROOT / "artifacts" / "surrogate" / "surrogate_meta.json").is_file()
        return [
            V2CapabilityStatus(
                mode="ADDITIVE_BINNED_GAM",
                available=True,
                data_status=sim_status,
                oof_roc_auc=gam_auc,
                reason=stale_reason or "Available in clean-room bundle (raw 24-feature binned GAM table).",
            ),
            V2CapabilityStatus(
                mode="SURROGATE_LGBM_GAM",
                available=False,
                data_status="UNAVAILABLE",
                oof_roc_auc=0.948053,
                reason=(
                    "Workbench surrogate weights present on host but clean-room nexus/api serves ADDITIVE_BINNED_GAM only "
                    "(use workbench /api/v2/score for LightGBM+GAM inference)."
                    if has_workbench_surrogate
                    else "Clean-room nexus/api runtime excludes LightGBM weights; use ADDITIVE_BINNED_GAM."
                ),
            ),
            V2CapabilityStatus(
                mode="FULL_ENSEMBLE",
                available=False,
                data_status="UNAVAILABLE",
                oof_roc_auc=0.949422,
                reason=(
                    "No serialized Level-1 model checkpoints (.cbm/.ubj/.pt) exist on disk for the 45-model ensemble; "
                    "requests specifying mode='FULL_ENSEMBLE' fail closed with HTTP 503 MODEL_MODE_UNAVAILABLE."
                ),
            ),
        ]

    def build_envelope(
        self,
        store: BundleStore,
        *,
        source: str,
        default_status: DataStatusLiteral = "DERIVED",
        model_version: str = "nexus-cleanroom-v2.2",
        sample_count: int | None = 699960,
        limitations: list[str] | None = None,
    ) -> ProvenanceEnvelope:
        is_stale, stale_reason = self.evaluate_staleness(store)
        if store.is_mock:
            status: DataStatusLiteral = "DEMO"
        elif is_stale and default_status not in ("SIMULATED", "UNAVAILABLE"):
            status = "STALE"
        else:
            status = default_status

        lims = list(limitations or [])
        if store.is_mock:
            lims.append("Served from deterministic demo fixture bundle (is_mock=true), not verified competition artifacts.")
        if stale_reason:
            lims.append(stale_reason)

        return ProvenanceEnvelope(
            data_status=status,
            is_mock=store.is_mock,
            is_stale=is_stale,
            stale_reason=stale_reason,
            dataset_version=str(self.registry.get("dataset_version", "s6e11-v1")),
            model_version=model_version,
            artifact_hash=store.manifest_hash,
            manifest_version=str(self.registry.get("registry_version", "2.2.0")),
            source=source,
            sample_count=sample_count,
            generated_at=str(store.manifest.get("generated_at", "")) or None,
            limitations=lims,
        )


def build_registry_context(cfg: Settings) -> RegistryContext:
    return RegistryContext(cfg.registry_dir, stale_after_hours=cfg.stale_after_hours)
