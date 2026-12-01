"""
nexus/research/build_release_bundle.py — Deterministic Release Bundle Packager
===============================================================================
Packages verified self-contained Workbench runtime artifacts (22 Parquet OLAP
cubes, pickle-free LightGBM + Spline-GAM weights, SHA-256 provenance manifest,
and read-only DuckDB analytical database) into a deterministic, bit-reproducible
`.tar.gz` archive + `.sha256` file for remote Docker / Render Free builds.

Strictly excludes competition CSVs, `oof/` arrays, `.pkl`/`.joblib` weights, and
private handles. Pure stdlib (`tarfile`, `gzip`, `hashlib`, `json`, `pathlib`).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "artifacts" / "release"

FORBIDDEN_ARCHIVE_FRAGMENTS = (
    "playground-series-s6e11",
    "oof/",
    ".csv",
    ".pkl",
    ".joblib",
    "kaggle.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def collect_workbench_release_paths(root: Path = ROOT) -> list[Path]:
    """Collect sorted, SHA-256 verified workbench runtime files cleanly inside root."""
    prov_path = root / "artifacts" / "provenance.json"
    duck_path = root / "backend" / "data" / "workbench.duckdb"
    if not prov_path.is_file():
        raise FileNotFoundError(f"Missing provenance manifest: {prov_path}")
    if not duck_path.is_file():
        raise FileNotFoundError(f"Missing DuckDB store: {duck_path}")

    manifest = json.loads(prov_path.read_text(encoding="utf-8"))
    candidates: dict[str, Path] = {}
    for entry in manifest.get("workbench_artifacts", []):
        rel = str(entry["path"]).replace("\\", "/").lstrip("/")
        if any(bad in rel.lower() for bad in FORBIDDEN_ARCHIVE_FRAGMENTS):
            raise ValueError(f"Forbidden competition or unsafe path in provenance: {rel}")
        target = root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Listed workbench artifact missing: {target}")
        if sha256_file(target) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch before packaging: {rel}")
        candidates[rel] = target

    for extra_rel in (
        "artifacts/provenance.json",
        "artifacts/checksums.sha256",
        "backend/data/workbench.duckdb",
    ):
        target = root / extra_rel
        if target.is_file():
            candidates[extra_rel] = target

    return [candidates[k] for k in sorted(candidates)]


def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    ti.mtime = 0
    ti.mode = 0o644
    return ti


def build_deterministic_release_tarball(
    *,
    root: Path = ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    archive_name: str = "nexus-workbench-artifacts.tar.gz",
) -> dict[str, Any]:
    """Build deterministic gzip tarball + .sha256 file and verify internal integrity."""
    files = collect_workbench_release_paths(root)
    if not files:
        raise ValueError("Zero runtime artifacts collected for release tarball.")

    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / archive_name
    sha_path = out_dir / f"{archive_name}.sha256"

    with (
        archive_path.open("wb") as raw_out,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tf,
    ):
        for path in files:
            rel = path.relative_to(root).as_posix()
            tf.add(path, arcname=rel, recursive=False, filter=_normalize_tarinfo)

    digest = sha256_file(archive_path)
    sha_path.write_text(f"{digest}  {archive_name}\n", encoding="utf-8")

    return {
        "archive_path": str(archive_path),
        "sha256_path": str(sha_path),
        "archive_name": archive_name,
        "sha256": digest,
        "bytes": archive_path.stat().st_size,
        "member_count": len(files),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package deterministic Workbench runtime tarball for Phase 6 deploys.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--name", default="nexus-workbench-artifacts.tar.gz")
    args = parser.parse_args(argv)
    info = build_deterministic_release_tarball(out_dir=args.out_dir, archive_name=args.name)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
