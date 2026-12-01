"""
nexus/tests/research/test_phase6_release_and_deploy.py — Phase 6 Readiness Tests
================================================================================
Validates Render Free Blueprint schema, Cloudflare security headers & redirects,
production env examples, remote tarball verification rules in Dockerfile.backend,
and deterministic tarball packaging in `build_release_bundle.py`.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest
import yaml

from nexus.research.build_release_bundle import (
    FORBIDDEN_ARCHIVE_FRAGMENTS,
    build_deterministic_release_tarball,
)

ROOT = Path(__file__).resolve().parents[3]


def test_phase6_render_blueprint_contract():
    bp = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    services = {svc["name"]: svc for svc in bp["services"]}
    assert set(services) == {"nexus-cleanroom-api", "nexus-workbench-api"}

    for name, svc in services.items():
        assert svc["runtime"] == "docker", f"{name} must use docker runtime"
        assert svc["plan"] == "free", f"{name} must stay free tier"
        assert svc["healthCheckPath"] == "/api/v2/health"
        assert (ROOT / svc["dockerfilePath"].lstrip("./")).is_file()
        env_map = {e["key"]: e for e in svc["envVars"]}
        assert env_map["NEXUS_WORKERS"]["value"] == "1"
        assert env_map["NEXUS_CORS_ORIGINS"].get("sync") is False

    wb_env = {e["key"]: e for e in services["nexus-workbench-api"]["envVars"]}
    assert wb_env["NEXUS_ARTIFACTS_TAR_URL"].get("sync") is False
    assert wb_env["NEXUS_ARTIFACTS_TAR_SHA256"].get("sync") is False


def test_phase6_cloudflare_headers_redirects_and_env_examples():
    for app_dir in (ROOT / "nexus" / "web", ROOT / "frontend"):
        hdrs = (app_dir / "public" / "_headers").read_text(encoding="utf-8")
        redirs = (app_dir / "public" / "_redirects").read_text(encoding="utf-8")
        env_ex = (app_dir / ".env.production.example").read_text(encoding="utf-8")
        assert "X-Content-Type-Options: nosniff" in hdrs
        assert "X-Frame-Options: DENY" in hdrs
        assert "Content-Security-Policy:" in hdrs
        assert "/* /index.html 200" in redirs
        assert "VITE_API_BASE_URL=https://" in env_ex
        assert "NEXUS_API_KEY" not in env_ex or "Zero secrets" in env_ex


def test_phase6_dockerfile_backend_supports_verified_remote_tarball():
    df = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    for token in (
        "NEXUS_ARTIFACTS_TAR_URL",
        "NEXUS_ARTIFACTS_TAR_SHA256",
        "https://",
        'filter="data"',
    ):
        assert token in df


def test_phase6_build_release_bundle_deterministic_and_blocks_csvs(tmp_path: Path):
    # 1. Synthetic deterministic roundtrip cleanly isolated in tmp_path
    fake_root = tmp_path / "repo"
    (fake_root / "artifacts" / "parquet").mkdir(parents=True)
    (fake_root / "backend" / "data").mkdir(parents=True)

    pq = fake_root / "artifacts" / "parquet" / "models_registry.parquet"
    pq.write_bytes(b"PAR1-synthetic-cube")
    pq_sha = hashlib.sha256(pq.read_bytes()).hexdigest()

    duck = fake_root / "backend" / "data" / "workbench.duckdb"
    duck.write_bytes(b"DUCK-synthetic-db")

    (fake_root / "artifacts" / "checksums.sha256").write_text(
        f"{pq_sha}  artifacts/parquet/models_registry.parquet\n",
        encoding="utf-8",
    )
    (fake_root / "artifacts" / "provenance.json").write_text(
        json.dumps(
            {
                "workbench_artifacts": [
                    {
                        "path": "artifacts/parquet/models_registry.parquet",
                        "sha256": pq_sha,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    r1 = build_deterministic_release_tarball(
        root=fake_root,
        out_dir=tmp_path / "out1",
        archive_name="test-release.tar.gz",
    )
    r2 = build_deterministic_release_tarball(
        root=fake_root,
        out_dir=tmp_path / "out2",
        archive_name="test-release.tar.gz",
    )
    assert r1["sha256"] == r2["sha256"]
    assert r1["bytes"] == r2["bytes"]
    with tarfile.open(r1["archive_path"], mode="r:gz") as tf:
        names = tf.getnames()
        assert sorted(names) == [
            "artifacts/checksums.sha256",
            "artifacts/parquet/models_registry.parquet",
            "artifacts/provenance.json",
            "backend/data/workbench.duckdb",
        ]
        assert not any(bad in n.lower() for n in names for bad in FORBIDDEN_ARCHIVE_FRAGMENTS)

    # 2. Tamper detection refuses packaging when SHA-256 mismatches
    pq.write_bytes(b"TAMPERED")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_deterministic_release_tarball(root=fake_root, out_dir=tmp_path / "out3")

    # 3. Forbidden competition path rejected immediately
    csv_bad = fake_root / "artifacts" / "train.csv"
    csv_bad.write_bytes(b"id,is_fraud\n1,0\n")
    (fake_root / "artifacts" / "provenance.json").write_text(
        json.dumps({"workbench_artifacts": [{"path": "artifacts/train.csv", "sha256": "0" * 64}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Forbidden"):
        build_deterministic_release_tarball(root=fake_root, out_dir=tmp_path / "out4")
