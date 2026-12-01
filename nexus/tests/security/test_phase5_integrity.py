"""
nexus/tests/security/test_phase5_integrity.py — Phase 5B/5D Security & Integrity Tests
======================================================================================
Verifies container hardening rules, tracked SHA-256 manifests, and production Vite
bundle purity cleanly inside nexus/ without importing backend.* or src.*.
"""
from __future__ import annotations

from nexus.research.verify_phase5_containers import (
    verify_production_frontend_bundles,
    verify_sha256_manifests,
    verify_static_container_hardening,
)


def test_phase5_static_container_hardening_passes():
    res = verify_static_container_hardening()
    assert res["status"] == "PASS", f"Container hardening regressions: {res['issues']}"


def test_phase5_cleanroom_and_registry_sha256_manifests_pass():
    res = verify_sha256_manifests()
    assert res["cleanroom_manifest_status"] == "PASS", f"Clean-room manifest issues: {res['cleanroom_failures']}"
    assert res["cleanroom_checked"] >= 40
    if res["workbench_artifacts_present"]:
        assert res["workbench_checked"] >= 56
        assert res["workbench_manifest_status"] == "PASS", f"Workbench manifest issues: {res['workbench_failures']}"


def test_phase5_frontend_production_bundles_free_of_mock_leaks():
    res = verify_production_frontend_bundles()
    for name, info in res.items():
        if info["status"] != "UNAVAILABLE":
            assert info["status"] == "PASS", f"{name} leaked mock markers: {info}"
