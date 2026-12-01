"""
nexus/research/verify_phase5_containers.py — Phase 5C/5D Container & Integrity Verifier
=====================================================================================
Verifies:
  - Phase 5A/5B static hardening rules across Dockerfiles, Compose, .dockerignore, and Nginx.
  - Phase 5D SHA-256 artifact manifests (`nexus/artifacts/bundle` + optional `artifacts/provenance.json`)
    and production Vite bundle purity (zero mock markers in dist/assets/*.js).
  - Phase 5C live Linux Docker `--memory=512m --memory-swap=512m` build & sustained concurrency
    stress suite across both Clean-Room and Workbench containers (only when Docker daemon is active).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_BUNDLE_DIR = ROOT / "nexus" / "artifacts" / "bundle"
REGISTRY_DIR = ROOT / "nexus" / "registry"
WORKBENCH_ARTIFACTS_DIR = ROOT / "artifacts"
WORKBENCH_DUCKDB = ROOT / "backend" / "data" / "workbench.duckdb"
CLEANROOM_DIST = ROOT / "nexus" / "web" / "dist" / "assets"
WORKBENCH_DIST = ROOT / "frontend" / "dist" / "assets"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_static_container_hardening() -> dict[str, Any]:
    """Audit Dockerfiles, Compose configs, .dockerignore, and Nginx for Phase 5B compliance."""
    issues: list[str] = []

    dockerignore_txt = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for required in (
        "playground-series-s6e11/",
        "oof/",
        "submissions/",
        "!/artifacts/provenance.json",
        "!/artifacts/checksums.sha256",
        "!/artifacts/parquet/",
        "!/artifacts/surrogate/",
        "!/backend/data/workbench.duckdb",
    ):
        if required not in dockerignore_txt:
            issues.append(f".dockerignore missing rule: {required}")

    clean_df = (ROOT / "nexus" / "Dockerfile.api").read_text(encoding="utf-8")
    for required in ("NEXUS_WORKERS=1", "${PORT:-8001}", "export_gate.py", "USER nexususer"):
        if required not in clean_df:
            issues.append(f"nexus/Dockerfile.api missing: {required}")

    wb_df = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    for required in ("NEXUS_WORKERS=1", "${PORT:-8000}", "phase4_summary.py", "nexus/artifacts/bundle", "USER nexus"):
        if required not in wb_df:
            issues.append(f"Dockerfile.backend missing: {required}")

    web_nginx = (ROOT / "nexus" / "web" / "nginx.conf").read_text(encoding="utf-8")
    for required in ("location /api/v1/", "location /api/v2/", "X-Content-Type-Options", "X-Frame-Options"):
        if required not in web_nginx:
            issues.append(f"nexus/web/nginx.conf missing: {required}")

    wb_nginx = (ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    for required in ("location /api/", "X-Content-Type-Options", "X-Frame-Options"):
        if required not in wb_nginx:
            issues.append(f"frontend/nginx.conf missing: {required}")

    clean_compose = (ROOT / "nexus" / "docker-compose.yml").read_text(encoding="utf-8")
    if "./artifacts/bundle:/app/nexus/artifacts/bundle" in clean_compose:
        issues.append("nexus/docker-compose.yml still relies on local runtime bind mount.")

    wb_compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    if "./backend/data:/app/backend/data" in wb_compose or "./artifacts:/app/artifacts" in wb_compose:
        issues.append("docker-compose.yml still relies on local runtime bind mounts.")

    web_df = (ROOT / "nexus" / "web" / "Dockerfile").read_text(encoding="utf-8")
    if "VITE_ALLOW_DEMO_MODE=false" not in web_df or "VITE_API_BASE_URL" not in web_df:
        issues.append("nexus/web/Dockerfile missing VITE_ALLOW_DEMO_MODE=false or VITE_API_BASE_URL.")

    fe_df = (ROOT / "Dockerfile.frontend").read_text(encoding="utf-8")
    if "VITE_API_BASE_URL" not in fe_df:
        issues.append("Dockerfile.frontend missing VITE_API_BASE_URL build arg.")

    return {
        "status": "PASS" if not issues else "FAIL",
        "issues": issues,
    }


def verify_sha256_manifests() -> dict[str, Any]:
    """Verify tracked clean-room SHA-256 manifests and local workbench provenance when present."""
    clean_manifest = json.loads((ARTIFACT_BUNDLE_DIR / "manifest.json").read_text(encoding="utf-8"))
    clean_failures: list[str] = []
    clean_checked = 0
    for entry in clean_manifest.get("tables", []):
        p = ARTIFACT_BUNDLE_DIR / str(entry["path"])
        if not p.is_file():
            clean_failures.append(f"MISSING:{entry['path']}")
        elif _sha256_file(p) != entry["sha256"]:
            clean_failures.append(f"CORRUPTED:{entry['path']}")
        clean_checked += 1

    # Also verify registry checksums.sha256 entries
    reg_sums = (REGISTRY_DIR / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    for line in reg_sums:
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel.strip()
        if not target.is_file():
            clean_failures.append(f"MISSING:{rel}")
        elif _sha256_file(target) != expected.strip():
            clean_failures.append(f"CORRUPTED:{rel}")
        clean_checked += 1

    wb_checked = 0
    wb_failures: list[str] = []
    wb_present = (WORKBENCH_ARTIFACTS_DIR / "provenance.json").is_file() and WORKBENCH_DUCKDB.is_file()
    if wb_present:
        wb_prov = json.loads((WORKBENCH_ARTIFACTS_DIR / "provenance.json").read_text(encoding="utf-8"))
        entries = [
            *wb_prov.get("workbench_artifacts", []),
            *wb_prov.get("clean_room_artifacts", []),
        ]
        for entry in entries:
            rel = str(entry["path"])
            target = ROOT / rel
            if not target.is_file():
                wb_failures.append(f"MISSING:{rel}")
            elif _sha256_file(target) != entry["sha256"]:
                wb_failures.append(f"CORRUPTED:{rel}")
            wb_checked += 1

    return {
        "cleanroom_manifest_status": "PASS" if not clean_failures else "FAIL",
        "cleanroom_checked": clean_checked,
        "cleanroom_failures": clean_failures,
        "workbench_artifacts_present": wb_present,
        "workbench_manifest_status": (
            "UNAVAILABLE" if not wb_present else ("PASS" if wb_checked > 0 and not wb_failures else "FAIL")
        ),
        "workbench_checked": wb_checked,
        "workbench_failures": wb_failures,
    }


def verify_production_frontend_bundles() -> dict[str, Any]:
    """Scan built Vite dist/assets/*.js across both UIs for mock markers or localhost leaks."""
    results: dict[str, Any] = {}
    forbidden_markers = ("0.945336", "N1 MOCK BUNDLE", "mock/bundle")
    for key, assets_dir in (("cleanroom_web", CLEANROOM_DIST), ("workbench_frontend", WORKBENCH_DIST)):
        if not assets_dir.is_dir():
            results[key] = {"status": "UNAVAILABLE", "js_files": 0, "leaks": []}
            continue
        js_files = sorted(assets_dir.glob("*.js"))
        leaks: list[str] = []
        for js in js_files:
            txt = js.read_text(encoding="utf-8", errors="ignore")
            for marker in forbidden_markers:
                if marker in txt:
                    leaks.append(f"{js.name}:{marker}")
        results[key] = {
            "status": "PASS" if js_files and not leaks else "FAIL",
            "js_files": len(js_files),
            "leaks": leaks,
        }
    return results


def _docker_daemon_available() -> tuple[bool, str]:
    try:
        res = subprocess.run(
            ["docker", "info", "--format", "{{.OSType}}/{{.ServerVersion}}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout or "").strip().splitlines()[-1:] or ["docker info failed"]
        return False, msg[0]
    return True, res.stdout.strip()


def _http_req(url: str, *, method: str = "GET", body: dict[str, Any] | None = None, timeout: float = 15.0) -> tuple[int, dict[str, Any] | None, float]:
    t0 = time.perf_counter()
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else None, round((time.perf_counter() - t0) * 1000.0, 2)
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="ignore")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        return err.code, parsed, round((time.perf_counter() - t0) * 1000.0, 2)


def _stress_container(
    *,
    name: str,
    image: str,
    port: int,
    env_args: list[str],
    valid_score_body: dict[str, Any],
    full_ensemble_body: dict[str, Any],
    concurrency: int = 8,
    total_requests: int = 160,
) -> dict[str, Any]:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=2",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "-p",
        f"127.0.0.1:{port}:{port}",
        "-e",
        f"PORT={port}",
        *env_args,
        image,
    ]
    run_res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if run_res.returncode != 0:
        raise RuntimeError(f"docker run {name} failed: {run_res.stderr}")

    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.perf_counter()
        idle_health: dict[str, Any] | None = None
        for _ in range(90):
            try:
                st, body, _ = _http_req(f"{base}/api/v2/health", timeout=2.0)
                if st == 200 and body is not None:
                    idle_health = body
                    break
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                _ = exc
            time.sleep(0.25)
        if idle_health is None:
            logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True, check=False)
            raise TimeoutError(f"Container {name} failed health check:\n{logs.stdout}\n{logs.stderr}")
        startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        cold_status, _, cold_ms = _http_req(f"{base}/api/v2/score", method="POST", body=valid_score_body)
        _, post_cold_health, _ = _http_req(f"{base}/api/v2/health")
        f503_status, f503_body, f503_ms = _http_req(f"{base}/api/v2/score", method="POST", body=full_ensemble_body)

        def _hit(idx: int) -> tuple[int, float]:
            mod = idx % 5
            if mod == 0:
                s, _, ms = _http_req(f"{base}/api/v2/score", method="POST", body=full_ensemble_body)
                return s, ms
            if mod == 1:
                s, _, ms = _http_req(f"{base}/api/v2/governance/verification")
                return s, ms
            s, _, ms = _http_req(f"{base}/api/v2/score", method="POST", body=valid_score_body)
            return s, ms

        status_counts: dict[str, int] = {}
        latencies: list[float] = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_hit, i) for i in range(total_requests)]
            for fut in as_completed(futs):
                st, ms = fut.result()
                status_counts[str(st)] = status_counts.get(str(st), 0) + 1
                latencies.append(ms)

        _, post_burst_health, _ = _http_req(f"{base}/api/v2/health")
        cgroup_peak_bytes = subprocess.run(
            ["docker", "exec", name, "sh", "-c", "cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null || echo 0"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        inspect_raw = subprocess.run(
            ["docker", "inspect", name, "--format", "{{.State.OOMKilled}}"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

        peak_mib = round(int(cgroup_peak_bytes or "0") / (1024.0 * 1024.0), 2) if cgroup_peak_bytes.isdigit() else None
        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))] if latencies else 0.0
        unexpected = sum(cnt for code, cnt in status_counts.items() if code not in {"200", "503"})

        return {
            "container": name,
            "dynamic_port_tested": port,
            "startup_ready_ms": startup_ms,
            "idle_app_rss_mb": idle_health.get("memory_rss_mb"),
            "artifact_integrity": idle_health.get("artifact_integrity"),
            "cold_first_score_status": cold_status,
            "cold_first_score_ms": cold_ms,
            "post_cold_app_rss_mb": (post_cold_health or {}).get("memory_rss_mb"),
            "full_ensemble_503_status": f503_status,
            "full_ensemble_503_body_ok": (f503_body or {}).get("error", {}).get("code") == "MODEL_MODE_UNAVAILABLE" or (f503_body or {}).get("detail", {}).get("code") == "MODEL_MODE_UNAVAILABLE",
            "full_ensemble_503_ms": f503_ms,
            "burst_status_counts": status_counts,
            "burst_unexpected_errors": unexpected,
            "burst_p95_ms": p95,
            "post_burst_app_rss_mb": (post_burst_health or {}).get("memory_rss_mb"),
            "cgroup_memory_peak_mb": peak_mib,
            "oom_killed": inspect_raw.lower() == "true",
        }
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


def _wait_http_ok(url: str, *, retries: int = 80) -> tuple[int, dict[str, Any] | None]:
    for _ in range(retries):
        try:
            st, body, _ = _http_req(url, timeout=2.0)
            if st == 200:
                return st, body
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            _ = exc
        time.sleep(0.25)
    raise TimeoutError(f"Endpoint did not become healthy in time: {url}")


def _verify_compose_bridges() -> dict[str, Any]:
    """Verify hardened API + Nginx web container bridges end-to-end over /api/v1 and /api/v2."""
    net = "nexus-p5-net"
    containers = ["nexus-api", "nexus-p5-web-cr", "backend", "nexus-p5-web-wb"]
    for c in containers:
        subprocess.run(["docker", "rm", "-f", c], capture_output=True, check=False)
    subprocess.run(["docker", "network", "rm", net], capture_output=True, check=False)
    subprocess.run(["docker", "network", "create", net], check=True, capture_output=True)
    try:
        subprocess.run(
            [
                "docker", "run", "-d", "--name", "nexus-api", "--network", net,
                "--memory=512m", "--memory-swap=512m", "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                "-e", "NEXUS_WORKERS=1", "nexus-cleanroom-api:phase5",
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "docker", "run", "-d", "--name", "nexus-p5-web-cr", "--network", net,
                "--read-only", "--tmpfs", "/var/cache/nginx:size=32m,mode=1777",
                "--tmpfs", "/tmp:size=8m,mode=1777",
                "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                "-p", "127.0.0.1:9180:8080", "nexus-cleanroom-web:phase5",
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "docker", "run", "-d", "--name", "backend", "--network", net,
                "--memory=512m", "--memory-swap=512m", "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                "-e", "NEXUS_WORKERS=1", "nexus-workbench-api:phase5",
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "docker", "run", "-d", "--name", "nexus-p5-web-wb", "--network", net,
                "-p", "127.0.0.1:9181:80", "nexus-workbench-web:phase5",
            ],
            check=True,
            capture_output=True,
        )

        _, cr_v1 = _wait_http_ok("http://127.0.0.1:9180/api/v1/health")
        _, cr_v2 = _wait_http_ok("http://127.0.0.1:9180/api/v2/health")
        _, cr_ver = _wait_http_ok("http://127.0.0.1:9180/api/v2/governance/verification")
        _, wb_v1 = _wait_http_ok("http://127.0.0.1:9181/api/health")
        _, wb_v2 = _wait_http_ok("http://127.0.0.1:9181/api/v2/health")
        _, wb_ver = _wait_http_ok("http://127.0.0.1:9181/api/v2/governance/verification")
        with urllib.request.urlopen("http://127.0.0.1:9180/", timeout=5) as r1:
            cr_html_ok = r1.status == 200 and b"NEXUS" in r1.read(4096)
        with urllib.request.urlopen("http://127.0.0.1:9181/", timeout=5) as r2:
            wb_html_ok = r2.status == 200 and b"NEXUS" in r2.read(4096)

        ok = (
            (cr_v1 or {}).get("status") == "ok"
            and (cr_v2 or {}).get("artifact_integrity") == "VERIFIED"
            and (cr_ver or {}).get("data_status") == "DERIVED"
            and (wb_v1 or {}).get("status") == "ok"
            and (wb_v2 or {}).get("artifact_integrity") == "VERIFIED"
            and (wb_ver or {}).get("data_status") == "DERIVED"
            and cr_html_ok
            and wb_html_ok
        )
        return {
            "status": "PASS" if ok else "FAIL",
            "cleanroom_bridge": {
                "v1_health": (cr_v1 or {}).get("status"),
                "v2_integrity": (cr_v2 or {}).get("artifact_integrity"),
                "v2_verification": (cr_ver or {}).get("data_status"),
                "html_ok": cr_html_ok,
            },
            "workbench_bridge": {
                "v1_health": (wb_v1 or {}).get("status"),
                "v2_integrity": (wb_v2 or {}).get("artifact_integrity"),
                "v2_verification": (wb_ver or {}).get("data_status"),
                "html_ok": wb_html_ok,
            },
        }
    finally:
        for c in containers:
            subprocess.run(["docker", "rm", "-f", c], capture_output=True, check=False)
        subprocess.run(["docker", "network", "rm", net], capture_output=True, check=False)


def _verify_container_tamper_rejection() -> dict[str, Any]:
    """Prove both baked containers fail closed when artifacts are corrupted or removed inside container."""
    cr_tamper = subprocess.run(
        [
            "docker", "run", "--rm",
            "nexus-cleanroom-api:phase5",
            "sh", "-c",
            "cp -r /app/nexus/artifacts/bundle /tmp/bad && echo '{\"corrupt\":1}' > /tmp/bad/shift.json && NEXUS_BUNDLE_DIR=/tmp/bad NEXUS_STRICT_STARTUP=true python -m uvicorn nexus.api.app.main:app --host 127.0.0.1 --port 8099 --workers 1",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    wb_cname = "nexus-p5-wb-tamper"
    subprocess.run(["docker", "rm", "-f", wb_cname], capture_output=True, check=False)
    try:
        subprocess.run(
            [
                "docker", "run", "-d", "--name", wb_cname, "--user", "0",
                "-p", "127.0.0.1:9182:8000", "nexus-workbench-api:phase5",
                "sh", "-c", "rm -f /app/artifacts/parquet/analytical_scalars.parquet && exec uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1",
            ],
            check=True,
            capture_output=True,
        )
        _, wb_h = _wait_http_ok("http://127.0.0.1:9182/api/v2/health")
        _, wb_p = _wait_http_ok("http://127.0.0.1:9182/api/v2/provenance")
    finally:
        subprocess.run(["docker", "rm", "-f", wb_cname], capture_output=True, check=False)

    cr_rejected = cr_tamper.returncode != 0
    wb_rejected = (
        (wb_h or {}).get("status") == "degraded"
        and (wb_h or {}).get("artifact_integrity") == "CORRUPTED"
        and (wb_p or {}).get("provenance", {}).get("data_status") == "UNAVAILABLE"
        and (wb_p or {}).get("missing_count", 0) >= 1
    )
    return {
        "status": "PASS" if (cr_rejected and wb_rejected) else "FAIL",
        "cleanroom_strict_startup_refused_tamper": cr_rejected,
        "workbench_degraded_on_missing_artifact": wb_rejected,
    }


def run_phase5_verification(*, run_docker_stress: bool = True) -> dict[str, Any]:
    static_res = verify_static_container_hardening()
    manifest_res = verify_sha256_manifests()
    bundle_res = verify_production_frontend_bundles()

    docker_ok, docker_info = _docker_daemon_available() if run_docker_stress else (False, "skipped")
    linux_512m: dict[str, Any]
    if not docker_ok:
        linux_512m = {
            "status": "DOCKER_DAEMON_UNAVAILABLE",
            "detail": docker_info,
            "cleanroom_api": None,
            "workbench_api": None,
        }
    else:
        for cmd in (
            ["docker", "build", "-f", "nexus/Dockerfile.api", "-t", "nexus-cleanroom-api:phase5", "."],
            ["docker", "build", "-f", "Dockerfile.backend", "-t", "nexus-workbench-api:phase5", "."],
            ["docker", "build", "-f", "nexus/web/Dockerfile", "-t", "nexus-cleanroom-web:phase5", "."],
            ["docker", "build", "-f", "Dockerfile.frontend", "-t", "nexus-workbench-web:phase5", "."],
        ):
            b = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
            if b.returncode != 0:
                raise RuntimeError(f"Image build failed {' '.join(cmd)}:\n{b.stdout}\n{b.stderr}")

        cr_res = _stress_container(
            name="nexus-p5-cleanroom",
            image="nexus-cleanroom-api:phase5",
            port=9101,
            env_args=["-e", "NEXUS_WORKERS=1", "-e", "NEXUS_RATE_LIMIT_PER_MIN=2000"],
            valid_score_body={"mode": "ADDITIVE_BINNED_GAM", "features": {"merchant_risk_score": 45.0}},
            full_ensemble_body={"mode": "FULL_ENSEMBLE", "features": {"merchant_risk_score": 45.0}},
        )
        wb_res = _stress_container(
            name="nexus-p5-workbench",
            image="nexus-workbench-api:phase5",
            port=9102,
            env_args=["-e", "NEXUS_WORKERS=1", "-e", "NEXUS_RATE_LIMIT_PER_MIN=2000"],
            valid_score_body={"mode": "SURROGATE_LGBM_GAM", "transaction": {"amount_usd": 250.0}},
            full_ensemble_body={"mode": "FULL_ENSEMBLE", "transaction": {"amount_usd": 250.0}},
        )

        # Container Nginx reverse-proxy + /api/v2/ bridge tests + fail-closed tamper checks
        bridge_ok = _verify_compose_bridges()
        tamper_ok = _verify_container_tamper_rejection()
        all_ok = (
            not cr_res["oom_killed"]
            and not wb_res["oom_killed"]
            and cr_res["cold_first_score_status"] == 200
            and wb_res["cold_first_score_status"] == 200
            and cr_res["full_ensemble_503_status"] == 503
            and wb_res["full_ensemble_503_status"] == 503
            and cr_res["burst_unexpected_errors"] == 0
            and wb_res["burst_unexpected_errors"] == 0
            and bridge_ok["status"] == "PASS"
            and tamper_ok["status"] == "PASS"
        )
        linux_512m = {
            "status": "PASS" if all_ok else "FAIL",
            "detail": docker_info,
            "cleanroom_api": cr_res,
            "workbench_api": wb_res,
            "nginx_bridges": bridge_ok,
            "container_tamper_rejection": tamper_ok,
        }

    return {
        "phase5_version": "5.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "static_container_hardening": static_res,
        "sha256_manifests": manifest_res,
        "frontend_production_bundles": bundle_res,
        "linux_512m_docker_verification": linux_512m,
    }


def main() -> int:
    report = run_phase5_verification(run_docker_stress=True)
    print(json.dumps(report, indent=2))
    out = REGISTRY_DIR / "phase5_container_verification.json"
    if report["linux_512m_docker_verification"]["status"] in {"PASS", "FAIL"}:
        out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
        print(f"Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
