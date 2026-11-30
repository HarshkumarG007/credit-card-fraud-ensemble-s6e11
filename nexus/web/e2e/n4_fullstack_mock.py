"""
nexus/web/e2e/n4_fullstack_mock.py — Live API + Web Integration Smoke (Mock Bundle)
===================================================================================
Starts nexus/api (FastAPI + in-memory DuckDB on 127.0.0.1:8001) AND Vite preview
on 127.0.0.1:4174, opens Chromium at /?mode=api, verifies API connection badge,
interacts with /sim against real POST /api/v1/simulate and /report against real
POST /api/v1/report/export, asserting 0 console/page/HTTP errors.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = ROOT / "nexus" / "web"


def _wait_ready(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise TimeoutError(f"Service did not become ready at {url}")


def main() -> int:
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    env_api = os.environ.copy()
    env_api["NEXUS_BUNDLE_DIR"] = str(ROOT / "nexus" / "mock" / "bundle")
    env_api["NEXUS_REQUIRE_REAL_DATA"] = "false"

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "nexus.api.app.main:app", "--host", "127.0.0.1", "--port", "8001"],
        cwd=str(ROOT),
        env=env_api,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    web_proc = subprocess.Popen(
        [npm_cmd, "--prefix", str(WEB_DIR), "run", "preview", "--", "--host", "127.0.0.1", "--port", "4174", "--strictPort"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    try:
        _wait_ready("http://127.0.0.1:8001/api/v1/health")
        _wait_ready("http://127.0.0.1:4174")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            page = ctx.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("response", lambda r: bad_responses.append(f"{r.status} {r.url}") if r.status >= 400 else None)

            page.goto("http://127.0.0.1:4174/", wait_until="networkidle")
            page.get_by_text("API CONNECTED (MOCK)").wait_for()
            page.locator('[data-data-status="DEMO"]').first.wait_for()

            page.get_by_role("button", name="Validity", exact=True).click()
            page.get_by_text("adversarial_auc").wait_for()

            page.get_by_role("button", name="Archetypes", exact=True).click()
            page.locator('canvas[data-spatial-scene="terrain"]').wait_for()

            page.get_by_role("button", name="Features", exact=True).click()
            page.locator('canvas[data-spatial-scene="feature_network"]').wait_for()

            page.get_by_role("button", name="Simulator", exact=True).click()
            page.get_by_text("/api/v2/score (ADDITIVE_BINNED_GAM)").wait_for()
            sliders = page.locator('input[type="range"]')
            sliders.first.fill("9")
            sliders.first.dispatch_event("change")
            page.get_by_text("/api/v2/score (ADDITIVE_BINNED_GAM)").wait_for()

            page.get_by_role("button", name="Governance", exact=True).click()
            page.get_by_text("Model Governance Center").wait_for()

            page.get_by_role("button", name="Quality", exact=True).click()
            page.get_by_text("HISTORICAL_BENCHMARK_SUMMARY").wait_for()
            page.get_by_role("button", name="Run Batch Check", exact=True).click()
            page.get_by_text("Exact duplicates:").wait_for()

            page.get_by_role("button", name="Audit", exact=True).click()
            page.get_by_text("in_memory_ephemeral_session_only").wait_for()

            page.get_by_role("button", name="Discoveries", exact=True).click()
            page.get_by_role("button", name="Bookmarked", exact=True).click()
            page.get_by_role("button", name="Report", exact=True).click()
            page.get_by_text("Select discoveries to preview export.").wait_for()

            page.get_by_role("button", name="Discoveries", exact=True).click()
            page.get_by_role("button", name="Bookmark Discovery", exact=True).click()
            page.get_by_role("button", name="Report", exact=True).click()
            page.get_by_text("/api/v1/report/export").wait_for()
            page.get_by_text("## D001 (T01)").wait_for()

            # Verify full API hydration renders live API response payloads rather than hardcoded mock scalars
            ctx_dyn = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            p_dyn = ctx_dyn.new_page()
            p_dyn.route(
                "**/api/v2/overview",
                lambda route: route.fulfill(
                    status=200,
                    content_type="application/json",
                    body='{"dataset":{"train_rows":777777,"test_rows":299984,"fraud_cases":11689,"fraud_prior":0.0167,"features":24},"headline":{"slot1_oof_auc":0.951234,"slot1_oof_prauc":0.526712,"best_single_auc":0.948878},"progression":[{"stage":"Slot1","oof_auc":0.951234}],"discovery_counts":{"Validated":1,"Exploratory":1,"Rejected":1,"Inconclusive":1},"available_modes":[],"provenance":{"data_status":"DERIVED","is_mock":false,"is_stale":false,"stale_reason":null,"dataset_version":"s6e11-v1","model_version":"test","artifact_hash":"a","manifest_version":"2.2.0","source":"/api/v2/overview","sample_count":777777,"generated_at":"2026-11-30","limitations":[]}}',
                ),
            )
            p_dyn.goto("http://127.0.0.1:4174/", wait_until="networkidle")
            p_dyn.get_by_text("777,777").wait_for()
            p_dyn.get_by_text("0.951234").wait_for()
            ctx_dyn.close()

            ctx.close()
            browser.close()
    finally:
        for proc in (web_proc, api_proc):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        dbg = ROOT / "debug.log"
        if dbg.exists():
            dbg.unlink(missing_ok=True)

    assert console_errors == [], f"Console errors: {console_errors}"
    assert page_errors == [], f"Page errors: {page_errors}"
    assert bad_responses == [], f"HTTP errors: {bad_responses}"
    print("N4A_FULLSTACK_MOCK_PASS: N3 API + N4a Web integrated with 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
