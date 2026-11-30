"""Self-contained live headless Chromium E2E verification suite for NEXUS // FRAUD INTELLIGENCE.

Launches the real FastAPI + DuckDB/SQLite backend and Vite production preview server on
127.0.0.1, drives full desktop (1440x900) and mobile (390x844) user journeys in Chromium
(including WebGL 3D Core + 2D Safe Fallback, Dark/Light themes, Ctrl+K command palette,
Discovery Investigation + Bookmark/Compare/Export, DuckDB OLAP slicing, Archetype-to-Sandbox
TreeSHAP simulation, fixed ROI cost/recovery slider recalculation), asserts zero console/
network errors, and captures verified UI screenshots under assets/.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
BACKEND_PORT = 8000
FRONTEND_PORT = 4173
BASE_URL = f"http://127.0.0.1:{FRONTEND_PORT}"


def _wait_http_ok(url: str, timeout_s: float = 35.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 400:
                    return
        except Exception as exc:  # pragma: no cover - polling loop
            last_err = exc
        time.sleep(0.3)
    raise RuntimeError(f"Service at {url} did not become ready within {timeout_s}s: {last_err}")


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _start_services() -> list[subprocess.Popen[Any]]:
    if _port_open(BACKEND_PORT) or _port_open(FRONTEND_PORT):
        raise RuntimeError(
            f"Ports {BACKEND_PORT}/{FRONTEND_PORT} already occupied; stop existing local servers before running E2E."
        )

    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(BACKEND_PORT)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_http_ok(f"http://127.0.0.1:{BACKEND_PORT}/api/health")

    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    frontend_proc = subprocess.Popen(
        [npm_cmd, "--prefix", "frontend", "run", "preview", "--", "--host", "127.0.0.1", "--port", str(FRONTEND_PORT), "--strictPort"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_http_ok(BASE_URL)
    return [backend_proc, frontend_proc]


def _stop_services(procs: list[subprocess.Popen[Any]]) -> None:
    for proc in reversed(procs):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    dbg = ROOT / "debug.log"
    if dbg.exists():
        dbg.unlink(missing_ok=True)


def _attach_error_listeners(
    page: Page,
    console_errors: list[str],
    page_errors: list[str],
    bad_responses: list[str],
    allow_expected_503: dict[str, bool] | None = None,
) -> None:
    def on_console(msg: Any) -> None:
        if msg.type == "error":
            text = msg.text
            if allow_expected_503 and allow_expected_503.get("enabled") and "503" in text:
                return
            console_errors.append(text)

    page.on("console", on_console)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "response",
        lambda res: bad_responses.append(f"{res.status} {res.url}")
        if res.status >= 400 and not (allow_expected_503 and allow_expected_503.get("enabled") and res.status == 503 and "/api/v2/score" in res.url)
        else None,
    )


def run_desktop_journey(page: Page) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []
    allow_503 = {"enabled": False}
    _attach_error_listeners(page, console_errors, page_errors, bad_responses, allow_503)

    page.goto(BASE_URL, wait_until="networkidle")
    expect(page.get_by_text("Beyond the visible signal.")).to_be_visible()
    expect(page.get_by_text("API v2 Runtime Telemetry & Provenance")).to_be_visible()
    expect(page.get_by_text("FULL_ENSEMBLE [UNAVAILABLE")).to_be_visible()

    # Env 00 landing must hide CommandDock nav (separated visual cinema vs command workstation)
    expect(page.locator('nav[aria-label="NEXUS Environments"]')).to_have_count(0)

    # Allow 3D WebGL core / staggered hero animation to settle, then save verified desktop screenshot
    page.wait_for_timeout(900)
    page.screenshot(path=str(ASSETS_DIR / "nexus_entry_landing.png"), full_page=False)

    # Toggle Light -> Dark theme
    theme_btn = page.get_by_role("button", name="Toggle Light/Dark Research Theme")
    theme_btn.click()
    expect(page.locator("html")).to_have_class(re.compile(r"\btheme-light\b"))
    theme_btn.click()
    expect(page.locator("html")).not_to_have_class(re.compile(r"\btheme-light\b"))

    # Cycle motion modes: 3D: Full -> Motion: Reduced -> 2D: WebGL Safe -> verify 2D fallback -> back to 3D: Full
    page.get_by_role("button", name="3D: Full").click()
    expect(page.get_by_role("button", name="Motion: Reduced")).to_be_visible()
    page.get_by_role("button", name="Motion: Reduced").click()
    expect(page.get_by_role("button", name="2D: WebGL Safe")).to_be_visible()
    expect(page.get_by_text("2D Precision Constellation Active")).to_be_visible()
    page.get_by_role("button", name="2D: WebGL Safe").click()
    expect(page.get_by_role("button", name="3D: Full")).to_be_visible()

    # Enter Command Center (Env 01) + test accessible 3D Camera Preset Toolbar & hotkey
    page.get_by_role("button", name=re.compile(r"ENTER INTELLIGENCE CENTER", re.I)).click()
    expect(page.locator('nav[aria-label="NEXUS Environments"]')).to_be_visible()
    expect(page.get_by_text("0.949422").first).to_be_visible()
    mds_top_btn = page.get_by_role("button", name=re.compile(r"Top Manifold"))
    expect(mds_top_btn).to_be_visible()
    mds_top_btn.click()
    expect(mds_top_btn).to_have_attribute("aria-pressed", "true")
    page.wait_for_timeout(700)
    page.screenshot(path=str(ASSETS_DIR / "nexus_command_center.png"), full_page=False)

    # Ctrl+K Command Palette -> jump straight to DISC-10 investigation
    page.keyboard.press("Control+k")
    palette = page.get_by_role("dialog", name="NEXUS Command Palette")
    expect(palette).to_be_visible()
    palette.locator("input").fill("DISC-10")
    palette.get_by_role("button", name=re.compile(r"DISC-10")).first.click()

    expect(page.get_by_role("button", name=re.compile(r"Back to Discovery Engine", re.I))).to_be_visible()
    expect(page.get_by_text("Statistical Evidence Trail")).to_be_visible()
    expect(page.locator(".js-plotly-plot").first).to_be_visible()

    # Return to Discovery Engine cards -> toggle DISC-04 bookmark (default 2 -> 3) -> Compare modal -> verify /api/export/report
    page.get_by_role("button", name=re.compile(r"Back to Discovery Engine", re.I)).click()
    page.wait_for_timeout(400)
    page.screenshot(path=str(ASSETS_DIR / "nexus_discovery_engine.png"), full_page=False)

    page.get_by_role("button", name="Bookmark DISC-04").click()
    page.get_by_role("button", name="Compare (3)").click()
    cmp_dialog = page.get_by_role("dialog", name="Discovery Side-by-Side Comparison")
    expect(cmp_dialog).to_be_visible()
    expect(cmp_dialog.get_by_text("DISC-01")).to_be_visible()
    expect(cmp_dialog.get_by_text("DISC-04")).to_be_visible()
    expect(cmp_dialog.get_by_text("DISC-10")).to_be_visible()
    cmp_dialog.locator("button").first.click()
    expect(cmp_dialog).to_have_count(0)

    export_resp = page.request.get(f"{BASE_URL}/api/export/report?format=markdown&ids=DISC-01,DISC-10")
    assert export_resp.status == 200, f"Export endpoint failed with {export_resp.status}"
    md_text = export_resp.text()
    assert "DISC-01" in md_text and "DISC-10" in md_text

    # Env 07 Experiment Autopsy Lab -> Compare modal + filter Rejected & verify aug_orig_20k_append (-0.000220)
    page.locator('nav[aria-label="NEXUS Environments"]').get_by_role("button", name=re.compile(r"Autopsy Lab")).click()
    expect(page.get_by_text("Full Normalized Experiment Ledger")).to_be_visible()
    with page.expect_response(lambda r: "/api/experiments/compare" in r.url and r.status == 200):
        page.get_by_role("button", name=re.compile(r"Compare Experiments")).click()
    exp_cmp_dialog = page.get_by_role("dialog", name="Experiment Side-by-Side Comparison")
    expect(exp_cmp_dialog).to_be_visible()
    page.get_by_role("button", name="Close Experiment Comparison").click()
    page.get_by_label("Filter Experiment Decision").select_option("Rejected")
    expect(page.locator("table tbody tr").filter(has_text="aug_orig_20k_append").first).to_be_visible()
    expect(page.get_by_text("-0.000220").first).to_be_visible()

    # Env 03 Data & DuckDB Lab -> Distribution-Shift Stress Simulator + Codebook Inspector + OLAP filter by Gift Cards
    page.locator('nav[aria-label="NEXUS Environments"]').get_by_role("button", name=re.compile(r"Data & DuckDB Lab")).click()
    expect(page.get_by_text("DuckDB + Parquet Multi-Dimensional Segment OLAP Explorer")).to_be_visible()
    expect(page.get_by_text("Distribution-Shift Stress Simulator (ROC-AUC · PR-AUC · ECE-15 Degradation)")).to_be_visible()
    expect(page.get_by_text("Codebook Point-Mass Inspector (Finite Value Pools & Safe Harbors)")).to_be_visible()
    page.get_by_role("button", name="velocity_score", exact=True).nth(1).click()
    expect(page.get_by_text("Exact Zero Safe-Harbor").first).to_be_visible()
    page.get_by_role("button", name=re.compile(r"Velocity & 24h Burst Amplification")).click()
    expect(page.get_by_text("2.50x Velocity").first).to_be_visible()
    with page.expect_response(lambda r: "/api/research/cube" in r.url and "Gift" in r.url and r.status == 200):
        page.get_by_label("Merchant Category").select_option("Gift Cards")
    expect(page.locator("table tbody tr").first).to_contain_text("Gift Cards")

    # Env 04 Archetype & Failures -> Bivariate ALE Interaction Heatmap + jump A2 centroid into Env 06 Simulation Sandbox
    page.locator('nav[aria-label="NEXUS Environments"]').get_by_role("button", name=re.compile(r"Archetype & Failures")).click()
    expect(page.get_by_text("Exact Closed-Form")).to_be_visible()
    expect(page.get_by_text("Second-Order Bivariate ALE Interaction Surfaces")).to_be_visible()
    with page.expect_response(lambda r: "/api/v2/score" in r.url and r.status == 200):
        page.get_by_role("button", name=re.compile(r"Inspect in Simulation")).nth(2).click()

    expect(page.get_by_text("[Synthetic Simulation]").first).to_be_visible()
    expect(page.locator(".js-plotly-plot").first).to_be_visible()

    # Probe FULL_ENSEMBLE 503 fail-closed behavior and verify return to SURROGATE_LGBM_GAM
    allow_503["enabled"] = True
    with page.expect_response(lambda r: "/api/v2/score" in r.url and r.status == 503):
        page.get_by_role("button", name="FULL_ENSEMBLE [UNAVAILABLE]").click()
    expect(page.get_by_text(re.compile(r"MODEL_MODE_UNAVAILABLE")).first).to_be_visible()
    allow_503["enabled"] = False
    with page.expect_response(lambda r: "/api/v2/score" in r.url and r.status == 200):
        page.get_by_role("button", name="Switch Back to SURROGATE_LGBM_GAM [SIMULATED]").click()

    # Solve Counterfactual Recourse on Cross-Border Attack preset before Safe Harbor test
    with page.expect_response(lambda r: "/api/v2/score" in r.url and r.status == 200):
        page.get_by_role("button", name="Cross-Border Attack").click()
    solve_btn = page.get_by_role("button", name="Solve Minimal Recourse")
    solve_btn.scroll_into_view_if_needed()
    with page.expect_response(lambda r: "/api/counterfactual" in r.url and r.status == 200) as cf_info:
        solve_btn.click()
    cf_json = cf_info.value.json()
    assert cf_json["is_surrogate_simulation"] is True
    assert cf_json["achieved"] is True and len(cf_json["candidates"]) >= 1
    assert cf_json["candidates"][0]["folds_below_target"] >= 1
    expect(page.get_by_text("Path #1").first).to_be_visible()
    expect(page.get_by_text("Non-Causal Caveat:").first).to_be_visible()
    expect(page.get_by_text("Milestone 2 · Counterfactual Stability & Surrogate Error Lab")).to_be_visible()

    # Batch Surrogate Sensitivity Sweep (/api/score/sweep) + Prometheus /api/metrics check
    sweep_btn = page.get_by_role("button", name="Run Sensitivity Sweep")
    sweep_btn.scroll_into_view_if_needed()
    with page.expect_response(lambda r: "/api/score/sweep" in r.url and r.status == 200) as sw_info:
        sweep_btn.click()
    sw_json = sw_info.value.json()
    assert sw_json["is_surrogate_simulation"] is True and sw_json["total_items"] == 11
    expect(page.get_by_text(re.compile(r"11 scenarios in"))).to_be_visible()

    metrics_resp = page.request.get(f"{BASE_URL}/api/metrics")
    assert metrics_resp.status == 200 and "nexus_http_requests_total" in metrics_resp.text()

    # Click Safe Harbor preset -> confirm low risk probability (< 5%) both in API v2 payload and rendered DOM
    prob_loc = page.locator("text=Blended Prob").locator("..").locator(".mono-num")
    with page.expect_response(lambda r: "/api/v2/score" in r.url and r.status == 200) as resp_info:
        page.get_by_role("button", name=re.compile(r"Safe Harbor", re.I)).click()
    score_json = resp_info.value.json()
    assert score_json["prediction_id"]
    expected_pct = f"{score_json['fraud_probability'] * 100:.2f}%"
    expect(prob_loc).to_have_text(expected_pct)
    assert score_json["fraud_probability"] < 0.05, f"Expected Safe Harbor < 5%, got {score_json['fraud_probability']}"

    # Env 08 Trust & Governance -> Model Governance, Phase 4 Audit & Benchmarks, Data Quality (+ batch check), Prediction Audit
    page.locator('nav[aria-label="NEXUS Environments"]').get_by_role("button", name=re.compile(r"Trust & Governance")).click()
    expect(page.get_by_text("Verifiable Model Lineage, SHA-256 Artifact Checks & Session Audit")).to_be_visible()
    expect(page.get_by_text("Slot 1 — Strict Nested Pruned Rank-Logit Ensemble").first).to_be_visible()

    page.get_by_role("button", name="Phase 4 Audit & Benchmarks").click()
    expect(page.get_by_text("Phase 4B Independent OOF Reproducibility Audit")).to_be_visible()
    expect(page.get_by_text("DISABLED_OPTION_A1").first).to_be_visible()
    expect(page.get_by_text("Slot1_F1_Pruned_RankLogit").first).to_be_visible()

    page.get_by_role("button", name="Data Quality & Provenance").click()
    expect(page.get_by_text("HISTORICAL_BENCHMARK_SUMMARY")).to_be_visible()
    expect(page.get_by_text("Active Runtime Artifact SHA-256 Registry")).to_be_visible()
    with page.expect_response(lambda r: "/api/v2/data-quality/validate" in r.url and r.status == 200):
        page.get_by_role("button", name="Run Batch Validation").click()
    expect(page.get_by_text("Exact Duplicates: 0")).to_be_visible()

    page.get_by_role("button", name="Prediction Audit").click()
    expect(page.get_by_text("in_memory_ephemeral_session_only")).to_be_visible()
    expect(page.get_by_text("REJECTED_MODE_UNAVAILABLE").first).to_be_visible()

    # Env 05 Ensemble & ROI -> Six-Family Rescue Matrix + update review cost slider -> confirm live recalculation
    page.locator('nav[aria-label="NEXUS Environments"]').get_by_role("button", name=re.compile(r"Ensemble & ROI")).click()
    expect(page.get_by_text("Six-Family Directional Rescue, Conflict & Solo Complementarity Matrix")).to_be_visible()
    expect(page.get_by_text("Solo TPs: 113").first).to_be_visible()
    page.get_by_role("button", name="FP Cleared by Challenger").click()
    expect(page.get_by_text("Net Financial Benefit")).to_be_visible()
    benefit_loc = page.locator("text=Net Financial Benefit").locator("..").locator(".text-lg")
    before_benefit = benefit_loc.inner_text()

    with page.expect_response(lambda r: "/api/simulate-threshold" in r.url and r.status == 200) as roi_info:
        page.locator("#nx-cost-slider").fill("40")
        page.locator("#nx-cost-slider").dispatch_event("change")
    roi_json = roi_info.value.json()
    expected_benefit = f"${round(roi_json['net_financial_benefit_usd']):,}"
    expect(benefit_loc).to_have_text(expected_benefit)
    assert before_benefit != expected_benefit, f"ROI Net Financial Benefit did not update ({before_benefit} == {expected_benefit})"

    assert not page_errors, f"Uncaught page errors detected: {page_errors}"
    assert not bad_responses, f"HTTP >= 400 responses detected: {bad_responses}"
    assert not console_errors, f"Console errors detected: {console_errors}"


def run_mobile_journey(page: Page) -> None:
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []
    _attach_error_listeners(page, console_errors, page_errors, bad_responses)

    page.goto(BASE_URL, wait_until="networkidle")
    expect(page.get_by_text("Beyond the visible signal.")).to_be_visible()
    scroll_w = page.evaluate("document.documentElement.scrollWidth")
    assert scroll_w <= 420, f"Mobile horizontal overflow on Entry: scrollWidth={scroll_w}"

    page.get_by_role("button", name=re.compile(r"ENTER INTELLIGENCE CENTER", re.I)).click()
    expect(page.locator('nav[aria-label="NEXUS Environments"]')).to_be_visible()
    page.locator('nav[aria-label="NEXUS Environments"]').get_by_role("button", name=re.compile(r"Trust & Governance")).click()
    expect(page.get_by_text("Verifiable Model Lineage, SHA-256 Artifact Checks & Session Audit")).to_be_visible()
    m_scroll_w = page.evaluate("document.documentElement.scrollWidth")
    assert m_scroll_w <= 420, f"Mobile horizontal overflow on Env 08 Trust: scrollWidth={m_scroll_w}"

    assert not page_errors, f"Mobile uncaught page errors: {page_errors}"
    assert not bad_responses, f"Mobile HTTP >= 400 responses: {bad_responses}"
    assert not console_errors, f"Mobile console errors: {console_errors}"


def main() -> int:
    procs = _start_services()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader-webgl",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    "--disable-logging",
                ],
            )
            try:
                desktop_ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                desktop_page = desktop_ctx.new_page()
                run_desktop_journey(desktop_page)
                desktop_ctx.close()

                mobile_ctx = browser.new_context(viewport={"width": 390, "height": 844})
                mobile_page = mobile_ctx.new_page()
                run_mobile_journey(mobile_page)
                mobile_ctx.close()
            finally:
                browser.close()
        print("E2E_NEXUS_PLAYWRIGHT_PASS: desktop (1440x900) + mobile (390x844), 0 console/page/HTTP errors.")
        return 0
    finally:
        _stop_services(procs)


if __name__ == "__main__":
    raise SystemExit(main())
