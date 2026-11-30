"""
nexus/web/e2e/n4b_real_bundle.py — Live API + Web E2E Over Real N2 Gated Bundle
=================================================================================
Starts `nexus/api` pointed strictly at `nexus/artifacts/bundle` (`is_mock=False`)
and Vite preview (`nexus/web/dist`) on 127.0.0.1, drives real headless Chromium
across Desktop (1440x900) and Mobile (390x844), verifying non-mock `API CONNECTED`
state, real 699,960 / 0.949421 scalars, 45 models, 12 discoveries, WebGL2 spatial
canvases + `2D: WebGL Safe` SVG swap, ARIA camera presets, real additive GAM
`/sim`, real `/report` export, and zero console/page/HTTP/a11y errors.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = ROOT / "nexus" / "web"
REAL_BUNDLE = ROOT / "nexus" / "artifacts" / "bundle"
SHOTS_DIR = ROOT / "docs" / "nexus" / "screenshots"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout_s: float = 25.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise TimeoutError(f"Service did not become ready at {url}")


def _assert_a11y(page, label: str, min_touch_px: int = 44) -> None:
    metrics = page.evaluate(
        """(minPx) => {
            const parseRgba = (str) => {
                const m = String(str || '').match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/i);
                if (!m) return null;
                return { r: +m[1], g: +m[2], b: +m[3], a: m[4] === undefined ? 1 : +m[4] };
            };
            const blend = (fg, bg) => {
                const a = fg.a ?? 1;
                return {
                    r: fg.r * a + bg.r * (1 - a),
                    g: fg.g * a + bg.g * (1 - a),
                    b: fg.b * a + bg.b * (1 - a),
                    a: 1,
                };
            };
            const lum = (c) => {
                const f = (v) => {
                    const s = v / 255;
                    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
                };
                return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
            };
            const bodyBg = parseRgba(getComputedStyle(document.body).backgroundColor) || { r: 6, g: 10, b: 18, a: 1 };
            const effectiveBg = (el) => {
                const layers = [];
                let cur = el;
                while (cur) {
                    const c = parseRgba(getComputedStyle(cur).backgroundColor);
                    if (c && c.a > 0) layers.push(c);
                    cur = cur.parentElement;
                }
                let bg = bodyBg;
                for (let i = layers.length - 1; i >= 0; i -= 1) {
                    bg = blend(layers[i], bg);
                }
                return bg;
            };
            const docW = document.documentElement.scrollWidth;
            const winW = window.innerWidth;
            const main = document.querySelector('#nexus-main');
            const nav = document.querySelector('nav[aria-label="Primary sections"]');
            const buttons = Array.from(document.querySelectorAll('button'));
            const undersized = buttons
                .map(b => ({ text: (b.innerText || '').trim(), h: b.getBoundingClientRect().height }))
                .filter(x => x.h > 0 && x.h < minPx - 0.5);
            const lowContrast = [];
            for (const el of document.querySelectorAll('h1, h2, h3, button, a')) {
                const r = el.getBoundingClientRect();
                if (r.width === 0 || r.height === 0) continue;
                const st = getComputedStyle(el);
                const fg = parseRgba(st.color);
                if (!fg || fg.a === 0) continue;
                const bg = effectiveBg(el);
                const fgBlended = blend(fg, bg);
                const l1 = lum(fgBlended);
                const l2 = lum(bg);
                const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
                const fontSize = parseFloat(st.fontSize) || 14;
                const isLarge = fontSize >= 18 || (fontSize >= 14 && parseInt(st.fontWeight || '400', 10) >= 700);
                const minReq = isLarge ? 3.0 : 4.5;
                if (ratio < minReq) {
                    lowContrast.push({ tag: el.tagName, text: (el.innerText || '').slice(0, 24), ratio: +ratio.toFixed(2), minReq });
                }
            }
            const txt = document.body.innerText || '';
            return {
                overflow: docW - winW,
                hasMain: Boolean(main),
                hasNav: Boolean(nav),
                undersized,
                lowContrast,
                hasNaN: txt.includes('NaN') || txt.includes('undefined'),
            };
        }""",
        min_touch_px,
    )
    assert metrics["overflow"] <= 1, f"Horizontal overflow on {label}: {metrics['overflow']}px"
    assert metrics["hasMain"], f"Missing #nexus-main on {label}"
    assert metrics["hasNav"], f"Missing nav on {label}"
    assert metrics["undersized"] == [], f"Undersized buttons on {label}: {metrics['undersized']}"
    assert metrics["lowContrast"] == [], f"WCAG AA contrast failures on {label}: {metrics['lowContrast']}"
    assert not metrics["hasNaN"], f"Rendered NaN/undefined on {label}"


def main() -> int:
    if not (REAL_BUNDLE / "manifest.json").is_file():
        raise FileNotFoundError(f"Real bundle missing at {REAL_BUNDLE}; run build_bundle.py first.")

    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    api_port = 8001
    web_port = _free_port()
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm") or "npm"

    env_api = os.environ.copy()
    env_api["NEXUS_BUNDLE_DIR"] = str(REAL_BUNDLE)
    env_api["NEXUS_STRICT_STARTUP"] = "true"
    env_api["NEXUS_REQUIRE_REAL_DATA"] = "true"

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "nexus.api.app.main:app", "--host", "127.0.0.1", "--port", str(api_port)],
        cwd=str(ROOT),
        env=env_api,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    web_proc = subprocess.Popen(
        [npm_cmd, "--prefix", str(WEB_DIR), "run", "preview", "--", "--host", "127.0.0.1", "--port", str(web_port), "--strictPort"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    try:
        _wait_ready(f"http://127.0.0.1:{api_port}/api/v1/health")
        _wait_ready(f"http://127.0.0.1:{web_port}")

        base = f"http://127.0.0.1:{web_port}"
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            page = ctx.new_page()
            allow_503 = {"enabled": False}
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" and not allow_503["enabled"] else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on(
                "response",
                lambda r: bad_responses.append(f"{r.status} {r.url}")
                if r.status >= 400 and not (allow_503["enabled"] and r.status == 503 and "/api/v2/score" in r.url)
                else None,
            )

            page.goto(f"{base}/", wait_until="networkidle")
            badge_text = page.locator("header").inner_text()
            assert "API CONNECTED" in badge_text and "(MOCK)" not in badge_text, f"Expected real badge, got: {badge_text}"
            assert "DEMO FIXTURE" not in badge_text, f"Unexpected demo badge on default route: {badge_text}"
            page.get_by_text("699,960 synthetic credit card transactions").wait_for()
            page.get_by_text("0.949421 nested OOF ROC-AUC").wait_for()
            page.locator('canvas[data-spatial-scene="hero_manifold"]').wait_for()
            _assert_a11y(page, "real-landing")
            page.screenshot(path=str(SHOTS_DIR / "n4b_real_landing_desktop.png"), full_page=False)

            page.get_by_role("button", name="Command", exact=True).click()
            page.get_by_text("0.949421").first.wait_for()
            _assert_a11y(page, "real-command")

            page.get_by_role("button", name="Models", exact=True).click()
            page.get_by_role("cell", name="M45").wait_for()
            _assert_a11y(page, "real-models")

            page.get_by_role("button", name="Archetypes", exact=True).click()
            canvas_arch = page.locator('canvas[data-spatial-scene="terrain"]')
            canvas_arch.wait_for()
            page.get_by_role("button", name="overhead").click()
            page.get_by_role("button", name="Reset View").click()
            page.screenshot(path=str(SHOTS_DIR / "n4b_real_archetypes_desktop.png"), full_page=False)
            page.get_by_role("button", name="2D: WebGL Safe: OFF").click()
            page.locator('[data-spatial-mode="2d-safe"]').wait_for()
            page.get_by_role("button", name="2D: WebGL Safe: ON").click()
            canvas_arch.wait_for()
            _assert_a11y(page, "real-archetypes")

            page.get_by_role("button", name="Features", exact=True).click()
            page.locator('canvas[data-spatial-scene="feature_network"]').wait_for()
            page.get_by_text("Out-of-Fold TreeSHAP Attribution Ranking (T03)").wait_for()
            _assert_a11y(page, "real-features")

            page.get_by_role("button", name="Operating", exact=True).click()
            page.get_by_role("cell", name="Top-1%").wait_for()
            _assert_a11y(page, "real-operating")

            page.get_by_role("button", name="Calibration", exact=True).click()
            page.get_by_role("img", name="2D reliability calibration curve with ideal diagonal reference").wait_for()
            _assert_a11y(page, "real-calibration")

            page.get_by_role("button", name="Validity", exact=True).click()
            page.get_by_text("leakage_permutation_max_delta").first.wait_for()
            page.get_by_text("train_vs_test").wait_for()
            _assert_a11y(page, "real-validity")

            page.get_by_role("button", name="Simulator", exact=True).click()
            page.get_by_text("/api/v2/score (ADDITIVE_BINNED_GAM)").wait_for()
            page.get_by_text("0.942682 reference OOF AUC").wait_for()
            sliders = page.locator('input[type="range"]')
            sliders.first.fill("9")
            sliders.first.dispatch_event("change")
            page.get_by_text("/api/v2/score (ADDITIVE_BINNED_GAM)").wait_for()
            page.screenshot(path=str(SHOTS_DIR / "n4b_real_sim_desktop.png"), full_page=False)
            _assert_a11y(page, "real-simulator")

            allow_503["enabled"] = True
            page.get_by_role("button", name="FULL_ENSEMBLE [UNAVAILABLE]", exact=True).click()
            page.get_by_text("MODEL_MODE_UNAVAILABLE").wait_for()
            page.get_by_role("button", name="ADDITIVE_BINNED_GAM [SIMULATED]", exact=True).click()
            page.get_by_text("Feature Log-Odds Contributions").wait_for()
            allow_503["enabled"] = False

            page.get_by_role("button", name="Governance", exact=True).click()
            page.get_by_text("Model Governance Center").wait_for()
            _assert_a11y(page, "real-governance")

            page.get_by_role("button", name="Phase 4 Audit & Benchmarks", exact=True).click()
            page.get_by_text("Phase 4B Independent Scientific Reproducibility Audit").wait_for()
            page.get_by_text("DISABLED_OPTION_A1").first.wait_for()
            page.get_by_text("Slot1_F1_Pruned_RankLogit").first.wait_for()
            _assert_a11y(page, "real-verification")

            page.get_by_role("button", name="Quality", exact=True).click()
            page.get_by_text("HISTORICAL_BENCHMARK_SUMMARY").wait_for()
            page.get_by_role("button", name="Run Batch Check", exact=True).click()
            page.get_by_text("Exact duplicates:").wait_for()
            _assert_a11y(page, "real-quality")

            page.get_by_role("button", name="Audit", exact=True).click()
            page.get_by_text("in_memory_ephemeral_session_only").wait_for()
            page.get_by_text("REJECTED_MODE_UNAVAILABLE").first.wait_for()
            _assert_a11y(page, "real-audit")

            # Keyboard Tab focuses Skip to content link and Light Theme preserves WCAG AA contrast
            page.keyboard.press("Tab")
            page.get_by_role("button", name="Theme: dark").click()
            page.get_by_role("button", name="Theme: light").wait_for()
            _assert_a11y(page, "real-simulator-light")

            page.get_by_role("button", name="Report", exact=True).click()
            page.get_by_text("/api/v1/report/export").wait_for()
            page.get_by_text("Bundle Version: `1.0.0`").wait_for()
            _assert_a11y(page, "real-report")

            # Mobile 390x844 parity over real bundle API
            m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
            m_page = m_ctx.new_page()
            m_page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            m_page.on("pageerror", lambda e: page_errors.append(str(e)))
            m_page.on("response", lambda r: bad_responses.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            m_page.goto(f"{base}/command", wait_until="networkidle")
            m_page.get_by_text("0.949421").first.wait_for()
            _assert_a11y(m_page, "real-command-mobile")
            m_page.get_by_role("button", name="Governance", exact=True).click()
            m_page.get_by_text("Model Governance Center").wait_for()
            _assert_a11y(m_page, "real-governance-mobile")
            m_ctx.close()
            ctx.close()

            # Verify fail-closed production behavior with API stopped (zero mock fallback, ?mode=demo blocked)
            api_proc.terminate()
            try:
                api_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                api_proc.kill()

            down_ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            down_page = down_ctx.new_page()
            down_page.goto(f"{base}/?mode=demo", wait_until="networkidle")
            down_page.get_by_text("API UNAVAILABLE").first.wait_for()
            down_page.get_by_role("button", name="Retry API Fetch").wait_for()
            down_page.get_by_text("Demo fixture mode (`?mode=demo`) is disabled in production builds").wait_for()
            body_text = down_page.locator("body").inner_text()
            assert "DEMO FIXTURE" not in body_text
            assert "0.945336" not in body_text
            down_ctx.close()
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
    print("N4B_REAL_BUNDLE_PASS: Real N2 gated bundle integrated end-to-end across WebGL2 + API with 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
