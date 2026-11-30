"""
nexus/web/e2e/n1_smoke.py — B-N1b / Q4 / Q5 / Q6 Verification
==============================================================
Starts Vite preview strictly on 127.0.0.1 against nexus/web/dist/
(mock bundle only), drives real headless Chromium across desktop (1440x900)
and mobile (390x844) routes, validates accessibility, touch target height,
zero horizontal overflow, zero non-localhost calls, zero console/page/HTTP
errors, and exports mock screenshots to docs/nexus/screenshots/.
"""
from __future__ import annotations

import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = ROOT / "nexus" / "web"
SHOTS_DIR = ROOT / "docs" / "nexus" / "screenshots"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise TimeoutError(f"Vite preview did not become ready at {url}")


def _assert_a11y_and_layout(page, base_url: str, min_touch_px: int = 44) -> None:
    metrics = page.evaluate(
        """(minPx) => {
            const docW = document.documentElement.scrollWidth;
            const winW = window.innerWidth;
            const main = document.querySelector('#nexus-main');
            const nav = document.querySelector('nav[aria-label="Primary sections"]');
            const headings = document.querySelectorAll('h1, h2').length;
            const buttons = Array.from(document.querySelectorAll('button'));
            const undersized = buttons
                .map(b => ({ text: (b.innerText || '').trim(), h: b.getBoundingClientRect().height }))
                .filter(x => x.h > 0 && x.h < minPx - 0.5);
            const txt = document.body.innerText || '';
            return {
                overflow: docW - winW,
                hasMain: Boolean(main),
                hasNav: Boolean(nav),
                headings,
                undersized,
                hasNaN: txt.includes('NaN') || txt.includes('undefined'),
            };
        }""",
        min_touch_px,
    )
    assert metrics["overflow"] <= 1, f"Horizontal overflow on {base_url}: {metrics['overflow']}px"
    assert metrics["hasMain"], "Missing #nexus-main landmark"
    assert metrics["hasNav"], "Missing Primary sections <nav> landmark"
    assert metrics["headings"] >= 1, "Missing semantic h1/h2 headings"
    assert metrics["undersized"] == [], f"Undersized buttons (<{min_touch_px}px): {metrics['undersized']}"
    assert not metrics["hasNaN"], "Rendered NaN or undefined string in UI"


def main() -> int:
    import os

    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    demo_dist = WEB_DIR / ".dist-demo"
    shutil.rmtree(demo_dist, ignore_errors=True)
    demo_env = os.environ.copy()
    demo_env["VITE_ALLOW_DEMO_MODE"] = "true"
    subprocess.run(
        [npm_cmd, "exec", "--", "vite", "build", "--outDir", ".dist-demo"],
        cwd=str(WEB_DIR),
        env=demo_env,
        check=True,
    )

    proc = subprocess.Popen(
        [
            npm_cmd,
            "exec",
            "--",
            "vite",
            "preview",
            "--outDir",
            ".dist-demo",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--strictPort",
        ],
        cwd=str(WEB_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []
    external_urls: list[str] = []

    try:
        _wait_ready(base_url)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)

            # Desktop 1440x900
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            page = ctx.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("response", lambda r: bad_responses.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            page.on("request", lambda req: external_urls.append(req.url) if not req.url.startswith(base_url) and not req.url.startswith("data:") else None)

            page.goto(f"{base_url}/?mode=demo", wait_until="networkidle")
            page.wait_for_selector("h1")
            page.get_by_text("DEMO FIXTURE").wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/")
            page.screenshot(path=str(SHOTS_DIR / "n1_landing_desktop.png"), full_page=False)

            page.goto(f"{base_url}/design?mode=demo", wait_until="networkidle")
            page.get_by_label("Status: Validated").wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/design")
            page.screenshot(path=str(SHOTS_DIR / "n1_design_desktop.png"), full_page=False)

            page.goto(f"{base_url}/command?mode=demo", wait_until="networkidle")
            page.get_by_text("0.949422").wait_for()
            page.get_by_role("button", name="Evidence").first.click()
            page.get_by_text("Artifact Provenance").wait_for()
            page.keyboard.press("Escape")
            page.get_by_text("Artifact Provenance").wait_for(state="detached")
            _assert_a11y_and_layout(page, f"{base_url}/command")
            page.screenshot(path=str(SHOTS_DIR / "n1_command_desktop.png"), full_page=False)

            page.goto(f"{base_url}/lab/discoveries/D003?mode=demo", wait_until="networkidle")
            page.get_by_text("D003 — Dense collinear ratio").wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/lab/discoveries/D003")

            # Verify lazy WebGL2 spatial scenes, ARIA camera presets, and 2D: WebGL Safe toggle
            page.goto(f"{base_url}/lab/archetypes?mode=demo", wait_until="networkidle")
            terrain_canvas = page.locator('canvas[data-spatial-scene="terrain"]')
            terrain_canvas.wait_for()
            box = terrain_canvas.bounding_box()
            assert box is not None and box["width"] > 100 and box["height"] > 100, f"Invalid terrain canvas box: {box}"
            page.get_by_role("button", name="overhead").click()
            page.get_by_role("button", name="side").click()
            page.get_by_role("button", name="Reset View").click()
            terrain_canvas.focus()
            page.keyboard.press("ArrowRight")
            _assert_a11y_and_layout(page, f"{base_url}/lab/archetypes (3D)")

            page.get_by_role("button", name="2D: WebGL Safe: OFF").click()
            page.get_by_role("button", name="2D: WebGL Safe: ON").wait_for()
            page.locator('[data-spatial-mode="2d-safe"]').wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/lab/archetypes (2D-safe)")
            page.get_by_role("button", name="2D: WebGL Safe: ON").click()
            page.get_by_role("button", name="2D: WebGL Safe: OFF").wait_for()

            page.goto(f"{base_url}/lab/features?mode=demo", wait_until="networkidle")
            page.locator('canvas[data-spatial-scene="feature_network"]').wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/lab/features (3D)")

            page.goto(f"{base_url}/lab/discoveries/D999?mode=demo", wait_until="networkidle")
            page.get_by_text("was not found in the verified bundle").wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/lab/discoveries/D999")

            page.goto(f"{base_url}/nonexistent-route?mode=demo", wait_until="networkidle")
            page.get_by_text("Unknown route").wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/nonexistent-route")

            page.goto(f"{base_url}/sim?mode=demo", wait_until="networkidle")
            page.get_by_label("Simulation disclaimer").wait_for()
            # Toggle to Light Theme and verify a11y + zero layout breaks
            page.get_by_role("button", name="Theme: dark").click()
            page.get_by_role("button", name="Theme: light").wait_for()
            _assert_a11y_and_layout(page, f"{base_url}/sim (light)")
            page.screenshot(path=str(SHOTS_DIR / "n1_sim_desktop.png"), full_page=False)
            ctx.close()

            # Mobile 390x844 across multiple core routes + unknown route touch targets
            m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
            m_page = m_ctx.new_page()
            m_page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            m_page.on("pageerror", lambda e: page_errors.append(str(e)))
            m_page.on("response", lambda r: bad_responses.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            m_page.on("request", lambda req: external_urls.append(req.url) if not req.url.startswith(base_url) and not req.url.startswith("data:") else None)

            m_page.goto(f"{base_url}/command?mode=demo", wait_until="networkidle")
            m_page.get_by_text("0.949422").wait_for()
            _assert_a11y_and_layout(m_page, f"{base_url}/command (mobile)")
            m_page.screenshot(path=str(SHOTS_DIR / "n1_command_mobile.png"), full_page=False)
            for mroute in ["/lab/models", "/sim", "/nonexistent-route"]:
                m_page.goto(f"{base_url}{mroute}?mode=demo", wait_until="networkidle")
                _assert_a11y_and_layout(m_page, f"{base_url}{mroute} (mobile)")
            m_ctx.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(demo_dist, ignore_errors=True)
        dbg = ROOT / "debug.log"
        if dbg.exists():
            dbg.unlink(missing_ok=True)

    assert console_errors == [], f"Console errors: {console_errors}"
    assert page_errors == [], f"Page errors: {page_errors}"
    assert bad_responses == [], f"HTTP errors: {bad_responses}"
    assert external_urls == [], f"Non-localhost network requests detected: {external_urls}"
    print("N1_WEB_PLAYWRIGHT_PASS: desktop (1440x900) + mobile (390x844), 0 console/page/HTTP/network/a11y errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
