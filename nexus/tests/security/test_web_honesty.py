"""
nexus/tests/security/test_web_honesty.py — Q10 / Q11
====================================================
Verifies NEXUS clean-room frontend enforces honesty and non-causality gates:
  Q11: Forbids misleading live-processing phrasing ('live', 'real-time', 'analyzing')
       in rendered UI source components outside static bundle/health checks.
  Q10: Ensures UI copies carry synthetic/association qualifiers where required.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WEB_SRC = ROOT / "nexus" / "web" / "src"

FORBIDDEN_UI_WORDS = re.compile(r"\b(live|real-time|analyzing)\b", re.IGNORECASE)


def test_q11_no_misleading_realtime_claims_in_nexus_web():
    offenses: list[str] = []
    for path in sorted(WEB_SRC.rglob("*")):
        if path.suffix not in {".ts", ".tsx"} or path.name.endswith(".test.tsx"):
            continue
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if FORBIDDEN_UI_WORDS.search(line):
                offenses.append(f"{path.relative_to(ROOT)}:{idx}: {line.strip()}")
    assert offenses == [], "Misleading real-time wording in NEXUS UI:\n" + "\n".join(offenses)


def test_q10_simulation_screen_enforces_simulation_banner_and_qualifier():
    views_tsx = (WEB_SRC / "views" / "Views.tsx").read_text(encoding="utf-8")
    assert "SimulationBanner" in views_tsx
    assert "SIMULATION" in views_tsx
    assert "association, not causation" in views_tsx


def test_sec_ids_never_leak_into_bundle_content():
    sec_re = re.compile(r"\bSEC-\d{2}\b")
    bundle_dir = ROOT / "nexus" / "mock" / "bundle"
    leaks = [
        p.name
        for p in sorted(bundle_dir.glob("*.json"))
        if sec_re.search(p.read_text(encoding="utf-8"))
    ]
    assert leaks == [], f"Internal SEC- audit markers leaked into mock bundle: {leaks}"


def test_phase1_no_static_mock_imports_in_production_web_src():
    offenses: list[str] = []
    for path in sorted(WEB_SRC.rglob("*")):
        if path.suffix not in {".ts", ".tsx"} or path.name.endswith(".test.tsx"):
            continue
        if path.name == "bundleLoader.ts":
            continue
        text = path.read_text(encoding="utf-8")
        if "from \"../mock/" in text or "from \"./mock/" in text:
            offenses.append(f"{path.relative_to(ROOT)}: static import from mock/ is forbidden")
        if path.name != "App.tsx" and "MOCK_BUNDLE" in text:
            offenses.append(f"{path.relative_to(ROOT)}: MOCK_BUNDLE reference outside App demo branch")
        if path.name == "App.tsx" and "VITE_ALLOW_DEMO_MODE" not in text:
            offenses.append("App.tsx: missing VITE_ALLOW_DEMO_MODE build guard around demo loader")
    assert offenses == [], "\n".join(offenses)


def test_phase1_production_dist_purged_of_mock_markers():
    dist_assets = ROOT / "nexus" / "web" / "dist" / "assets"
    if not dist_assets.is_dir():
        return
    leaks: list[str] = []
    for js_file in sorted(dist_assets.glob("*.js")):
        txt = js_file.read_text(encoding="utf-8", errors="ignore")
        for marker in ("0.945336", "N1 MOCK BUNDLE", "mock/bundle"):
            if marker in txt:
                leaks.append(f"{js_file.name}: leaked {marker!r}")
    assert leaks == [], f"Mock fixture markers leaked into production dist bundle: {leaks}"


def test_phase3a_v2_typescript_schema_parity():
    web_v2 = (ROOT / "nexus" / "web" / "src" / "types" / "v2.ts").read_text(encoding="utf-8")
    wb_v2 = (ROOT / "frontend" / "src" / "types" / "v2.ts").read_text(encoding="utf-8")
    assert web_v2.replace("\r\n", "\n") == wb_v2.replace("\r\n", "\n"), (
        "nexus/web/src/types/v2.ts and frontend/src/types/v2.ts have drifted; keep canonical v2 schemas byte-identical."
    )
    required_types = (
        "V2DataStatus",
        "V2InferenceMode",
        "ProvenanceEnvelope",
        "V2CapabilityStatus",
        "V2ArtifactCheckItem",
        "V2HealthResponse",
        "V2ProvenanceResponse",
        "V2ModelsResponse",
        "V2ModelCard",
        "V2ModelCardsResponse",
        "V2QualityCheckItem",
        "V2HistoricalQualityBenchmarks",
        "V2DataQualityResponse",
        "V2FeatureQualitySummary",
        "V2DataQualityValidateResponse",
        "V2ScoreResponse",
        "V2AuditPredictionRecord",
        "V2AuditPredictionsResponse",
        "V2TimedResult",
    )
    missing = [name for name in required_types if f"export interface {name}" not in web_v2 and f"export type {name}" not in web_v2]
    assert missing == [], f"Missing canonical v2 TypeScript exports: {missing}"
