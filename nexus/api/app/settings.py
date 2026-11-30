"""
nexus/api/app/settings.py — Runtime Configuration (N3-1)
========================================================
Loads clean-room API configuration strictly pointing at a gated bundle
directory (defaults to nexus/mock/bundle until G-N2 passes post-freeze).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE_DIR = ROOT / "nexus" / "mock" / "bundle"


@dataclass(frozen=True)
class Settings:
    bundle_dir: Path = DEFAULT_BUNDLE_DIR
    strict_startup: bool = False
    cors_origins: tuple[str, ...] = (
        "http://127.0.0.1:4174",
        "http://127.0.0.1:5174",
        "http://localhost:4174",
        "http://localhost:5174",
    )
    max_request_bytes: int = 32_768
    rate_limit_per_min: int = 600
    rate_limit_max_clients: int = 10_000
    allowed_proxies: tuple[str, ...] = field(default_factory=lambda: ("127.0.0.1", "::1"))


def get_settings() -> Settings:
    bundle_env = os.environ.get("NEXUS_BUNDLE_DIR", "").strip()
    bundle_dir = Path(bundle_env).resolve() if bundle_env else DEFAULT_BUNDLE_DIR
    strict = os.environ.get("NEXUS_STRICT_STARTUP", "0") == "1"
    rate_limit = int(os.environ.get("NEXUS_RATE_LIMIT_PER_MIN", "600"))
    cors_env = os.environ.get("NEXUS_CORS_ORIGINS", "").strip()
    cors = tuple(o.strip() for o in cors_env.split(",") if o.strip()) if cors_env else Settings.cors_origins
    return Settings(
        bundle_dir=bundle_dir,
        strict_startup=strict,
        cors_origins=cors,
        rate_limit_per_min=max(1, rate_limit),
    )
