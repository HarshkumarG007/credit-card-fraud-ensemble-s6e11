"""
nexus/api/app/settings.py — Runtime Configuration (N3-1)
========================================================
Loads clean-room API configuration strictly pointing at a gated bundle
directory (defaults to nexus/mock/bundle until G-N2 passes post-freeze).
"""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE_DIR = ROOT / "nexus" / "mock" / "bundle"
REAL_BUNDLE_DIR = ROOT / "nexus" / "artifacts" / "bundle"
DEFAULT_REGISTRY_DIR = ROOT / "nexus" / "registry"


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    """Parse boolean environment flags consistently across platforms and containers."""
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean environment flag value: {raw!r}")


@dataclass(frozen=True)
class Settings:
    bundle_dir: Path = DEFAULT_BUNDLE_DIR
    strict_startup: bool = False
    require_real_data: bool = False
    registry_dir: Path = DEFAULT_REGISTRY_DIR
    stale_after_hours: float | None = None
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

    def __post_init__(self) -> None:
        if "*" in self.cors_origins:
            raise ValueError("Wildcard CORS origin '*' is forbidden.")
        if self.max_request_bytes < 1:
            raise ValueError("max_request_bytes must be >= 1.")
        if self.rate_limit_per_min < 1:
            raise ValueError("rate_limit_per_min must be >= 1.")
        if self.rate_limit_max_clients < 1:
            raise ValueError("rate_limit_max_clients must be >= 1.")


def _is_trusted_proxy(peer_host: str, allowed_proxies: tuple[str, ...]) -> bool:
    if peer_host in allowed_proxies:
        return True
    try:
        peer_ip = ipaddress.ip_address(peer_host)
    except ValueError:
        return False
    for entry in allowed_proxies:
        try:
            if "/" in entry:
                if peer_ip in ipaddress.ip_network(entry, strict=False):
                    return True
            elif peer_ip == ipaddress.ip_address(entry):
                return True
        except ValueError:
            continue
    return False


def resolve_client_ip(
    peer_host: str | None,
    x_forwarded_for: str | None,
    allowed_proxies: tuple[str, ...],
) -> str:
    """Resolve client identity safely: honor XFF only when peer is an allowlisted proxy."""
    host = (peer_host or "").strip() or "unknown"
    if not x_forwarded_for or not _is_trusted_proxy(host, allowed_proxies):
        return host
    hops = [part.strip() for part in x_forwarded_for.split(",") if part.strip()]
    if not hops:
        return host
    # Walk right-to-left skipping trusted proxy hops; fail closed on malformed IP tokens
    for candidate in reversed(hops):
        try:
            normalized = str(ipaddress.ip_address(candidate))
        except ValueError:
            return host
        if not _is_trusted_proxy(normalized, allowed_proxies):
            return normalized
    return host


def get_settings() -> Settings:
    bundle_env = os.environ.get("NEXUS_BUNDLE_DIR", "").strip()
    require_real = _parse_bool(os.environ.get("NEXUS_REQUIRE_REAL_DATA"), default=False)
    default_dir = REAL_BUNDLE_DIR if require_real else DEFAULT_BUNDLE_DIR
    bundle_dir = Path(bundle_env).resolve() if bundle_env else default_dir
    reg_env = os.environ.get("NEXUS_REGISTRY_DIR", "").strip()
    registry_dir = Path(reg_env).resolve() if reg_env else DEFAULT_REGISTRY_DIR
    stale_env = os.environ.get("NEXUS_STALE_AFTER_HOURS", "").strip()
    stale_after_hours = float(stale_env) if stale_env else None
    strict = _parse_bool(os.environ.get("NEXUS_STRICT_STARTUP"), default=False)
    rate_limit = int(os.environ.get("NEXUS_RATE_LIMIT_PER_MIN", "600"))
    cors_env = os.environ.get("NEXUS_CORS_ORIGINS", "").strip()
    cors = tuple(o.strip() for o in cors_env.split(",") if o.strip()) if cors_env else Settings.cors_origins
    if "*" in cors:
        raise ValueError("Wildcard CORS origin '*' in NEXUS_CORS_ORIGINS is forbidden.")
    return Settings(
        bundle_dir=bundle_dir,
        strict_startup=strict,
        require_real_data=require_real,
        registry_dir=registry_dir,
        stale_after_hours=stale_after_hours,
        cors_origins=cors,
        rate_limit_per_min=max(1, rate_limit),
    )
