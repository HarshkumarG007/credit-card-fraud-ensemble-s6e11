"""
nexus/api/app/security.py — Pure ASGI Rate Limiter, Streaming Cap, ETag & Headers (N3-5)
=========================================================================================
Thread-safe bounded LRU rate limiter, streaming body size cap (including chunked requests
with omitted or malformed Content-Length), post-routing RFC 9110 ETag / 304 handling,
bundle provenance headers, and uniform security / cache headers across all HTTP statuses.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict, deque
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .settings import resolve_client_ip

logger = logging.getLogger("nexus.api.security")

_CSP_POLICY = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
_PERMISSIONS_POLICY = "geolocation=(), camera=(), microphone=()"


class _PayloadTooLargeError(Exception):
    """Internal control-flow signal when streamed request body exceeds cap."""


class BoundedSlidingWindowRateLimiter:
    """Thread-safe bounded LRU sliding-window rate limiter per client IP."""

    def __init__(self, limit_per_min: int = 600, max_clients: int = 10_000, window_s: float = 60.0) -> None:
        self.limit = max(1, int(limit_per_min))
        self.max_clients = max(1, int(max_clients))
        self.window_s = float(window_s)
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, client_key: str, now: float | None = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_s
        with self._lock:
            bucket = self._buckets.get(client_key)
            if bucket is not None:
                self._buckets.move_to_end(client_key)
            else:
                # Reclaim oldest expired buckets before evicting active callers
                while len(self._buckets) >= self.max_clients:
                    _oldest_key, oldest_bucket = next(iter(self._buckets.items()))
                    if not oldest_bucket or oldest_bucket[-1] <= cutoff:
                        self._buckets.popitem(last=False)
                    else:
                        self._buckets.popitem(last=False)
                        break
                bucket = deque()
                self._buckets[client_key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.limit:
                return False, 0

            bucket.append(ts)
            return True, self.limit - len(bucket)


def _etag_matches(header_value: str | None, etag_value: str | None) -> bool:
    """Evaluate RFC 9110 If-None-Match (* or weak/strong entity-tag list)."""
    if not header_value or not etag_value:
        return False
    raw = header_value.strip()
    if raw == "*":
        return True
    target_opaque = etag_value.removeprefix("W/").strip()
    for token in raw.split(","):
        cand = token.strip().removeprefix("W/").strip()
        if cand == target_opaque:
            return True
    return False


def _set_header(headers: list[tuple[bytes, bytes]], name: bytes, value: bytes) -> list[tuple[bytes, bytes]]:
    lname = name.lower()
    filtered = [(k, v) for k, v in headers if k.lower() != lname]
    filtered.append((name, value))
    return filtered


def _remove_header(headers: list[tuple[bytes, bytes]], name: bytes) -> list[tuple[bytes, bytes]]:
    lname = name.lower()
    return [(k, v) for k, v in headers if k.lower() != lname]


class NexusSecurityMiddleware:
    """Pure ASGI middleware enforcing streaming size limits, LRU rate limiting, ETag, and headers."""

    def __init__(
        self,
        app: ASGIApp,
        max_request_bytes: int,
        limiter: BoundedSlidingWindowRateLimiter,
        allowed_proxies: tuple[str, ...] = ("127.0.0.1", "::1"),
    ) -> None:
        self.app = app
        self.max_request_bytes = max(1, int(max_request_bytes))
        self.limiter = limiter
        self.allowed_proxies = allowed_proxies

    def _build_security_headers(
        self,
        existing: list[tuple[bytes, bytes]],
        *,
        status: int,
        method: str,
        path: str,
        remaining: int,
        store: Any,
        emit_etag: bool,
    ) -> list[tuple[bytes, bytes]]:
        hdrs = list(existing)
        hdrs = _set_header(hdrs, b"x-content-type-options", b"nosniff")
        hdrs = _set_header(hdrs, b"x-frame-options", b"DENY")
        hdrs = _set_header(hdrs, b"referrer-policy", b"no-referrer")
        hdrs = _set_header(hdrs, b"permissions-policy", _PERMISSIONS_POLICY.encode("ascii"))
        hdrs = _set_header(hdrs, b"content-security-policy", _CSP_POLICY.encode("ascii"))
        hdrs = _set_header(hdrs, b"x-ratelimit-remaining", str(remaining).encode("ascii"))

        no_store_get_paths = {
            "/api/v1/health",
            "/api/v2/health",
            "/api/v2/provenance",
            "/api/v2/governance/data-quality",
            "/api/v2/governance/verification",
            "/api/v2/audit/predictions",
        }
        is_cacheable_bundle_get = (
            status in (200, 304)
            and method in ("GET", "HEAD")
            and path not in no_store_get_paths
        )
        cache_val = b"public, max-age=60" if is_cacheable_bundle_get else b"no-store"
        hdrs = _set_header(hdrs, b"cache-control", cache_val)

        if store is not None and status < 500:
            hdrs = _set_header(hdrs, b"x-bundle-version", str(store.bundle_version).encode("ascii"))
            hdrs = _set_header(hdrs, b"x-bundle-hash", str(store.manifest_hash).encode("ascii"))
            hdrs = _set_header(hdrs, b"x-bundle-is-mock", b"true" if store.is_mock else b"false")
            existing_status = next((v for k, v in hdrs if k.lower() == b"x-data-status"), None)
            if existing_status is not None and not store.is_mock:
                data_status = existing_status
            elif store.is_mock:
                data_status = b"DEMO"
            elif path in ("/api/v1/simulate", "/api/v2/score") and status == 200:
                data_status = b"SIMULATED"
            else:
                data_status = b"DERIVED"
            hdrs = _set_header(hdrs, b"x-data-status", data_status)
            if emit_etag and status in (200, 304) and method in ("GET", "HEAD"):
                hdrs = _set_header(hdrs, b"etag", f'"{store.manifest_hash[:16]}"'.encode("ascii"))
            else:
                hdrs = _remove_header(hdrs, b"etag")
        else:
            if status == 503:
                hdrs = _set_header(hdrs, b"x-data-status", b"UNAVAILABLE")
            hdrs = _remove_header(hdrs, b"etag")
        return hdrs

    async def _send_json_error(
        self,
        send: Send,
        *,
        status: int,
        code: str,
        message: str,
        method: str,
        path: str,
        remaining: int,
        store: Any,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        body = json.dumps({"error": {"code": code, "message": message}}, separators=(",", ":")).encode("utf-8")
        headers: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if extra_headers:
            headers.extend(extra_headers)
        headers = self._build_security_headers(
            headers,
            status=status,
            method=method,
            path=path,
            remaining=remaining,
            store=store,
            emit_etag=False,
        )
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "/"))
        app_obj = scope.get("app")
        store = getattr(app_obj.state, "bundle_store", None) if app_obj is not None else None

        raw_headers = scope.get("headers") or []
        cl_values: list[str] = []
        origin_present = False
        xff_values: list[str] = []
        if_none_match: str | None = None

        for raw_k, raw_v in raw_headers:
            kl = raw_k.lower()
            if kl == b"content-length":
                cl_values.append(raw_v.decode("latin-1").strip(" \t"))
            elif kl == b"origin":
                origin_present = True
            elif kl == b"x-forwarded-for":
                part = raw_v.decode("latin-1").strip(" \t")
                if part:
                    xff_values.append(part)
            elif kl == b"if-none-match":
                if_none_match = raw_v.decode("latin-1").strip(" \t")

        client = scope.get("client")
        peer_host = client[0] if client else None
        xff_value = ", ".join(xff_values) if xff_values else None
        client_ip = resolve_client_ip(peer_host, xff_value, self.allowed_proxies)

        # Reject duplicate conflicting Content-Length or non-ASCII / negative / signed headers
        if cl_values:
            if len(set(cl_values)) > 1:
                await self._send_json_error(
                    send,
                    status=400,
                    code="INVALID_CONTENT_LENGTH",
                    message="Conflicting Content-Length headers.",
                    method=method,
                    path=path,
                    remaining=self.limiter.limit,
                    store=store,
                )
                return
            cl_str = cl_values[0]
            if not cl_str or not cl_str.isascii() or not cl_str.isdigit():
                await self._send_json_error(
                    send,
                    status=400,
                    code="INVALID_CONTENT_LENGTH",
                    message="Invalid Content-Length header.",
                    method=method,
                    path=path,
                    remaining=self.limiter.limit,
                    store=store,
                )
                return
            if int(cl_str) > self.max_request_bytes:
                await self._send_json_error(
                    send,
                    status=413,
                    code="PAYLOAD_TOO_LARGE",
                    message=f"Request exceeds maximum {self.max_request_bytes} bytes.",
                    method=method,
                    path=path,
                    remaining=self.limiter.limit,
                    store=store,
                )
                return

        # Exempt CORS OPTIONS preflights from draining API quota (GB-09)
        if method == "OPTIONS" and origin_present:
            remaining = self.limiter.limit
        else:
            allowed, remaining = self.limiter.allow(client_ip)
            if not allowed:
                await self._send_json_error(
                    send,
                    status=429,
                    code="RATE_LIMIT_EXCEEDED",
                    message="Per-minute request limit reached.",
                    method=method,
                    path=path,
                    remaining=0,
                    store=store,
                    extra_headers=[(b"retry-after", b"60")],
                )
                return

        received_bytes = 0
        response_started = False
        convert_to_304 = False
        payload_too_large = False
        suppress_body = False

        async def capped_receive() -> Message:
            nonlocal received_bytes, payload_too_large
            msg = await receive()
            if msg["type"] == "http.request":
                chunk = msg.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self.max_request_bytes:
                    payload_too_large = True
                    raise _PayloadTooLargeError()
            return msg

        async def wrapped_send(msg: Message) -> None:
            nonlocal response_started, convert_to_304, suppress_body
            mtype = msg["type"]
            if mtype == "http.response.start":
                if payload_too_large and not response_started:
                    response_started = True
                    suppress_body = True
                    await self._send_json_error(
                        send,
                        status=413,
                        code="PAYLOAD_TOO_LARGE",
                        message=f"Request exceeds maximum {self.max_request_bytes} bytes.",
                        method=method,
                        path=path,
                        remaining=remaining,
                        store=store,
                    )
                    return

                response_started = True
                status = int(msg["status"])
                active_store = getattr(app_obj.state, "bundle_store", None) if app_obj is not None else store
                etag_value = f'"{active_store.manifest_hash[:16]}"' if active_store is not None else None

                # Post-routing 304 check ONLY for valid 200 GET/HEAD responses (GB-04)
                if (
                    status == 200
                    and method in ("GET", "HEAD")
                    and path not in {
                        "/api/v1/health",
                        "/api/v2/health",
                        "/api/v2/provenance",
                        "/api/v2/governance/data-quality",
                        "/api/v2/audit/predictions",
                    }
                    and _etag_matches(if_none_match, etag_value)
                ):
                    convert_to_304 = True
                    status = 304
                    hdrs = _remove_header(_remove_header(list(msg.get("headers") or []), b"content-length"), b"content-type")
                else:
                    hdrs = list(msg.get("headers") or [])

                hdrs = self._build_security_headers(
                    hdrs,
                    status=status,
                    method=method,
                    path=path,
                    remaining=remaining,
                    store=active_store,
                    emit_etag=True,
                )
                await send({"type": "http.response.start", "status": status, "headers": hdrs})
                return

            if mtype == "http.response.body":
                if suppress_body:
                    return
                if convert_to_304:
                    if not msg.get("more_body", False):
                        await send({"type": "http.response.body", "body": b"", "more_body": False})
                    return
                await send(msg)
                return

            await send(msg)

        try:
            await self.app(scope, capped_receive, wrapped_send)
        except _PayloadTooLargeError:
            if not response_started:
                await self._send_json_error(
                    send,
                    status=413,
                    code="PAYLOAD_TOO_LARGE",
                    message=f"Request exceeds maximum {self.max_request_bytes} bytes.",
                    method=method,
                    path=path,
                    remaining=remaining,
                    store=store,
                )
        except Exception:
            logger.exception("Unhandled exception inside API application")
            if not response_started:
                await self._send_json_error(
                    send,
                    status=500,
                    code="INTERNAL_ERROR",
                    message="An unexpected internal error occurred.",
                    method=method,
                    path=path,
                    remaining=remaining,
                    store=store,
                )
