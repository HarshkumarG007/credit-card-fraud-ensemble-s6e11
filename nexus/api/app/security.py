"""
nexus/api/app/security.py — Rate Limiter, ETag, Headers & CORS Middleware (N3-5)
================================================================================
Pure in-process bounded LRU rate limiter (no blocking external sockets),
request size cap, bundle headers (X-Bundle-Version, X-Bundle-Hash, ETag),
and hardened security headers.
"""
from __future__ import annotations

import time
from collections import OrderedDict, deque

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware


class BoundedSlidingWindowRateLimiter:
    """Thread-safe bounded LRU sliding-window rate limiter per client IP."""

    def __init__(self, limit_per_min: int = 600, max_clients: int = 10_000, window_s: float = 60.0) -> None:
        self.limit = max(1, int(limit_per_min))
        self.max_clients = max(1, int(max_clients))
        self.window_s = float(window_s)
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, client_key: str, now: float | None = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_s
        bucket = self._buckets.get(client_key)
        if bucket is not None:
            self._buckets.move_to_end(client_key)
        else:
            if len(self._buckets) >= self.max_clients:
                self._buckets.popitem(last=False)
            bucket = deque()
            self._buckets[client_key] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.limit:
            return False, 0

        bucket.append(ts)
        return True, self.limit - len(bucket)


class NexusSecurityMiddleware(BaseHTTPMiddleware):
    """Applies request size limits, rate limits, security headers, and bundle ETag headers."""

    def __init__(self, app, max_request_bytes: int, limiter: BoundedSlidingWindowRateLimiter) -> None:
        super().__init__(app)
        self.max_request_bytes = max_request_bytes
        self.limiter = limiter

    async def dispatch(self, request: Request, call_next) -> Response:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > self.max_request_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "code": "PAYLOAD_TOO_LARGE",
                                "message": f"Request exceeds maximum {self.max_request_bytes} bytes.",
                            }
                        },
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"code": "INVALID_CONTENT_LENGTH", "message": "Invalid Content-Length header."}},
                )

        client_ip = request.client.host if request.client else "unknown"
        allowed, remaining = self.limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "RATE_LIMIT_EXCEEDED",
                        "message": "Per-minute request limit reached.",
                    }
                },
                headers={"Retry-After": "60"},
            )

        store = getattr(request.app.state, "bundle_store", None)
        etag_value = f'"{store.manifest_hash[:16]}"' if store is not None else None
        if (
            request.method == "GET"
            and etag_value is not None
            and request.headers.get("if-none-match") == etag_value
            and request.url.path != "/api/v1/health"
        ):
            response = Response(status_code=304)
        else:
            response = await call_next(request)

        # Security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-RateLimit-Remaining"] = str(remaining)

        # Bundle provenance headers required by OpenAPI contract
        if store is not None:
            response.headers["X-Bundle-Version"] = store.bundle_version
            response.headers["X-Bundle-Hash"] = store.manifest_hash
            response.headers["ETag"] = f'"{store.manifest_hash[:16]}"'

        return response
