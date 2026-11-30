"""
nexus/api/app/main.py — Clean-Room FastAPI Application (N3-1..N3-5)
====================================================================
Serves the 22 endpoints defined in nexus/contracts/openapi.yaml strictly
from a verified NEXUS bundle (mock in pre-freeze N3; gated bundle after G-N2).
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .bundle_loader import BundleIntegrityError, BundleStore
from .routers import actions, research
from .schemas import HealthResponse
from .security import BoundedSlidingWindowRateLimiter, NexusSecurityMiddleware
from .settings import Settings, get_settings
from .v2 import router as v2_router
from .v2.audit import PredictionAuditBuffer
from .v2.provenance import build_registry_context

logger = logging.getLogger("nexus.api.main")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle_store = None
        app.state.bundle_error = None
        app.state.registry_ctx = build_registry_context(cfg)
        app.state.audit_buffer = PredictionAuditBuffer(maxlen=250)
        try:
            app.state.bundle_store = BundleStore(
                cfg.bundle_dir,
                require_real_data=cfg.require_real_data,
            )
        except BundleIntegrityError as exc:
            logger.warning("Bundle failed startup check: %s", exc)
            app.state.bundle_error = "Bundle directory unavailable or failed integrity verification."
            if cfg.strict_startup:
                raise
        except Exception:
            logger.exception("Unexpected error during bundle startup")
            app.state.bundle_error = "Bundle directory unavailable or failed integrity verification."
            if cfg.strict_startup:
                raise
        yield
        if app.state.bundle_store is not None:
            app.state.bundle_store.close()

    # Disable external-CDN Swagger/ReDoc & unrequested schema routes (air-gapped GB-05/BB-08).
    # app.openapi() continues to build the OpenAPI 3.1 schema for in-process contract tests.
    app = FastAPI(
        title="NEXUS Fraud Intelligence API",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    limiter = BoundedSlidingWindowRateLimiter(
        limit_per_min=cfg.rate_limit_per_min,
        max_clients=cfg.rate_limit_max_clients,
    )
    # Register GZipMiddleware first (innermost), then NexusSecurityMiddleware (middle),
    # then CORSMiddleware (outermost) so gzipped bodies retain security/provenance & CORS headers.
    app.add_middleware(GZipMiddleware, minimum_size=512)
    app.add_middleware(
        NexusSecurityMiddleware,
        max_request_bytes=cfg.max_request_bytes,
        limiter=limiter,
        allowed_proxies=cfg.allowed_proxies,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "If-None-Match"],
        expose_headers=[
            "X-Bundle-Version",
            "X-Bundle-Hash",
            "X-Bundle-Is-Mock",
            "X-Data-Status",
            "ETag",
            "X-RateLimit-Remaining",
            "Retry-After",
        ],
    )

    @app.exception_handler(StarletteHTTPException)
    @app.exception_handler(HTTPException)
    async def http_exc_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            payload = {"error": exc.detail}
        else:
            payload = {"error": {"code": f"HTTP_{exc.status_code}", "message": str(exc.detail)[:200]}}
        return JSONResponse(status_code=exc.status_code, content=payload, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed against API contract.",
                    "detail": f"{len(exc.errors())} field validation issue(s).",
                }
            },
        )

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["Infrastructure"])
    def get_health(store: research.BundleDep) -> HealthResponse:
        return HealthResponse(
            status="ok",
            bundle_version=store.bundle_version,
            bundle_hash=store.manifest_hash,
            gate_version=store.gate_version,
            uptime_s=round(time.monotonic() - store.loaded_at, 3),
        )

    app.include_router(research.router, prefix="/api/v1")
    app.include_router(actions.router, prefix="/api/v1")
    app.include_router(v2_router.router, prefix="/api/v2")
    return app


app = create_app()
