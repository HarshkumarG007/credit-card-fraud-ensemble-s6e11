"""
nexus/api/app/main.py — Clean-Room FastAPI Application (N3-1..N3-5)
====================================================================
Serves the 22 endpoints defined in nexus/contracts/openapi.yaml strictly
from a verified NEXUS bundle (mock in pre-freeze N3; gated bundle after G-N2).
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .bundle_loader import BundleIntegrityError, BundleStore
from .routers import actions, research
from .schemas import HealthResponse
from .security import BoundedSlidingWindowRateLimiter, NexusSecurityMiddleware
from .settings import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle_store = None
        app.state.bundle_error = None
        try:
            app.state.bundle_store = BundleStore(cfg.bundle_dir)
        except BundleIntegrityError as exc:
            app.state.bundle_error = str(exc)
            if cfg.strict_startup:
                raise
        yield
        if app.state.bundle_store is not None:
            app.state.bundle_store.close()

    app = FastAPI(
        title="NEXUS Fraud Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "If-None-Match"],
    )
    limiter = BoundedSlidingWindowRateLimiter(
        limit_per_min=cfg.rate_limit_per_min,
        max_clients=cfg.rate_limit_max_clients,
    )
    app.add_middleware(
        NexusSecurityMiddleware,
        max_request_bytes=cfg.max_request_bytes,
        limiter=limiter,
    )

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            payload = {"error": exc.detail}
        else:
            payload = {"error": {"code": f"HTTP_{exc.status_code}", "message": str(exc.detail)}}
        return JSONResponse(status_code=exc.status_code, content=payload)

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed against API contract.",
                    "detail": str(exc.errors()[:3]),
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
    return app


app = create_app()
