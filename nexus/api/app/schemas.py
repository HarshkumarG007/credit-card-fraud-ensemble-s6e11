"""
nexus/api/app/schemas.py — Strict OpenAPI 3.1 Contract Schemas (N3-2 / N3-3)
============================================================================
All schemas mirror nexus/contracts/openapi.yaml with extra="forbid".
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorDetail(StrictModel):
    code: str
    message: str
    detail: str | None = None


class ErrorResponse(StrictModel):
    error: ErrorDetail


class HealthResponse(StrictModel):
    status: Literal["ok"]
    bundle_version: str
    bundle_hash: str
    gate_version: str
    uptime_s: float


class SimulationRequest(StrictModel):
    features: dict[str, float] = Field(min_length=1, max_length=24)


class SimulationContribution(StrictModel):
    feature: str
    bin: str
    logit: float


class SimulationResponse(StrictModel):
    label: Literal["SIMULATION"] = "SIMULATION"
    model: Literal["transparent additive surrogate (not the 45-model stack)"] = (
        "transparent additive surrogate (not the 45-model stack)"
    )
    surrogate_oof_auc: float
    score: float = Field(ge=0.0, le=1.0)
    percentile: float = Field(ge=0.0, le=100.0)
    contributions: list[SimulationContribution]
    notes: list[str]


class ReportExportRequest(StrictModel):
    discovery_ids: list[str] = Field(
        min_length=1,
        max_length=20,
    )
