"""
nexus/api/app/schemas.py — Strict OpenAPI 3.1 Contract Schemas (N3-2 / N3-3)
============================================================================
All schemas mirror nexus/contracts/openapi.yaml with extra="forbid".
"""
from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
)

_FEATURE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}\Z")
_DISC_ID_RE = re.compile(r"^D[0-9]{3}\Z")


def _check_finite_number(val: float) -> float:
    if isinstance(val, bool):
        raise TypeError("Boolean is not permitted as a finite number.")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError("Numeric value overflows finite IEEE-754 float range.") from exc
    if not math.isfinite(fval):
        raise ValueError("Numeric value must be finite (not NaN/Infinity).")
    return val


StrictFiniteFloat = Annotated[StrictFloat | StrictInt, AfterValidator(_check_finite_number)]
DiscoveryIdStr = Annotated[str, Field(min_length=4, max_length=4, pattern=r"^D[0-9]{3}$")]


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
    features: dict[str, StrictFiniteFloat] = Field(min_length=1, max_length=24)

    @field_validator("features")
    @classmethod
    def _validate_feature_map(cls, value: dict[str, float | int]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in value.items():
            if not _FEATURE_KEY_RE.fullmatch(k):
                raise ValueError(f"Invalid feature identifier: {k!r}")
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(f"Feature {k!r} must be a finite number (not bool/NaN/Inf).")
            out[k] = float(v)
        return out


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
    discovery_ids: list[DiscoveryIdStr] = Field(
        min_length=1,
        max_length=20,
    )

    @field_validator("discovery_ids")
    @classmethod
    def _validate_unique_ids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("Duplicate discovery_ids are not permitted.")
        for did in value:
            if not _DISC_ID_RE.fullmatch(did):
                raise ValueError(f"Invalid discovery_id {did!r}")
        return value
