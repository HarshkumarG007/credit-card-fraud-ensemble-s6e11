"""
nexus/api/app/routers/actions.py — Simulation & Markdown Export Endpoints (N3-3 / N3-4)
========================================================================================
Implements:
  - POST /api/v1/simulate (strictly SIMULATION-labeled raw Spline-GAM table scoring)
  - POST /api/v1/report/export (renders Markdown solely from verified bundle content)
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse

from nexus.research.export_gate import load_json_strict

from ..schemas import (
    ReportExportRequest,
    SimulationContribution,
    SimulationRequest,
    SimulationResponse,
)
from .research import BundleDep

router = APIRouter(tags=["Actions"])
DISC_ID_RE = re.compile(r"^D[0-9]{3}\Z")


async def _require_strict_json(request: Request) -> None:
    raw = await request.body()
    if not raw:
        return
    try:
        load_json_strict(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "HTTP_400", "message": "Invalid UTF-8 request body."},
        ) from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_JSON", "message": f"Invalid strict JSON payload: {exc}"},
        ) from exc


StrictJsonDep = Depends(_require_strict_json)


def _md_safe(val: Any) -> str:
    text = str(val).replace("\r", " ").replace("\n", " ").strip()
    return (
        text.replace("\\", "\\\\")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("`", "\\`")
    )


def compute_binned_gam_score(
    features: dict[str, float],
    store: Any,
) -> tuple[float, float, float, list[SimulationContribution]]:
    """Evaluate verified aggregate Spline-GAM bin tables on caller-supplied synthetic inputs."""
    sim_table = store.get_table("simulator")
    rows_by_feature = store.simulator_bins

    total_logit = float(sim_table["intercept"])
    if not math.isfinite(total_logit):
        raise HTTPException(
            status_code=503,
            detail={"code": "BUNDLE_UNAVAILABLE", "message": "Simulator table contains invalid intercept."},
        )
    contributions: list[SimulationContribution] = []

    for feat, val in features.items():
        if not math.isfinite(val):
            raise HTTPException(
                status_code=422,
                detail={"code": "INVALID_FEATURE_VALUE", "message": f"Feature '{feat}' must be finite."},
            )
        bins = rows_by_feature.get(feat)
        if not bins:
            raise HTTPException(
                status_code=422,
                detail={"code": "UNKNOWN_FEATURE", "message": f"Feature '{feat}' is not present in simulator table."},
            )
        min_v = float(bins[0]["bin_low"])
        max_v = float(bins[-1]["bin_high"])
        if val < min_v or val > max_v:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "FEATURE_OUT_OF_RANGE",
                    "message": f"Feature '{feat}' value {val} outside allowed range [{min_v}, {max_v}].",
                },
            )
        chosen = None
        for idx, b in enumerate(bins):
            in_left = val >= float(b["bin_low"])
            in_right = val <= float(b["bin_high"]) if idx == len(bins) - 1 else val < float(b["bin_high"])
            if in_left and in_right:
                chosen = b
                break
        if chosen is None:
            raise HTTPException(
                status_code=422,
                detail={"code": "FEATURE_OUT_OF_RANGE", "message": f"No contiguous spline bin covers value {val} for '{feat}'."},
            )
        logit = float(chosen["logit"])
        if not math.isfinite(logit):
            raise HTTPException(
                status_code=503,
                detail={"code": "BUNDLE_UNAVAILABLE", "message": "Simulator table contains invalid logit."},
            )
        total_logit += logit
        contributions.append(
            SimulationContribution(
                feature=feat,
                bin=f"[{chosen['bin_low']}, {chosen['bin_high']}]",
                logit=round(logit, 6),
            )
        )

    score = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, total_logit))))
    percentile = store.score_percentile(score)
    return round(score, 6), percentile, float(sim_table["surrogate_oof_auc"]), contributions


@router.post("/simulate", response_model=SimulationResponse, dependencies=[StrictJsonDep])
def post_simulate(req: SimulationRequest, store: BundleDep) -> SimulationResponse:
    score, percentile, surr_auc, contributions = compute_binned_gam_score(req.features, store)

    return SimulationResponse(
        label="SIMULATION",
        model="transparent additive surrogate (not the 45-model stack)",
        surrogate_oof_auc=surr_auc,
        score=score,
        percentile=percentile,
        contributions=contributions,
        notes=[
            "SIMULATION output computed strictly from aggregate Spline-GAM bin tables.",
            "User-entered hypothetical scenario only; never real customer transactions or production decisions.",
        ],
    )


@router.post("/report/export", response_class=PlainTextResponse, dependencies=[StrictJsonDep])
def post_report_export(req: ReportExportRequest, store: BundleDep) -> PlainTextResponse:
    by_id = store.discoveries_by_id
    lines = [
        "# NEXUS Research Discovery Export",
        "",
        f"- Bundle Version: `{_md_safe(store.bundle_version)}`",
        f"- Bundle Hash: `{_md_safe(store.manifest_hash)}`",
        "- Scope: Synthetic benchmark aggregates (`n >= 50` per cell); observational association, not causation.",
        "",
    ]
    for did in req.discovery_ids:
        if not DISC_ID_RE.fullmatch(did):
            raise HTTPException(
                status_code=422,
                detail={"code": "INVALID_DISCOVERY_ID", "message": f"Invalid discovery ID '{did}' (expected ^D[0-9]{{3}}$)."},
            )
        rec = by_id.get(did)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "NOT_FOUND", "message": f"Discovery '{did}' was not found in bundle."},
            )
        eff = rec["effect"]
        lines.extend(
            [
                f"## {did} ({_md_safe(rec['track'])}) — {_md_safe(rec['title'])}",
                f"- **Status:** {_md_safe(rec['status'])} ({_md_safe(rec['status_rationale'])})",
                f"- **Question:** {_md_safe(rec['question'])}",
                f"- **Method:** {_md_safe(rec['method'])}",
                f"- **Sample Support (n):** {rec['n']}",
                (
                    f"- **Effect:** {eff['value']} [{eff['ci_low']}, {eff['ci_high']}] "
                    f"({_md_safe(eff['unit'])}) · **BH-FDR q:** {rec['test']['q']}"
                ),
                f"- **Caveat:** {_md_safe(rec['caveat'])}",
                "",
            ]
        )

    return PlainTextResponse(content="\n".join(lines), media_type="text/markdown; charset=utf-8")
