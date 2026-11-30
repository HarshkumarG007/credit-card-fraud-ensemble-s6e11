"""
nexus/api/app/routers/actions.py — Simulation & Markdown Export Endpoints (N3-3 / N3-4)
========================================================================================
Implements:
  - POST /api/v1/simulate (strictly SIMULATION-labeled raw Spline-GAM table scoring)
  - POST /api/v1/report/export (renders Markdown solely from verified bundle content)
"""
from __future__ import annotations

import math
import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from ..schemas import (
    ReportExportRequest,
    SimulationContribution,
    SimulationRequest,
    SimulationResponse,
)
from .research import BundleDep

router = APIRouter(tags=["Actions"])
DISC_ID_RE = re.compile(r"^D[0-9]{3}$")


@router.post("/simulate", response_model=SimulationResponse)
def post_simulate(req: SimulationRequest, store: BundleDep) -> SimulationResponse:
    sim_table = store.tables["simulator"]
    rows_by_feature: dict[str, list[dict]] = {}
    for r in store.query_dicts(
        "SELECT feature, bin_index, bin_low, bin_high, logit FROM simulator_tbl ORDER BY feature, bin_index ASC"
    ):
        rows_by_feature.setdefault(r["feature"], []).append(r)

    total_logit = float(sim_table["intercept"])
    contributions: list[SimulationContribution] = []

    for feat, val in req.features.items():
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
        chosen = bins[-1]
        for idx, b in enumerate(bins):
            in_left = val >= float(b["bin_low"])
            in_right = val <= float(b["bin_high"]) if idx == len(bins) - 1 else val < float(b["bin_high"])
            if in_left and in_right:
                chosen = b
                break
        logit = float(chosen["logit"])
        total_logit += logit
        contributions.append(
            SimulationContribution(
                feature=feat,
                bin=f"[{chosen['bin_low']}, {chosen['bin_high']}]",
                logit=round(logit, 6),
            )
        )

    score = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, total_logit))))
    hist_rows = store.query_dicts(
        "SELECT bin_high, SUM(count)::DOUBLE AS cnt FROM score_hist_tbl GROUP BY bin_high ORDER BY bin_high ASC"
    )
    total_cnt = sum(r["cnt"] for r in hist_rows)
    below_cnt = sum(r["cnt"] for r in hist_rows if float(r["bin_high"]) <= score)
    percentile = round((below_cnt / total_cnt) * 100.0, 2) if total_cnt > 0 else 50.0

    return SimulationResponse(
        label="SIMULATION",
        model="transparent additive surrogate (not the 45-model stack)",
        surrogate_oof_auc=float(sim_table["surrogate_oof_auc"]),
        score=round(score, 6),
        percentile=percentile,
        contributions=contributions,
        notes=[
            "SIMULATION output computed strictly from aggregate Spline-GAM bin tables.",
            "User-entered hypothetical scenario only; never real customer transactions or production decisions.",
        ],
    )


@router.post("/report/export", response_class=PlainTextResponse)
def post_report_export(req: ReportExportRequest, store: BundleDep) -> PlainTextResponse:
    by_id = {r["discovery_id"]: r for r in store.tables["discoveries"]["records"]}
    lines = [
        "# NEXUS Research Discovery Export",
        "",
        f"- Bundle Version: `{store.bundle_version}`",
        f"- Bundle Hash: `{store.manifest_hash}`",
        "- Scope: Synthetic benchmark aggregates (`n >= 50` per cell); observational association, not causation.",
        "",
    ]
    for did in req.discovery_ids:
        if not DISC_ID_RE.match(did):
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
                f"## {did} ({rec['track']}) — {rec['title']}",
                f"- **Status:** {rec['status']} ({rec['status_rationale']})",
                f"- **Question:** {rec['question']}",
                f"- **Method:** {rec['method']}",
                f"- **Sample Support (n):** {rec['n']}",
                f"- **Effect:** {eff['value']} [{eff['ci_low']}, {eff['ci_high']}] ({eff['unit']}) · **BH-FDR q:** {rec['test']['q']}",
                f"- **Caveat:** {rec['caveat']}",
                "",
            ]
        )

    return PlainTextResponse(content="\n".join(lines), media_type="text/markdown; charset=utf-8")
