"""
nexus/api/app/routers/research.py — Read-Only Analytical Endpoints (N3-2)
==========================================================================
Implements the 19 analytical GET endpoints under /api/v1 matching
nexus/contracts/openapi.yaml strictly.
Zero raw competition data, zero row identifiers, static routes registered before
parameterized routes.
"""
from __future__ import annotations

import re
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from pydantic import AfterValidator

from ..bundle_loader import BundleStore

router = APIRouter(tags=["Research"])
_ASCII_CURSOR_RE = re.compile(r"^[0-9]{1,7}\Z")
_DISC_PATH_RE = re.compile(r"^D[0-9]{3}\Z")
_FEAT_PATH_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}\Z")
_MODEL_PATH_RE = re.compile(r"^M[0-9]{2}\Z")
_MAX_CURSOR_OFFSET = 10_000


def _strict_path(pattern: re.Pattern[str]):
    def _validate(val: str) -> str:
        if not pattern.fullmatch(val):
            raise ValueError("Path parameter contains invalid characters or trailing newline.")
        return val
    return AfterValidator(_validate)


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def require_bundle(request: Request) -> BundleStore:
    store = getattr(request.app.state, "bundle_store", None)
    if store is None:
        detail = getattr(request.app.state, "bundle_error", "Verified bundle is unavailable.")
        raise HTTPException(
            status_code=503,
            detail={
                "code": "BUNDLE_UNAVAILABLE",
                "message": "NEXUS bundle missing or failed integrity check.",
                "detail": str(detail),
            },
        )
    return store


BundleDep = Annotated[BundleStore, Depends(require_bundle)]


def _project_discovery(rec: dict[str, Any]) -> dict[str, Any]:
    """Project internal bundle discovery_id -> API contract field 'id' (HO-001)."""
    out = dict(rec)
    out["id"] = out.pop("discovery_id")
    return out


def build_overview_payload(store: BundleStore) -> dict[str, Any]:
    """Compute aggregate overview KPIs, progression, and discovery counts from verified DuckDB tables."""
    unc = store.query_dicts("SELECT name, oof_auc FROM uncertainty_tbl ORDER BY oof_auc DESC")
    ens = store.get_table("ensemble")
    disc_counts = {"Validated": 0, "Exploratory": 0, "Rejected": 0, "Inconclusive": 0}
    for row in store.query_dicts("SELECT status, COUNT(*)::INT AS cnt FROM discoveries_index_tbl GROUP BY status"):
        if row["status"] in disc_counts:
            disc_counts[row["status"]] = row["cnt"]

    slot1 = unc[0]["oof_auc"] if unc else 0.0
    best_single = next(
        (s["oof_auc"] for s in ens["strategies"] if "single" in s["name"].lower()),
        unc[-1]["oof_auc"] if unc else 0.0,
    )
    feat_count = store.query_dicts("SELECT COUNT(*)::INT AS cnt FROM features_tbl")[0]["cnt"]
    progression = [
        {"stage": s["name"], "oof_auc": s["oof_auc"]}
        for s in sorted(ens["strategies"], key=lambda x: x["oof_auc"])
    ]
    return {
        "dataset": {
            "train_rows": 699960,
            "test_rows": 299984,
            "fraud_cases": 11689,
            "fraud_prior": 0.0167,
            "features": feat_count,
        },
        "headline": {
            "slot1_oof_auc": slot1,
            "slot1_oof_prauc": 0.526712,
            "best_single_auc": best_single,
        },
        "progression": progression,
        "discovery_counts": disc_counts,
    }


@router.get("/overview")
def get_overview(store: BundleDep) -> dict[str, Any]:
    return build_overview_payload(store)


@router.get("/uncertainty")
def get_uncertainty(store: BundleDep) -> dict[str, Any]:
    rows = store.query_dicts(
        "SELECT name, oof_auc, ci_low, ci_high, se, n FROM uncertainty_tbl ORDER BY oof_auc DESC"
    )
    return {"candidates": rows}


@router.get("/discoveries")
def list_discoveries(
    store: BundleDep,
    status: str | None = Query(default=None, pattern="^(Validated|Exploratory|Rejected|Inconclusive)$"),
    track: str | None = Query(default=None, pattern="^T(0[1-9]|1[0-2])$"),
    q: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = Query(default=None),
) -> dict[str, Any]:
    offset = 0
    if cursor is not None:
        if not _ASCII_CURSOR_RE.fullmatch(cursor):
            raise HTTPException(
                status_code=422,
                detail={"code": "INVALID_CURSOR", "message": "Cursor must be a non-negative ASCII integer offset."},
            )
        offset = int(cursor)
        if offset > _MAX_CURSOR_OFFSET:
            raise HTTPException(
                status_code=422,
                detail={"code": "INVALID_CURSOR", "message": f"Cursor offset exceeds maximum {_MAX_CURSOR_OFFSET}."},
            )

    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if track:
        clauses.append("track = ?")
        params.append(track)
    if q:
        clauses.append("(LOWER(id) LIKE ? ESCAPE '\\' OR LOWER(title) LIKE ? ESCAPE '\\' OR LOWER(question) LIKE ? ESCAPE '\\')")
        like_q = f"%{_escape_like(q.lower())}%"
        params.extend([like_q, like_q, like_q])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    matched_ids = [
        r["id"]
        for r in store.query_dicts(
            f"SELECT id FROM discoveries_index_tbl {where_sql} ORDER BY id ASC LIMIT ? OFFSET ?",
            [*params, limit + 1, offset],
        )
    ]
    has_more = len(matched_ids) > limit
    page_ids = matched_ids[:limit]
    by_id = store.discoveries_by_id
    return {
        "items": [_project_discovery(by_id[did]) for did in page_ids if did in by_id],
        "next_cursor": str(offset + limit) if has_more else None,
    }


@router.get("/discoveries/{id}")
def get_discovery(
    id: Annotated[str, Path(min_length=4, max_length=4, pattern=r"^D[0-9]{3}$"), _strict_path(_DISC_PATH_RE)],
    store: BundleDep,
) -> dict[str, Any]:
    rec = store.discoveries_by_id.get(id)
    if rec is not None:
        return _project_discovery(rec)
    raise HTTPException(
        status_code=404,
        detail={"code": "NOT_FOUND", "message": f"Discovery '{id}' was not found."},
    )


@router.get("/features")
def list_features(store: BundleDep) -> dict[str, Any]:
    rows = store.query_dicts(
        "SELECT name, type_ AS type, univariate_auc, mi, n FROM features_tbl ORDER BY univariate_auc DESC"
    )
    return {"features": rows}


@router.get("/features/graph")
def get_feature_graph(store: BundleDep) -> dict[str, Any]:
    nodes = store.query_dicts(
        "SELECT name, type_ AS type, univariate_auc, mi, n FROM features_tbl ORDER BY univariate_auc DESC LIMIT 24"
    )
    edges = store.query_dicts(
        "SELECT feature_a, feature_b, status, log_odds_diff, q, n FROM interactions_tbl ORDER BY ABS(log_odds_diff) DESC LIMIT 66"
    )
    return {"nodes": nodes, "edges": edges}


@router.get("/features/{name}")
def get_feature(
    name: Annotated[str, Path(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]{0,63}$"), _strict_path(_FEAT_PATH_RE)],
    store: BundleDep,
) -> dict[str, Any]:
    meta = store.query_dicts(
        "SELECT name, type_ AS type, univariate_auc, mi, n FROM features_tbl WHERE name = ?",
        [name],
    )
    if not meta:
        raise HTTPException(
            status_code=404,
            detail={"code": "NOT_FOUND", "message": f"Feature '{name}' was not found."},
        )
    bins = store.query_dicts(
        "SELECT bin_index, bin_low, bin_high, logit, n FROM simulator_tbl WHERE feature = ? ORDER BY bin_index ASC",
        [name],
    )
    codebook = store.query_dicts(
        "SELECT unique_count, collision_rate, orig_overlap, n FROM codebooks_tbl WHERE feature = ?",
        [name],
    )
    shap = store.query_dicts(
        "SELECT feature, mean_abs_shap, rank, n FROM shap_summary_tbl WHERE feature = ?",
        [name],
    )
    shift = store.query_dicts("SELECT comparison, adversarial_auc, label, n FROM shift_tbl")
    return {
        "name": name,
        "summary": meta[0],
        "bins": bins,
        "codebook": codebook[0] if codebook else None,
        "shift": shift,
        "shap_summary": shap,
    }


@router.get("/models")
def list_models(store: BundleDep) -> dict[str, Any]:
    rows = store.query_dicts(
        "SELECT model_id, name, family, view, oof_auc, n FROM models_tbl ORDER BY oof_auc DESC"
    )
    return {"models": rows}


@router.get("/models/graph")
def get_model_graph(store: BundleDep) -> dict[str, Any]:
    return store.get_table("model_graph")


@router.get("/models/correlations")
def get_model_correlations(store: BundleDep) -> dict[str, Any]:
    return store.get_table("corr_matrix")


@router.get("/models/{model_id}")
def get_model(
    model_id: Annotated[str, Path(min_length=3, max_length=3, pattern=r"^M[0-9]{2}$"), _strict_path(_MODEL_PATH_RE)],
    store: BundleDep,
) -> dict[str, Any]:
    rows = store.query_dicts(
        "SELECT model_id, name, family, view, oof_auc, n FROM models_tbl WHERE model_id = ?",
        [model_id],
    )
    if not rows:
        raise HTTPException(
            status_code=404,
            detail={"code": "NOT_FOUND", "message": f"Model '{model_id}' was not found."},
        )
    return rows[0]


@router.get("/ensemble")
def get_ensemble(store: BundleDep) -> dict[str, Any]:
    return store.get_table("ensemble")


@router.get("/archetypes")
def list_archetypes(store: BundleDep) -> dict[str, Any]:
    rows = store.query_dicts(
        "SELECT cluster, n, fraud_rate, stability_ari FROM archetypes_tbl ORDER BY cluster ASC"
    )
    return {"clusters": rows}


@router.get("/archetypes/terrain")
def get_archetype_terrain(store: BundleDep) -> dict[str, Any]:
    rows = store.query_dicts("SELECT x, y, n, density, fraud_rate FROM terrain_tbl ORDER BY x ASC, y ASC")
    return {"grid": rows}


@router.get("/errors/segments")
def get_hard_segments(store: BundleDep) -> dict[str, Any]:
    rows = store.query_dicts(
        "SELECT segment, fn_rate, ci_low, ci_high, n FROM hard_segments_tbl ORDER BY fn_rate DESC"
    )
    return {"segments": rows}


@router.get("/calibration")
def get_calibration(
    store: BundleDep,
    model: str | None = Query(default=None, max_length=64),
    subgroup: str | None = Query(default=None, max_length=64),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if model:
        clauses.append("LOWER(model) = LOWER(?)")
        params.append(model)
    if subgroup:
        clauses.append("LOWER(subgroup) = LOWER(?)")
        params.append(subgroup)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = store.query_dicts(
        f"SELECT model, subgroup, bin_mid, mean_pred, observed_rate, n FROM calibration_tbl {where_sql} ORDER BY model, subgroup, bin_mid ASC",
        params,
    )
    return {"curves": rows}


@router.get("/operating/histograms")
def get_score_histograms(store: BundleDep) -> dict[str, Any]:
    fraud = store.query_dicts(
        "SELECT bin_low, bin_high, count FROM score_hist_tbl WHERE class = 'fraud' ORDER BY bin_low ASC"
    )
    non_fraud = store.query_dicts(
        "SELECT bin_low, bin_high, count FROM score_hist_tbl WHERE class = 'non_fraud' ORDER BY bin_low ASC"
    )
    return {"fraud": fraud, "non_fraud": non_fraud}


@router.get("/operating/tiers")
def get_operating_tiers(store: BundleDep) -> dict[str, Any]:
    rows = store.query_dicts(
        "SELECT tier, threshold, precision, recall, f1, lift, n FROM operating_tbl ORDER BY threshold DESC"
    )
    return {"tiers": rows}


@router.get("/validity")
def get_validity(store: BundleDep) -> dict[str, Any]:
    leakage = store.query_dicts('SELECT "check", value, status, note, n FROM validity_tbl')
    rejected = store.query_dicts("SELECT experiment, delta, root_cause, folds, n FROM rejected_tbl")
    return {"leakage_audits": leakage, "rejected": rejected}
