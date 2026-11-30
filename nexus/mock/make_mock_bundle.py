"""
nexus/mock/make_mock_bundle.py — NEXUS Mock Bundle Generator (N1-2)
===================================================================
Generates synthetic aggregate tables for every table in the OpenAPI contract.
Writes nexus/mock/bundle/ and a manifest.json that passes EVERY contract schema
and the fail-closed export gate cleanly (0 violations, zero real data).

Run from repo root:
    python nexus/mock/make_mock_bundle.py
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nexus.research.export_gate import GATE_VERSION, K_MIN, check_bundle, sha256

# Alias stdlib module calls in main() to an isolated local Random instance at runtime
# so importing make_mock_bundle never mutates global random state.
_rng = random.Random(42)
BUNDLE = Path(__file__).resolve().parent / "bundle"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def r6(val: float) -> float:
    return round(float(val), 6)


def r4(val: float) -> float:
    return round(float(val), 4)


def clamp01(val: float) -> float:
    return r6(max(0.0, min(1.0, val)))


def _git_commit() -> str:
    res = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True, check=False)
    hex_id = res.stdout.strip().lower()
    if len(hex_id) >= 7 and all(c in "0123456789abcdef" for c in hex_id):
        return hex_id
    return "0000000"


def write_table(name: str, data: dict, kind: str = "cell") -> dict:
    path = BUNDLE / f"{name}.json"
    text = json.dumps(data, indent=2)
    _atomic_write_text(path, text)
    row_count = len(data.get("rows", data.get("records", [])))
    return {
        "name":   name,
        "path":   f"{name}.json",
        "kind":   kind,
        "rows":   row_count,
        "sha256": sha256(path),
        "k_min":  K_MIN,
    }


def cell_row(n: int | None = None, **kwargs) -> dict:
    return {"n": n if n is not None else (K_MIN + _rng.randint(50, 5000)), **kwargs}


def main() -> int:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    _rng.seed(42)
    tables_meta = []

    # 1. uncertainty (T12)
    tables_meta.append(write_table("uncertainty", {
        "rows": [
            cell_row(699960, name="Slot1_F1_Pruned_RankLogit", oof_auc=0.949422,
                     ci_low=0.9487, ci_high=0.9501, se=0.00035),
            cell_row(699960, name="Slot2_D_Nested_Rank_NM", oof_auc=0.949371,
                     ci_low=0.94865, ci_high=0.95005, se=0.000355),
            cell_row(699960, name="lgb_vd_3seed", oof_auc=0.948878,
                     ci_low=0.9481, ci_high=0.9496, se=0.00038),
        ]
    }, kind="cell"))

    # 2. models (T07)
    families = ["LightGBM", "CatBoost", "XGBoost", "Spline-GAM", "TabM", "NeuralNet"]
    models_rows = []
    for i in range(45):
        fam = families[i % len(families)]
        models_rows.append(cell_row(
            699960,
            model_id=f"M{i+1:02d}",
            name=f"{fam.lower().replace('-', '_')}_v{i // len(families) + 1}",
            family=fam,
            view=f"V{'BCDE'[i % 4]}",
            oof_auc=r6(0.93 + _rng.uniform(0.0, 0.019)),
        ))
    tables_meta.append(write_table("models", {"rows": models_rows}, kind="cell"))
    model_auc_map = {r["model_id"]: r["oof_auc"] for r in models_rows}

    # 3. model_graph (T07)
    edges = []
    for i in range(1, 46):
        for j in range(i + 1, 46):
            r = r4(0.8 + _rng.uniform(0.0, 0.195))
            if r >= 0.95:
                edges.append({"source": f"M{i:02d}", "target": f"M{j:02d}", "correlation": r})
    tables_meta.append(write_table("model_graph", {
        "nodes": [
            {
                "model_id": f"M{i:02d}",
                "family": families[(i - 1) % len(families)],
                "oof_auc": model_auc_map[f"M{i:02d}"],
            }
            for i in range(1, 46)
        ],
        "edges": edges[:300],
    }, kind="meta"))

    # 4. corr_matrix (T07) — strictly symmetric with unit diagonal
    names = [f"M{i:02d}" for i in range(1, 46)]
    matrix = [[1.0] * 45 for _ in range(45)]
    for i in range(45):
        for j in range(i + 1, 45):
            r = r4(0.8 + _rng.uniform(0.0, 0.19))
            matrix[i][j] = r
            matrix[j][i] = r
    tables_meta.append(write_table("corr_matrix", {"model_names": names, "matrix": matrix}, kind="meta"))

    # 5. ensemble (T09)
    tables_meta.append(write_table("ensemble", {
        "strategies": [
            {"name": "Slot1_F1_Pruned_RankLogit", "oof_auc": 0.949422, "n_models": 39},
            {"name": "Slot2_D_Nested_Rank_NM",    "oof_auc": 0.949371, "n_models": 45},
            {"name": "lgb_vd_3seed_best_single",  "oof_auc": 0.948878, "n_models": 1},
        ],
        "pruning_curve": [
            {"n_models": k, "oof_auc": r6(0.945 + 0.0004 * min(k, 39) - 0.0001 * max(0, k - 39))}
            for k in range(1, 46)
        ],
    }, kind="meta"))

    # 6. features (T03)
    feature_names = [
        "amount_usd", "account_balance_usd", "transaction_hour", "transaction_day",
        "merchant_id", "merchant_category", "auth_method", "device_type",
        "distance_km", "merchant_risk_score", "velocity_1h", "velocity_24h",
        "avg_transaction_amount", "active_flags", "customer_age_years",
        "credit_score", "account_age_days", "session_duration_s",
        "failed_attempts_24h", "ip_risk_score", "browser_fingerprint_flag",
        "time_since_last_txn_s", "zip_fraud_rate", "geo_distance_km",
    ]
    feat_rows = [
        cell_row(
            699960,
            name=fn,
            type_="numeric" if ("usd" in fn or "km" in fn or fn.endswith("_s") or "score" in fn) else "categorical",
            univariate_auc=r4(0.5 + _rng.uniform(0.0, 0.3)),
            mi=round(_rng.uniform(0.0, 0.08), 5),
        )
        for fn in feature_names
    ]
    tables_meta.append(write_table("features", {"rows": feat_rows}, kind="cell"))

    # 7. codebooks (T01)
    codebook_rows = [
        cell_row(
            699960,
            feature=fn,
            unique_count=_rng.randint(50, 50000),
            collision_rate=round(0.952 + _rng.uniform(0.0, 0.047), 5),
            orig_overlap=round(0.84 + _rng.uniform(0.0, 0.16), 5),
        )
        for fn in feature_names[:13]
    ]
    tables_meta.append(write_table("codebooks", {"rows": codebook_rows}, kind="cell"))

    # 8. shift (T02)
    tables_meta.append(write_table("shift", {
        "rows": [
            cell_row(40000, comparison="train_vs_test", adversarial_auc=0.500631, label="no-shift control"),
            cell_row(40000, comparison="train_vs_external", adversarial_auc=r4(0.65 + _rng.uniform(0.0, 0.1)), label="distribution shift"),
        ]
    }, kind="cell"))

    # 9. interactions (T04)
    inter_rows = []
    pairs = [(feature_names[i], feature_names[j]) for i in range(12) for j in range(i + 1, 12)][:66]
    for a, b in pairs:
        inter_rows.append(cell_row(
            K_MIN + _rng.randint(50, 2000),
            feature_a=a,
            feature_b=b,
            status=_rng.choice(["Validated", "Exploratory", "Rejected"]),
            log_odds_diff=r4(_rng.uniform(-0.5, 0.5)),
            q=round(_rng.uniform(0.0, 0.15), 5),
        ))
    tables_meta.append(write_table("interactions", {"rows": inter_rows}, kind="cell"))

    # 10. archetypes (T05)
    tables_meta.append(write_table("archetypes", {
        "rows": [
            cell_row(
                K_MIN + _rng.randint(50, 500),
                cluster=i,
                fraud_rate=r4(_rng.uniform(0.01, 0.5)),
                stability_ari=round(_rng.uniform(0.6, 0.95), 3),
            )
            for i in range(5)
        ]
    }, kind="cell"))

    # 11. terrain (T05)
    terrain_rows = []
    for x in range(10):
        for y in range(10):
            n = K_MIN + _rng.randint(50, 2000)
            terrain_rows.append({
                "x": x,
                "y": y,
                "n": n,
                "density": round(n / 50000.0, 5),
                "fraud_rate": r4(_rng.uniform(0.0, 0.3)),
            })
    tables_meta.append(write_table("terrain", {"rows": terrain_rows}, kind="cell"))

    # 12. hard_segments (T06)
    hard_rows = []
    for i in range(8):
        lo = round(_rng.uniform(0.05, 0.25), 3)
        fn = round(lo + _rng.uniform(0.05, 0.25), 3)
        hi = round(min(1.0, fn + _rng.uniform(0.05, 0.25)), 3)
        hard_rows.append(cell_row(
            K_MIN + _rng.randint(50, 300),
            segment=f"seg_{i}",
            fn_rate=fn,
            ci_low=lo,
            ci_high=hi,
        ))
    tables_meta.append(write_table("hard_segments", {"rows": hard_rows}, kind="cell"))

    # 13. calibration (T08)
    cal_rows = []
    for model in ["Slot1", "lgb_vd_3seed"]:
        for subgroup in ["overall", "merchant_category_food", "auth_method_chip"]:
            for bin_i in range(20):
                mid = round((bin_i + 0.5) / 20.0, 3)
                cal_rows.append(cell_row(
                    K_MIN + _rng.randint(50, 5000),
                    model=model,
                    subgroup=subgroup,
                    bin_mid=mid,
                    mean_pred=clamp01(r4(mid + _rng.uniform(-0.03, 0.03))),
                    observed_rate=clamp01(r4(mid + _rng.uniform(-0.04, 0.04))),
                ))
    tables_meta.append(write_table("calibration", {"rows": cal_rows}, kind="cell"))

    # 14. score_hist (T11)
    hist_rows = []
    for cls in ["fraud", "non_fraud"]:
        for b in range(1000):
            hist_rows.append({
                "class": cls,
                "bin_low": round(b / 1000.0, 3),
                "bin_high": round((b + 1) / 1000.0, 3),
                "count": max(K_MIN, _rng.randint(50, 2000) if cls == "fraud" else _rng.randint(50, 20000)),
            })
    tables_meta.append(write_table("score_hist", {"rows": hist_rows}, kind="meta"))

    # 15. operating (T11)
    op_rows = []
    for k in [1, 2, 5, 10, 20]:
        prec = r4(0.3 + _rng.uniform(0.0, 0.6))
        rec = r4(min(1.0, (k / 100.0) * _rng.uniform(3.0, 6.0)))
        f1 = r4(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        op_rows.append(cell_row(
            699960,
            tier=f"Top-{k}%",
            threshold=r4(1.0 - k / 100.0),
            precision=prec,
            recall=rec,
            f1=f1,
            lift=round(_rng.uniform(2.0, 20.0), 2),
        ))
    tables_meta.append(write_table("operating", {"rows": op_rows}, kind="cell"))

    # 16. validity (T10)
    tables_meta.append(write_table("validity", {
        "rows": [
            cell_row(699960, check="adversarial_auc", value=0.500631, status="pass", note="train vs test indistinguishable"),
            cell_row(699960, check="duplicate_24col", value=0, status="pass", note="zero exact duplicates"),
            cell_row(699960, check="leakage_permutation_max_delta", value=0.0, status="pass", note="max|va1-va2|=0.0"),
        ]
    }, kind="cell"))

    # 17. rejected (T10)
    tables_meta.append(write_table("rejected", {
        "rows": [
            cell_row(699960, experiment=exp, delta=r6(val), root_cause=reason, folds=5)
            for exp, val, reason in [
                ("View_B_alone", -0.00012, "Redundant signals with View_D pruned feature mask"),
                ("GSAP_polish_v1", -0.00008, "exceeded GPU millisecond budget on integrated laptop"),
                ("PostgreSQL_backend", -0.00001, "Single-user static bundle; DuckDB views avoid server state"),
            ]
        ]
    }, kind="cell"))

    # 18. simulator (raw-feature Spline-GAM mock shape functions)
    sim_rows = [
        cell_row(
            K_MIN + _rng.randint(50, 2000),
            feature=fn,
            bin_index=b,
            bin_low=round(b / 10.0, 2),
            bin_high=round((b + 1) / 10.0, 2),
            logit=round(_rng.uniform(-0.5, 0.5), 5),
        )
        for fn in feature_names
        for b in range(10)
    ]
    tables_meta.append(write_table("simulator", {
        "surrogate_oof_auc": 0.945336,
        "model_description": "Spline-GAM on 24 raw features (mock synthetic bins; no target encodings)",
        "intercept": -4.3521,
        "rows": sim_rows,
    }, kind="cell"))

    # 19. shap_summary (T03)
    tables_meta.append(write_table("shap_summary", {
        "rows": [
            cell_row(699960, feature=fn, mean_abs_shap=round(_rng.uniform(0.001, 0.15), 5), rank=i + 1)
            for i, fn in enumerate(sorted(feature_names, key=lambda _: _rng.random()))
        ]
    }, kind="cell"))

    # 20. discoveries (seeded across all 4 rubric statuses for N1 UI prototyping)
    mock_hash = "0" * 64
    git_hex = _git_commit()
    now_iso = datetime.now(timezone.utc).isoformat()
    discovery_records = [
        {
            "discovery_id": "D001",
            "track": "T01",
            "title": "Finite discrete value pools across numeric features (mock)",
            "question": "Do numeric features sample repeated discrete codebooks shared with external data?",
            "hypothesis_ref": mock_hash,
            "method": "Mock collision-rate & external value overlap summary with bootstrap intervals.",
            "inputs": [{"name": "mock_codebooks", "sha256": mock_hash}],
            "n": 699960,
            "effect": {"value": 0.9852, "ci_low": 0.9841, "ci_high": 0.9863, "unit": "repetition_rate"},
            "test": {"statistic": 412.5, "p": 0.0, "q": 0.0, "family": "T01_codebooks"},
            "replication": {"split": "folds_3_4", "direction_match": True, "effect_ratio": 1.0},
            "stability": {"folds_passing": 5, "folds_total": 5},
            "status": "Validated",
            "status_rationale": "Pre-registered direction, BH-FDR q < 0.05, 5/5 fold consistency, all cells n >= 50.",
            "evidence": [{"table": "codebooks", "key": "amount_usd"}],
            "caveat": "Mock UI data for a synthetic benchmark; observational association, not causation.",
            "post_hoc": False,
            "created_at": now_iso,
            "git_commit": git_hex,
        },
        {
            "discovery_id": "D002",
            "track": "T05",
            "title": "Behavioral fraud clusters along velocity and ticket size (mock)",
            "question": "Do mock fraud observations group into stable latent clusters under BIC selection?",
            "hypothesis_ref": mock_hash,
            "method": "GMM clustering over standardized aggregates with bootstrap adjusted Rand index.",
            "inputs": [{"name": "mock_archetypes", "sha256": mock_hash}],
            "n": 11689,
            "effect": {"value": 0.742, "ci_low": 0.65, "ci_high": 0.82, "unit": "bootstrap_ari"},
            "test": {"statistic": 19.4, "p": 0.002, "q": 0.008, "family": "T05_archetypes"},
            "replication": {"split": "folds_3_4", "direction_match": True, "effect_ratio": 0.78},
            "stability": {"folds_passing": 3, "folds_total": 5},
            "status": "Exploratory",
            "status_rationale": "Signal present on discovery split; fold stability below 4/5 validation bar.",
            "evidence": [{"table": "archetypes", "key": "cluster_0"}],
            "caveat": "Mock UI data for a synthetic benchmark; observational association, not causation.",
            "post_hoc": False,
            "created_at": now_iso,
            "git_commit": git_hex,
        },
        {
            "discovery_id": "D003",
            "track": "T10",
            "title": "Dense collinear ratio transform group underperforms baseline (mock)",
            "question": "Does appending pairwise collinear ratio blocks improve 5-fold ROC-AUC?",
            "hypothesis_ref": mock_hash,
            "method": "5-fold paired comparison against baseline raw 24-feature LightGBM.",
            "inputs": [{"name": "mock_rejected", "sha256": mock_hash}],
            "n": 699960,
            "effect": {"value": -0.000371, "ci_low": -0.00051, "ci_high": -0.00023, "unit": "auc_delta"},
            "test": {"statistic": -5.12, "p": 0.001, "q": 0.004, "family": "T10_ablations"},
            "replication": {"split": "folds_3_4", "direction_match": True, "effect_ratio": 0.95},
            "stability": {"folds_passing": 5, "folds_total": 5},
            "status": "Rejected",
            "status_rationale": "Confidence interval excludes positive threshold; consistently degrades generalization.",
            "evidence": [{"table": "rejected", "key": "View_B_alone"}],
            "caveat": "Mock UI data for a synthetic benchmark; negative ablation result, not causation.",
            "post_hoc": False,
            "created_at": now_iso,
            "git_commit": git_hex,
        },
        {
            "discovery_id": "D004",
            "track": "T12",
            "title": "Narrow rank-margin between top two candidate blends (mock)",
            "question": "Does Slot 1 exceed Slot 2 by more than empirical model noise floor?",
            "hypothesis_ref": mock_hash,
            "method": "Paired bootstrap test over aligned candidate OOF score distributions.",
            "inputs": [{"name": "mock_uncertainty", "sha256": mock_hash}],
            "n": 699960,
            "effect": {"value": 0.000051, "ci_low": -0.00002, "ci_high": 0.00012, "unit": "auc_delta"},
            "test": {"statistic": 1.42, "p": 0.155, "q": 0.31, "family": "T12_uncertainty"},
            "replication": {"split": "folds_3_4", "direction_match": True, "effect_ratio": 0.55},
            "stability": {"folds_passing": 2, "folds_total": 5},
            "status": "Inconclusive",
            "status_rationale": "Confidence interval spans zero and observed fold stability is insufficient.",
            "evidence": [{"table": "uncertainty", "key": "Slot1_F1_Pruned_RankLogit"}],
            "caveat": "Mock UI data for a synthetic benchmark; statistical proximity, not causation.",
            "post_hoc": False,
            "created_at": now_iso,
            "git_commit": git_hex,
        },
    ]
    tables_meta.append(write_table(
        "discoveries",
        {"note": "Mock discoveries covering all 4 rubric states (zero competition data)", "records": discovery_records},
        kind="meta",
    ))

    # ── Manifest ──────────────────────────────────────────────────────────────
    manifest = {
        "bundle_version": "0.1.0",
        "is_mock": True,
        "generated_at": now_iso,
        "git_commit": git_hex,
        "input_hashes": {
            "train_csv":    mock_hash,
            "test_csv":     mock_hash,
            "external_csv": mock_hash,
        },
        "tables": tables_meta,
        "discoveries": [
            {"id": rec["discovery_id"], "status": rec["status"]}
            for rec in discovery_records
        ],
        "gate": {
            "passed":  True,
            "version": GATE_VERSION,
            "checks":  [
                "manifest_schema_draft2020_12",
                "table_schemas_draft2020_12",
                "k_min_50",
                "forbidden_keys",
                "causal_language_lint",
                "sha256_integrity",
                "size_caps",
            ],
        },
    }
    _atomic_write_text(BUNDLE / "manifest.json", json.dumps(manifest, indent=2))

    # Verify self-check against export_gate (fail closed if anything violates)
    violations = check_bundle(BUNDLE, require_table_schemas=True)
    if violations:
        print(f"MOCK BUNDLE FAILED EXPORT GATE ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print("  VIOLATION:", v, file=sys.stderr)
        return 1

    print(f"Mock bundle written & GATE PASSED -> {BUNDLE.resolve()} ({len(tables_meta)} tables, is_mock=True)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
