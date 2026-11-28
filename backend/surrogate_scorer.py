"""Pickle-free live surrogate scoring & exact LightGBM TreeSHAP explainer for Transaction Sandbox."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.interpolate import BSpline
from scipy.special import expit, logit

from backend.schemas import (
    FeatureContribution,
    TransactionScoreResponse,
    TransactionSimulationInput,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SURROGATE_DIR = ROOT_DIR / "artifacts" / "surrogate"
BIN_FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


class SurrogateEngine:
    """Thread-safe, pickle-free 5-fold LightGBM + Spline-GAM surrogate inference engine."""

    def __init__(self, model_dir: Path = SURROGATE_DIR) -> None:
        meta_path = model_dir / "surrogate_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing {meta_path}. Run src/deep_excavation.py first.")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.features: List[str] = self.meta["features"]
        self.cat_levels: Dict[str, List[str]] = self.meta["cat_levels"]
        self.spline_cols: List[str] = self.meta["spline_cols"]
        self.ohe_cols: List[str] = self.meta["ohe_cols"]
        self.pass_cols: List[str] = self.meta["pass_cols"]
        self.w_lgb = float(self.meta["blend_weights"]["lgb"])
        self.w_gam = float(self.meta["blend_weights"]["spline_gam"])

        self.boosters: List[lgb.Booster] = [
            lgb.Booster(model_file=str(model_dir / f"lgb_fold_{f}.txt")) for f in range(5)
        ]
        self.explainer = shap.TreeExplainer(self.boosters[0])
        self.base_logit = float(np.atleast_1d(self.explainer.expected_value)[-1])
        self.gam_coefs: List[np.ndarray] = [
            np.load(model_dir / f"gam_coef_fold_{f}.npy").astype(np.float64) for f in range(5)
        ]

    def _to_lgb_df(self, payload: TransactionSimulationInput) -> pd.DataFrame:
        raw = payload.model_dump()
        row = {}
        for c in self.features:
            val = raw[c]
            if c in BIN_FLAGS:
                row[c] = np.int8(1 if bool(val) else 0)
            elif c in self.cat_levels:
                row[c] = pd.Categorical([str(val)], categories=self.cat_levels[c], ordered=False)
            elif isinstance(val, bool):
                row[c] = np.int8(1 if val else 0)
            elif isinstance(val, int):
                row[c] = np.int32(val)
            else:
                row[c] = np.float32(val)
        return pd.DataFrame(row)[self.features]

    def _eval_gam_fold_prob(self, payload: TransactionSimulationInput, fold_idx: int) -> float:
        raw = payload.model_dump()
        fold_cfg = self.meta["gam_folds"][fold_idx]
        deg = int(fold_cfg["bsplines_degree"])
        parts: List[np.ndarray] = []

        # 1. Exact B-spline basis per spline column matching sklearn extrapolation="constant"
        for col, t_list in zip(self.spline_cols, fold_cfg["bsplines_knots"]):
            t = np.asarray(t_list, dtype=np.float64)
            x_val = float(np.clip(float(raw[col]), float(t[deg]), float(t[-deg - 1])))
            basis = BSpline.design_matrix(np.array([x_val], dtype=np.float64), t, deg).toarray()[0]
            parts.append(basis)

        # 2. Exact OneHotEncoder vector (handle_unknown="ignore")
        for col, cats in zip(self.ohe_cols, fold_cfg["ohe_categories"]):
            val = raw[col]
            vec = np.zeros(len(cats), dtype=np.float64)
            for idx, cval in enumerate(cats):
                if str(val) == str(cval) or val == cval:
                    vec[idx] = 1.0
                    break
            parts.append(vec)

        # 3. Binary flags + sharp indicator pass-throughs
        bin_vec = [1.0 if bool(raw[c]) else 0.0 for c in BIN_FLAGS]
        bin_vec.append(1.0 if float(raw["velocity_score"]) == 0.0 else 0.0)
        bin_vec.append(1.0 if float(raw["merchant_risk_score"]) < 13.1 else 0.0)
        parts.append(np.asarray(bin_vec, dtype=np.float64))

        x_full = np.concatenate(parts)
        coef = self.gam_coefs[fold_idx]
        z = float(fold_cfg["intercept"]) + float(np.dot(x_full, coef))
        return float(expit(np.clip(z, -20.0, 20.0)))

    def _predict_probs(self, payload: TransactionSimulationInput, df_lgb: pd.DataFrame | None = None) -> tuple[float, float, float, str]:
        """Compute pure 5-fold LightGBM + Spline-GAM blended probability and tier without TreeSHAP overhead."""
        if df_lgb is None:
            df_lgb = self._to_lgb_df(payload)
        lgb_probs = [float(b.predict(df_lgb)[0]) for b in self.boosters]
        gam_probs = [self._eval_gam_fold_prob(payload, f) for f in range(5)]

        p_lgb = float(np.mean(lgb_probs))
        p_gam = float(np.mean(gam_probs))
        z_blend = self.w_lgb * float(logit(np.clip(p_lgb, 1e-6, 1.0 - 1e-6))) + self.w_gam * float(
            logit(np.clip(p_gam, 1e-6, 1.0 - 1e-6))
        )
        p_blend = float(expit(z_blend))

        if p_blend >= 0.37622:
            tier = "Critical (Top 1% Alert Tier)"
        elif p_blend >= 0.26817:
            tier = "High (F1-Optimal Review Tier)"
        elif p_blend >= 0.06137:
            tier = "Elevated (Top 5% Watch Tier)"
        else:
            tier = "Low Risk (Standard Clear)"
        return p_blend, p_lgb, p_gam, tier

    def score_probability(self, payload: TransactionSimulationInput) -> tuple[float, str]:
        """Fast verified surrogate blended probability & tier for search/counterfactual steps."""
        p_blend, _, _, tier = self._predict_probs(payload)
        return round(p_blend, 6), tier

    def score(self, payload: TransactionSimulationInput) -> TransactionScoreResponse:
        df_lgb = self._to_lgb_df(payload)
        p_blend, p_lgb, p_gam, tier = self._predict_probs(payload, df_lgb=df_lgb)

        # Exact TreeSHAP local explanation from Fold-0 LightGBM surrogate
        sv = self.explainer.shap_values(df_lgb)
        if isinstance(sv, list):
            sv = sv[-1]
        sv_row = np.asarray(sv, dtype=np.float64).reshape(-1)
        raw = payload.model_dump()
        contribs = [
            FeatureContribution(
                feature=self.features[i],
                value=str(raw[self.features[i]]),
                shap_logit=round(float(sv_row[i]), 5),
            )
            for i in range(len(self.features))
        ]
        contribs.sort(key=lambda item: abs(item.shap_logit), reverse=True)

        active_flags = sum(1 for c in BIN_FLAGS if bool(raw[c]))

        val_m = self.meta["validation"]
        return TransactionScoreResponse(
            is_surrogate_simulation=True,
            simulation_notice=self.meta["simulation_disclaimer"],
            risk_tier=tier,
            blended_probability=round(p_blend, 6),
            lgb_surrogate_prob=round(p_lgb, 6),
            spline_gam_prob=round(p_gam, 6),
            base_logit=round(self.base_logit, 5),
            predicted_logit=round(float(logit(np.clip(p_blend, 1e-6, 1.0 - 1e-6))), 5),
            active_risk_flags=active_flags,
            top_contributors=contribs[:12],
            surrogate_oof_auc=float(val_m["surrogate_oof_auc"]),
            slot1_benchmark_oof_auc=0.949422,
        )


@lru_cache(maxsize=1)
def get_surrogate_engine() -> SurrogateEngine:
    return SurrogateEngine()
