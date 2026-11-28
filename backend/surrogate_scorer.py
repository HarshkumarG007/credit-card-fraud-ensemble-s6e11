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

    def _to_raw_df_batch(self, payloads: List[TransactionSimulationInput]) -> pd.DataFrame:
        raw_list = [p.model_dump() for p in payloads]
        cols: Dict[str, Any] = {}
        for c in self.features:
            vals = [r[c] for r in raw_list]
            if c in BIN_FLAGS:
                cols[c] = np.array([1 if bool(v) else 0 for v in vals], dtype=np.int8)
            elif c in self.cat_levels:
                cols[c] = pd.Categorical([str(v) for v in vals], categories=self.cat_levels[c], ordered=False)
            elif isinstance(vals[0], bool):
                cols[c] = np.array([1 if bool(v) else 0 for v in vals], dtype=np.int8)
            elif isinstance(vals[0], int):
                cols[c] = np.array(vals, dtype=np.int32)
            else:
                cols[c] = np.array(vals, dtype=np.float32)
        return pd.DataFrame(cols)[self.features]

    def _to_lgb_df_batch(self, payloads: List[TransactionSimulationInput]) -> pd.DataFrame:
        return self._to_raw_df_batch(payloads)

    def _to_lgb_df(self, payload: TransactionSimulationInput) -> pd.DataFrame:
        return self._to_lgb_df_batch([payload])

    def _eval_gam_fold_probs_df(self, df_raw: pd.DataFrame, fold_idx: int) -> np.ndarray:
        fold_cfg = self.meta["gam_folds"][fold_idx]
        deg = int(fold_cfg["bsplines_degree"])
        n = len(df_raw)
        parts: List[np.ndarray] = []

        for col, t_list in zip(self.spline_cols, fold_cfg["bsplines_knots"]):
            t = np.asarray(t_list, dtype=np.float64)
            x_arr = np.clip(df_raw[col].to_numpy(dtype=np.float64), float(t[deg]), float(t[-deg - 1]))
            basis = BSpline.design_matrix(x_arr, t, deg).toarray()
            parts.append(basis)

        for col, cats in zip(self.ohe_cols, fold_cfg["ohe_categories"]):
            cat_lookup = {str(cval): idx for idx, cval in enumerate(cats)}
            mat = np.zeros((n, len(cats)), dtype=np.float64)
            vals = df_raw[col].astype(str).tolist()
            for row_idx, v in enumerate(vals):
                idx = cat_lookup.get(v)
                if idx is not None:
                    mat[row_idx, idx] = 1.0
            parts.append(mat)

        bin_mat = np.zeros((n, len(BIN_FLAGS) + 2), dtype=np.float64)
        for col_idx, c in enumerate(BIN_FLAGS):
            bin_mat[:, col_idx] = df_raw[c].to_numpy(dtype=np.float64)
        bin_mat[:, len(BIN_FLAGS)] = (df_raw["velocity_score"].to_numpy(dtype=np.float64) == 0.0).astype(np.float64)
        bin_mat[:, len(BIN_FLAGS) + 1] = (df_raw["merchant_risk_score"].to_numpy(dtype=np.float64) < 13.1).astype(np.float64)
        parts.append(bin_mat)

        x_full = np.hstack(parts)
        coef = self.gam_coefs[fold_idx]
        z = float(fold_cfg["intercept"]) + x_full @ coef
        return expit(np.clip(z, -20.0, 20.0))

    @staticmethod
    def _tier_of(p_blend: float) -> str:
        if p_blend >= 0.37622:
            return "Critical (Top 1% Alert Tier)"
        if p_blend >= 0.26817:
            return "High (F1-Optimal Review Tier)"
        if p_blend >= 0.06137:
            return "Elevated (Top 5% Watch Tier)"
        return "Low Risk (Standard Clear)"

    def predict_probs_df(self, df_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 5-fold LightGBM + Spline-GAM blended probabilities directly from a 24-col DataFrame."""
        if len(df_raw) == 0:
            empty = np.zeros((0,), dtype=np.float64)
            return empty, empty, empty, np.zeros((0, 5), dtype=np.float64)
        df_lgb = df_raw[self.features].copy()
        for c in BIN_FLAGS:
            df_lgb[c] = df_lgb[c].astype(np.int8)
        for c, levels in self.cat_levels.items():
            df_lgb[c] = pd.Categorical(df_lgb[c].astype(str), categories=levels, ordered=False)

        lgb_folds = np.column_stack([np.asarray(b.predict(df_lgb), dtype=np.float64) for b in self.boosters])
        gam_folds = np.column_stack([self._eval_gam_fold_probs_df(df_lgb, f) for f in range(5)])

        p_lgb = lgb_folds.mean(axis=1)
        p_gam = gam_folds.mean(axis=1)
        z_blend = self.w_lgb * logit(np.clip(p_lgb, 1e-6, 1.0 - 1e-6)) + self.w_gam * logit(
            np.clip(p_gam, 1e-6, 1.0 - 1e-6)
        )
        p_blend = expit(z_blend)
        fold_blends = expit(
            self.w_lgb * logit(np.clip(lgb_folds, 1e-6, 1.0 - 1e-6))
            + self.w_gam * logit(np.clip(gam_folds, 1e-6, 1.0 - 1e-6))
        )
        return p_blend, p_lgb, p_gam, fold_blends

    def _predict_probs_batch(
        self, payloads: List[TransactionSimulationInput], df_lgb: pd.DataFrame | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 5-fold LightGBM + Spline-GAM blended probabilities across Pydantic payloads."""
        if not payloads:
            empty = np.zeros((0,), dtype=np.float64)
            return empty, empty, empty, np.zeros((0, 5), dtype=np.float64)
        df_frame = df_lgb if df_lgb is not None else self._to_lgb_df_batch(payloads)
        return self.predict_probs_df(df_frame)

    def score_probabilities_batch(self, payloads: List[TransactionSimulationInput]) -> List[tuple[float, str]]:
        """Fast vectorized surrogate blended probability & tier for search/validation."""
        p_blend, _, _, _ = self._predict_probs_batch(payloads)
        return [(round(float(p), 6), self._tier_of(float(p))) for p in p_blend]

    def score_probability(self, payload: TransactionSimulationInput) -> tuple[float, str]:
        """Fast verified surrogate blended probability & tier for search/counterfactual steps."""
        return self.score_probabilities_batch([payload])[0]

    def score_fold_probabilities(self, payload: TransactionSimulationInput) -> List[float]:
        """Return all 5 per-fold LightGBM + Spline-GAM blended probabilities for uncertainty analysis."""
        _, _, _, fold_blends = self._predict_probs_batch([payload])
        return [round(float(x), 6) for x in fold_blends[0]]

    def score(self, payload: TransactionSimulationInput) -> TransactionScoreResponse:
        df_lgb = self._to_lgb_df(payload)
        p_blend_arr, p_lgb_arr, p_gam_arr, _ = self._predict_probs_batch([payload], df_lgb=df_lgb)
        p_blend = float(p_blend_arr[0])
        p_lgb = float(p_lgb_arr[0])
        p_gam = float(p_gam_arr[0])
        tier = self._tier_of(p_blend)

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
