"""Clean-room NEXUS research utilities package (strictly decoupled from src/ and backend/)."""
from __future__ import annotations

from .derive_blend_oof import fit_predict_nested_rank_logit, rank_logit_transform
from .stats import (
    K_MIN,
    bh_fdr,
    cohens_h,
    haldane_anscombe_log_or,
    hanley_mcneil_auc_ci,
    hanley_mcneil_auc_se,
    k_anonymize_cells,
    stratified_bootstrap_auc_ci,
)

__all__ = [
    "K_MIN",
    "bh_fdr",
    "cohens_h",
    "fit_predict_nested_rank_logit",
    "haldane_anscombe_log_or",
    "hanley_mcneil_auc_ci",
    "hanley_mcneil_auc_se",
    "k_anonymize_cells",
    "rank_logit_transform",
    "stratified_bootstrap_auc_ci",
]
