"""Strict Pydantic v2 input/output schemas for NEXUS Fraud Intelligence API (v2.1)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

MerchantCategoryLiteral = Literal[
    "Crypto Exchange",
    "Electronics",
    "Fuel",
    "Gaming",
    "Gift Cards",
    "Groceries",
    "Healthcare",
    "Online Retail",
    "Restaurants",
    "Streaming",
    "Travel",
    "Utilities",
]
CardTypeLiteral = Literal["Amex", "Discover", "Mastercard", "RuPay", "Visa"]
AuthMethodLiteral = Literal["3D Secure", "Biometric", "No Authentication", "OTP", "PIN"]
ChannelLiteral = Literal["ATM", "Contactless", "In-App", "Online", "POS"]
# Synchronized verbatim with training dataset & surrogate_meta.json cat_levels["device_type"]
DeviceTypeLiteral = Literal[
    "ATM Machine",
    "Android Phone",
    "Mac",
    "POS Terminal",
    "Smart Watch",
    "Tablet",
    "Windows PC",
    "iPhone",
]

TRANSACTION_FEATURE_NAMES = frozenset(
    {
        "amount_usd",
        "hours_since_last_txn",
        "txn_count_last_24h",
        "distance_from_home_km",
        "card_age_months",
        "customer_age",
        "account_balance_usd",
        "cvv_retry_count",
        "velocity_score",
        "time_of_day_hour",
        "day_of_week",
        "merchant_risk_score",
        "prior_disputes",
        "merchant_category",
        "card_type",
        "auth_method",
        "channel",
        "device_type",
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    }
)


class TransactionSimulationInput(BaseModel):
    """Single user-defined synthetic transaction payload with strict dataset domain bounds."""

    model_config = ConfigDict(extra="forbid")

    amount_usd: float = Field(default=125.0, ge=0.01, le=25000.0)
    hours_since_last_txn: float = Field(default=2.5, ge=0.0, le=500.0)
    txn_count_last_24h: int = Field(default=3, ge=0, le=50)
    distance_from_home_km: float = Field(default=8.5, ge=0.0, le=5000.0)
    card_age_months: int = Field(default=42, ge=1, le=240)
    customer_age: int = Field(default=48, ge=18, le=100)
    account_balance_usd: float = Field(default=1850.0, ge=0.0, le=500000.0)
    cvv_retry_count: int = Field(default=0, ge=0, le=10)
    velocity_score: float = Field(default=16.5, ge=0.0, le=150.0)
    time_of_day_hour: int = Field(default=14, ge=0, le=23)
    day_of_week: int = Field(default=3, ge=0, le=6)
    merchant_risk_score: float = Field(default=42.0, ge=0.0, le=100.0)
    prior_disputes: int = Field(default=0, ge=0, le=20)
    merchant_category: MerchantCategoryLiteral = "Online Retail"
    card_type: CardTypeLiteral = "Visa"
    auth_method: AuthMethodLiteral = "OTP"
    channel: ChannelLiteral = "Online"
    device_type: DeviceTypeLiteral = "Android Phone"
    is_foreign_transaction: bool = False
    is_new_merchant: bool = False
    used_vpn: bool = False
    ip_country_mismatch: bool = False
    billing_shipping_mismatch: bool = False
    is_ai_generated_scam_attempt: bool = False


class FeatureContribution(BaseModel):
    feature: str
    value: str
    shap_logit: float


class TransactionScoreResponse(BaseModel):
    is_surrogate_simulation: bool = True
    simulation_notice: str
    risk_tier: str
    blended_probability: float
    lgb_surrogate_prob: float
    spline_gam_prob: float
    base_logit: float
    predicted_logit: float
    active_risk_flags: int
    top_contributors: List[FeatureContribution]
    surrogate_oof_auc: float
    slot1_benchmark_oof_auc: float


class CounterfactualRecourseRequest(BaseModel):
    """Strict Pydantic v2 request for constrained counterfactual recourse search over synthetic inputs."""

    model_config = ConfigDict(extra="forbid")

    transaction: TransactionSimulationInput
    target_probability: float = Field(default=0.26817, ge=0.01, le=0.95)
    locked_features: List[str] = Field(default_factory=list, max_length=24)
    max_changes: int = Field(default=3, ge=1, le=5)
    allow_amount_reduction: bool = True

    @field_validator("locked_features")
    @classmethod
    def _validate_locked_features(cls, value: List[str]) -> List[str]:
        cleaned: List[str] = []
        for item in value:
            key = item.strip()
            if key not in TRANSACTION_FEATURE_NAMES:
                raise ValueError(f"Unknown feature name in locked_features: '{item}'")
            if key not in cleaned:
                cleaned.append(key)
        return cleaned


class CounterfactualChange(BaseModel):
    feature: str
    from_value: str
    to_value: str
    step_blended_probability: float
    policy_category: str
    action_rationale: str


class CounterfactualCandidate(BaseModel):
    rank: int
    n_changes: int
    normalized_cost: float
    resulting_probability: float
    probability_drop: float
    resulting_tier: str
    crosses_target: bool
    fold_std: float = 0.0
    fold_min_prob: float = 0.0
    fold_max_prob: float = 0.0
    folds_below_target: int = 0
    slot1_discordance_risk_pct: Optional[float] = None
    conservative_margin_safe: bool = False
    changes: List[CounterfactualChange]
    remediated_transaction: TransactionSimulationInput


class CounterfactualRecourseResponse(BaseModel):
    is_surrogate_simulation: bool = True
    simulation_notice: str
    epistemic_warning: str
    security_policy_enforced: str
    immutable_features: List[str]
    target_probability: float
    already_below_threshold: bool
    achieved: bool
    baseline: TransactionScoreResponse
    candidates: List[CounterfactualCandidate]


class ThresholdSimulationRequest(BaseModel):
    """Unified ROI simulation contract (eliminates silent extra-field loss)."""

    model_config = ConfigDict(extra="forbid")

    alert_rate_pct: float = Field(default=1.4417, ge=0.1, le=15.0)
    manual_review_cost_usd: float = Field(default=12.0, ge=0.0, le=1000.0)
    recovery_rate: float = Field(default=0.85, ge=0.05, le=1.0)
    avg_fraud_loss_usd: Optional[float] = Field(default=None, ge=1.0, le=50000.0)


class ThresholdSimulationResponse(BaseModel):
    alert_rate_pct: float
    interpolated_threshold: float
    estimated_alerts: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    lift_vs_prior: float
    dollar_capture_rate_pct: float
    fraud_dollars_captured: float
    fraud_dollars_missed: float
    gross_loss_prevented_usd: float
    review_ops_cost_usd: float
    net_financial_benefit_usd: float
    roi_multiple: float


class ExperimentAutopsyRecord(BaseModel):
    experiment_id: str
    source_file: str
    track_stage: str
    experiment_name: str
    hypothesis: str
    change_summary: str
    eval_scope: str
    baseline_ref: str
    baseline_auc: float
    candidate_auc: float
    metric_delta: float
    candidate_logloss: Optional[float] = None
    n_cols: Optional[int] = None
    runtime_sec: Optional[float] = None
    linked_test_id: str
    linked_discovery_id: str
    decision: str
    decision_cause: str
    top_signals: Any


class ErrorSubgroupAuditRecord(BaseModel):
    rank: int
    feature: str
    bucket: str
    n: int
    fraud_rate: float
    mean_pred: float
    mean_ll: float
    loss_sum: float
    loss_ratio_vs_global: float
    loss_share_pct: float


class ExperimentsAutopsyResponse(BaseModel):
    engine: str
    total_experiments: int
    filtered_count: int
    scope_counts: Dict[str, int]
    decision_counts: Dict[str, int]
    track_stages: List[str]
    source_files: List[str]
    residual_summary: Dict[str, float]
    experiments: List[ExperimentAutopsyRecord]
    error_subgroups: List[ErrorSubgroupAuditRecord]


class SurrogateApproximationBin(BaseModel):
    bin_idx: int
    bin_label: str
    prob_low: float
    prob_high: float
    n: int
    mean_surrogate: float
    mean_slot1: float
    mae: float
    p90_abs_err: float
    slot1_exceeds_f1_pct: float
    slot1_exceeds_f1_ci_low_pct: float
    slot1_exceeds_f1_ci_high_pct: float
    slot1_exceeds_top1_pct: float


class PolicyValidationRecord(BaseModel):
    policy_name: str
    target_probability: float
    max_changes: int
    allow_amount_reduction: bool
    n_cohort: int
    n_feasible: int
    feasibility_pct: float
    feasibility_ci_low_pct: float
    feasibility_ci_high_pct: float
    mean_edits: Optional[float] = None
    median_edits: Optional[float] = None
    mean_cost: Optional[float] = None
    mean_prob_drop: Optional[float] = None
    mean_interfold_std: Optional[float] = None
    unanimous_5of5_folds_pct: float
    conservative_margin_safe_pct: float
    immutable_violations: int
    security_downgrades: int
    action_frequencies: List[Dict[str, Any]]
    stability: Dict[str, Any]


class CounterfactualValidationResponse(BaseModel):
    engine: str
    validation_version: str
    privacy_notice: str
    runtime_sec: float
    surrogate_fidelity: Dict[str, Any]
    approximation_bins: List[SurrogateApproximationBin]
    policy_benchmarks: List[PolicyValidationRecord]
    archetype_centroid_recourse: List[Dict[str, Any]]
    safety_audit: Dict[str, int]


class BivariateAleSummary(BaseModel):
    pair_id: str
    title: str
    feature_x: str
    feature_y: str
    kx: int
    ky: int
    interaction_std_logit: float
    max_abs_ale_logit: float
    total_cells: int = 0
    sparse_cells_lt10: int = 0


class BivariateAleCell(BaseModel):
    pair_id: str
    title: str
    feature_x: str
    feature_y: str
    cell_i: int
    cell_j: int
    x_center: float
    y_center: float
    x_label: str
    y_label: str
    cell_count: int
    ale_logit: float
    has_support: bool
    interaction_std_logit: float


class DistributionShiftStressPoint(BaseModel):
    scenario_id: str
    scenario_title: str
    severity_idx: int
    severity_label: str
    psi_shift: float
    base_rate: float
    model_family: str
    roc_auc: float
    pr_auc: float
    logloss: float
    brier_score: float
    ece_quantile15: float
    mean_pred: float
    roc_auc_delta_vs_base: float = 0.0
    pr_auc_delta_vs_base: float = 0.0
    ece_delta_vs_base: float = 0.0


class RobustnessAleResponse(BaseModel):
    engine: str
    version: str
    random_seed: int = 42
    privacy_notice: str
    stress_epistemic_notice: str
    ale_epistemic_notice: str
    evaluation_sample_n: int
    ale_sample_n: int
    runtime_sec: float
    ale_pair_summaries: List[BivariateAleSummary]
    ale_cells: List[BivariateAleCell]
    stress_curves: List[DistributionShiftStressPoint]


class ExperimentCompareResponse(BaseModel):
    compared_count: int
    scopes_present: List[str]
    scope_mismatch_warning: Optional[str] = None
    experiments: List[ExperimentAutopsyRecord]


class BatchSweepRequest(BaseModel):
    """Strict batch surrogate sensitivity sweep request (max 100 synthetic items per call)."""

    model_config = ConfigDict(extra="forbid")

    items: List[TransactionSimulationInput] = Field(..., min_length=1, max_length=100)
    labels: Optional[List[str]] = Field(default=None, max_length=100)

    @field_validator("labels")
    @classmethod
    def _validate_labels(cls, v: Optional[List[str]], info: Any) -> Optional[List[str]]:
        if v is None:
            return None
        items = info.data.get("items") or []
        if len(v) != len(items):
            raise ValueError(f"labels length ({len(v)}) must match items length ({len(items)})")
        return v


class BatchSweepItemResult(BaseModel):
    index: int
    label: str
    blended_probability: float
    lgb_surrogate_prob: float
    spline_gam_prob: float
    fold_min_prob: float
    fold_max_prob: float
    fold_std: float
    risk_tier: str


class BatchSweepResponse(BaseModel):
    is_surrogate_simulation: bool = True
    simulation_notice: str
    total_items: int
    mean_probability: float
    min_probability: float
    max_probability: float
    above_top_1_pct_count: int
    above_f1_optimal_count: int
    above_safe_buffer_count: int
    latency_ms: float
    results: List[BatchSweepItemResult]


class CodebookFeatureSummary(BaseModel):
    feature: str
    train_unique: int
    orig_unique: int
    codebook_collision_pct: float
    hhi_concentration: float
    top1_value: float
    top1_share_pct: float
    top10_cumulative_share_pct: float
    top20_cumulative_share_pct: float
    exact_integer_share_pct: float
    round_00_cents_share_pct: float
    ending_99_cents_share_pct: float
    zero_value_share_pct: float
    synth_in_orig_exact_pct: Optional[float] = None


class CodebookPointMassRecord(BaseModel):
    feature: str
    rank_idx: int
    exact_value: float
    value_label: str
    train_count: int
    train_share_pct: float
    fraud_count: int
    fraud_rate_pct: float
    wilson_ci_low_pct: float
    wilson_ci_high_pct: float
    lift_vs_base: float
    chi2_p_value: float
    fdr_q_value: float
    orig_count: int
    orig_share_pct: float
    orig_fraud_rate_pct: float
    synth_to_orig_share_ratio: Optional[float] = None
    point_mass_tag: str


class CodebookInspectorResponse(BaseModel):
    engine: str
    version: str
    privacy_notice: str
    base_rate_pct: float
    n_train: int
    n_orig: int
    min_privacy_support: int
    fdr_method: str
    feature_summaries: List[CodebookFeatureSummary]
    point_masses: List[CodebookPointMassRecord]


class FamilyRescueRegimeMeta(BaseModel):
    regime: str
    title: str
    rate: float
    queue_alerts: int


class FamilyCoverageSummaryRecord(BaseModel):
    regime: str
    regime_title: str
    queue_alerts: int
    family: str
    oof_roc_auc: float
    oof_pr_auc: float
    tp_count: int
    fp_count: int
    recall_pct: float
    precision_pct: float
    unique_solo_rescues: int
    rescued_vs_lgb: int
    cleared_fp_vs_lgb: int
    caught_by_all_six: int
    caught_by_any_six: int
    missed_by_all_six: int


class FamilyRescueCellRecord(BaseModel):
    regime: str
    regime_title: str
    queue_alerts: int
    anchor_family: str
    challenger_family: str
    anchor_tp: int
    challenger_tp: int
    both_tp: int
    anchor_fn_rescued: int
    challenger_fn_rescued: int
    anchor_fp_cleared: int
    rescue_rate_of_anchor_fn_pct: float
    union_recall_pct: float
    jaccard_alert_overlap_pct: float
    spearman_r: float
    residual_error_corr: float
    rank_blend_50_50_auc_delta_bps: float


class FamilyRescueMatrixResponse(BaseModel):
    engine: str
    version: str
    privacy_notice: str
    total_positives: int
    regimes: List[FamilyRescueRegimeMeta]
    coverage_summary: List[FamilyCoverageSummaryRecord]
    matrix_cells: List[FamilyRescueCellRecord]
