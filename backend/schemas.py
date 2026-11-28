"""Strict Pydantic v2 input/output schemas for the Fraud Intelligence Workbench API."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

MerchantCategoryLiteral = Literal[
    "Online Retail",
    "Groceries",
    "Restaurants",
    "Fuel",
    "Healthcare",
    "Utilities",
    "Travel",
    "Streaming",
    "Electronics",
    "Gaming",
    "Crypto Exchange",
    "Gift Cards",
]
CardTypeLiteral = Literal["Visa", "Mastercard", "Amex", "RuPay", "Discover"]
AuthMethodLiteral = Literal["3D Secure", "OTP", "PIN", "Biometric", "No Authentication"]
ChannelLiteral = Literal["Online", "POS", "Contactless", "In-App", "ATM"]
DeviceTypeLiteral = Literal[
    "Android Phone",
    "iPhone",
    "POS Terminal",
    "Windows PC",
    "MacBook",
    "iPad / Tablet",
    "ATM Terminal",
    "Linux Desktop",
]


class TransactionSimulationInput(BaseModel):
    """Single user-defined synthetic transaction payload with strict domain bounds."""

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
    merchant_category: str = Field(default="Online Retail", max_length=64)
    card_type: CardTypeLiteral = "Visa"
    auth_method: AuthMethodLiteral = "OTP"
    channel: ChannelLiteral = "Online"
    device_type: str = Field(default="Android Phone", max_length=64)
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


class ThresholdSimulationRequest(BaseModel):
    alert_rate_pct: float = Field(default=1.4417, ge=0.1, le=15.0)
    avg_fraud_loss_usd: float = Field(default=165.0, ge=1.0, le=50000.0)
    manual_review_cost_usd: float = Field(default=4.5, ge=0.0, le=1000.0)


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
