"""
src/schemas/risk.py
Pydantic contracts for Risk Assessment and model scoring metadata.
Strictly distinguishes raw model scores from calibrated probabilities.
"""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ExplanatoryFactor(BaseModel):
    """A behavioral or profile factor contributing to the risk score."""
    factor_name: str = Field(description="Name of the feature or metric")
    category: str = Field(description="Dormancy, Velocity, Structuring, Network, KYC")
    observed_value: float = Field(description="Empirical value observed in account history")
    impact_direction: str = Field(description="HIGH_RISK, ELEVATED, or NEUTRAL")
    summary: str = Field(description="Contextual explanation of this factor's significance")


class RiskAssessment(BaseModel):
    """Comprehensive risk assessment for an account."""
    account_id: str = Field(description="Unique account identifier")
    model_score: float = Field(description="Raw predicted ensemble score in [0.0, 1.0] (Ranking signal)")
    is_calibrated: bool = Field(default=False, description="Whether output is a calibrated real-world probability")
    calibrated_probability: Optional[float] = Field(
        default=None,
        description="Calibrated probability (null if uncalibrated/unvalidated)"
    )
    risk_tier: str = Field(description="Assigned policy risk tier: CRITICAL, HIGH, MEDIUM, LOW")
    model_version: str = Field(description="Version hash/tag of the serving model")
    feature_version: str = Field(default="v4_128_leakage_free", description="Feature schema version used in model")
    calibration_version: str = Field(default="power(0.85)_oof", description="Calibration method and training scope")
    policy_version: str = Field(description="Version of the evaluated risk policy")
    scored_at: str = Field(description="ISO timestamp when the score was evaluated")
    top_factors: List[ExplanatoryFactor] = Field(
        default_factory=list,
        description="Ranked explanatory behavioral factors"
    )
    score_disclaimer: str = Field(
        default="Model score is an empirical ranking metric, not a verified legal finding of financial crime.",
        description="Regulatory and compliance disclaimer"
    )
