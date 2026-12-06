"""
src/schemas/metrics.py
Pydantic contracts for Model Performance and System Health.
Includes empirical calibration metrics (Brier score, ECE) and provenance.
"""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness and readiness probe response."""
    status: str = Field(description="'ok', 'degraded', or 'unhealthy'")
    app_name: str = Field(description="Service name")
    version: str = Field(description="Service version")
    environment: str = Field(description="Runtime environment")
    serving_data_ready: bool = Field(description="Whether analytical store is loaded")
    model_artifacts_ready: bool = Field(description="Whether model artifacts are loaded")
    database_ready: bool = Field(default=True, description="Whether persistent relational DB is reachable")
    total_accounts_indexed: int = Field(default=0, description="Count of indexed accounts")


class MetricScore(BaseModel):
    """Metric name and verified value."""
    metric_name: str = Field(description="AUC-ROC, F1, Precision, Recall, Brier, ECE")
    value: float = Field(description="Metric numeric value")
    evaluation_protocol: str = Field(description="Validation protocol context (e.g. 5-Fold Stratified OOF)")


class ModelMetricsResponse(BaseModel):
    """Published model performance benchmarks (without leaking validation sets)."""
    model_version: str = Field(description="Model identifier")
    model_family: str = Field(description="LightGBM + XGBoost + CatBoost Ensemble")
    decision_threshold: Optional[float] = Field(default=None, description="Optimized F1 operating threshold")
    ensemble_weights: Dict[str, float] = Field(default_factory=dict, description="Component weights (LGB, XGB, CB)")
    score_transform: Optional[str] = Field(default=None, description="Score calibration mapping used")
    features_count: Optional[int] = Field(default=None, description="Number of behavioral features used")
    metrics: List[MetricScore] = Field(default_factory=list, description="List of verified performance metrics")
    brier_score: Optional[float] = Field(default=None, description="Brier calibration score on validation cohort (null if unavailable)")
    expected_calibration_error: Optional[float] = Field(default=None, description="10-bin ECE metric on validation cohort (null if unavailable)")
    binary_log_loss: Optional[float] = Field(default=None, description="Binary log loss on validation cohort (null if unavailable)")
    mule_class_prevalence: Optional[float] = Field(default=None, description="Training class balance (null if unavailable)")
    registry_available: bool = Field(default=True, description="Whether authoritative model_registry.json was loaded cleanly")
    calibration_scope: str = Field(
        default="Fitted strictly on 5-fold Out-Of-Fold (OOF) training predictions; test set remained untouched.",
        description="Audit verification of calibration provenance"
    )
