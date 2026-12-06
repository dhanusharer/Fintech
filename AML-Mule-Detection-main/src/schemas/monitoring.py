"""
src/schemas/monitoring.py
Workstream 9 (Stage 3I) — Model Monitoring, Drift Detection & Model Observatory schemas.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DriftMetricEntry(BaseModel):
    dimension: str  # FEATURE_DRIFT | PREDICTION_DRIFT | DATA_QUALITY | TEMPORAL_DRIFT | CALIBRATION_DRIFT | MOTIF_DRIFT | GRAPH_DRIFT
    feature_or_metric: str
    reference_window: str
    current_window: str
    psi: Optional[float] = None
    ks_statistic: Optional[float] = None
    ks_pvalue: Optional[float] = None
    js_divergence: Optional[float] = None
    reference_summary: Dict[str, float] = Field(default_factory=dict)
    current_summary: Dict[str, float] = Field(default_factory=dict)
    threshold_psi: float = 0.20
    status: str  # OK | WATCH | DRIFT_WARNING


class MonitoringAlertItem(BaseModel):
    alert_id: str
    dimension: str
    metric_name: str
    metric_value: float
    threshold_value: float
    severity: str
    window_label: str
    message: str
    acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    created_at: datetime


class MonitoringObservatoryResponse(BaseModel):
    report_available: bool = True
    generated_at_utc: Optional[str] = None
    reference_window: str = "2020-2023"
    comparison_window: str = "2024-2025H1"
    overall_status: str = "OK"
    metrics: List[DriftMetricEntry] = Field(default_factory=list)
    prediction_distribution: Dict[str, Any] = Field(default_factory=dict)
    data_quality_summary: Dict[str, Any] = Field(default_factory=dict)
    motif_monitoring: Dict[str, Any] = Field(default_factory=dict)
    graph_monitoring: Dict[str, Any] = Field(default_factory=dict)
    alerts: List[MonitoringAlertItem] = Field(default_factory=list)
    drift_disclaimer: str = (
        "Statistical drift (PSI, KS, JSD) is an operational warning signal calibrated against historical variance; "
        "it must not be interpreted automatically as proof of predictive degradation."
    )
