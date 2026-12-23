"""
src/schemas/timeline.py
Pydantic contracts for transaction timeline buckets and anomaly intervals.
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class TimelineBucket(BaseModel):
    """Aggregated transaction statistics for a single date bucket (day or week)."""
    date: str = Field(description="ISO date string for bucket start (YYYY-MM-DD)")
    credit_amount: float = Field(default=0.0, description="Total inflow volume in INR")
    debit_amount: float = Field(default=0.0, description="Total outflow volume in INR")
    credit_count: int = Field(default=0, description="Number of incoming credit transactions")
    debit_count: int = Field(default=0, description="Number of outgoing debit transactions")
    net_flow: float = Field(default=0.0, description="credit_amount - debit_amount")
    end_of_period_balance: Optional[float] = Field(default=None, description="Ledger balance after last transaction")


class AnomalyCandidateWindow(BaseModel):
    """Candidate temporal interval proposed for suspicious activity review."""
    start_date: str = Field(description="ISO start timestamp of burst interval")
    end_date: str = Field(description="ISO end timestamp of burst interval")
    duration_days: int = Field(description="Window span in days")
    window_type: str = Field(
        default="anomaly_candidate",
        description="Type classification: anomaly_candidate (heuristic) or ground_truth_verified"
    )
    detection_method: str = Field(
        default="rolling_transaction_density",
        description="Algorithm used: rolling_transaction_density, changepoint_pelt"
    )
    ground_truth_verified: bool = Field(
        default=False,
        description="Strictly false unless verified by external official evaluation label"
    )
    confidence_score: float = Field(description="Burst density concentration metric in [0.0, 1.0]")
    burst_transaction_count: int = Field(description="Transactions falling inside this window")
    burst_volume: float = Field(description="Total turnover volume inside this window")


class TimelineResponse(BaseModel):
    """Complete temporal timeline response for an account."""
    account_id: str = Field(description="Unique account identifier")
    bucket_frequency: str = Field(default="daily", description="daily or weekly")
    total_buckets: int = Field(description="Total number of timeline intervals")
    earliest_transaction: Optional[str] = Field(default=None, description="First transaction timestamp")
    latest_transaction: Optional[str] = Field(default=None, description="Most recent transaction timestamp")
    buckets: List[TimelineBucket] = Field(default_factory=list, description="Chronological time buckets")
    candidate_window: Optional[AnomalyCandidateWindow] = Field(
        default=None,
        description="Heuristic proposed anomalous activity window"
    )
