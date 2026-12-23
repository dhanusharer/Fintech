"""
src/ml/motifs/contracts.py
Pydantic v2 output contracts and enums for Phase 1B Temporal Motif Intelligence.
"""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class MotifType(str, Enum):
    FAN_IN = "FAN_IN"
    FAN_OUT = "FAN_OUT"
    RAPID_INFLOW_OUTFLOW = "RAPID_INFLOW_OUTFLOW"
    BURST_ACTIVITY = "BURST_ACTIVITY"
    DORMANT_TO_ACTIVE = "DORMANT_TO_ACTIVE"
    REPEATED_AMOUNT_PATTERN = "REPEATED_AMOUNT_PATTERN"


class RuleStatus(str, Enum):
    EXPERIMENTAL = "EXPERIMENTAL"
    POLICY_ALIGNED = "POLICY_ALIGNED"
    INTERNALLY_TESTED = "INTERNALLY_TESTED"
    DISABLED = "DISABLED"


class CoverageStatus(str, Enum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"


class DetectionStatus(str, Enum):
    DETECTED = "DETECTED"
    NOT_DETECTED = "NOT_DETECTED"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    UNSUPPORTED = "UNSUPPORTED"
    DISABLED = "DISABLED"


class NegativePostingClass(str, Enum):
    POSITIVE_INFLOW = "POSITIVE_INFLOW"
    POSITIVE_OUTFLOW = "POSITIVE_OUTFLOW"
    NEGATIVE_REVERSAL_OR_ADJUSTMENT = "NEGATIVE_REVERSAL_OR_ADJUSTMENT"
    ZERO_OR_INVALID = "ZERO_OR_INVALID"
    AMBIGUOUS_DIRECTION = "AMBIGUOUS_DIRECTION"


class MotifRuleDefinition(BaseModel):
    rule_id: str
    rule_version: str
    motif_type: MotifType
    status: RuleStatus
    time_window_hours: int
    min_event_count: int
    min_counterparty_count: Optional[int] = None
    required_history_days: int
    min_baseline_events: int = 1
    amount_conditions: Dict[str, Any] = Field(default_factory=dict)
    threshold_rationale: str
    limitations: str

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_rule_status(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class HistoryCoverageReport(BaseModel):
    account_opening_date: Optional[str] = None
    dataset_history_start: str = "2020-07-01T00:00:00Z"
    observation_cutoff: str = "2025-06-30T23:59:59Z"
    coverage_status: CoverageStatus = CoverageStatus.COMPLETE
    total_source_partitions: int = 0
    candidate_partitions_matched: int = 0
    partitions_examined: List[str] = Field(default_factory=list)
    partitions_with_rows: List[str] = Field(default_factory=list)
    failed_partitions: List[str] = Field(default_factory=list)
    left_censored: bool = False
    left_censoring_note: Optional[str] = None
    earliest_observed_ts: Optional[str] = None
    latest_observed_ts: Optional[str] = None
    observed_span_days: int = 0
    raw_events_scanned: int = 0
    valid_events_retained: int = 0
    excluded_events_total: int = 0
    positive_inflow_count: int = 0
    positive_outflow_count: int = 0
    post_cutoff_excluded: int = 0
    missing_timestamp_excluded: int = 0
    duplicate_ids_removed: int = 0
    negative_postings_isolated: int = 0
    negative_postings_total_delta: float = 0.0
    ambiguous_direction_count: int = 0
    missing_counterparty_count: int = 0
    system_counterparty_count: int = 0
    history_truncated: bool = False
    truncation_limit: Optional[int] = None
    additional_enrichment_available: Optional[bool] = None
    additional_enrichment_note: Optional[str] = None
    coverage_notes: List[str] = Field(default_factory=list)


class MotifRuleEvaluation(BaseModel):
    rule_id: str
    rule_version: str
    motif_type: MotifType
    rule_status: RuleStatus
    detection_status: DetectionStatus
    candidate_count: int = 0
    reason: str
    limitations: str


class MotifInstance(BaseModel):
    motif_id: str
    account_id: str
    motif_type: MotifType
    rule_id: str
    rule_version: str
    rule_status: RuleStatus
    window_start: str
    window_end: str
    transaction_count: int
    counterparty_count: Optional[int] = None
    total_inflow: Optional[float] = None
    total_outflow: Optional[float] = None
    supporting_transaction_ids: List[str] = Field(default_factory=list)
    total_supporting_events: int = 0
    supporting_ids_truncated: bool = False
    observation_cutoff: str
    history_coverage: HistoryCoverageReport
    detection_status: DetectionStatus = DetectionStatus.DETECTED
    limitations: str
    evidence_metadata: Dict[str, Any] = Field(default_factory=dict)
    generated_at: str


class MotifEpisode(BaseModel):
    episode_id: str
    account_id: str
    motif_type: MotifType
    rule_id: str
    rule_version: str
    rule_status: RuleStatus
    first_observed_at: str
    last_observed_at: str
    window_count: int
    unique_transaction_count: int
    supporting_motif_ids: List[str] = Field(default_factory=list)
    supporting_transaction_ids: List[str] = Field(default_factory=list)
    supporting_ids_truncated: bool = False
    max_gap_hours_applied: int
    episode_grouping_rule_version: str = "episode_v1.0"
    limitations: str


class AccountMotifAnalysisResult(BaseModel):
    account_id: str
    catalogue_version: str
    episode_grouping_rule_version: str = "episode_v1.0"
    observation_cutoff: str
    direction_semantics_verified: bool
    coverage_status: CoverageStatus = CoverageStatus.COMPLETE
    partitions_examined: List[str] = Field(default_factory=list)
    history_coverage: HistoryCoverageReport
    rule_evaluations: List[MotifRuleEvaluation] = Field(default_factory=list)
    motifs: List[MotifInstance] = Field(default_factory=list)
    episodes: List[MotifEpisode] = Field(default_factory=list)
    analysis_disclaimer: str = (
        "Temporal motifs summarize observed transaction sequences and heuristic pattern matches. "
        "They are investigation-support signals only, do not prove criminal activity or end-to-end "
        "funds tracing, and do not trigger automated account actions."
    )
    generated_at: str
