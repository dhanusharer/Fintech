"""
src/schemas/motifs.py
FastAPI Pydantic v2 contracts for Phase 1B Temporal Motif Intelligence API endpoints.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.ml.motifs.contracts import (
    CoverageStatus,
    DetectionStatus,
    HistoryCoverageReport,
    MotifEpisode,
    MotifRuleEvaluation,
    MotifType,
    RuleStatus,
)
from src.schemas.common import OffsetPaginationMeta

CLAIM_BOUNDARY_DISCLAIMER = (
    "Temporal motifs are derived behavioural indicators, not proof of financial crime. "
    "Rule execution does not establish criminal intent or trace ownership of funds."
)


class MotifInstanceResponse(BaseModel):
    """API representation of a detected motif window without redundant per-instance coverage blobs."""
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
    detection_status: DetectionStatus = DetectionStatus.DETECTED
    limitations: str
    evidence_metadata: Dict[str, Any] = Field(default_factory=dict)
    generated_at: str


class AccountMotifAnalysisResponse(BaseModel):
    """Full account-level temporal motif, episode, rule-status, and coverage response."""
    account_id: str
    rule_catalogue_version: str
    episode_grouping_rule_version: str = "episode_v1.0"
    observation_cutoff: str
    direction_semantics_verified: bool
    coverage_status: CoverageStatus = CoverageStatus.COMPLETE
    partitions_examined: List[str] = Field(default_factory=list)
    raw_events_scanned: int = 0
    valid_events_retained: int = 0
    excluded_events: int = 0
    negative_postings_isolated: int = 0
    duplicate_ids_removed: int = 0
    history_truncated: bool = False
    history_coverage: HistoryCoverageReport
    total_motifs: int = 0
    total_episodes: int = 0
    motif_type_filter: Optional[MotifType] = Field(
        default=None,
        description="Optional MotifType filter applied to returned motifs and episodes.",
    )
    filtered_total_motifs: int = Field(
        default=0,
        ge=0,
        description="Exact total motif instances matching the active filter (equals total_motifs when unfiltered).",
    )
    filtered_total_episodes: int = Field(
        default=0,
        ge=0,
        description="Exact total grouped episodes matching the active filter (equals total_episodes when unfiltered).",
    )
    motifs_pagination: Optional[OffsetPaginationMeta] = Field(
        default=None,
        description="Offset/limit pagination metadata for the returned motifs slice.",
    )
    episodes_pagination: Optional[OffsetPaginationMeta] = Field(
        default=None,
        description="Offset/limit pagination metadata for the returned episodes slice.",
    )
    transaction_refs_deduplicated: bool = Field(
        default=False,
        description="True when duplicate intra-list refs and episode supporting_transaction_ids recoverable via supporting_motif_ids in returned motifs were omitted.",
    )
    transaction_refs: Optional[List[str]] = Field(
        default=None,
        description="Optional sorted unique transaction ID lookup list; null when refs are resolved directly via returned motifs and episode supporting_transaction_ids.",
    )
    motifs_by_type: Dict[str, int] = Field(default_factory=dict)
    episodes_by_type: Dict[str, int] = Field(default_factory=dict)
    motifs: List[MotifInstanceResponse] = Field(default_factory=list)
    episodes: List[MotifEpisode] = Field(default_factory=list)
    rule_statuses: List[MotifRuleEvaluation] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str = Field(default=CLAIM_BOUNDARY_DISCLAIMER)
    generated_at: str


class AccountMotifSummaryResponse(BaseModel):
    """Lightweight summary response for account-level temporal motif counts and coverage."""
    account_id: str
    rule_catalogue_version: str
    episode_grouping_rule_version: str = "episode_v1.0"
    observation_cutoff: str
    direction_semantics_verified: bool
    coverage_status: CoverageStatus = CoverageStatus.COMPLETE
    partitions_examined_count: int = 0
    partitions_examined: List[str] = Field(default_factory=list)
    raw_events_scanned: int = 0
    valid_events_retained: int = 0
    excluded_events: int = 0
    negative_postings_isolated: int = 0
    duplicate_ids_removed: int = 0
    history_truncated: bool = False
    observed_span_days: int = 0
    earliest_observed_ts: Optional[str] = None
    latest_observed_ts: Optional[str] = None
    left_censored: bool = False
    total_motifs: int = 0
    total_episodes: int = 0
    motifs_by_type: Dict[str, int] = Field(default_factory=dict)
    episodes_by_type: Dict[str, int] = Field(default_factory=dict)
    rule_statuses: List[MotifRuleEvaluation] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str = Field(default=CLAIM_BOUNDARY_DISCLAIMER)
    generated_at: str
