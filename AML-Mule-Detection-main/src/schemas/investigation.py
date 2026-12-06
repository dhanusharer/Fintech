"""
src/schemas/investigation.py
Stages 3D & 3E — Unified Evidence-to-Decision Investigation Package &
Transparent Multi-Dimensional Investigation Prioritization contracts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.schemas.evidence_ledger import EvidenceManifestResponse
from src.schemas.motifs import AccountMotifSummaryResponse
from src.schemas.verification import VerificationRecommendationResponse


class EvidenceConflictItem(BaseModel):
    conflict_id: str
    component_a: str
    component_b: str
    conflict_type: str
    severity: str
    summary: str
    recommended_action_id: Optional[str] = None


class PrioritizationDimensions(BaseModel):
    model_risk_score: float
    risk_tier: str
    transformer_research_score: Optional[float] = None
    transformer_score_note: str = "Uncalibrated research OOF signal when present; null for unlabelled test accounts."
    evidence_strength: str  # STRONG | MODERATE | LIMITED
    observed_fact_count: int
    derived_indicator_count: int
    policy_aligned_motif_count: int
    network_pagerank: float
    shared_high_risk_peers: int
    detected_cycles_count: int
    financial_exposure_inr: float
    transaction_velocity_count: int
    data_completeness: float
    uncertainty_level: str  # LOW | MODERATE | HIGH


class InvestigationPriorityAssessment(BaseModel):
    account_id: str
    priority_tier: str  # P1_IMMEDIATE | P2_HIGH | P3_ELEVATED | P4_ROUTINE
    policy_version: str
    triggered_rules: List[str] = Field(default_factory=list)
    explanation: str
    dimensions: PrioritizationDimensions
    uncertainty_reasons: List[str] = Field(default_factory=list)
    recommended_next_action: Optional[str] = None
    non_coercive_notice: str = (
        "Prioritization assists investigator triage only; it is neither an accusation nor an automated restriction."
    )


class InvestigationPackageResponse(BaseModel):
    account_id: str
    account_status: str
    split: str
    gbdt_risk_score: float
    gbdt_risk_tier: str
    transformer_research_score: Optional[float] = None
    transformer_research_disclaimer: str = "Uncalibrated Phase 2D2 sequence rank signal (internal 5-fold OOF cohort only)."
    prioritization: InvestigationPriorityAssessment
    evidence_manifest: EvidenceManifestResponse
    motif_summary: AccountMotifSummaryResponse
    graph_highlights: Dict[str, Any] = Field(default_factory=dict)
    counterparty_summary: Dict[str, Any] = Field(default_factory=dict)
    flow_reconciliation: Dict[str, Any] = Field(default_factory=dict)
    evidence_conflicts: List[EvidenceConflictItem] = Field(default_factory=list)
    verification_recommendations: VerificationRecommendationResponse
    active_case_id: Optional[str] = None
    active_case_status: Optional[str] = None
    investigation_limitations: List[str] = Field(default_factory=list)


class PrioritizedQueueItem(BaseModel):
    account_id: str
    split: str
    account_status: str
    priority_tier: str
    gbdt_risk_score: float
    risk_tier: str
    transformer_research_score: Optional[float] = None
    top_indicator: Optional[str] = None
    uncertainty_level: str
    triggered_rule: str
    active_case_id: Optional[str] = None
    active_case_status: Optional[str] = None


class PrioritizedQueueResponse(BaseModel):
    items: List[PrioritizedQueueItem]
    total: int
    page: int
    page_size: int
    total_pages: int
    policy_version: str


class LivePolicyResponse(BaseModel):
    risk_policy: Dict[str, Any]
    prioritization_policy: Dict[str, Any]
