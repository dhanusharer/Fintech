"""
src/schemas/cases.py
Stage 3F — Persistent Case Management, Append-Only Audit Chain, and Decision Replay Snapshot schemas.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CaseStatus(str, Enum):
    NEW = "NEW"
    UNDER_REVIEW = "UNDER_REVIEW"
    VERIFICATION_REQUIRED = "VERIFICATION_REQUIRED"
    ESCALATED = "ESCALATED"
    CLOSED = "CLOSED"
    REOPENED = "REOPENED"


class CaseDisposition(str, Enum):
    FIU_IND_STR_RECOMMENDED = "FIU_IND_STR_RECOMMENDED"
    ENHANCED_MONITORING = "ENHANCED_MONITORING"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    CLEARED = "CLEARED"
    UNRESOLVED_DATA_GAP = "UNRESOLVED_DATA_GAP"


class CaseCreateRequest(BaseModel):
    account_id: str = Field(..., pattern=r"^ACCT_\d{6}$")
    priority_tier: str = Field(default="P2_HIGH", pattern=r"^(P1_IMMEDIATE|P2_HIGH|P3_ELEVATED|P4_ROUTINE)$")
    assigned_to: Optional[str] = Field(default=None, max_length=64)
    summary: Optional[str] = Field(default=None, max_length=2000)
    initial_note: Optional[str] = Field(default=None, max_length=4000)


class CaseUpdateRequest(BaseModel):
    case_status: Optional[CaseStatus] = None
    disposition: Optional[CaseDisposition] = None
    priority_tier: Optional[str] = Field(default=None, pattern=r"^(P1_IMMEDIATE|P2_HIGH|P3_ELEVATED|P4_ROUTINE)$")
    assigned_to: Optional[str] = Field(default=None, max_length=64)
    justification_note: Optional[str] = Field(default=None, max_length=4000)


class CaseNoteCreateRequest(BaseModel):
    content: str = Field(..., min_length=2, max_length=4000)
    note_type: str = Field(default="OBSERVATION", pattern=r"^(OBSERVATION|EVIDENCE_LINK|SUPERVISOR_DIRECTIVE)$")
    evidence_refs: List[str] = Field(default_factory=list)


class VerificationTaskUpdateRequest(BaseModel):
    status: str = Field(..., pattern=r"^(PENDING|IN_PROGRESS|COMPLETED|WAIVED)$")
    resolution_note: Optional[str] = Field(default=None, max_length=2000)


class CaseNoteResponse(BaseModel):
    note_id: str
    case_id: str
    author_id: str
    author_username: str
    author_role: str
    note_type: str
    content: str
    evidence_refs: List[str] = Field(default_factory=list)
    is_internal_only: bool = True
    created_at: datetime


class CaseVerificationTaskResponse(BaseModel):
    task_id: str
    case_id: str
    action_id: str
    action_type: str
    owner_role: str
    priority: str
    status: str
    resolution_note: Optional[str] = None
    updated_by: Optional[str] = None
    updated_at: datetime


class ReplaySnapshotResponse(BaseModel):
    snapshot_id: str
    case_id: Optional[str] = None
    account_id: str
    created_by: str
    model_version: str
    model_artifact_hashes: Dict[str, Any]
    input_features_hash: str
    dataset_snapshot_id: str
    temporal_cutoff: str
    preprocessing_version: str
    policy_version: str
    evidence_summary: Dict[str, Any]
    actions_snapshot: List[Dict[str, Any]]
    final_decision: Dict[str, Any]
    runtime_env: Dict[str, Any]
    created_at: datetime


class CaseSummaryResponse(BaseModel):
    case_id: str
    account_id: str
    case_status: CaseStatus
    disposition: Optional[CaseDisposition] = None
    priority_tier: str
    assigned_to: Optional[str] = None
    created_by: str
    policy_version: str
    model_version: str
    risk_score_snapshot: Optional[float] = None
    summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class CaseDetailResponse(CaseSummaryResponse):
    notes: List[CaseNoteResponse] = Field(default_factory=list)
    verification_tasks: List[CaseVerificationTaskResponse] = Field(default_factory=list)
    replay_snapshots: List[ReplaySnapshotResponse] = Field(default_factory=list)


class CaseListResponse(BaseModel):
    items: List[CaseSummaryResponse]
    total: int
    page: int
    page_size: int


class AuditEventItem(BaseModel):
    event_id: str
    seq_no: int
    actor_id: str
    actor_role: str
    action: str
    resource_type: str
    resource_id: str
    previous_state: Optional[Dict[str, Any]] = None
    new_state: Optional[Dict[str, Any]] = None
    supporting_refs: List[str] = Field(default_factory=list)
    prev_event_hash: str
    event_hash: str
    created_at: datetime


class CaseAuditTrailResponse(BaseModel):
    case_id: str
    chain_valid: bool
    global_events_checked: int
    broken_event_id: Optional[str] = None
    events: List[AuditEventItem]


class ReplayVerificationResponse(BaseModel):
    case_id: str
    snapshot_id: str
    account_id: str
    determinism_verified: bool
    artifact_hashes_match: bool
    input_fingerprint_match: bool
    current_inference_abs_error: Optional[float] = None
    notes: List[str] = Field(default_factory=list)
