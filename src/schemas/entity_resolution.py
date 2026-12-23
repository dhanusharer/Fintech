"""
src/schemas/entity_resolution.py
Workstream 3 — Counterparty Identity Resolution Engine contracts.
Explicitly distinguishes verified internal accounts, unresolved internal-looking IDs,
domestic external counterparties, foreign endpoints, and unknown endpoints.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class EntityConflict(BaseModel):
    conflict_code: str
    severity: str
    description: str
    evidence_refs: List[str] = Field(default_factory=list)


class ManualEntityVerification(BaseModel):
    link_id: str
    resolved_classification: str
    verification_status: str  # VERIFIED | REJECTED | NEEDS_INFO
    justification: str
    verified_by: str
    created_at: datetime


class CounterpartyEntityProfile(BaseModel):
    counterparty_id: str
    normalized_id: str
    classification: str
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_basis: str
    gross_txn_count: int
    gross_amount: float
    negative_txn_count: int = 0
    first_ts: str
    last_ts: str
    source_txn_refs: List[str] = Field(default_factory=list)
    shared_internal_accounts_count: int = 1
    shared_sample_accounts: List[str] = Field(default_factory=list)
    candidate_attribute_signals: List[str] = Field(default_factory=list)
    conflicts: List[EntityConflict] = Field(default_factory=list)
    manual_verification: Optional[ManualEntityVerification] = None


class AccountEntityResolutionResponse(BaseModel):
    account_id: str
    total_counterparties: int
    classification_counts: Dict[str, int] = Field(default_factory=dict)
    mean_confidence: float = 0.0
    unresolved_ratio: float = 0.0
    entities: List[CounterpartyEntityProfile] = Field(default_factory=list)
    entity_merging_policy: str = (
        "Heuristic identifier similarity or shared endpoint clusters remain DERIVED_INDICATOR candidates only; "
        "formal entity merges require adequate verified evidence and human authorization."
    )
    visibility_caveat: str = (
        "External counterparties (CP_*) and unresolved ACCT_* IDs cannot be resolved against beneficiary bank KYC ledgers."
    )


class EntityVerificationRequest(BaseModel):
    account_id: str = Field(..., pattern=r"^ACCT_\d{6}$")
    resolved_classification: str
    verification_status: str = Field(..., pattern=r"^(VERIFIED|REJECTED|NEEDS_INFO)$")
    justification: str = Field(..., min_length=5, max_length=2000)
