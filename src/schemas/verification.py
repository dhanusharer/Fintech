"""
src/schemas/verification.py
Pydantic contracts for deterministic next verification actions mapped from identifiable data gaps.
"""
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class VerificationPriority(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class VerificationActionType(str, Enum):
    CORE_BANKING_LOOKUP = "CORE_BANKING_LOOKUP"
    CLEARING_OPERATIONS_REQUEST = "CLEARING_OPERATIONS_REQUEST"
    INTER_BANK_COORDINATION = "INTER_BANK_COORDINATION"
    CHANNEL_LOG_AUDIT = "CHANNEL_LOG_AUDIT"
    TRANSACTION_JOURNAL_REVIEW = "TRANSACTION_JOURNAL_REVIEW"
    KYC_RE_VERIFICATION = "KYC_RE_VERIFICATION"


class VerificationAction(BaseModel):
    """A concrete, deterministic verification action triggered by a specific data gap."""
    action_id: str = Field(..., description="Unique action rule identifier (e.g. ACT-UNRESOLVED-01)")
    recommendation_title: str = Field(..., description="Concise imperative action title")
    action_type: VerificationActionType = Field(..., description="Category of verification action")
    priority: VerificationPriority = Field(..., description="Urgency priority")
    priority_rationale: str = Field(..., description="Justification for assigned priority tier")
    trigger_gap: str = Field(..., description="Documented data gap or unobservable attribute triggering the action")
    triggering_evidence_ids: List[str] = Field(default_factory=list, description="IDs of triggering Evidence Ledger assertions")
    missing_information: str = Field(..., description="Exact field or relationship missing from dataset")
    required_source: str = Field(..., description="Specific external database, system, or authority required")
    owner_role: str = Field(..., description="Role responsible for executing the verification")
    required_permissions: str = Field(..., description="Operational or legal permission tier required")
    expected_verification_outcome: str = Field(..., description="Expected diagnostic resolution upon completing check")
    supporting_ids: List[str] = Field(default_factory=list, description="Referenced entity or transaction identifiers")
    rationale: str = Field(..., description="Why this action is justified by available records")
    limitations: str = Field(..., description="What this check will NOT prove or cannot achieve")
    rule_version: str = Field("1.0.0", description="Rule catalog specification version")
    completion_status: str = Field(default="PENDING", description="Case workflow completion state (PENDING, IN_PROGRESS, COMPLETED, WAIVED)")


class VerificationRecommendationResponse(BaseModel):
    """List of deterministic verification recommendations for an account."""
    account_id: str
    total_recommended_actions: int
    actions: List[VerificationAction]
    disclaimer: str = Field(
        default=(
            "Verification actions are deterministic diagnostic steps to resolve identifiable data gaps. "
            "They do not constitute an instruction to freeze, report, or accuse an account holder."
        )
    )
