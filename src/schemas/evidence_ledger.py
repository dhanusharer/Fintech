"""
src/schemas/evidence_ledger.py
Pydantic contracts for typed evidence assertions, separating observed facts,
derived indicators, model inferences, unknowns, and data gaps with explicit provenance.
"""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AssertionType(str, Enum):
    OBSERVED_FACT = "OBSERVED_FACT"
    DERIVED_INDICATOR = "DERIVED_INDICATOR"
    MODEL_INFERENCE = "MODEL_INFERENCE"
    UNKNOWN = "UNKNOWN"
    DATA_GAP = "DATA_GAP"


class IdentityResolutionStatus(str, Enum):
    VERIFIED_INTERNAL = "VERIFIED_INTERNAL"
    UNRESOLVED = "UNRESOLVED"
    EXTERNAL = "EXTERNAL"
    FOREIGN = "FOREIGN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EvidenceQualityProfile(BaseModel):
    """Transparent evidence-quality profile reporting separate quality dimensions."""
    source_traceability_rate: float = Field(
        ...,
        description="Share of evidence assertions with resolvable source references (0.0 to 100.0%)"
    )
    identifier_resolution_rate: Optional[float] = Field(
        default=None,
        description="Extract account-formatted counterparty match rate (0.0 to 100.0%), or null when zero ACCT_* counterparties are present"
    )
    temporal_coverage_span_days: int = Field(
        ...,
        description="Observed transaction time span in days"
    )
    required_fields_availability_pct: float = Field(
        ...,
        description="Percentage of mandatory compliance and profile fields populated"
    )
    transformation_reproducible: bool = Field(
        default=True,
        description="True if all derived indicators can be deterministically recomputed from raw records"
    )


class EvidenceAssertion(BaseModel):
    """A typed, verifiable claim grounded in source data with explicit epistemic status."""
    assertion_id: str = Field(..., description="Unique assertion identifier")
    account_id: str = Field(..., description="Target account identifier")
    assertion_type: AssertionType = Field(..., description="Epistemic status of the assertion")
    claim_code: str = Field(..., description="Controlled versioned vocabulary code")
    title: str = Field(..., description="Human-readable summary of the claim")
    description: str = Field(..., description="Detailed description of what is claimed")
    value: Any = Field(..., description="Observed, derived, or inferred value")
    unit: Optional[str] = Field(None, description="Unit of measurement (e.g. INR, days, ratio)")
    observation_window: str = Field(..., description="Time window covered by the assertion")
    observation_cutoff: str = Field("2025-06-30T23:59:59Z", description="Point-in-time temporal ceiling")
    source_dataset: str = Field("RBIH_NFPC_Phase2_Frozen", description="Dataset extraction namespace")
    source_table: str = Field(..., description="Primary source parquet table or partition")
    source_record_id: str = Field(..., description="Exact primary key or transaction ID")
    source_refs: List[str] = Field(default_factory=list, description="Direct source file/table/record references")
    transformation_id: str = Field(..., description="Rule, query, or model artifact version")
    rule_version: str = Field("1.0.0", description="Rule specification version")
    identity_resolution_status: IdentityResolutionStatus = Field(
        default=IdentityResolutionStatus.NOT_APPLICABLE,
        description="Counterparty identity resolution status"
    )
    limitations: str = Field(..., description="Explicit statement of what CANNOT be inferred from this assertion")
    created_at: str = Field(..., description="Timestamp when assertion was generated")
    snapshot_id: str = Field("RBIH_NFPC_PHASE2_20250630", description="Dataset frozen snapshot identifier")


class EvidenceManifestResponse(BaseModel):
    """Complete evidence assertion manifest for an account investigation."""
    account_id: str
    total_assertions: int
    observed_facts_count: int
    derived_indicators_count: int
    model_inferences_count: int
    unknowns_count: int
    data_gaps_count: int
    assertions: List[EvidenceAssertion]
    quality_profile: EvidenceQualityProfile = Field(
        ...,
        description="Separately reported dimensions of evidentiary completeness and traceability"
    )
    disclaimer: str = Field(
        default="Factual assertions are traced to source ledger records. Model inferences and heuristics reflect statistical ranking signals and do not constitute legal proof of financial crime."
    )
