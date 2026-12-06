"""
src/schemas/observability.py
Pydantic contracts for per-account dataset observability, quantifying relationship
resolution, transaction-weighted endpoint mix, field coverage, and explicit denominators.
"""
from typing import Dict, Optional
from pydantic import BaseModel, Field


class CounterpartyResolutionBreakdown(BaseModel):
    """Counts and percentages of distinct counterparty identifiers by endpoint class."""
    total_distinct_counterparties: int = Field(..., description="Denominator: total distinct counterparties observed")
    verified_internal_count: int = Field(..., description="Counterparties verified in accounts.parquet dimension")
    verified_internal_share: float = Field(..., description="Percentage of counterparties resolving to verified internal accounts")
    unresolved_account_count: int = Field(..., description="Account-formatted (ACCT_*) counterparties absent from accounts.parquet")
    unresolved_account_share: float = Field(..., description="Percentage of counterparties with unresolved account-formatted IDs")
    domestic_external_count: int = Field(..., description="Standard domestic external endpoints (CP_*)")
    domestic_external_share: float = Field(..., description="Percentage of domestic external endpoints")
    foreign_count: int = Field(..., description="Foreign endpoints (CP_FOREIGN_*)")
    foreign_share: float = Field(..., description="Percentage of foreign endpoints")
    account_formatted_match_rate: Optional[float] = Field(
        default=None,
        description="Percentage of account-formatted IDs that matched accounts dimension: verified / (verified + unresolved); null when denominator is zero"
    )


class TransactionWeightedEndpointMix(BaseModel):
    """Volume- and count-weighted transaction flow breakdown across endpoint classes."""
    total_transactions_with_counterparty: int = Field(..., description="Denominator: transactions with non-null counterparty")
    total_volume_with_counterparty: float = Field(..., description="Denominator: gross turnover amount in INR")
    internal_txn_count_share: float = Field(..., description="Share of transaction count flowing to/from verified accounts")
    internal_txn_amount_share: float = Field(..., description="Share of transaction amount flowing to/from verified accounts")
    unresolved_txn_count_share: float = Field(..., description="Share of transaction count with unresolved account endpoints")
    unresolved_txn_amount_share: float = Field(..., description="Share of transaction amount with unresolved account endpoints")
    external_txn_count_share: float = Field(..., description="Share of transaction count flowing to external merchants/endpoints")
    external_txn_amount_share: float = Field(..., description="Share of transaction amount flowing to external merchants/endpoints")


class FieldCoverageProfile(BaseModel):
    """Presence and nullness rates of critical investigative attributes."""
    pan_available: Optional[bool] = Field(
        default=None,
        description="PAN availability from account dimension (null when unrecorded; never inferred false)"
    )
    aadhaar_available: Optional[bool] = Field(
        default=None,
        description="Aadhaar availability from account dimension (null when unrecorded; never inferred false)"
    )
    mobile_update_date_available: bool
    freeze_history_available: bool
    counterparty_id_null_rate: float = Field(0.0, description="Null rate of counterparty_id in transactions")
    transaction_enrichment_coverage: float = Field(1.0, description="Join coverage of channel and mcc_code fields")


class TemporalCoverageProfile(BaseModel):
    """Observed time boundaries and span."""
    earliest_observed_txn: Optional[str]
    latest_observed_txn: Optional[str]
    observation_span_days: int


class AccountObservabilityProfile(BaseModel):
    """Full dataset relationship and field observability profile for an account."""
    account_id: str
    counterparty_resolution: CounterpartyResolutionBreakdown
    transaction_weighted_mix: TransactionWeightedEndpointMix
    field_coverage: FieldCoverageProfile
    temporal_coverage: TemporalCoverageProfile
    evidence_source_reference_rate: float = Field(
        ...,
        description="Percentage of factual evidence assertions possessing resolvable source file/table references"
    )
    dataset_snapshot: str = Field("RBIH_NFPC_PHASE2_20250630", description="Frozen dataset snapshot")
    observability_caveat: str = Field(
        default=(
            "Observability metrics quantify relationship and field resolution within this single-institution dataset extract only. "
            "They do not establish the completeness of the real-world financial network. External counterparty downstream transactions "
            "are not observable in this dataset."
        )
    )
