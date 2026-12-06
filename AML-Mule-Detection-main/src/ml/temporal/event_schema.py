"""
src/ml/temporal/event_schema.py
Canonical, PII-free, label-free temporal event schema and sequence contracts for Phase 2A.
Preserves verified Phase 1 transaction direction and negative-posting semantics,
while strictly decoupling optional transactions_additional enrichment.
"""
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from src.ml.motifs.contracts import CoverageStatus, NegativePostingClass


EVENT_SCHEMA_VERSION = "event_v1.0"
ENRICHMENT_SCHEMA_VERSION = "enrichment_v1.0"
DEFAULT_MAX_SEQ_LEN = 256
DEFAULT_CHUNK_STRIDE = 192

# Forbidden fields that must never appear inside model event tensors or encoded metadata.
FORBIDDEN_EVENT_MODEL_FIELDS = frozenset({
    "is_mule",
    "mule_flag_date",
    "alert_reason",
    "flagged_by_branch",
    "freeze_date",
    "unfreeze_date",
    "account_status",
    "account_id",
    "customer_id",
    "name",
    "masked_name",
    "phone_number",
    "masked_phone",
    "address",
    "masked_address",
    "date_of_birth",
    "pan_available",
    "aadhaar_available",
    "latitude",
    "longitude",
    "ip_address",
})

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
MISSING_TOKEN = "<MISSING>"
PAD_ID = 0
UNK_ID = 1
MISSING_ID = 2


class CounterpartyTypeClass(str, Enum):
    MISSING = "MISSING"
    INTERNAL_ACCOUNT = "INTERNAL_ACCOUNT"
    EXTERNAL_COUNTERPARTY = "EXTERNAL_COUNTERPARTY"
    SYSTEM = "SYSTEM"
    OTHER = "OTHER"


# Closed vocabulary for flow_class preserving Phase 1 NegativePostingClass semantics.
FLOW_CLASS_VOCAB: Dict[str, int] = {
    PAD_TOKEN: PAD_ID,
    UNK_TOKEN: UNK_ID,
    NegativePostingClass.POSITIVE_INFLOW.value: 2,
    NegativePostingClass.POSITIVE_OUTFLOW.value: 3,
    NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value: 4,
    NegativePostingClass.AMBIGUOUS_DIRECTION.value: 5,
    NegativePostingClass.ZERO_OR_INVALID.value: 6,
}

# Closed vocabulary for txn_type so unrecognized values map explicitly to <UNK> (1).
TXN_TYPE_VOCAB: Dict[str, int] = {
    PAD_TOKEN: PAD_ID,
    UNK_TOKEN: UNK_ID,
    MISSING_TOKEN: MISSING_ID,
    "C": 3,
    "D": 4,
}

COUNTERPARTY_TYPE_VOCAB: Dict[str, int] = {
    PAD_TOKEN: PAD_ID,
    UNK_TOKEN: UNK_ID,
    CounterpartyTypeClass.MISSING.value: MISSING_ID,
    CounterpartyTypeClass.INTERNAL_ACCOUNT.value: 3,
    CounterpartyTypeClass.EXTERNAL_COUNTERPARTY.value: 4,
    CounterpartyTypeClass.SYSTEM.value: 5,
    CounterpartyTypeClass.OTHER.value: 6,
}

# Continuous primary columns: first 7 are unbounded/log-scaled magnitudes fitted fold-locally;
# remaining 12 are bounded cyclic [-1, 1] or semantic binary indicators {0.0, 1.0}.
CORE_SCALABLE_NUMERIC_COLS: Tuple[str, ...] = (
    "log1p_abs_amount",
    "signed_log1p_amount",
    "delta_t_log1p_sec",
    "delta_t_hours_clipped",
    "delta_since_last_inflow_log1p",
    "delta_since_last_outflow_log1p",
    "elapsed_since_window_start_log1p",
)

CORE_BOUNDED_NUMERIC_COLS: Tuple[str, ...] = (
    "is_first_event",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "has_prior_inflow",
    "has_prior_outflow",
    "is_negative_posting",
    "is_zero_or_invalid_amount",
    "counterparty_available",
    "is_system_counterparty",
)

CORE_NUMERIC_COLS: Tuple[str, ...] = CORE_SCALABLE_NUMERIC_COLS + CORE_BOUNDED_NUMERIC_COLS

CORE_CATEGORICAL_COLS: Tuple[str, ...] = (
    "flow_class",
    "txn_type",
    "channel",
    "mcc_code",
    "counterparty_type",
)

# Optional enrichment columns (strictly separated; never required for primary sequence validity).
ENRICHMENT_SCALABLE_NUMERIC_COLS: Tuple[str, ...] = (
    "signed_log1p_balance_after",
)

ENRICHMENT_BOUNDED_NUMERIC_COLS: Tuple[str, ...] = (
    "enrichment_row_available",
    "balance_available",
    "geo_available",
    "ip_available",
    "atm_deposit_available",
)

ENRICHMENT_NUMERIC_COLS: Tuple[str, ...] = (
    ENRICHMENT_SCALABLE_NUMERIC_COLS + ENRICHMENT_BOUNDED_NUMERIC_COLS
)

ENRICHMENT_CATEGORICAL_COLS: Tuple[str, ...] = (
    "part_transaction_type",
    "transaction_sub_type",
    "atm_deposit_channel_code",
)


def classify_counterparty_type(
    cp_clean: Optional[str],
    is_system_counterparty: bool = False,
) -> str:
    """Classify sanitized counterparty identifier without storing raw IDs in features."""
    if cp_clean is None or str(cp_clean).strip() == "":
        return CounterpartyTypeClass.MISSING.value
    if is_system_counterparty:
        return CounterpartyTypeClass.SYSTEM.value
    s = str(cp_clean).strip().upper()
    if s.startswith("ACCT_"):
        return CounterpartyTypeClass.INTERNAL_ACCOUNT.value
    if s.startswith("CP_"):
        return CounterpartyTypeClass.EXTERNAL_COUNTERPARTY.value
    return CounterpartyTypeClass.OTHER.value


class EventFeatureSpec(BaseModel):
    """Describes exact deterministic ordering and dimensions of encoded event features."""

    schema_version: str = EVENT_SCHEMA_VERSION
    enrichment_schema_version: str = ENRICHMENT_SCHEMA_VERSION
    include_enrichment: bool = False
    core_numeric_cols: List[str] = Field(default_factory=lambda: list(CORE_NUMERIC_COLS))
    core_scalable_numeric_cols: List[str] = Field(
        default_factory=lambda: list(CORE_SCALABLE_NUMERIC_COLS)
    )
    core_categorical_cols: List[str] = Field(default_factory=lambda: list(CORE_CATEGORICAL_COLS))
    enrichment_numeric_cols: List[str] = Field(default_factory=lambda: list(ENRICHMENT_NUMERIC_COLS))
    enrichment_categorical_cols: List[str] = Field(
        default_factory=lambda: list(ENRICHMENT_CATEGORICAL_COLS)
    )
    fourier_num_bands: int = 0

    @property
    def numeric_dim(self) -> int:
        base = len(self.core_numeric_cols) + (2 * self.fourier_num_bands)
        if self.include_enrichment:
            base += len(self.enrichment_numeric_cols)
        return base

    @property
    def categorical_dim(self) -> int:
        base = len(self.core_categorical_cols)
        if self.include_enrichment:
            base += len(self.enrichment_categorical_cols)
        return base


class SequenceCoverageMetadata(BaseModel):
    """Explicit non-silent accounting of event retention, censoring, and chunking coverage."""

    account_id: str
    observation_cutoff: str
    dataset_history_start: str
    coverage_status: CoverageStatus = CoverageStatus.COMPLETE
    left_censored: bool = False
    account_opening_date: Optional[str] = None
    original_event_count: int = 0
    events_retained: int = 0
    events_excluded: int = 0
    post_cutoff_excluded: int = 0
    duplicate_ids_removed: int = 0
    negative_postings_count: int = 0
    ambiguous_direction_count: int = 0
    missing_counterparty_count: int = 0
    system_counterparty_count: int = 0
    num_chunks: int = 0
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    stride: int = DEFAULT_CHUNK_STRIDE
    windowing_strategy: str = "FULL_OVERLAPPING_CHUNKS"
    historical_coverage_ratio: float = 1.0
    history_truncated: bool = False
    truncation_reason: Optional[str] = None
    partitions_examined: List[str] = Field(default_factory=list)
    partitions_with_rows: List[str] = Field(default_factory=list)
    failed_partitions: List[str] = Field(default_factory=list)
    additional_enrichment_available: Optional[bool] = None
    enrichment_rows_matched: int = 0
    earliest_observed_ts: Optional[str] = None
    latest_observed_ts: Optional[str] = None
    observed_span_days: int = 0


class AccountSequenceChunkRef(BaseModel):
    """Metadata describing one fixed-cap chronological chunk from an account history."""

    chunk_id: str
    account_id: str
    customer_id: Optional[str] = None
    fold_id: Optional[int] = None
    split_membership: str = "unassigned"
    chunk_index: int
    total_chunks_for_account: int
    start_event_index: int
    end_event_index_excl: int
    valid_length: int
    max_seq_len: int
    chunk_start_ts: Optional[str] = None
    chunk_end_ts: Optional[str] = None
    has_negative_posting: bool = False
    has_ambiguous_direction: bool = False
    enrichment_coverage_ratio: float = 0.0
