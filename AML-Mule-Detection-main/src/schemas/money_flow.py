"""
src/schemas/money_flow.py
Workstream 2 — Money Flow Tracing Engine Pydantic contracts.
Strictly separates OBSERVED_PATH, AMOUNT_COMPATIBLE_PATH, ESTIMATED_FLOW, and AMBIGUOUS_FLOW
with fungibility disclosures and full source transaction ID references.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class MoneyFlowHop(BaseModel):
    hop_index: int
    source_id: str
    target_id: str
    source_classification: str
    target_classification: str
    txn_count: int
    gross_amount: float
    negative_postings_count: int = 0
    first_ts: str
    last_ts: str
    supporting_txn_ids: List[str] = Field(default_factory=list)
    channel: Optional[str] = None
    downstream_observable: bool = True


class TracedMoneyFlowPath(BaseModel):
    path_id: str
    direction: str  # outbound | inbound
    attribution_status: str  # OBSERVED_PATH | AMOUNT_COMPATIBLE_PATH | ESTIMATED_FLOW | AMBIGUOUS_FLOW
    hop_count: int
    path_nodes: List[str]
    hops: List[MoneyFlowHop]
    path_min_amount: float
    estimated_flow_share_pct: Optional[float] = None
    time_span_hours: float
    fungibility_note: str
    terminal_visibility_gap: Optional[str] = None


class FlowReconciliationSummary(BaseModel):
    window_hours: int
    min_amount_filter: float
    total_gross_inflow: float
    total_gross_outflow: float
    net_flow: float
    negative_postings_isolated_count: int
    traced_outbound_volume: float
    observed_internal_volume: float
    external_or_unresolved_terminal_volume: float
    reconciliation_ratio: float


class MoneyFlowTraceResponse(BaseModel):
    seed_account_id: str
    direction: str
    max_hops: int
    window_hours: int
    min_amount: float
    index_available: bool = True
    reconciliation: FlowReconciliationSummary
    attribution_counts: Dict[str, int] = Field(default_factory=dict)
    paths: List[TracedMoneyFlowPath] = Field(default_factory=list)
    fungibility_disclaimer: str = (
        "Money is fungible inside commingled accounts: AMOUNT_COMPATIBLE_PATH and ESTIMATED_FLOW "
        "indicate temporal/amount consistency rather than cryptographic provenance of specific rupee units."
    )
