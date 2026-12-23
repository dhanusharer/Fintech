"""
src/schemas/graph_v3.py
Phase 3 Multi-Hop Graph Intelligence contracts (Workstream 1).
Preserves source transaction references, negative-posting separation, and visibility limits.
"""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class GraphNodeDetail(BaseModel):
    id: str
    label: str
    node_type: str
    resolution_status: str
    is_seed_account: bool = False
    risk_score: Optional[float] = None
    risk_tier: Optional[str] = None
    degree: int = 0
    in_degree: int = 0
    out_degree: int = 0
    total_inflow: float = 0.0
    total_outflow: float = 0.0
    pagerank: float = 0.0
    betweenness_centrality: float = 0.0
    community_id: Optional[int] = None
    linked_account_count: Optional[int] = None


class GraphEdgeDetail(BaseModel):
    id: str
    source: str
    target: str
    account_id: str
    counterparty_id: str
    txn_type: str
    resolution_status: str
    gross_txn_count: int
    gross_amount: float
    negative_txn_count: int = 0
    negative_amount_sum: float = 0.0
    first_ts: str
    last_ts: str
    first_txn_id: str
    last_txn_id: str
    primary_channel: Optional[str] = None
    distinct_channels: int = 1


class GraphCommunitySummary(BaseModel):
    community_id: int
    size: int
    internal_accounts_count: int
    high_risk_accounts_count: int
    sample_nodes: List[str] = Field(default_factory=list)


class SharedCounterpartyLink(BaseModel):
    counterparty_id: str
    resolution_status: str
    total_linked_accounts: int
    seed_gross_amount: float
    seed_txn_count: int
    linked_sample_accounts: List[str] = Field(default_factory=list)
    linked_high_risk_count: int = 0


class GraphCyclePattern(BaseModel):
    length: int
    nodes: List[str]
    min_edge_amount: float


class GraphAnalyticsSummary(BaseModel):
    seed_pagerank: float = 0.0
    seed_betweenness: float = 0.0
    seed_degree_centrality: float = 0.0
    seed_inflow_hhi: float = 0.0
    seed_outflow_hhi: float = 0.0
    fan_in_count: int = 0
    fan_out_count: int = 0
    fan_out_in_ratio: float = 0.0
    weakly_connected_components: int = 0
    community_count: int = 0
    communities: List[GraphCommunitySummary] = Field(default_factory=list)
    detected_cycles: List[GraphCyclePattern] = Field(default_factory=list)
    shared_counterparties: List[SharedCounterpartyLink] = Field(default_factory=list)


class GraphIntelligenceResponse(BaseModel):
    seed_account_id: str
    hops_requested: int
    max_nodes: int
    start_ts: Optional[str] = None
    end_ts: Optional[str] = None
    index_available: bool = True
    index_version: str = "graph_v1.0"
    node_count: int
    edge_count: int
    nodes: List[GraphNodeDetail] = Field(default_factory=list)
    edges: List[GraphEdgeDetail] = Field(default_factory=list)
    analytics: GraphAnalyticsSummary
    visibility_caveats: List[str] = Field(default_factory=list)
