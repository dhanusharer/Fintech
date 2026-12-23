"""
src/schemas/graph.py
Cytoscape-compatible Pydantic models for Bipartite Account-Counterparty network graphs.
Empirically separates internal account counterparties, external merchants, and foreign endpoints.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CytoscapeNodeData(BaseModel):
    """Data payload for a Cytoscape graph node."""
    id: str = Field(description="Unique node identifier")
    label: str = Field(description="Display label")
    node_type: str = Field(
        description="Heterogeneous typed node: 'ACCOUNT', 'EXTERNAL_COUNTERPARTY', 'FOREIGN_COUNTERPARTY', or 'UNRESOLVED_ACCOUNT_ENDPOINT'"
    )
    is_seed_account: bool = Field(default=False, description="Whether this is the target investigated account")
    risk_score: Optional[float] = Field(default=None, description="Risk score (verified accounts only)")
    risk_tier: Optional[str] = Field(default=None, description="Risk tier (verified accounts only)")
    degree: int = Field(default=0, description="Connected edge count")
    total_inflow: float = Field(default=0.0, description="Total funds received from this node")
    total_outflow: float = Field(default=0.0, description="Total funds sent to this node")


class CytoscapeNode(BaseModel):
    """Cytoscape element wrapper for a node."""
    data: CytoscapeNodeData
    group: str = "nodes"


class CytoscapeEdgeData(BaseModel):
    """Data payload for a Cytoscape graph edge."""
    id: str = Field(description="Unique edge identifier")
    source: str = Field(description="Source node ID")
    target: str = Field(description="Target node ID")
    transaction_count: int = Field(description="Number of transactions between these nodes")
    total_amount: float = Field(description="Aggregate transaction volume in INR")
    primary_channel: Optional[str] = Field(default=None, description="Most frequent channel (UPI, IMPS, ATM)")
    direction: str = Field(description="'inflow' (CP -> Account) or 'outflow' (Account -> CP)")


class CytoscapeEdge(BaseModel):
    """Cytoscape element wrapper for an edge."""
    data: CytoscapeEdgeData
    group: str = "edges"


class CytoscapeGraphResponse(BaseModel):
    """Bounded, Cytoscape.js-ready graph representation."""
    seed_account_id: str = Field(description="Investigated account ID")
    node_count: int = Field(description="Total nodes in bounded subgraph")
    edge_count: int = Field(description="Total edges in bounded subgraph")
    elements: Dict[str, List[Any]] = Field(
        description="Cytoscape elements dictionary containing 'nodes' and 'edges'"
    )
    graph_semantics: str = Field(
        default="heterogeneous_typed_bipartite_network",
        description="Heterogeneous typed node representation: verified ACCOUNT, UNRESOLVED_ACCOUNT_ENDPOINT, EXTERNAL_COUNTERPARTY, FOREIGN_COUNTERPARTY"
    )
    fund_tracing_limitations: str = Field(
        default=(
            "Multi-hop fund tracing is strictly bounded: downstream transactions for external "
            "counterparties (CP_*) are unobservable in the bank ledger."
        ),
        description="Explicit limitation on network graph interpretation"
    )
