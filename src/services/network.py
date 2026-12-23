"""
src/services/network.py
Bounded heterogeneous network service generating Cytoscape-compliant graph representations.
Strictly respects the empirical finding:
- 75% CP_* are external endpoints
- 24% ACCT_* are intra-bank counterparties
- 1% CP_FOREIGN_* are cross-border endpoints
"""
from typing import Any, Dict, List
from src.core.config import settings
from src.data.store import account_store
from src.data.transactions import transaction_reader
from src.schemas.graph import (
    CytoscapeEdge,
    CytoscapeEdgeData,
    CytoscapeGraphResponse,
    CytoscapeNode,
    CytoscapeNodeData,
)


class NetworkService:
    """Builds bounded, Cytoscape-ready bipartite account-counterparty networks."""

    def get_account_network(self, account_id: str, max_counterparties: int = 30) -> CytoscapeGraphResponse:
        """
        Construct bounded 1-hop bipartite graph:
        Seed Account (Node) <---> Counterparty Endpoints (Nodes) via Transaction Flows (Edges).
        """
        rec = account_store.get_account_record(account_id)
        score = float(rec.get("model_score", 0.0))
        tier = str(rec.get("risk_tier", "LOW"))

        # Fetch top interacting counterparties (enforcing maximum bound)
        limit = min(max(1, max_counterparties), settings.max_graph_nodes)
        cp_records = transaction_reader.get_account_counterparties(account_id, limit=limit)

        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []

        # 1. Seed Account Node (Heterogeneous Type: ACCOUNT)
        seed_node = CytoscapeNode(
            data=CytoscapeNodeData(
                id=account_id,
                label=account_id,
                node_type="ACCOUNT",
                is_seed_account=True,
                risk_score=score,
                risk_tier=tier,
                degree=len(cp_records),
                total_inflow=round(sum(c["inflow_amount"] for c in cp_records), 2),
                total_outflow=round(sum(c["outflow_amount"] for c in cp_records), 2),
            )
        )
        nodes.append(seed_node.model_dump())

        # 2. Counterparty Nodes & Flow Edges
        edge_idx = 1
        for cp in cp_records:
            cp_id = cp["counterparty_id"]

            # Classify node type based on verified heterogeneous schema:
            # 1. ACCOUNT: verified presence in accounts.parquet dimension
            # 2. UNRESOLVED_ACCOUNT_ENDPOINT: ACCT_ format but unmapped in master ledger
            # 3. FOREIGN_COUNTERPARTY: CP_FOREIGN_ prefix
            # 4. EXTERNAL_COUNTERPARTY: standard non-account domestic merchant/party (CP_)
            if cp_id.startswith("CP_FOREIGN_"):
                node_type = "FOREIGN_COUNTERPARTY"
                cp_score = None
                cp_tier = None
            elif cp_id.startswith("ACCT_"):
                if account_store.has_account(cp_id):
                    node_type = "ACCOUNT"
                    try:
                        cp_rec = account_store.get_account_record(cp_id)
                        cp_score = float(cp_rec.get("model_score", 0.0))
                        cp_tier = str(cp_rec.get("risk_tier", "LOW"))
                    except Exception:
                        cp_score = None
                        cp_tier = None
                else:
                    node_type = "UNRESOLVED_ACCOUNT_ENDPOINT"
                    cp_score = None
                    cp_tier = None
            else:
                node_type = "EXTERNAL_COUNTERPARTY"
                cp_score = None
                cp_tier = None

            # Counterparty Node
            cp_node = CytoscapeNode(
                data=CytoscapeNodeData(
                    id=cp_id,
                    label=cp_id,
                    node_type=node_type,
                    is_seed_account=False,
                    risk_score=cp_score,
                    risk_tier=cp_tier,
                    degree=1,
                    total_inflow=cp["inflow_amount"],
                    total_outflow=cp["outflow_amount"],
                )
            )
            nodes.append(cp_node.model_dump())

            # Edge representation
            if cp["inflow_amount"] >= cp["outflow_amount"]:
                source_id = cp_id
                target_id = account_id
                direction = "inflow"
            else:
                source_id = account_id
                target_id = cp_id
                direction = "outflow"

            edge = CytoscapeEdge(
                data=CytoscapeEdgeData(
                    id=f"edge_{edge_idx}",
                    source=source_id,
                    target=target_id,
                    transaction_count=cp["transaction_count"],
                    total_amount=cp["total_volume"],
                    primary_channel=cp["primary_channel"],
                    direction=direction,
                )
            )
            edges.append(edge.model_dump())
            edge_idx += 1

        return CytoscapeGraphResponse(
            seed_account_id=account_id,
            node_count=len(nodes),
            edge_count=len(edges),
            elements={"nodes": nodes, "edges": edges},
            graph_semantics="heterogeneous_typed_bipartite_network"
        )


network_service = NetworkService()
