"""
src/api/v1/network.py
FastAPI router for bounded Cytoscape-compatible account-counterparty networks.
"""
from fastapi import APIRouter, HTTPException, Query, status
from src.core.exceptions import AccountNotFoundError
from src.schemas.graph import CytoscapeGraphResponse
from src.services.network import network_service

router = APIRouter(prefix="/accounts", tags=["Network Intelligence"])


@router.get(
    "/{account_id}/network",
    response_model=CytoscapeGraphResponse,
    summary="Get Bounded Account-Counterparty Graph",
    description="Retrieve 1-hop Cytoscape.js network payload with external counterparty nodes and fund flows."
)
def get_account_network(
    account_id: str,
    max_counterparties: int = Query(default=30, ge=1, le=50, description="Max counterparty nodes to return")
) -> CytoscapeGraphResponse:
    return network_service.get_account_network(account_id, max_counterparties=max_counterparties)

