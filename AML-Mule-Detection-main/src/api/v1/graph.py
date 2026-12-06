"""
src/api/v1/graph.py
Phase 3 Multi-Hop Graph Intelligence endpoints (/api/v1/accounts/{account_id}/graph-intelligence, etc.).
Preserves legacy /api/v1/accounts/{account_id}/network untouched.
"""
from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Query, Request

from src.core.rate_limit import limiter
from src.core.config import settings
from src.schemas.graph_v3 import GraphIntelligenceResponse, SharedCounterpartyLink
from src.services.graph_intelligence import graph_intelligence_service

router = APIRouter(tags=["Graph Intelligence (Phase 3)"])


@router.get(
    "/accounts/{account_id}/graph-intelligence",
    response_model=GraphIntelligenceResponse,
    summary="Multi-Hop Graph Intelligence & Community Analytics",
    description="Extracts a bounded k-hop directed temporal transaction graph with NetworkX centrality, Louvain communities, cycle detection, and shared counterparties.",
)
@limiter.limit(settings.rate_limit_heavy_per_minute)
def get_account_graph_intelligence(
    request: Request,
    account_id: str,
    hops: int = Query(default=2, ge=1, le=3),
    max_nodes: int = Query(default=120, ge=10, le=400),
    start_ts: Optional[str] = Query(default=None),
    end_ts: Optional[str] = Query(default=None),
):
    return graph_intelligence_service.analyze_account_graph(
        account_id=account_id,
        hops=hops,
        max_nodes=max_nodes,
        start_ts=start_ts,
        end_ts=end_ts,
    )


@router.get(
    "/graph/shared-clusters/{account_id}",
    response_model=list[SharedCounterpartyLink],
    summary="Cross-Account Shared Counterparty Clusters",
    description="Identifies external or internal counterparties linking the target account to other accounts.",
)
def get_shared_counterparty_clusters(account_id: str):
    res = graph_intelligence_service.analyze_account_graph(account_id=account_id, hops=1, max_nodes=80)
    return res.analytics.shared_counterparties
