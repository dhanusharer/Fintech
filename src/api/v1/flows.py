"""
src/api/v1/flows.py
Workstream 2 — Money Flow Tracing Engine API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, Query, Request

from src.core.config import settings
from src.core.rate_limit import limiter
from src.schemas.money_flow import MoneyFlowTraceResponse
from src.services.money_flow import money_flow_service

router = APIRouter(tags=["Money Flow Tracing (Phase 3)"])


@router.get(
    "/accounts/{account_id}/money-flows",
    response_model=MoneyFlowTraceResponse,
    summary="Trace Multi-Hop Observed & Compatible Money Flows",
    description="Reconstructs chronological transaction chains with fungibility-aware attribution classification and reconciliation totals.",
)
@limiter.limit(settings.rate_limit_heavy_per_minute)
def get_account_money_flows(
    request: Request,
    account_id: str,
    direction: str = Query(default="both", pattern=r"^(both|outbound|inbound)$"),
    max_hops: int = Query(default=3, ge=1, le=3),
    window_hours: int = Query(default=72, ge=1, le=720),
    min_amount: float = Query(default=1000.0, ge=0.0),
):
    return money_flow_service.trace_account_flows(
        account_id=account_id,
        direction=direction,
        max_hops=max_hops,
        window_hours=window_hours,
        min_amount=min_amount,
    )
