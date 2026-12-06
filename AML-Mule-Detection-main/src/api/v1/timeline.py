"""
src/api/v1/timeline.py
FastAPI router for transaction timelines and candidate burst window intervals.
"""
from fastapi import APIRouter, HTTPException, Query, status
from src.core.exceptions import AccountNotFoundError
from src.schemas.timeline import TimelineResponse
from src.services.timeline import timeline_service

router = APIRouter(prefix="/accounts", tags=["Temporal Timelines"])


@router.get(
    "/{account_id}/timeline",
    response_model=TimelineResponse,
    summary="Get Account Transaction Timeline",
    description="Retrieve daily or weekly credit/debit aggregates and proposed candidate anomaly windows."
)
def get_account_timeline(
    account_id: str,
    frequency: str = Query(default="daily", description="Aggregation granularity: daily or weekly")
) -> TimelineResponse:
    return timeline_service.get_account_timeline(account_id, frequency=frequency)

