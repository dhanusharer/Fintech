"""
src/api/v1/risk.py
FastAPI router for account risk assessment and model scoring details.
"""
from fastapi import APIRouter, HTTPException, status
from src.core.exceptions import AccountNotFoundError
from src.schemas.risk import RiskAssessment
from src.services.triage import triage_service

router = APIRouter(prefix="/accounts", tags=["Risk Assessment"])


@router.get(
    "/{account_id}/risk",
    response_model=RiskAssessment,
    summary="Get Account Risk Assessment",
    description="Retrieve model score, risk tier, policy metadata, and top explanatory factors."
)
def get_account_risk(account_id: str) -> RiskAssessment:
    return triage_service.get_risk_assessment(account_id)

