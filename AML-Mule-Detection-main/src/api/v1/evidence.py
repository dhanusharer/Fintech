"""
src/api/v1/evidence.py
FastAPI router for verifiable investigative indicators and evidence reports.
"""
from fastapi import APIRouter, HTTPException, status
from src.core.exceptions import AccountNotFoundError
from src.schemas.evidence import EvidenceReport
from src.services.evidence import evidence_service

router = APIRouter(prefix="/accounts", tags=["Evidence & Indicators"])


@router.get(
    "/{account_id}/evidence",
    response_model=EvidenceReport,
    summary="Get Investigative Evidence Report",
    description="Retrieve verifiable AML indicators (structuring, pass-through, dormancy) with provenance."
)
def get_account_evidence(account_id: str) -> EvidenceReport:
    return evidence_service.generate_evidence_report(account_id)

