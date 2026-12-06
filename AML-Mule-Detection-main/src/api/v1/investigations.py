"""
src/api/v1/investigations.py
Stages 3D & 3E API endpoints:
- GET /api/v1/accounts/{account_id}/investigation-package
- GET /api/v1/investigations/queue
- GET /api/v1/policy
"""
from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from src.core.config import settings
from src.core.rate_limit import limiter
from src.core.risk_policy import risk_policy
from src.db.session import get_db
from src.schemas.investigation import (
    InvestigationPackageResponse,
    LivePolicyResponse,
    PrioritizedQueueResponse,
)
from src.services.investigation_package import investigation_package_service
from src.services.prioritization import prioritization_service

router = APIRouter(tags=["Investigation Package & Prioritization (Phase 3)"])


@router.get(
    "/accounts/{account_id}/investigation-package",
    response_model=InvestigationPackageResponse,
    summary="Assemble Complete Evidence-to-Decision Investigation Package",
)
@limiter.limit(settings.rate_limit_heavy_per_minute)
def get_account_investigation_package(
    request: Request,
    account_id: str,
    db: Session = Depends(get_db),
):
    return investigation_package_service.build_package(account_id=account_id, db=db)


@router.get(
    "/investigations/queue",
    response_model=PrioritizedQueueResponse,
    summary="Multi-Dimensional Prioritized Investigation Queue",
)
def get_investigation_queue(
    priority_tier: Optional[str] = Query(default=None),
    risk_tier: Optional[str] = Query(default=None),
    split: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
):
    return prioritization_service.get_prioritized_queue(
        db=db,
        priority_tier=priority_tier,
        risk_tier=risk_tier,
        split=split,
        search=search,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/policy",
    response_model=LivePolicyResponse,
    summary="Live Risk & Prioritization Policy Configuration",
)
def get_live_policy():
    return LivePolicyResponse(
        risk_policy={
            "version": risk_policy.version,
            "calibrated": risk_policy.is_calibrated,
            "scoring_model_version": risk_policy.model_version,
            "thresholds": risk_policy.thresholds,
            "rules": risk_policy.rules,
        },
        prioritization_policy=prioritization_service.load_policy(),
    )
