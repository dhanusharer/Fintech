"""
src/api/v1/entities.py
Workstream 3 — Counterparty Identity Resolution API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.core.auth import AuthenticatedUser, UserRole, require_roles
from src.db.session import get_db
from src.schemas.entity_resolution import (
    AccountEntityResolutionResponse,
    EntityVerificationRequest,
    ManualEntityVerification,
)
from src.services.entity_resolution import entity_resolution_service

router = APIRouter(tags=["Counterparty Resolution (Phase 3)"])


@router.get(
    "/accounts/{account_id}/counterparties/resolution",
    response_model=AccountEntityResolutionResponse,
    summary="Resolve & Classify Account Counterparties",
    description="Returns uncertainty-aware counterparty classifications, shared endpoint signals, identity conflicts, and manual verification status.",
)
def get_account_counterparty_resolution(
    account_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return entity_resolution_service.resolve_account_counterparties(account_id=account_id, db=db, limit=limit)


@router.post(
    "/entities/{counterparty_id}/verify-link",
    response_model=ManualEntityVerification,
    status_code=201,
    summary="Record Human Counterparty Verification (Investigator / Supervisor)",
)
def verify_counterparty_entity(
    counterparty_id: str,
    payload: EntityVerificationRequest,
    actor: AuthenticatedUser = Depends(require_roles(UserRole.INVESTIGATOR, UserRole.SUPERVISOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    return entity_resolution_service.record_manual_verification(
        db,
        counterparty_id=counterparty_id,
        payload=payload,
        actor_id=actor.user_id,
        actor_role=actor.role.value,
    )
