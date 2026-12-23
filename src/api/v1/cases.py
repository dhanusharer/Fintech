"""
src/api/v1/cases.py
Stage 3F — Persistent Case Management & Reproducible Decision Replay REST API.
Strictly enforces authenticated identity propagation, RBAC, and append-only notes/audit.
"""
from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.core.auth import AuthenticatedUser, UserRole, require_roles
from src.db.session import get_db
from src.schemas.cases import (
    CaseAuditTrailResponse,
    CaseCreateRequest,
    CaseDetailResponse,
    CaseListResponse,
    CaseNoteCreateRequest,
    CaseNoteResponse,
    CaseUpdateRequest,
    CaseVerificationTaskResponse,
    ReplaySnapshotResponse,
    ReplayVerificationResponse,
    VerificationTaskUpdateRequest,
)
from src.services.case_management import case_management_service

router = APIRouter(prefix="/cases", tags=["Case Management & Decision Replay (Phase 3)"])

_ANY_AUTH_STAFF = require_roles(UserRole.INVESTIGATOR, UserRole.SUPERVISOR, UserRole.ADMIN)


@router.post("", response_model=CaseDetailResponse, status_code=201, summary="Create Persistent Investigation Case")
def create_case(
    payload: CaseCreateRequest,
    actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.create_case(db, payload=payload, actor=actor)


@router.get("", response_model=CaseListResponse, summary="List Investigation Cases")
def list_cases(
    case_status: Optional[str] = Query(default=None),
    priority_tier: Optional[str] = Query(default=None),
    assigned_to: Optional[str] = Query(default=None),
    account_id: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    _actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.list_cases(
        db,
        case_status=case_status,
        priority_tier=priority_tier,
        assigned_to=assigned_to,
        account_id=account_id,
        page=page,
        page_size=page_size,
    )


@router.get("/{case_id}", response_model=CaseDetailResponse, summary="Get Case Detail, Notes, Tasks & Replay Snapshots")
def get_case_detail(
    case_id: str,
    _actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.get_case_detail(db, case_id=case_id)


@router.patch("/{case_id}", response_model=CaseDetailResponse, summary="Update Case Status, Assignee, Priority, or Disposition")
def update_case(
    case_id: str,
    payload: CaseUpdateRequest,
    actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.update_case(db, case_id=case_id, payload=payload, actor=actor)


@router.post("/{case_id}/notes", response_model=CaseNoteResponse, status_code=201, summary="Append Immutable Investigation Note")
def add_case_note(
    case_id: str,
    payload: CaseNoteCreateRequest,
    actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.add_note(db, case_id=case_id, payload=payload, actor=actor)


@router.patch("/{case_id}/tasks/{action_id}", response_model=CaseVerificationTaskResponse, summary="Update Case Verification Action Status")
def update_case_verification_task(
    case_id: str,
    action_id: str,
    payload: VerificationTaskUpdateRequest,
    actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.update_verification_task(db, case_id=case_id, action_id=action_id, payload=payload, actor=actor)


@router.get("/{case_id}/audit", response_model=CaseAuditTrailResponse, summary="Get Append-Only Case Audit Chain")
def get_case_audit(
    case_id: str,
    _actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.get_case_audit(db, case_id=case_id)


@router.get("/{case_id}/replay-verify", response_model=ReplayVerificationResponse, summary="Verify Stored Case Decision Replay Against Live Environment")
def verify_case_replay(
    case_id: str,
    _actor: AuthenticatedUser = Depends(_ANY_AUTH_STAFF),
    db: Session = Depends(get_db),
):
    return case_management_service.verify_case_replay(db, case_id=case_id)
