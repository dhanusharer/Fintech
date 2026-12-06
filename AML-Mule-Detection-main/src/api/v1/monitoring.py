"""
src/api/v1/monitoring.py
Workstream 9 (Stage 3I) — Model Monitoring, Drift Observatory & Alerts endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.core.auth import AuthenticatedUser, UserRole, require_roles
from src.db.session import get_db
from src.schemas.monitoring import MonitoringAlertItem, MonitoringObservatoryResponse
from src.services.monitoring import compute_drift_baseline, monitoring_service

router = APIRouter(prefix="/monitoring", tags=["Model Monitoring & Drift (Phase 3)"])


@router.get(
    "/summary",
    response_model=MonitoringObservatoryResponse,
    summary="Get Multi-Dimension Model Monitoring & Drift Observatory",
)
def get_monitoring_summary(db: Session = Depends(get_db)):
    return monitoring_service.get_observatory_summary(db=db)


@router.post(
    "/recompute",
    response_model=MonitoringObservatoryResponse,
    summary="Recompute Drift Baseline & Sync Alerts (Supervisor / Admin)",
)
def recompute_monitoring_baseline(
    _actor: AuthenticatedUser = Depends(require_roles(UserRole.SUPERVISOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    compute_drift_baseline(db=db)
    return monitoring_service.get_observatory_summary(db=db)


@router.post(
    "/alerts/{alert_id}/acknowledge",
    response_model=MonitoringAlertItem,
    summary="Acknowledge Drift Alert (Supervisor / Admin)",
)
def acknowledge_monitoring_alert(
    alert_id: str,
    actor: AuthenticatedUser = Depends(require_roles(UserRole.SUPERVISOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    return monitoring_service.acknowledge_alert(
        db,
        alert_id=alert_id,
        actor_id=actor.user_id,
        actor_role=actor.role.value,
    )
