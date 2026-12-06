"""
src/services/case_management.py
Workstream 8 — Persistent Case Management & Reproducible Decision Replay Engine.
Enforces state-machine transitions, RBAC checks, append-only notes & audit hash chaining,
and full Decision Replay snapshot capture + live verification.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import platform
from typing import Any, Dict, List, Optional
import uuid
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from src.core.audit import record_audit_event, verify_audit_chain
from src.core.auth import AuthenticatedUser, UserRole
from src.core.config import settings
from src.core.exceptions import AccountNotFoundError
from src.core.risk_policy import risk_policy
from src.data.store import account_store
from src.db.models import (
    AuditEventRecord,
    CaseNoteRecord,
    CaseRecord,
    CaseVerificationTaskRecord,
    DecisionReplaySnapshotRecord,
    UserRecord,
)
from src.schemas.cases import (
    AuditEventItem,
    CaseAuditTrailResponse,
    CaseCreateRequest,
    CaseDetailResponse,
    CaseDisposition,
    CaseListResponse,
    CaseNoteCreateRequest,
    CaseNoteResponse,
    CaseStatus,
    CaseSummaryResponse,
    CaseUpdateRequest,
    CaseVerificationTaskResponse,
    ReplaySnapshotResponse,
    ReplayVerificationResponse,
    VerificationTaskUpdateRequest,
)
from src.services.evidence_ledger import evidence_ledger_service
from src.services.replay import replay_service
from src.services.verification import verification_service

_ALLOWED_TRANSITIONS = {
    CaseStatus.NEW: {CaseStatus.UNDER_REVIEW, CaseStatus.VERIFICATION_REQUIRED, CaseStatus.CLOSED},
    CaseStatus.UNDER_REVIEW: {CaseStatus.VERIFICATION_REQUIRED, CaseStatus.ESCALATED, CaseStatus.CLOSED},
    CaseStatus.VERIFICATION_REQUIRED: {CaseStatus.UNDER_REVIEW, CaseStatus.ESCALATED, CaseStatus.CLOSED},
    CaseStatus.ESCALATED: {CaseStatus.CLOSED},
    CaseStatus.CLOSED: {CaseStatus.REOPENED},
    CaseStatus.REOPENED: {CaseStatus.UNDER_REVIEW, CaseStatus.VERIFICATION_REQUIRED, CaseStatus.ESCALATED, CaseStatus.CLOSED},
}


class CaseManagementService:
    """Service layer for persistent, auditable investigation cases and replay snapshots."""

    def _to_summary(self, row: CaseRecord) -> CaseSummaryResponse:
        return CaseSummaryResponse(
            case_id=row.case_id,
            account_id=row.account_id,
            case_status=CaseStatus(row.case_status),
            disposition=CaseDisposition(row.disposition) if row.disposition else None,
            priority_tier=row.priority_tier,
            assigned_to=row.assigned_to,
            created_by=row.created_by,
            policy_version=row.policy_version,
            model_version=row.model_version,
            risk_score_snapshot=row.risk_score_snapshot,
            summary=row.summary,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    def _to_snapshot(self, s: DecisionReplaySnapshotRecord) -> ReplaySnapshotResponse:
        return ReplaySnapshotResponse(
            snapshot_id=s.snapshot_id,
            case_id=s.case_id,
            account_id=s.account_id,
            created_by=s.created_by,
            model_version=s.model_version,
            model_artifact_hashes=json.loads(s.model_artifact_hashes_json),
            input_features_hash=s.input_features_hash,
            dataset_snapshot_id=s.dataset_snapshot_id,
            temporal_cutoff=s.temporal_cutoff,
            preprocessing_version=s.preprocessing_version,
            policy_version=s.policy_version,
            evidence_summary=json.loads(s.evidence_manifest_json),
            actions_snapshot=json.loads(s.actions_snapshot_json),
            final_decision=json.loads(s.final_decision_json),
            runtime_env=json.loads(s.runtime_env_json),
            created_at=s.created_at,
        )

    def _capture_replay_snapshot(
        self,
        db: Session,
        *,
        case_row: CaseRecord,
        actor: AuthenticatedUser,
    ) -> DecisionReplaySnapshotRecord:
        manifest = replay_service.get_replay_manifest(case_row.account_id)
        ev = evidence_ledger_service.get_evidence_manifest(case_row.account_id)
        verif = verification_service.get_verification_recommendations(case_row.account_id)

        artifact_hashes = {
            **manifest.model_artifact_sha256,
            **manifest.dataset_checksum_manifest,
            "feature_config_checksum": manifest.feature_config_checksum,
        }
        ev_summary = {
            "total_assertions": len(ev.assertions),
            "assertion_ids": [a.assertion_id for a in ev.assertions],
            "claim_codes": [a.claim_code for a in ev.assertions],
            "observation_cutoff": manifest.temporal_cutoff,
        }
        actions_snap = [
            {
                "action_id": a.action_id,
                "action_type": str(a.action_type.value if hasattr(a.action_type, "value") else a.action_type),
                "priority": str(a.priority.value if hasattr(a.priority, "value") else a.priority),
            }
            for a in verif.actions
        ]
        final_dec = {
            "case_status": case_row.case_status,
            "disposition": case_row.disposition,
            "risk_score_snapshot": case_row.risk_score_snapshot,
            "inference_replay_status": manifest.inference_replay_status,
            "inference_abs_error": manifest.inference_abs_error,
        }
        runtime_env = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "code_commit_hash": manifest.code_commit_hash,
            "git_working_tree_dirty": manifest.git_working_tree_dirty,
            "source_code_fingerprint": manifest.source_code_fingerprint,
        }

        snap = DecisionReplaySnapshotRecord(
            snapshot_id=f"RPL-{uuid.uuid4().hex[:10].upper()}",
            case_id=case_row.case_id,
            account_id=case_row.account_id,
            created_by=actor.user_id,
            model_version=manifest.model_version,
            model_artifact_hashes_json=json.dumps(artifact_hashes, sort_keys=True),
            input_features_hash=manifest.input_features_hash,
            dataset_snapshot_id=manifest.dataset_snapshot_id,
            temporal_cutoff=manifest.temporal_cutoff,
            preprocessing_version=manifest.feature_version,
            policy_version=risk_policy.version,
            evidence_manifest_json=json.dumps(ev_summary, sort_keys=True),
            actions_snapshot_json=json.dumps(actions_snap, sort_keys=True),
            final_decision_json=json.dumps(final_dec, sort_keys=True),
            runtime_env_json=json.dumps(runtime_env, sort_keys=True),
        )
        db.add(snap)
        db.flush()
        return snap

    def create_case(
        self,
        db: Session,
        *,
        payload: CaseCreateRequest,
        actor: AuthenticatedUser,
    ) -> CaseDetailResponse:
        if not account_store.has_account(payload.account_id):
            raise AccountNotFoundError(f"Account '{payload.account_id}' not found.")
        if payload.assigned_to:
            assignee = db.query(UserRecord).filter(UserRecord.user_id == payload.assigned_to).first()
            if assignee is None:
                raise HTTPException(status_code=400, detail=f"Assignee user_id '{payload.assigned_to}' does not exist.")

        acct = account_store.get_account_record(payload.account_id)
        score = float(acct.get("model_score") or 0.0)
        case_id = f"CASE-{payload.account_id}-{uuid.uuid4().hex[:6].upper()}"

        case_row = CaseRecord(
            case_id=case_id,
            account_id=payload.account_id,
            case_status=CaseStatus.NEW.value,
            disposition=None,
            priority_tier=payload.priority_tier,
            assigned_to=payload.assigned_to or actor.user_id,
            created_by=actor.user_id,
            policy_version=risk_policy.version,
            model_version=settings.model_version,
            risk_score_snapshot=round(score, 6),
            summary=payload.summary or f"Investigation initiated for {payload.account_id} (GBDT={score:.4f}).",
        )
        db.add(case_row)
        db.flush()

        # Populate verification tasks from deterministic VerificationEngine
        verif = verification_service.get_verification_recommendations(payload.account_id)
        for rec in verif.actions:
            db.add(
                CaseVerificationTaskRecord(
                    task_id=f"TSK-{uuid.uuid4().hex[:10].upper()}",
                    case_id=case_id,
                    action_id=rec.action_id,
                    action_type=str(rec.action_type.value if hasattr(rec.action_type, "value") else rec.action_type),
                    owner_role=rec.owner_role,
                    priority=str(rec.priority.value if hasattr(rec.priority, "value") else rec.priority),
                    status="PENDING",
                    updated_by=actor.user_id,
                )
            )

        if payload.initial_note:
            db.add(
                CaseNoteRecord(
                    note_id=f"NOTE-{uuid.uuid4().hex[:10].upper()}",
                    case_id=case_id,
                    author_id=actor.user_id,
                    author_username=actor.username,
                    author_role=actor.role.value,
                    note_type="OBSERVATION",
                    content=payload.initial_note,
                    evidence_refs_json="[]",
                    is_internal_only=True,
                )
            )

        snap = self._capture_replay_snapshot(db, case_row=case_row, actor=actor)
        record_audit_event(
            db,
            actor_id=actor.user_id,
            actor_role=actor.role.value,
            action="CASE_CREATED",
            resource_type="case",
            resource_id=case_id,
            new_state={
                "account_id": payload.account_id,
                "case_status": case_row.case_status,
                "priority_tier": case_row.priority_tier,
                "assigned_to": case_row.assigned_to,
                "replay_snapshot_id": snap.snapshot_id,
            },
            supporting_refs=[snap.snapshot_id, payload.account_id],
        )
        db.commit()
        return self.get_case_detail(db, case_id=case_id)

    def list_cases(
        self,
        db: Session,
        *,
        case_status: Optional[str] = None,
        priority_tier: Optional[str] = None,
        assigned_to: Optional[str] = None,
        account_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 25,
    ) -> CaseListResponse:
        q = db.query(CaseRecord)
        if case_status and case_status != "ALL":
            q = q.filter(CaseRecord.case_status == case_status)
        if priority_tier and priority_tier != "ALL":
            q = q.filter(CaseRecord.priority_tier == priority_tier)
        if assigned_to:
            q = q.filter(CaseRecord.assigned_to == assigned_to)
        if account_id:
            q = q.filter(CaseRecord.account_id == account_id)

        total = q.count()
        rows = q.order_by(CaseRecord.updated_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
        return CaseListResponse(items=[self._to_summary(r) for r in rows], total=total, page=page, page_size=page_size)

    def get_case_detail(self, db: Session, *, case_id: str) -> CaseDetailResponse:
        row = db.query(CaseRecord).filter(CaseRecord.case_id == case_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        notes = (
            db.query(CaseNoteRecord)
            .filter(CaseNoteRecord.case_id == case_id)
            .order_by(CaseNoteRecord.created_at.asc())
            .all()
        )
        tasks = (
            db.query(CaseVerificationTaskRecord)
            .filter(CaseVerificationTaskRecord.case_id == case_id)
            .order_by(CaseVerificationTaskRecord.action_id.asc())
            .all()
        )
        snaps = (
            db.query(DecisionReplaySnapshotRecord)
            .filter(DecisionReplaySnapshotRecord.case_id == case_id)
            .order_by(DecisionReplaySnapshotRecord.created_at.desc())
            .all()
        )
        base = self._to_summary(row)
        return CaseDetailResponse(
            **base.model_dump(),
            notes=[
                CaseNoteResponse(
                    note_id=n.note_id,
                    case_id=n.case_id,
                    author_id=n.author_id,
                    author_username=n.author_username,
                    author_role=n.author_role,
                    note_type=n.note_type,
                    content=n.content,
                    evidence_refs=json.loads(n.evidence_refs_json),
                    is_internal_only=bool(n.is_internal_only),
                    created_at=n.created_at,
                )
                for n in notes
            ],
            verification_tasks=[
                CaseVerificationTaskResponse(
                    task_id=t.task_id,
                    case_id=t.case_id,
                    action_id=t.action_id,
                    action_type=t.action_type,
                    owner_role=t.owner_role,
                    priority=t.priority,
                    status=t.status,
                    resolution_note=t.resolution_note,
                    updated_by=t.updated_by,
                    updated_at=t.updated_at,
                )
                for t in tasks
            ],
            replay_snapshots=[self._to_snapshot(s) for s in snaps],
        )

    def update_case(
        self,
        db: Session,
        *,
        case_id: str,
        payload: CaseUpdateRequest,
        actor: AuthenticatedUser,
    ) -> CaseDetailResponse:
        row = db.query(CaseRecord).filter(CaseRecord.case_id == case_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

        prev_state = {
            "case_status": row.case_status,
            "disposition": row.disposition,
            "priority_tier": row.priority_tier,
            "assigned_to": row.assigned_to,
        }
        cur_status = CaseStatus(row.case_status)
        if payload.case_status and payload.case_status != cur_status:
            allowed = _ALLOWED_TRANSITIONS.get(cur_status, set())
            if payload.case_status not in allowed:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid transition {cur_status.value} -> {payload.case_status.value}. Allowed: {[s.value for s in allowed]}",
                )
            # Supervisor authorization gates for closing escalated cases or reopening closed cases
            if cur_status == CaseStatus.ESCALATED and payload.case_status == CaseStatus.CLOSED:
                if actor.role not in {UserRole.SUPERVISOR, UserRole.ADMIN}:
                    raise HTTPException(status_code=403, detail="Supervisor or Admin role required to close an ESCALATED case.")
            if cur_status == CaseStatus.CLOSED and payload.case_status == CaseStatus.REOPENED:
                if actor.role not in {UserRole.SUPERVISOR, UserRole.ADMIN}:
                    raise HTTPException(status_code=403, detail="Supervisor or Admin role required to reopen a CLOSED case.")
                if not payload.justification_note or len(payload.justification_note.strip()) < 5:
                    raise HTTPException(status_code=400, detail="Reopening a CLOSED case requires a formal justification_note.")
            row.case_status = payload.case_status.value

        if payload.disposition is not None:
            row.disposition = payload.disposition.value
        if payload.priority_tier is not None:
            row.priority_tier = payload.priority_tier
        if payload.assigned_to is not None:
            assignee = db.query(UserRecord).filter(UserRecord.user_id == payload.assigned_to).first()
            if assignee is None:
                raise HTTPException(status_code=400, detail=f"Assignee user_id '{payload.assigned_to}' does not exist.")
            row.assigned_to = payload.assigned_to

        row.updated_at = datetime.now(timezone.utc)
        if payload.justification_note:
            note_type = "REOPEN_JUSTIFICATION" if row.case_status == CaseStatus.REOPENED.value else "STATUS_JUSTIFICATION"
            db.add(
                CaseNoteRecord(
                    note_id=f"NOTE-{uuid.uuid4().hex[:10].upper()}",
                    case_id=case_id,
                    author_id=actor.user_id,
                    author_username=actor.username,
                    author_role=actor.role.value,
                    note_type=note_type,
                    content=payload.justification_note.strip(),
                    evidence_refs_json="[]",
                    is_internal_only=True,
                )
            )

        new_state = {
            "case_status": row.case_status,
            "disposition": row.disposition,
            "priority_tier": row.priority_tier,
            "assigned_to": row.assigned_to,
        }
        record_audit_event(
            db,
            actor_id=actor.user_id,
            actor_role=actor.role.value,
            action="CASE_UPDATED",
            resource_type="case",
            resource_id=case_id,
            previous_state=prev_state,
            new_state=new_state,
        )
        # Capture fresh decision replay snapshot whenever escalating or closing
        if payload.case_status in {CaseStatus.ESCALATED, CaseStatus.CLOSED}:
            self._capture_replay_snapshot(db, case_row=row, actor=actor)
        db.commit()
        return self.get_case_detail(db, case_id=case_id)

    def add_note(
        self,
        db: Session,
        *,
        case_id: str,
        payload: CaseNoteCreateRequest,
        actor: AuthenticatedUser,
    ) -> CaseNoteResponse:
        row = db.query(CaseRecord).filter(CaseRecord.case_id == case_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        note = CaseNoteRecord(
            note_id=f"NOTE-{uuid.uuid4().hex[:10].upper()}",
            case_id=case_id,
            author_id=actor.user_id,
            author_username=actor.username,
            author_role=actor.role.value,
            note_type=payload.note_type,
            content=payload.content.strip(),
            evidence_refs_json=json.dumps(payload.evidence_refs),
            is_internal_only=True,
        )
        db.add(note)
        row.updated_at = datetime.now(timezone.utc)
        record_audit_event(
            db,
            actor_id=actor.user_id,
            actor_role=actor.role.value,
            action="CASE_NOTE_ADDED",
            resource_type="case",
            resource_id=case_id,
            new_state={"note_id": note.note_id, "note_type": note.note_type},
            supporting_refs=payload.evidence_refs,
        )
        db.commit()
        db.refresh(note)
        return CaseNoteResponse(
            note_id=note.note_id,
            case_id=note.case_id,
            author_id=note.author_id,
            author_username=note.author_username,
            author_role=note.author_role,
            note_type=note.note_type,
            content=note.content,
            evidence_refs=json.loads(note.evidence_refs_json),
            is_internal_only=bool(note.is_internal_only),
            created_at=note.created_at,
        )

    def update_verification_task(
        self,
        db: Session,
        *,
        case_id: str,
        action_id: str,
        payload: VerificationTaskUpdateRequest,
        actor: AuthenticatedUser,
    ) -> CaseVerificationTaskResponse:
        task = (
            db.query(CaseVerificationTaskRecord)
            .filter(
                CaseVerificationTaskRecord.case_id == case_id,
                CaseVerificationTaskRecord.action_id == action_id,
            )
            .first()
        )
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task '{action_id}' not found on case '{case_id}'.")
        prev = {"status": task.status, "resolution_note": task.resolution_note}
        task.status = payload.status
        task.resolution_note = payload.resolution_note
        task.updated_by = actor.user_id
        task.updated_at = datetime.now(timezone.utc)
        record_audit_event(
            db,
            actor_id=actor.user_id,
            actor_role=actor.role.value,
            action="VERIFICATION_TASK_UPDATED",
            resource_type="case",
            resource_id=case_id,
            previous_state=prev,
            new_state={"action_id": action_id, "status": task.status},
        )
        db.commit()
        db.refresh(task)
        return CaseVerificationTaskResponse(
            task_id=task.task_id,
            case_id=task.case_id,
            action_id=task.action_id,
            action_type=task.action_type,
            owner_role=task.owner_role,
            priority=task.priority,
            status=task.status,
            resolution_note=task.resolution_note,
            updated_by=task.updated_by,
            updated_at=task.updated_at,
        )

    def get_case_audit(self, db: Session, *, case_id: str) -> CaseAuditTrailResponse:
        row = db.query(CaseRecord).filter(CaseRecord.case_id == case_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        chain = verify_audit_chain(db)
        rows = (
            db.query(AuditEventRecord)
            .filter(AuditEventRecord.resource_id == case_id)
            .order_by(AuditEventRecord.seq_no.asc())
            .all()
        )
        return CaseAuditTrailResponse(
            case_id=case_id,
            chain_valid=bool(chain["chain_valid"]),
            global_events_checked=int(chain["checked_count"]),
            broken_event_id=chain["broken_event_id"],
            events=[
                AuditEventItem(
                    event_id=e.event_id,
                    seq_no=int(e.seq_no),
                    actor_id=e.actor_id,
                    actor_role=e.actor_role,
                    action=e.action,
                    resource_type=e.resource_type,
                    resource_id=e.resource_id,
                    previous_state=json.loads(e.previous_state_json) if e.previous_state_json else None,
                    new_state=json.loads(e.new_state_json) if e.new_state_json else None,
                    supporting_refs=json.loads(e.supporting_refs_json),
                    prev_event_hash=e.prev_event_hash,
                    event_hash=e.event_hash,
                    created_at=e.created_at,
                )
                for e in rows
            ],
        )

    def verify_case_replay(self, db: Session, *, case_id: str) -> ReplayVerificationResponse:
        snap = (
            db.query(DecisionReplaySnapshotRecord)
            .filter(DecisionReplaySnapshotRecord.case_id == case_id)
            .order_by(DecisionReplaySnapshotRecord.created_at.desc())
            .first()
        )
        if snap is None:
            raise HTTPException(status_code=404, detail=f"No decision replay snapshot found for case '{case_id}'.")

        live = replay_service.get_replay_manifest(snap.account_id)
        live_hashes = {
            **live.model_artifact_sha256,
            **live.dataset_checksum_manifest,
            "feature_config_checksum": live.feature_config_checksum,
        }
        saved_hashes = json.loads(snap.model_artifact_hashes_json)
        art_match = live_hashes == saved_hashes
        fp_match = live.input_features_hash == snap.input_features_hash
        det_ok = bool(live.determinism_verified and art_match and fp_match)

        notes: List[str] = []
        if not art_match:
            notes.append("One or more artifact SHA-256 digests differ from the original snapshot.")
        if not fp_match:
            notes.append("Input feature vector SHA-256 differs from the original snapshot.")
        if det_ok:
            notes.append("Live model re-scoring, artifact digests, and input feature fingerprint match original snapshot.")

        return ReplayVerificationResponse(
            case_id=case_id,
            snapshot_id=snap.snapshot_id,
            account_id=snap.account_id,
            determinism_verified=det_ok,
            artifact_hashes_match=art_match,
            input_fingerprint_match=fp_match,
            current_inference_abs_error=live.inference_abs_error,
            notes=notes,
        )


case_management_service = CaseManagementService()
