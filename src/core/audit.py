"""
src/core/audit.py
Append-only cryptographic hash-chained audit logging & tamper verification.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy import desc
from sqlalchemy.orm import Session

from src.db.models import AuditEventRecord

GENESIS_HASH = "0" * 64


def _canonical_ts(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def compute_audit_event_hash(
    *,
    seq_no: int,
    event_id: str,
    actor_id: str,
    actor_role: str,
    action: str,
    resource_type: str,
    resource_id: str,
    previous_state_json: Optional[str],
    new_state_json: Optional[str],
    auth_context_json: str,
    supporting_refs_json: str,
    prev_event_hash: str,
    created_at: datetime,
) -> str:
    payload = {
        "seq_no": seq_no,
        "event_id": event_id,
        "actor_id": actor_id,
        "actor_role": actor_role,
        "action": action,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "previous_state_json": previous_state_json,
        "new_state_json": new_state_json,
        "auth_context_json": auth_context_json,
        "supporting_refs_json": supporting_refs_json,
        "prev_event_hash": prev_event_hash,
        "created_at": _canonical_ts(created_at),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def record_audit_event(
    db: Session,
    *,
    actor_id: str,
    actor_role: str,
    action: str,
    resource_type: str,
    resource_id: str,
    previous_state: Optional[Dict[str, Any]] = None,
    new_state: Optional[Dict[str, Any]] = None,
    auth_context: Optional[Dict[str, Any]] = None,
    supporting_refs: Optional[List[str]] = None,
) -> AuditEventRecord:
    """Append an immutable hash-chained audit event inside the caller's DB session."""
    latest = db.query(AuditEventRecord).order_by(desc(AuditEventRecord.seq_no)).first()
    seq_no = (int(latest.seq_no) + 1) if latest else 1
    prev_hash = str(latest.event_hash) if latest else GENESIS_HASH

    event_id = f"AUD-{uuid.uuid4().hex[:12].upper()}"
    created_at = datetime.now(timezone.utc)
    prev_json = json.dumps(previous_state, sort_keys=True) if previous_state is not None else None
    new_json = json.dumps(new_state, sort_keys=True) if new_state is not None else None
    auth_json = json.dumps(auth_context or {}, sort_keys=True)
    refs_json = json.dumps(supporting_refs or [], sort_keys=True)

    event_hash = compute_audit_event_hash(
        seq_no=seq_no,
        event_id=event_id,
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        previous_state_json=prev_json,
        new_state_json=new_json,
        auth_context_json=auth_json,
        supporting_refs_json=refs_json,
        prev_event_hash=prev_hash,
        created_at=created_at,
    )

    row = AuditEventRecord(
        event_id=event_id,
        seq_no=seq_no,
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        previous_state_json=prev_json,
        new_state_json=new_json,
        auth_context_json=auth_json,
        supporting_refs_json=refs_json,
        prev_event_hash=prev_hash,
        event_hash=event_hash,
        created_at=created_at,
    )
    db.add(row)
    db.flush()
    return row


def verify_audit_chain(db: Session) -> Dict[str, Any]:
    """Verify full sequential hash-chain integrity across all audit_events."""
    events = db.query(AuditEventRecord).order_by(AuditEventRecord.seq_no.asc()).all()
    expected_prev = GENESIS_HASH
    for idx, ev in enumerate(events, start=1):
        if int(ev.seq_no) != idx or ev.prev_event_hash != expected_prev:
            return {"chain_valid": False, "checked_count": len(events), "broken_event_id": ev.event_id}
        recomputed = compute_audit_event_hash(
            seq_no=int(ev.seq_no),
            event_id=ev.event_id,
            actor_id=ev.actor_id,
            actor_role=ev.actor_role,
            action=ev.action,
            resource_type=ev.resource_type,
            resource_id=ev.resource_id,
            previous_state_json=ev.previous_state_json,
            new_state_json=ev.new_state_json,
            auth_context_json=ev.auth_context_json,
            supporting_refs_json=ev.supporting_refs_json,
            prev_event_hash=ev.prev_event_hash,
            created_at=ev.created_at,
        )
        if recomputed != ev.event_hash:
            return {"chain_valid": False, "checked_count": len(events), "broken_event_id": ev.event_id}
        expected_prev = ev.event_hash
    return {"chain_valid": True, "checked_count": len(events), "broken_event_id": None}
