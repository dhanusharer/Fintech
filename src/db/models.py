"""
src/db/models.py
SQLAlchemy 2.x persistent ORM models for Cases, Append-Only Notes & Audit Chain,
Decision Replay Snapshots, Sensitivity Runs, Verification Tasks, Entity Links, and Model Monitoring.
"""
from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from src.db.session import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UserRecord(Base):
    __tablename__ = "users"

    user_id = Column(String(64), primary_key=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    full_name = Column(String(128), nullable=False)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(32), nullable=False, index=True)  # INVESTIGATOR | SUPERVISOR | ADMIN
    department = Column(String(64), nullable=False, default="Financial Crime Operations")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class CaseRecord(Base):
    __tablename__ = "cases"

    case_id = Column(String(64), primary_key=True)
    account_id = Column(String(32), nullable=False, index=True)
    case_status = Column(String(32), nullable=False, index=True)
    disposition = Column(String(64), nullable=True)
    priority_tier = Column(String(32), nullable=False, index=True)
    assigned_to = Column(String(64), ForeignKey("users.user_id"), nullable=True, index=True)
    created_by = Column(String(64), ForeignKey("users.user_id"), nullable=False)
    policy_version = Column(String(32), nullable=False, default="1.0.0")
    model_version = Column(String(64), nullable=False, default="v7_GBDT_Ensemble")
    risk_score_snapshot = Column(Float, nullable=True)
    summary = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    notes = relationship("CaseNoteRecord", back_populates="case", cascade="all, delete-orphan")
    verification_tasks = relationship("CaseVerificationTaskRecord", back_populates="case", cascade="all, delete-orphan")
    replay_snapshots = relationship("DecisionReplaySnapshotRecord", back_populates="case", cascade="all, delete-orphan")


class CaseNoteRecord(Base):
    __tablename__ = "case_notes"

    note_id = Column(String(64), primary_key=True)
    case_id = Column(String(64), ForeignKey("cases.case_id"), nullable=False, index=True)
    author_id = Column(String(64), ForeignKey("users.user_id"), nullable=False)
    author_username = Column(String(64), nullable=False)
    author_role = Column(String(32), nullable=False)
    note_type = Column(String(32), nullable=False, default="OBSERVATION")  # OBSERVATION | STATUS_JUSTIFICATION | REOPEN_JUSTIFICATION | EVIDENCE_LINK
    content = Column(Text, nullable=False)
    evidence_refs_json = Column(Text, nullable=False, default="[]")
    is_internal_only = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)

    case = relationship("CaseRecord", back_populates="notes")


class CaseVerificationTaskRecord(Base):
    __tablename__ = "case_verification_tasks"
    __table_args__ = (UniqueConstraint("case_id", "action_id", name="uq_case_action"),)

    task_id = Column(String(64), primary_key=True)
    case_id = Column(String(64), ForeignKey("cases.case_id"), nullable=False, index=True)
    action_id = Column(String(64), nullable=False)
    action_type = Column(String(64), nullable=False)
    owner_role = Column(String(64), nullable=False)
    priority = Column(String(16), nullable=False)
    status = Column(String(32), nullable=False, default="PENDING")  # PENDING | IN_PROGRESS | COMPLETED | WAIVED
    resolution_note = Column(Text, nullable=True)
    updated_by = Column(String(64), ForeignKey("users.user_id"), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    case = relationship("CaseRecord", back_populates="verification_tasks")


class AuditEventRecord(Base):
    __tablename__ = "audit_events"

    event_id = Column(String(64), primary_key=True)
    seq_no = Column(Integer, unique=True, nullable=False, index=True)
    actor_id = Column(String(64), nullable=False, index=True)
    actor_role = Column(String(32), nullable=False)
    action = Column(String(64), nullable=False, index=True)
    resource_type = Column(String(64), nullable=False, index=True)
    resource_id = Column(String(64), nullable=False, index=True)
    previous_state_json = Column(Text, nullable=True)
    new_state_json = Column(Text, nullable=True)
    auth_context_json = Column(Text, nullable=False, default="{}")
    supporting_refs_json = Column(Text, nullable=False, default="[]")
    prev_event_hash = Column(String(64), nullable=False)
    event_hash = Column(String(64), nullable=False, unique=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)


class DecisionReplaySnapshotRecord(Base):
    __tablename__ = "decision_replay_snapshots"

    snapshot_id = Column(String(64), primary_key=True)
    case_id = Column(String(64), ForeignKey("cases.case_id"), nullable=True, index=True)
    account_id = Column(String(32), nullable=False, index=True)
    created_by = Column(String(64), nullable=False)
    model_version = Column(String(64), nullable=False)
    model_artifact_hashes_json = Column(Text, nullable=False)
    input_features_hash = Column(String(64), nullable=False)
    dataset_snapshot_id = Column(String(128), nullable=False)
    temporal_cutoff = Column(String(64), nullable=False)
    preprocessing_version = Column(String(64), nullable=False)
    policy_version = Column(String(32), nullable=False)
    evidence_manifest_json = Column(Text, nullable=False)
    actions_snapshot_json = Column(Text, nullable=False)
    final_decision_json = Column(Text, nullable=False)
    runtime_env_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)

    case = relationship("CaseRecord", back_populates="replay_snapshots")


class EntityVerificationLinkRecord(Base):
    __tablename__ = "entity_verification_links"

    link_id = Column(String(64), primary_key=True)
    account_id = Column(String(32), nullable=False, index=True)
    counterparty_id = Column(String(64), nullable=False, index=True)
    resolved_classification = Column(String(64), nullable=False)
    verification_status = Column(String(32), nullable=False)  # VERIFIED | REJECTED | NEEDS_INFO
    justification = Column(Text, nullable=False)
    verified_by = Column(String(64), ForeignKey("users.user_id"), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class SensitivityRunRecord(Base):
    __tablename__ = "sensitivity_runs"

    run_id = Column(String(64), primary_key=True)
    account_id = Column(String(32), nullable=False, index=True)
    strategy = Column(String(64), nullable=False)
    mask_rate = Column(Float, nullable=False)
    seed = Column(Integer, nullable=False)
    ml_rescored = Column(Boolean, nullable=False, default=False)
    payload_json = Column(Text, nullable=False)
    created_by = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)


class ModelRegistrySnapshotRecord(Base):
    __tablename__ = "model_registry_snapshots"

    snapshot_id = Column(String(64), primary_key=True)
    model_name = Column(String(64), nullable=False, index=True)
    model_version = Column(String(64), nullable=False)
    artifact_sha256 = Column(String(64), nullable=False)
    metrics_json = Column(Text, nullable=False)
    validation_scope = Column(String(128), nullable=False)
    recorded_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class MonitoringAlertRecord(Base):
    __tablename__ = "monitoring_alerts"

    alert_id = Column(String(64), primary_key=True)
    dimension = Column(String(64), nullable=False, index=True)
    metric_name = Column(String(64), nullable=False)
    metric_value = Column(Float, nullable=False)
    threshold_value = Column(Float, nullable=False)
    severity = Column(String(16), nullable=False, index=True)
    window_label = Column(String(64), nullable=False)
    message = Column(Text, nullable=False)
    acknowledged = Column(Boolean, nullable=False, default=False)
    acknowledged_by = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)


Index("ix_cases_status_priority", CaseRecord.case_status, CaseRecord.priority_tier)
