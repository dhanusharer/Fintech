"""
tests/test_phase3_auth_rbac.py
Tests Stage 3.0 Authentication (JWT + Argon2), RBAC role boundaries,
health readiness checks, and SQLAlchemy/Alembic persistence setup.
"""
from fastapi.testclient import TestClient
import pytest

from src.core.audit import record_audit_event, verify_audit_chain
from src.core.auth import seed_default_dev_users
from src.core.config import settings
from src.db.models import AuditEventRecord
from src.db.session import db_session_scope, init_db, reset_database_engine
from src.main import app


@pytest.fixture
def isolated_phase3_app(tmp_path):
    orig_db = settings.database_url
    orig_enforce = settings.auth_enforce_read_endpoints
    db_path = tmp_path / "phase3_auth_test.db"
    reset_database_engine(f"sqlite:///{db_path.as_posix()}")
    init_db()
    with db_session_scope() as db:
        seed_default_dev_users(db)
    with TestClient(app) as client:
        yield client
    settings.auth_enforce_read_endpoints = orig_enforce
    reset_database_engine(orig_db)


def _login(client: TestClient, username: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return resp.json()["access_token"]


def test_login_me_and_rbac_enforcement(isolated_phase3_app: TestClient):
    # Invalid password rejected
    bad = isolated_phase3_app.post("/api/v1/auth/login", json={"username": "investigator1", "password": "wrong-password"})
    assert bad.status_code == 401

    inv_tok = _login(isolated_phase3_app, "investigator1", "mulex-dev-inv-2026!")
    sup_tok = _login(isolated_phase3_app, "supervisor1", "mulex-dev-sup-2026!")
    adm_tok = _login(isolated_phase3_app, "admin1", "mulex-dev-adm-2026!")

    me = isolated_phase3_app.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {inv_tok}"})
    assert me.status_code == 200
    assert me.json()["role"] == "INVESTIGATOR"

    # Investigator cannot list or create users
    r_inv_list = isolated_phase3_app.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {inv_tok}"})
    assert r_inv_list.status_code == 403

    r_sup_list = isolated_phase3_app.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {sup_tok}"})
    assert r_sup_list.status_code == 200
    assert len(r_sup_list.json()) >= 3

    # Supervisor cannot create user (ADMIN only)
    r_sup_create = isolated_phase3_app.post(
        "/api/v1/auth/users",
        headers={"Authorization": f"Bearer {sup_tok}"},
        json={"username": "inv2", "full_name": "Inv Two", "password": "StrongPassword1!", "role": "INVESTIGATOR"},
    )
    assert r_sup_create.status_code == 403

    # Admin can create user
    r_adm_create = isolated_phase3_app.post(
        "/api/v1/auth/users",
        headers={"Authorization": f"Bearer {adm_tok}"},
        json={"username": "inv2", "full_name": "Inv Two", "password": "StrongPassword1!", "role": "INVESTIGATOR"},
    )
    assert r_adm_create.status_code == 201
    assert r_adm_create.json()["username"] == "inv2"


def test_read_endpoint_auth_toggle_and_health_ready(isolated_phase3_app: TestClient):
    health = isolated_phase3_app.get("/health/ready")
    assert health.status_code == 200
    body = health.json()
    assert body["database_ready"] is True
    assert body["model_artifacts_ready"] is True

    # Enforce JWT on read endpoints
    settings.auth_enforce_read_endpoints = True
    unauth = isolated_phase3_app.get("/api/v1/accounts")
    assert unauth.status_code == 401

    tok = _login(isolated_phase3_app, "investigator1", "mulex-dev-inv-2026!")
    authed = isolated_phase3_app.get("/api/v1/accounts?page_size=5", headers={"Authorization": f"Bearer {tok}"})
    assert authed.status_code == 200


def test_audit_hash_chain_and_tamper_detection(isolated_phase3_app: TestClient):
    with db_session_scope() as db:
        record_audit_event(
            db,
            actor_id="USR-INV-01",
            actor_role="INVESTIGATOR",
            action="TEST_STEP_1",
            resource_type="case",
            resource_id="CASE-001",
            new_state={"status": "NEW"},
        )
        record_audit_event(
            db,
            actor_id="USR-SUP-01",
            actor_role="SUPERVISOR",
            action="TEST_STEP_2",
            resource_type="case",
            resource_id="CASE-001",
            previous_state={"status": "NEW"},
            new_state={"status": "ESCALATED"},
        )
        ok = verify_audit_chain(db)
        assert ok["chain_valid"] is True
        assert ok["checked_count"] >= 2

        # Simulate direct DB tampering on first audit row
        ev = db.query(AuditEventRecord).order_by(AuditEventRecord.seq_no.asc()).first()
        ev.action = "TAMPERED_ACTION"
        db.flush()
        broken = verify_audit_chain(db)
        assert broken["chain_valid"] is False
        assert broken["broken_event_id"] == ev.event_id
