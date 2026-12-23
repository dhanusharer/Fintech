"""
tests/test_phase3_cases_and_investigations.py
Tests Stages 3D (Investigation Package & Conflicts), 3E (Multi-Dimensional Prioritization Queue & Live Policy),
and 3F (Persistent Cases, RBAC Transitions, Append-Only Notes, Audit Hash Chain, Decision Replay Verification).
"""
from fastapi.testclient import TestClient
import pytest

from src.core.auth import seed_default_dev_users
from src.core.config import settings
from src.data.store import account_store
from src.db.session import db_session_scope, init_db, reset_database_engine
from src.main import app


@pytest.fixture
def case_client(tmp_path):
    orig_db = settings.database_url
    db_path = tmp_path / "phase3_cases_test.db"
    reset_database_engine(f"sqlite:///{db_path.as_posix()}")
    init_db()
    with db_session_scope() as db:
        seed_default_dev_users(db)
    with TestClient(app) as client:
        yield client
    reset_database_engine(orig_db)


def _tok(client: TestClient, username: str, password: str) -> str:
    r = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200
    return r.json()["access_token"]


def test_investigation_package_priority_queue_and_live_policy(case_client: TestClient):
    if not account_store.is_loaded:
        account_store.load()
    sample_id = str(account_store._joined_df.iloc[0]["account_id"])

    pol = case_client.get("/api/v1/policy")
    assert pol.status_code == 200
    assert pol.json()["risk_policy"]["thresholds"]["high"] == 0.68

    q = case_client.get("/api/v1/investigations/queue?page_size=5")
    assert q.status_code == 200
    qbody = q.json()
    assert len(qbody["items"]) == 5
    assert qbody["items"][0]["priority_tier"] in {"P1_IMMEDIATE", "P2_HIGH", "P3_ELEVATED", "P4_ROUTINE"}

    pkg = case_client.get(f"/api/v1/accounts/{sample_id}/investigation-package")
    assert pkg.status_code == 200
    pbody = pkg.json()
    assert pbody["account_id"] == sample_id
    assert "dimensions" in pbody["prioritization"]
    assert "data_completeness" in pbody["prioritization"]["dimensions"]


def test_case_lifecycle_rbac_notes_audit_and_replay_persistence(case_client: TestClient):
    if not account_store.is_loaded:
        account_store.load()
    sample_id = str(account_store._joined_df.iloc[0]["account_id"])

    # Anonymous case creation strictly blocked
    anon = case_client.post("/api/v1/cases", json={"account_id": sample_id})
    assert anon.status_code == 401

    inv_tok = _tok(case_client, "investigator1", "mulex-dev-inv-2026!")
    sup_tok = _tok(case_client, "supervisor1", "mulex-dev-sup-2026!")
    inv_hdr = {"Authorization": f"Bearer {inv_tok}"}
    sup_hdr = {"Authorization": f"Bearer {sup_tok}"}

    created = case_client.post(
        "/api/v1/cases",
        headers=inv_hdr,
        json={"account_id": sample_id, "priority_tier": "P1_IMMEDIATE", "initial_note": "Initial triage note"},
    )
    assert created.status_code == 201
    case_id = created.json()["case_id"]
    assert created.json()["case_status"] == "NEW"
    assert len(created.json()["notes"]) == 1
    assert len(created.json()["replay_snapshots"]) == 1

    # Add append-only note
    note = case_client.post(
        f"/api/v1/cases/{case_id}/notes",
        headers=inv_hdr,
        json={"content": "Observed burst outflow to CP endpoints.", "evidence_refs": [sample_id]},
    )
    assert note.status_code == 201

    # Transition NEW -> UNDER_REVIEW -> ESCALATED
    r1 = case_client.patch(f"/api/v1/cases/{case_id}", headers=inv_hdr, json={"case_status": "UNDER_REVIEW"})
    assert r1.status_code == 200
    r2 = case_client.patch(
        f"/api/v1/cases/{case_id}",
        headers=inv_hdr,
        json={"case_status": "ESCALATED", "disposition": "FIU_IND_STR_RECOMMENDED", "justification_note": "Escalating for FIU review"},
    )
    assert r2.status_code == 200
    assert r2.json()["case_status"] == "ESCALATED"
    assert len(r2.json()["replay_snapshots"]) == 2

    # Investigator cannot close an ESCALATED case (403)
    inv_close = case_client.patch(
        f"/api/v1/cases/{case_id}",
        headers=inv_hdr,
        json={"case_status": "CLOSED", "disposition": "ENHANCED_MONITORING"},
    )
    assert inv_close.status_code == 403

    # Supervisor can close and reopen (reopen requires justification note)
    sup_close = case_client.patch(
        f"/api/v1/cases/{case_id}",
        headers=sup_hdr,
        json={"case_status": "CLOSED", "disposition": "ENHANCED_MONITORING", "justification_note": "Filed STR"},
    )
    assert sup_close.status_code == 200
    assert sup_close.json()["case_status"] == "CLOSED"

    reopen_no_note = case_client.patch(f"/api/v1/cases/{case_id}", headers=sup_hdr, json={"case_status": "REOPENED"})
    assert reopen_no_note.status_code == 400

    reopen_ok = case_client.patch(
        f"/api/v1/cases/{case_id}",
        headers=sup_hdr,
        json={"case_status": "REOPENED", "justification_note": "New counterparty alert received"},
    )
    assert reopen_ok.status_code == 200

    # Audit trail & hash chain integrity
    audit = case_client.get(f"/api/v1/cases/{case_id}/audit", headers=inv_hdr)
    assert audit.status_code == 200
    assert audit.json()["chain_valid"] is True
    assert len(audit.json()["events"]) >= 5

    # Decision replay verification matches live GBDT + feature vectors + artifact hashes
    rv = case_client.get(f"/api/v1/cases/{case_id}/replay-verify", headers=inv_hdr)
    assert rv.status_code == 200
    assert rv.json()["determinism_verified"] is True
    assert rv.json()["artifact_hashes_match"] is True
    assert rv.json()["input_fingerprint_match"] is True
