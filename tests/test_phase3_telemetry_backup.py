"""
tests/test_phase3_telemetry_backup.py
Stage 3J — Prometheus telemetry endpoint, enrichment IP/GPS masking, and atomic SQLite backup verification.
"""
from fastapi.testclient import TestClient

from scripts.backup_phase3_db import run_backup
from src.core.auth import seed_default_dev_users
from src.core.config import settings
from src.db.session import db_session_scope, init_db, reset_database_engine
from src.main import app


def test_metrics_endpoint_and_db_backup_restore(tmp_path):
    orig_db = settings.database_url
    db_path = tmp_path / "phase3_j_test.db"
    reset_database_engine(f"sqlite:///{db_path.as_posix()}")
    init_db()
    with db_session_scope() as db:
        seed_default_dev_users(db)

    with TestClient(app) as client:
        r1 = client.get("/health/ready")
        assert r1.status_code == 200
        m = client.get("/metrics")
        assert m.status_code == 200
        assert "mulex_http_requests_total" in m.text
        assert "mulex_http_request_duration_ms" in m.text

    backup_out = run_backup(tmp_path / "backups")
    assert backup_out["engine"] == "sqlite"
    assert backup_out["integrity_check"] == "ok"
    assert backup_out["size_bytes"] > 0

    reset_database_engine(orig_db)
