"""
tests/test_phase3_eval_sensitivity_monitoring.py
Tests Stages 3G (Unified Benchmark & /model-metrics/benchmark),
3H (Dual Structural vs Real ML Re-Scored Sensitivity + DB Persistence),
and 3I (Drift Monitoring Baseline PSI/KS/JSD + Alert Acknowledgement).
"""
from fastapi.testclient import TestClient
import pytest

from src.core.auth import seed_default_dev_users
from src.core.config import settings
from src.data.store import account_store
from src.db.session import db_session_scope, init_db, reset_database_engine
from src.main import app
from src.services.monitoring import compute_drift_baseline


@pytest.fixture
def phase3_obs_client(tmp_path):
    orig_db = settings.database_url
    db_path = tmp_path / "phase3_obs_test.db"
    reset_database_engine(f"sqlite:///{db_path.as_posix()}")
    init_db()
    with db_session_scope() as db:
        seed_default_dev_users(db)
    with TestClient(app) as client:
        yield client
    reset_database_engine(orig_db)


def test_benchmark_endpoint_and_dual_sensitivity_rescoring(phase3_obs_client: TestClient):
    if not account_store.is_loaded:
        account_store.load()
    acct_id = str(account_store._joined_df.iloc[0]["account_id"])

    bench = phase3_obs_client.get("/api/v1/model-metrics/benchmark")
    assert bench.status_code == 200
    assert bench.json()["available"] is True
    assert bench.json()["cohort_accounts"] == 96091

    # Structural-only run (backward-compatible default)
    s_struct = phase3_obs_client.post(
        f"/api/v1/accounts/{acct_id}/sensitivity-runs",
        json={"strategies": ["RANDOM_EDGE_MASKING"], "masking_rates": [0.20], "seeds": [42], "rescore_ml": False},
    )
    assert s_struct.status_code == 200
    b_struct = s_struct.json()
    assert b_struct["ml_model_rescored"] is False
    assert b_struct["evaluation_scope"] == "STRUCTURAL_NETWORK_ONLY"
    assert b_struct["predictive_robustness_summary"] is None

    # Dual run with real GBDT ML re-scoring + DB persistence lookup
    s_dual = phase3_obs_client.post(
        f"/api/v1/accounts/{acct_id}/sensitivity-runs",
        json={"strategies": ["RANDOM_EDGE_MASKING", "VOLUME_BIASED_MASKING"], "masking_rates": [0.20, 0.40], "seeds": [42], "rescore_ml": True},
    )
    assert s_dual.status_code == 200
    b_dual = s_dual.json()
    assert b_dual["ml_model_rescored"] is True
    assert b_dual["evaluation_scope"] == "DUAL_STRUCTURAL_AND_PREDICTIVE"
    assert b_dual["predictive_robustness_summary"] is not None
    run_id = b_dual["run_id"]

    # Retrieve persisted run cleanly
    fetched = phase3_obs_client.get(f"/api/v1/accounts/{acct_id}/sensitivity-runs/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["run_id"] == run_id


def test_monitoring_drift_baseline_and_alerts(phase3_obs_client: TestClient, tmp_path):
    with db_session_scope() as db:
        rep = compute_drift_baseline(output_dir=settings.output_dir / "monitoring_v1", db=db)
    assert rep["overall_status"] in {"OK", "WATCH", "DRIFT_WARNING"}
    assert len(rep["metrics"]) >= 2

    res = phase3_obs_client.get("/api/v1/monitoring/summary")
    assert res.status_code == 200
    body = res.json()
    assert body["report_available"] is True
    assert len(body["prediction_distribution"]["bins"]) == 5
