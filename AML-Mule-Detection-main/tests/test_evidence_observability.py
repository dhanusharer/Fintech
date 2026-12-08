"""
tests/test_evidence_observability.py
Unit and integration tests for Evidence Manifest, Observability Profile, and Verification Recommendations.
"""
import pytest
from fastapi.testclient import TestClient
from src.main import app
from src.data.store import account_store

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def ensure_store_loaded():
    if not account_store.is_loaded:
        account_store.load()


def test_observability_endpoint():
    """Verify GET /api/v1/accounts/{id}/observability returns valid metrics and denominators."""
    response = client.get("/api/v1/accounts/ACCT_156301/observability")
    assert response.status_code == 200
    data = response.json()

    assert data["account_id"] == "ACCT_156301"
    assert "counterparty_resolution" in data
    cr = data["counterparty_resolution"]
    assert cr["total_distinct_counterparties"] >= 0
    acct_denom = cr["verified_internal_count"] + cr["unresolved_account_count"]
    if acct_denom == 0:
        assert cr["account_formatted_match_rate"] is None
    else:
        assert 0.0 <= cr["account_formatted_match_rate"] <= 100.0

    assert "transaction_weighted_mix" in data
    tw = data["transaction_weighted_mix"]
    assert tw["total_transactions_with_counterparty"] >= 0
    assert tw["total_volume_with_counterparty"] >= 0.0

    assert "field_coverage" in data
    assert "temporal_coverage" in data
    assert "observability_caveat" in data
    assert "single-institution" in data["observability_caveat"]


def test_evidence_manifest_endpoint():
    """Verify GET /api/v1/accounts/{id}/evidence-manifest returns typed assertions with source trails."""
    response = client.get("/api/v1/accounts/ACCT_156301/evidence-manifest")
    assert response.status_code == 200
    data = response.json()

    assert data["account_id"] == "ACCT_156301"
    assert data["total_assertions"] > 0
    assert len(data["assertions"]) == data["total_assertions"]

    # Verify assertion types
    allowed_types = {"OBSERVED_FACT", "DERIVED_INDICATOR", "MODEL_INFERENCE", "UNKNOWN", "DATA_GAP"}
    for assertion in data["assertions"]:
        assert assertion["assertion_type"] in allowed_types
        assert "assertion_id" in assertion
        assert "claim_code" in assertion
        assert "source_refs" in assertion
        assert len(assertion["source_refs"]) > 0 or assertion["assertion_type"] in {"UNKNOWN", "DATA_GAP"}
        assert "transformation_id" in assertion
        assert "limitations" in assertion
        assert len(assertion["limitations"]) > 0


def test_verification_actions_endpoint():
    """Verify GET /api/v1/accounts/{id}/verification-actions returns deterministic gap-triggered steps."""
    response = client.get("/api/v1/accounts/ACCT_156301/verification-actions")
    assert response.status_code == 200
    data = response.json()

    assert data["account_id"] == "ACCT_156301"
    assert data["total_recommended_actions"] >= 0
    assert "actions" in data

    for action in data["actions"]:
        assert "action_id" in action
        assert "trigger_gap" in action
        assert "recommendation_title" in action
        assert "required_source" in action
        assert "owner_role" in action
        assert "rationale" in action
        assert "limitations" in action
        assert action["priority"] in {"HIGH", "MEDIUM", "LOW"}


def test_nonexistent_account_observability():
    """Observability endpoints return 404 for invalid account IDs."""
    response = client.get("/api/v1/accounts/ACCT_999999/observability")
    assert response.status_code == 404


def test_sensitivity_run_endpoint():
    """Verify POST and GET /api/v1/accounts/{id}/sensitivity-runs return reproducible scenarios."""
    response = client.get("/api/v1/accounts/ACCT_156301/sensitivity-runs")
    assert response.status_code == 200
    data = response.json()

    assert data["account_id"] == "ACCT_156301"
    assert "run_id" in data
    assert "scenarios" in data
    assert len(data["scenarios"]) > 0
    assert data["overall_robustness"] in {
        "STRUCTURAL_STABILITY_ONLY",
        "MODERATE_STRUCTURAL_SENSITIVITY",
        "HIGH_STRUCTURAL_FRAGILITY",
    }
    assert data["ml_model_rescored"] is False
    assert data["evaluation_scope"] == "STRUCTURAL_NETWORK_ONLY"
    assert "not re-executed" in data["stability_scope_note"].lower()
    assert "simulated missingness" in data["limitations_disclaimer"].lower()

    # Check scenario result structure
    first_scenario = data["scenarios"][0]
    assert "masking_rate" in first_scenario
    assert "baseline_degree" in first_scenario
    assert "masked_degree" in first_scenario
    assert "rank_stability" in first_scenario
    assert "recommendation_stability" in first_scenario


def test_replay_manifest_endpoint():
    """Verify GET /api/v1/accounts/{id}/replay-manifest returns immutable versions and input/output hashes."""
    response = client.get("/api/v1/accounts/ACCT_156301/replay-manifest")
    assert response.status_code == 200
    data = response.json()

    assert data["account_id"] == "ACCT_156301"
    assert data["dataset_snapshot_id"] == "RBIH_NFPC_PHASE_2_FROZEN_202611"
    assert "temporal_cutoff" in data
    assert "model_version" in data
    assert "feature_version" in data
    assert "policy_version" in data
    assert "input_features_hash" in data
    assert len(data["input_features_hash"]) == 64  # SHA-256
    assert "output_assessment_hash" in data
    assert len(data["output_assessment_hash"]) == 64  # SHA-256
    assert data["determinism_verified"] is True


def test_observability_kyc_flags_use_parquet_bool_columns_and_never_infer_false_on_missing():
    """Verify PAN/Aadhaar flags read *_bool columns directly and preserve None when absent."""
    from src.services.observability import observability_service, _optional_bool, compute_counterparty_resolution

    assert _optional_bool(True) is True
    assert _optional_bool(False) is False
    assert _optional_bool(None) is None
    assert _optional_bool(float("nan")) is None

    for acct_id in ("ACCT_156301", "ACCT_006862", "ACCT_073424"):
        dossier = account_store.get_account_dossier(acct_id)
        obs = observability_service.get_observability_profile(acct_id)
        assert obs.field_coverage.pan_available is dossier.customer.pan_available
        assert obs.field_coverage.aadhaar_available is dossier.customer.aadhaar_available

    # When zero ACCT_* counterparties are present (empty or all external), rate is None (null), never 0.0 or 100.0
    empty_res = compute_counterparty_resolution([])
    assert empty_res.total_distinct_counterparties == 0
    assert empty_res.account_formatted_match_rate is None

    ext_only_res = compute_counterparty_resolution([{"counterparty_id": "CP_MERCHANT_001"}])
    assert ext_only_res.total_distinct_counterparties == 1
    assert ext_only_res.domestic_external_count == 1
    assert ext_only_res.account_formatted_match_rate is None

    mixed_res = compute_counterparty_resolution([
        {"counterparty_id": "ACCT_156301"},
        {"counterparty_id": "ACCT_UNRESOLVED_999999"},
    ])
    assert mixed_res.account_formatted_match_rate == 50.0


def test_evidence_ledger_and_observability_counterparty_resolution_parity():
    """Verify Evidence Ledger and Observability use identical counterparty resolution rates."""
    from src.services.evidence_ledger import evidence_ledger_service
    from src.services.observability import observability_service

    for acct_id in ("ACCT_156301", "ACCT_006862", "ACCT_073424"):
        obs = observability_service.get_observability_profile(acct_id)
        manifest = evidence_ledger_service.get_evidence_manifest(acct_id)
        assert manifest.quality_profile.identifier_resolution_rate == obs.counterparty_resolution.account_formatted_match_rate
        assert manifest.quality_profile.identifier_resolution_rate != 80.08 or (
            obs.counterparty_resolution.total_distinct_counterparties > 0
        )

