"""
tests/test_differentiator_api_contracts.py
Comprehensive integration tests validating API contracts for all 5 strategic differentiators:
1. Evidence Ledger (/evidence-manifest)
2. Network Observability Profile (/observability)
3. Visibility Sensitivity Lab (/sensitivity-runs, POST and cached GET)
4. Next Verification Engine (/verification-actions)
5. Decision Replay and Lineage (/replay-manifest)
"""
import pytest
from fastapi.testclient import TestClient
from src.main import app
from src.data.store import account_store

client = TestClient(app)

TEST_ACCOUNT = "ACCT_156301"
INVALID_ACCOUNT = "ACCT_DOES_NOT_EXIST_999999"


@pytest.fixture(scope="module", autouse=True)
def ensure_store():
    if not account_store.is_loaded:
        account_store.load()


def test_contract_observability():
    """Verify GET /observability API contract and required fields."""
    res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/observability")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["account_id"] == TEST_ACCOUNT
    assert "counterparty_resolution" in data
    assert "transaction_weighted_mix" in data
    assert "field_coverage" in data
    assert "temporal_coverage" in data
    assert "observability_caveat" in data
    assert "single-institution" in data["observability_caveat"]


def test_contract_evidence_manifest():
    """Verify GET /evidence-manifest API contract and quality profile."""
    res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/evidence-manifest")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["account_id"] == TEST_ACCOUNT
    assert data["total_assertions"] > 0
    assert "assertions" in data
    assert "quality_profile" in data
    qp = data["quality_profile"]
    assert "source_traceability_rate" in qp
    assert "identifier_resolution_rate" in qp
    assert "required_fields_availability_pct" in qp
    assert "temporal_coverage_span_days" in qp
    assert qp["source_traceability_rate"] == 100.0


def test_contract_verification_actions():
    """Verify GET /verification-actions API contract, sorting and limitations."""
    res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/verification-actions")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["account_id"] == TEST_ACCOUNT
    assert "actions" in data
    assert data["total_recommended_actions"] == len(data["actions"])
    assert len(data["actions"]) > 0
    for act in data["actions"]:
        assert "action_id" in act
        assert "priority" in act
        assert act["priority"] in ["HIGH", "MEDIUM", "LOW"]
        assert "limitations" in act
        assert "NOT" in act["limitations"] or "cannot" in act["limitations"] or "does not" in act["limitations"]


def test_contract_sensitivity_runs():
    """Verify POST and GET /sensitivity-runs, cached retrieval and 404 behavior."""
    # 1. GET default sensitivity
    res_get = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/sensitivity-runs")
    assert res_get.status_code == 200, res_get.text
    get_data = res_get.json()
    run_id = get_data["run_id"]
    assert run_id is not None
    assert get_data["total_runs"] > 0
    assert "statistical_summary" in get_data

    # 2. GET cached run by run_id
    res_cached = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/sensitivity-runs/{run_id}")
    assert res_cached.status_code == 200, res_cached.text
    cached_data = res_cached.json()
    assert cached_data["run_id"] == run_id
    assert cached_data["account_id"] == TEST_ACCOUNT

    # 3. GET cached run with non-existent run_id -> 404
    res_404 = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/sensitivity-runs/nonexistent-run-id-1234")
    assert res_404.status_code == 404

    # 4. POST custom sensitivity run
    payload = {
        "strategies": ["RANDOM_EDGE_MASKING", "DEGREE_BIASED_MASKING"],
        "masking_rates": [0.1, 0.2],
        "seeds": [42, 43],
    }
    res_post = client.post(f"/api/v1/accounts/{TEST_ACCOUNT}/sensitivity-runs", json=payload)
    assert res_post.status_code == 200, res_post.text
    post_data = res_post.json()
    post_run_id = post_data["run_id"]
    # 2 strategies * 2 rates * 2 seeds = 8 scenarios
    assert post_data["total_runs"] == 8
    assert post_run_id != run_id

    # 5. Retrieve the POST-generated run from cache
    res_post_cached = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/sensitivity-runs/{post_run_id}")
    assert res_post_cached.status_code == 200
    assert res_post_cached.json()["run_id"] == post_run_id


def test_contract_replay_manifest():
    """Verify GET /replay-manifest API contract and RFC-8785 hashes."""
    res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/replay-manifest")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["manifest_schema_version"] == "replay_manifest_v2.0"
    assert data["account_id"] == TEST_ACCOUNT
    assert len(data["dataset_checksum_manifest"]) > 0
    assert len(data["model_artifact_sha256"]) > 0
    assert len(data["feature_config_checksum"]) == 64
    assert len(data["canonical_input_hash"]) == 64
    assert len(data["canonical_output_hash"]) == 64
    assert data["determinism_verified"] is True


def test_differentiator_endpoints_404_handling():
    """Verify all differentiator endpoints correctly return 404 for nonexistent accounts."""
    endpoints = [
        f"/api/v1/accounts/{INVALID_ACCOUNT}/observability",
        f"/api/v1/accounts/{INVALID_ACCOUNT}/evidence-manifest",
        f"/api/v1/accounts/{INVALID_ACCOUNT}/verification-actions",
        f"/api/v1/accounts/{INVALID_ACCOUNT}/sensitivity-runs",
        f"/api/v1/accounts/{INVALID_ACCOUNT}/replay-manifest",
    ]
    for ep in endpoints:
        res = client.get(ep)
        assert res.status_code == 404, f"Endpoint {ep} should return 404 for invalid account"


def test_sensitivity_service_lru_cache_eviction_and_immutability():
    """Verify bounded LRU cache eviction, recency refresh, deep-copy isolation, and determinism."""
    from src.services.sensitivity import SensitivityService, sensitivity_service
    from src.schemas.sensitivity import SensitivityRunRequest

    assert sensitivity_service._max_cache_size == 256

    bounded_svc = SensitivityService(max_cache_size=3)
    r1 = bounded_svc.run_sensitivity_analysis(
        TEST_ACCOUNT, SensitivityRunRequest(masking_rates=[0.1], seeds=[1])
    )
    r2 = bounded_svc.run_sensitivity_analysis(
        TEST_ACCOUNT, SensitivityRunRequest(masking_rates=[0.2], seeds=[1])
    )
    r3 = bounded_svc.run_sensitivity_analysis(
        TEST_ACCOUNT, SensitivityRunRequest(masking_rates=[0.3], seeds=[1])
    )
    assert len(bounded_svc._run_cache) == 3

    # Touch r1 so r2 becomes the least recently used entry
    hit_r1 = bounded_svc.get_cached_run(r1.run_id)
    assert hit_r1 is not None
    assert hit_r1.run_id == r1.run_id

    # Verify caller mutation does not corrupt cached entry
    hit_r1.scenarios[0].masked_degree = 999999
    clean_r1 = bounded_svc.get_cached_run(r1.run_id)
    assert clean_r1 is not None
    assert clean_r1.scenarios[0].masked_degree != 999999

    # Insert r4 -> r2 must be evicted while r1, r3, r4 remain
    r4 = bounded_svc.run_sensitivity_analysis(
        TEST_ACCOUNT, SensitivityRunRequest(masking_rates=[0.4], seeds=[1])
    )
    assert len(bounded_svc._run_cache) == 3
    assert bounded_svc.get_cached_run(r2.run_id) is None
    assert bounded_svc.get_cached_run(r1.run_id) is not None
    assert bounded_svc.get_cached_run(r3.run_id) is not None
    assert bounded_svc.get_cached_run(r4.run_id) is not None

    # Determinism check across repeat executions
    repeat_r1 = bounded_svc.run_sensitivity_analysis(
        TEST_ACCOUNT, SensitivityRunRequest(masking_rates=[0.1], seeds=[1])
    )
    assert repeat_r1.scenarios == clean_r1.scenarios
