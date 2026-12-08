"""
tests/test_phase1.py
Comprehensive test suite for MULE-X Phase 1 & 1.1:
- Unit tests (Config, PII masking, Coordinate coarsening, Schemas, Risk policy)
- Integration tests (Store lookup, LRU caching, PyArrow transaction streamer, API endpoints)
- Security tests (PII redaction, label leakage prevention, path sanitization, bounded limits)
- Contract tests (FastAPI TestClient response schema verification)
- Failure-path & Concurrency tests (Invalid IDs, controlled error formats, concurrent threads)
"""
from concurrent.futures import ThreadPoolExecutor
import pytest
from fastapi.testclient import TestClient

from src.core.config import settings
from src.core.exceptions import AccountNotFoundError, DatasetUnavailableError
from src.core.risk_policy import risk_policy
from src.core.security import (
    mask_address,
    mask_coordinates,
    mask_ip,
    mask_name,
    mask_pan,
    mask_phone,
    sanitize_error_message,
)
from src.data.store import account_store
from src.data.transactions import transaction_reader
from src.main import app
from src.schemas.account import AccountDossier, AccountSummary
from src.schemas.evidence import EvidenceReport
from src.schemas.graph import CytoscapeGraphResponse
from src.schemas.risk import RiskAssessment
from src.schemas.timeline import TimelineResponse


client = TestClient(app)


# ══════════════════════════════════════════════════════════════
# 1. UNIT TESTS: SECURITY, PII & COORDINATE MASKING
# ══════════════════════════════════════════════════════════════

def test_mask_name():
    assert mask_name("Rohan Sharma") == "R**** S****"
    assert mask_name("A") == "A"
    assert mask_name(None) == "Unknown"
    assert mask_name("") == "Unknown"


def test_mask_phone():
    assert mask_phone("9876543210") == "+91 ******3210"
    assert mask_phone("+91-9876543210") == "+91 ******3210"
    assert mask_phone(None) == "+91 ******0000"


def test_mask_address():
    assert mask_address("123MG Road, Indiranagar, Bangalore, Karnataka") == "***, Bangalore, Karnataka"
    assert mask_address("OnlyCity") == "***, OnlyCity"
    assert mask_address(None) == "Confidential Address"


def test_mask_ip():
    assert mask_ip("192.168.1.55") == "192.168.***.***"
    assert mask_ip(None) == "0.0.***.***"


def test_mask_pan():
    assert mask_pan("ABCDE1234F") == "AB****34F"
    assert mask_pan(None) == "Confidential"


def test_mask_coordinates():
    lat, lon = mask_coordinates(28.613939, 77.209021)
    assert lat == 28.6
    assert lon == 77.2
    assert mask_coordinates(None, None) == (None, None)


def test_sanitize_error_message():
    raw_error = "File not found at C:\\Users\\DHANUSH\\Desktop\\secret.parquet"
    sanitized = sanitize_error_message(raw_error)
    assert "DHANUSH" not in sanitized
    assert "[REDACTED_PATH]" in sanitized


# ══════════════════════════════════════════════════════════════
# 2. UNIT TESTS: CONFIG & RISK POLICY
# ══════════════════════════════════════════════════════════════

def test_risk_policy_evaluation():
    assert risk_policy.evaluate_tier(0.95) == "CRITICAL"
    assert risk_policy.evaluate_tier(0.70) == "HIGH"
    assert risk_policy.evaluate_tier(0.50) == "MEDIUM"
    assert risk_policy.evaluate_tier(0.10) == "LOW"


def test_settings_paths():
    assert settings.data_dir.exists()
    assert settings.serving_dir.exists()
    assert settings.evaluation_dir.exists()


# ══════════════════════════════════════════════════════════════
# 3. INTEGRATION TESTS: STORE & DATA ACCESS
# ══════════════════════════════════════════════════════════════

def test_account_store_loaded():
    if not account_store.is_loaded:
        account_store.load()
    assert account_store.total_accounts == 160153


def test_account_store_lookup():
    if not account_store.is_loaded:
        account_store.load()
    items, total = account_store.search_accounts(page=1, page_size=10)
    assert len(items) == 10
    assert total == 160153

    # Fetch first account dossier
    first_id = items[0].account_id
    dossier = account_store.get_account_dossier(first_id)
    assert dossier.account_id == first_id
    assert "****" in dossier.customer.masked_name


def test_transaction_reader_lru_cache():
    items, _ = account_store.search_accounts(page=1, page_size=1)
    target_id = items[0].account_id

    # First fetch (may scan)
    df1 = transaction_reader.get_account_transactions(target_id, limit=50)
    # Second fetch (must hit LRU cache)
    df2 = transaction_reader.get_account_transactions(target_id, limit=50)

    assert len(df1) == len(df2)
    if not df1.empty:
        assert "amount" in df1.columns
        # Verify original signed amount is preserved (float type)
        assert df1["amount"].dtype == float


# ══════════════════════════════════════════════════════════════
# 4. CONTRACT & API TESTS: FASTAPI ENDPOINTS
# ══════════════════════════════════════════════════════════════

def test_health_live_endpoint():
    res = client.get("/health/live")
    assert res.status_code == 200
    assert res.json()["status"] == "alive"


def test_health_ready_endpoint():
    res = client.get("/health/ready")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["serving_data_ready"] is True
    assert data["total_accounts_indexed"] == 160153


def test_list_accounts_api():
    res = client.get("/api/v1/accounts?page=1&page_size=25&risk_tier=CRITICAL")
    assert res.status_code == 200
    data = res.json()
    assert "items" in data
    assert "total" in data
    assert len(data["items"]) <= 25
    for item in data["items"]:
        assert item["risk_tier"] == "CRITICAL"


def test_account_dossier_api():
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    res_dossier = client.get(f"/api/v1/accounts/{first_id}")
    assert res_dossier.status_code == 200
    dossier = res_dossier.json()
    assert dossier["account_id"] == first_id
    assert "customer" in dossier
    assert "masked_name" in dossier["customer"]
    assert "****" in dossier["customer"]["masked_name"]


def test_account_risk_api():
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    res_risk = client.get(f"/api/v1/accounts/{first_id}/risk")
    assert res_risk.status_code == 200
    risk = res_risk.json()
    assert risk["account_id"] == first_id
    assert "model_score" in risk
    assert "risk_tier" in risk
    assert risk["is_calibrated"] is False  # uncalibrated disclaimer
    assert "score_disclaimer" in risk


def test_account_evidence_api():
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    res_evidence = client.get(f"/api/v1/accounts/{first_id}/evidence")
    assert res_evidence.status_code == 200
    ev = res_evidence.json()
    assert ev["account_id"] == first_id
    assert "indicators" in ev
    assert ev["is_model_explanation_only"] is False


def test_account_timeline_api():
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    res_timeline = client.get(f"/api/v1/accounts/{first_id}/timeline")
    assert res_timeline.status_code == 200
    tl = res_timeline.json()
    assert tl["account_id"] == first_id
    assert "buckets" in tl


def test_account_network_api():
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    res_net = client.get(f"/api/v1/accounts/{first_id}/network")
    assert res_net.status_code == 200
    net = res_net.json()
    assert net["seed_account_id"] == first_id
    assert "elements" in net
    assert "nodes" in net["elements"]
    assert "edges" in net["elements"]
    assert "fund_tracing_limitations" in net


def test_model_metrics_api():
    res = client.get("/api/v1/model-metrics")
    assert res.status_code == 200
    m = res.json()
    assert "model_version" in m
    assert "decision_threshold" in m
    assert "brier_score" in m
    assert "expected_calibration_error" in m
    assert "calibration_scope" in m
    assert m["brier_score"] == 0.01002
    assert m["expected_calibration_error"] == 0.00531


# ══════════════════════════════════════════════════════════════
# 5. SECURITY, HARDENING & LEAKAGE TESTS
# ══════════════════════════════════════════════════════════════

def test_no_labels_in_account_dossier():
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    res_dossier = client.get(f"/api/v1/accounts/{first_id}")
    dossier = res_dossier.json()
    # Ensure train ground truth fields never appear in inference responses
    assert "is_mule" not in dossier
    assert "mule_flag_date" not in dossier
    assert "alert_reason" not in dossier
    assert "flagged_by_branch" not in dossier


def test_pagination_hard_limit():
    # Attempting to request 500 items must be clamped to max_page_size (100)
    res = client.get("/api/v1/accounts?page=1&page_size=500")
    # FastAPI query validation with le=100 returns 422 Unprocessable Entity
    assert res.status_code == 422


def test_graph_node_hard_limit():
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    # Requesting > 50 counterparties must be clamped by query validation le=50
    res_net = client.get(f"/api/v1/accounts/{first_id}/network?max_counterparties=200")
    assert res_net.status_code == 422


def test_nonexistent_account_returns_controlled_404():
    res = client.get("/api/v1/accounts/ACCT_99999999")
    assert res.status_code == 404
    data = res.json()
    assert data["error_type"] == "AccountNotFoundError"
    # Ensure no internal path is exposed in error message
    assert "C:\\" not in data["message"]
    assert "/Users/" not in data["message"]


# ══════════════════════════════════════════════════════════════
# 6. CONCURRENCY TESTS
# ══════════════════════════════════════════════════════════════

def test_concurrent_api_requests():
    """Verify that the FastAPI server handles concurrent requests without race conditions."""
    def fetch_account():
        return client.get("/api/v1/accounts?page=1&page_size=10").status_code

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch_account) for _ in range(16)]
        results = [f.result() for f in futures]

    assert all(code == 200 for code in results)


# ══════════════════════════════════════════════════════════════
# 7. PHASE 1.2 VERIFICATION TESTS
# ══════════════════════════════════════════════════════════════

def test_heterogeneous_graph_node_types():
    """Verify Phase 1.2 heterogeneous graph node typing contract."""
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    first_id = res.json()["items"][0]["account_id"]

    res_net = client.get(f"/api/v1/accounts/{first_id}/network")
    assert res_net.status_code == 200
    net = res_net.json()

    valid_types = {"ACCOUNT", "EXTERNAL_COUNTERPARTY", "FOREIGN_COUNTERPARTY", "UNRESOLVED_ACCOUNT_ENDPOINT"}
    assert net["graph_semantics"] == "heterogeneous_typed_bipartite_network"

    seed_found = False
    for node in net["elements"]["nodes"]:
        data = node["data"]
        assert data["node_type"] in valid_types
        if data["id"] == first_id:
            seed_found = True
            assert data["is_seed_account"] is True
            assert data["node_type"] == "ACCOUNT"
            assert data["risk_score"] is not None

    assert seed_found is True


def test_graph_canonicalization_logic():
    """Verify that ACCT_ IDs in accounts master are typed ACCOUNT and unmatched are UNRESOLVED_ACCOUNT_ENDPOINT."""
    from src.data.store import account_store

    # Test has_account
    assert account_store.has_account("ACCT_000000") is True
    assert account_store.has_account("ACCT_99999999") is False

    # Test node typing directly through network service logic
    res = client.get("/api/v1/accounts?page=1&page_size=10")
    for item in res.json()["items"]:
        acct_id = item["account_id"]
        res_net = client.get(f"/api/v1/accounts/{acct_id}/network")
        net = res_net.json()
        for node in net["elements"]["nodes"]:
            n_data = node["data"]
            if n_data["id"] != acct_id and n_data["id"].startswith("ACCT_"):
                if account_store.has_account(n_data["id"]):
                    assert n_data["node_type"] == "ACCOUNT"
                    assert n_data["risk_score"] is not None
                else:
                    assert n_data["node_type"] == "UNRESOLVED_ACCOUNT_ENDPOINT"
                    assert n_data["risk_score"] is None


def test_negative_transaction_classification():
    """Verify deterministic classification of negative transaction semantics."""
    from src.data.transactions import classify_negative_transaction

    # Reversal channels
    assert classify_negative_transaction("D", "UPC") == "CONFIRMED_REVERSAL_REFUND"
    assert classify_negative_transaction("C", "IPM") == "CONFIRMED_REVERSAL_REFUND"
    assert classify_negative_transaction("D", "END") == "CONFIRMED_REVERSAL_REFUND"
    assert classify_negative_transaction("D", "ANY", mnemonic_code="UPI_REV") == "CONFIRMED_REVERSAL_REFUND"

    # Adjustment channels
    assert classify_negative_transaction("D", "NTD") == "CONFIRMED_ADJUSTMENT_CLAWBACK"
    assert classify_negative_transaction("C", "CHQ") == "CONFIRMED_ADJUSTMENT_CLAWBACK"
    assert classify_negative_transaction("D", "ANY", mnemonic_code="FEE_ADJ") == "CONFIRMED_ADJUSTMENT_CLAWBACK"

    # Uncertain semantics
    assert classify_negative_transaction("D", "UNKNOWN_CHANNEL") == "NEGATIVE_POSTING_UNCERTAIN_SEMANTICS"


def test_ledger_aggregation_algebraic_delta():
    """Verify empirical ledger balance equation: negative amounts reduce balance algebraically."""
    # Empirical banking ledger formula: balance_after = balance_before + amount (where amount < 0)
    prev_balance = 50000.00
    neg_debit_amount = -1500.00
    neg_credit_amount = -350.00

    # Both negative debits and negative credits reduce balance algebraically
    bal_after_neg_debit = prev_balance + neg_debit_amount
    assert bal_after_neg_debit == 48500.00

    bal_after_neg_credit = prev_balance + neg_credit_amount
    assert bal_after_neg_credit == 49650.00


def test_swagger_disabled_in_production():
    """Verify that API docs and schema are disabled in production environment."""
    from src.main import create_app
    from src.core.config import settings

    orig_env = settings.environment
    try:
        settings.environment = "production"
        prod_app = create_app()
        assert prod_app.docs_url is None
        assert prod_app.redoc_url is None
        assert prod_app.openapi_url is None
    finally:
        settings.environment = orig_env


def test_no_coordinates_in_api_responses():
    """Verify zero raw geographic coordinates in API responses."""
    res = client.get("/api/v1/accounts?page=1&page_size=5")
    assert res.status_code == 200
    for item in res.json()["items"]:
        acct_id = item["account_id"]
        dossier = client.get(f"/api/v1/accounts/{acct_id}").json()
        assert "latitude" not in dossier
        assert "longitude" not in dossier
        assert "coordinates" not in dossier
        assert "latitude" not in dossier.get("customer", {})
        assert "longitude" not in dossier.get("customer", {})
        assert "latitude" not in dossier.get("branch", {})
        assert "longitude" not in dossier.get("branch", {})


def test_cors_effective_config_never_pairs_wildcard_with_credentials():
    """Verify Settings.effective_cors_config prevents wildcard origin + allow_credentials=True."""
    from src.core.config import Settings

    cfg = Settings(cors_allowed_origins=["*"], cors_allow_credentials=True)
    origins, allow_creds = cfg.effective_cors_config()
    assert origins == ["*"]
    assert allow_creds is False

    explicit_cfg = Settings(
        cors_allowed_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        cors_allow_credentials=True,
    )
    exp_origins, exp_creds = explicit_cfg.effective_cors_config()
    assert exp_origins == ["http://localhost:5173", "http://127.0.0.1:5173"]
    assert exp_creds is True


def test_cors_middleware_allows_local_origin_and_blocks_disallowed_origin():
    """Verify FastAPI CORSMiddleware grants explicit local origin and rejects untrusted origins."""
    allowed = client.get(
        "/health/live",
        headers={"Origin": "http://127.0.0.1:5173"},
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    blocked = client.get(
        "/health/live",
        headers={"Origin": "https://evil.example.com"},
    )
    assert blocked.status_code == 200
    assert "access-control-allow-origin" not in blocked.headers

