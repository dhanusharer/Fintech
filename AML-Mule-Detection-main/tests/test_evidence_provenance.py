"""
tests/test_evidence_provenance.py
Independent automated verification of Evidence Ledger assertions, provenance references,
epistemic boundaries, and zero-leakage enforcement.
"""
import pytest
from datetime import datetime
from src.data.store import account_store
from src.data.transactions import transaction_reader
from src.services.evidence_ledger import evidence_ledger_service
from src.schemas.evidence_ledger import AssertionType


@pytest.fixture(scope="module", autouse=True)
def setup_stores():
    if not account_store.is_loaded:
        account_store.load()


def test_evidence_provenance_and_integrity():
    """Verify that every assertion for ACCT_156301 traces to real records and satisfies contracts."""
    manifest = evidence_ledger_service.get_evidence_manifest("ACCT_156301")

    assert manifest.account_id == "ACCT_156301"
    assert manifest.total_assertions > 0
    assert len(manifest.assertions) == manifest.total_assertions

    seen_ids = set()
    cutoff_dt = datetime.fromisoformat("2025-06-30T23:59:59+00:00")

    for a in manifest.assertions:
        # 1. Unique assertion ID
        assert a.assertion_id not in seen_ids, f"Duplicate assertion ID: {a.assertion_id}"
        seen_ids.add(a.assertion_id)

        # 2. Cutoff enforcement: observation cutoff must be <= 2025-06-30
        assert "2025-06-30" in a.observation_cutoff

        # 3. No leakage from training labels
        assert "is_mule" not in str(a.value).lower()
        assert "mule_label" not in str(a.value).lower()

        # 4. Mandatory limitations
        assert len(a.limitations) >= 20, f"Limitation notice too short on {a.assertion_id}"

        # 5. Provenance references
        assert a.source_dataset == "RBIH_NFPC_Phase2_Frozen"
        assert len(a.source_table) > 0
        assert len(a.source_record_id) > 0
        assert len(a.source_refs) > 0

        # Check observed facts have exact table:key references
        if a.assertion_type == AssertionType.OBSERVED_FACT:
            assert any("accounts.parquet:account_id=" in ref for ref in a.source_refs)


def test_independent_recomputation_of_derived_indicators():
    """Independently recompute derived structuring clustering and compare with assertion."""
    account_id = "ACCT_156301"
    manifest = evidence_ledger_service.get_evidence_manifest(account_id)
    txns = transaction_reader.get_account_transactions(account_id, limit=500)

    # Check structuring assertion if present
    struct_assertions = [a for a in manifest.assertions if a.claim_code == "DERIVED_STRUCTURING_CLUSTER"]
    if struct_assertions:
        sa = struct_assertions[0]
        # Independent recomputation from raw transactions
        amounts = txns["amount"].abs().values
        in_band = (amounts >= 45000.0) & (amounts <= 50000.0)
        expected_count = int(in_band.sum())

        assert sa.value["count"] == expected_count, "Independently recomputed count does not match assertion!"

        # Verify referenced transaction IDs physically exist in txns DataFrame
        for ref in sa.source_refs:
            if ref.startswith("transactions:transaction_id="):
                tid = ref.split("=")[-1]
                assert tid in txns["transaction_id"].values, f"Referenced transaction {tid} does not exist in account history!"


def test_evidence_quality_profile_dimensions():
    """Verify that EvidenceQualityProfile reports separated dimensions without opaque collapsing."""
    from src.services.observability import observability_service

    manifest = evidence_ledger_service.get_evidence_manifest("ACCT_156301")
    obs = observability_service.get_observability_profile("ACCT_156301")
    qp = manifest.quality_profile

    assert 0.0 <= qp.source_traceability_rate <= 100.0
    assert qp.identifier_resolution_rate == obs.counterparty_resolution.account_formatted_match_rate
    assert qp.temporal_coverage_span_days >= 0
    assert 0.0 <= qp.required_fields_availability_pct <= 100.0
    assert qp.transformation_reproducible is True

    # Ensure authoritative leakage-free feature version is embedded in MODEL_INFERENCE provenance
    model_assertions = [
        a for a in manifest.assertions if a.assertion_type == AssertionType.MODEL_INFERENCE
    ]
    assert len(model_assertions) > 0
    assert "v4_128_leakage_free" in model_assertions[0].transformation_id
