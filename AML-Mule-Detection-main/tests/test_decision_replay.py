"""
tests/test_decision_replay.py
Phase 0.5B tests for 128-feature lineage, frozen contract alignment, canonical 128-feature
input fingerprinting, dynamic execution provenance, and frozen-model inference verification.
"""
import hashlib
import pickle
import numpy as np
import pandas as pd
import pytest

from src.core.config import settings
from src.data.store import account_store
from src.services.feature_lineage import (
    compute_model_input_fingerprint,
    feature_lineage_service,
)
from src.services.replay import ReplayService, canonical_json_serialize, replay_service


@pytest.fixture(scope="module", autouse=True)
def setup_stores():
    if not account_store.is_loaded:
        account_store.load()


def test_canonical_json_serialization_stability():
    """Verify that key ordering and whitespace variations produce identical binary digests."""
    dict_a = {"z_risk": 0.8500001, "a_account": "ACCT_123", "m_tier": "HIGH"}
    dict_b = {"a_account": "ACCT_123", "m_tier": "HIGH", "z_risk": 0.8500001}

    bytes_a = canonical_json_serialize(dict_a)
    bytes_b = canonical_json_serialize(dict_b)

    assert bytes_a == bytes_b
    assert hashlib.sha256(bytes_a).hexdigest() == hashlib.sha256(bytes_b).hexdigest()


def test_128_feature_lineage_inventory_order_and_unknown_provenance():
    """Verify all 128 frozen features match exact order and unknown/artifact-only provenance is explicit."""
    manifest = feature_lineage_service.get_lineage_manifest()
    fcols = feature_lineage_service.get_feature_cols()

    assert manifest is not None
    assert fcols is not None and len(fcols) == 128
    assert manifest["active_feature_count"] == 128

    entries = manifest["features"]
    assert len(entries) == 128
    assert [e["feature_name"] for e in entries] == fcols
    assert [e["position"] for e in entries] == list(range(128))

    by_name = {e["feature_name"]: e for e in entries}
    four_unresolved = [
        "f_bal_volatility",
        "f_bal_near_zero_v2",
        "f_amount_cv",
        "f_passthrough_index",
    ]
    for fname in four_unresolved:
        assert by_name[fname]["provenance_status"] == "UNKNOWN_PROVENANCE"
        assert by_name[fname]["generating_script_or_function"] is None

    # Downstream-mentioned features without builders must NOT pretend SOURCE_REPRODUCIBLE
    assert by_name["f_graph_in_degree"]["provenance_status"] == "ARTIFACT_ONLY"
    assert by_name["f_dormant_months"]["provenance_status"] == "ARTIFACT_ONLY"

    contract = manifest["frozen_contract_checks"]
    assert contract["duplicate_account_ids"] == 0
    assert contract["all_128_ordered_columns_present"] is True
    assert contract["aligned_with_account_dimension"] is True
    assert contract["aligned_with_account_predictions"] is True


def test_account_id_uniqueness_and_alignment_live():
    """Verify frozen feature matrix account_ids are unique and aligned with serving dimension."""
    matrix_path = feature_lineage_service.feature_matrix_path
    df_ids = pd.read_parquet(matrix_path, columns=["account_id"])
    assert df_ids["account_id"].duplicated().sum() == 0
    assert len(df_ids) == account_store.total_accounts
    assert all(account_store.has_account(aid) for aid in df_ids["account_id"].head(50))


def test_input_fingerprint_determinism_tampering_reordering_and_nulls():
    """Verify fingerprint determinism, value sensitivity, order sensitivity, and null != 0 distinction."""
    fcols = feature_lineage_service.get_feature_cols()
    assert fcols is not None
    vec_res = feature_lineage_service.get_account_feature_vector("ACCT_156301")
    assert vec_res is not None
    ordered_cols, vals = vec_res
    assert ordered_cols == fcols

    h1, meta1 = compute_model_input_fingerprint(
        "ACCT_156301", ordered_cols, vals, "v4_128_leakage_free", "2025-06-30T23:59:59Z", "feature_lineage_v1.0"
    )
    h2, _ = compute_model_input_fingerprint(
        "ACCT_156301", ordered_cols, vals, "v4_128_leakage_free", "2025-06-30T23:59:59Z", "feature_lineage_v1.0"
    )
    assert h1 == h2 and len(h1) == 64
    assert meta1["feature_count"] == 128
    assert meta1["raw_feature_values_redacted"] is True
    # ACCT_156301 has null f_bal_near_zero_v2 explicitly captured in metadata
    assert "f_bal_near_zero_v2" in meta1["null_feature_names"]

    # Mutating a single feature value must alter fingerprint
    changed_vals = dict(vals)
    changed_vals[ordered_cols[0]] = float(vals[ordered_cols[0]]) + 1.0
    h_val_changed, _ = compute_model_input_fingerprint(
        "ACCT_156301", ordered_cols, changed_vals, "v4_128_leakage_free", "2025-06-30T23:59:59Z", "feature_lineage_v1.0"
    )
    assert h_val_changed != h1

    # Reordering feature columns must alter fingerprint
    reordered_cols = list(ordered_cols)
    reordered_cols[0], reordered_cols[1] = reordered_cols[1], reordered_cols[0]
    h_reordered, _ = compute_model_input_fingerprint(
        "ACCT_156301", reordered_cols, vals, "v4_128_leakage_free", "2025-06-30T23:59:59Z", "feature_lineage_v1.0"
    )
    assert h_reordered != h1

    # Explicit null vs 0.0 distinction
    null_vals = dict(vals)
    zero_vals = dict(vals)
    null_vals["f_bal_near_zero_v2"] = np.nan
    zero_vals["f_bal_near_zero_v2"] = 0.0
    h_null, _ = compute_model_input_fingerprint(
        "ACCT_156301", ordered_cols, null_vals, "v4_128_leakage_free", "2025-06-30T23:59:59Z", "feature_lineage_v1.0"
    )
    h_zero, _ = compute_model_input_fingerprint(
        "ACCT_156301", ordered_cols, zero_vals, "v4_128_leakage_free", "2025-06-30T23:59:59Z", "feature_lineage_v1.0"
    )
    assert h_null != h_zero


def test_replay_manifest_structure_dynamic_provenance_and_dirty_tree():
    """Verify ReplayManifestResponse uses dynamic execution metadata and captures dirty workspace."""
    manifest = replay_service.get_replay_manifest("ACCT_156301")

    assert manifest.manifest_schema_version == "replay_manifest_v2.0"
    assert manifest.account_id == "ACCT_156301"
    assert manifest.model_version == "v7_GBDT_Ensemble"
    assert manifest.model_registry_version == "model_registry_v2.2_frozen_claims"
    assert manifest.feature_version == "v4_128_leakage_free"
    assert manifest.feature_lineage_manifest_version == "feature_lineage_v1.0"
    assert manifest.input_fingerprint_status == "VERIFIED_128_FEATURES"
    assert manifest.inference_replay_status == "VERIFIED_MATCH"
    assert manifest.inference_abs_error is not None and manifest.inference_abs_error <= 1e-6
    assert manifest.determinism_verified is True

    # Dynamic provenance checks
    assert len(manifest.canonical_input_hash) == 64
    assert manifest.input_features_hash == manifest.canonical_input_hash
    assert len(manifest.canonical_output_hash) == 64
    assert len(manifest.feature_config_checksum) == 64
    assert manifest.source_code_fingerprint is not None and len(manifest.source_code_fingerprint) == 64
    assert manifest.dependency_lockfile_sha256 != "MISSING_FILE"
    assert "lightgbm" in manifest.package_versions
    assert "all_features_v4.parquet" in manifest.dataset_checksum_manifest
    assert manifest.assessment_timestamp != "2026-11-23T00:00:00Z"

    # Dirty tree representation must be explicit when workspace is dirty
    if manifest.git_working_tree_dirty:
        assert manifest.dirty_file_count is not None and manifest.dirty_file_count > 0
        assert "does not identify current execution code" in manifest.reproducibility_notes.lower()

    # No sensitive raw 128-feature values exposed publicly
    assert manifest.canonical_input_features.get("raw_feature_values_redacted") is True


def test_actual_live_historical_replay():
    """Verify frozen-model historical inference replay succeeds within 1e-6 tolerance."""
    success, message = replay_service.verify_historical_replay("ACCT_156301")
    assert success is True, f"Replay verification failed: {message}"
    assert "bit-identical" in message.lower()


def test_tamper_detection_on_replayed_assessment():
    """Verify altering an input metadata/feature value alters hash and detects tampering."""
    manifest = replay_service.get_replay_manifest("ACCT_156301")
    tampered_inputs = manifest.canonical_input_features.copy()
    tampered_inputs["avg_balance"] = 9999999.99

    tampered_hash = hashlib.sha256(canonical_json_serialize(tampered_inputs)).hexdigest()
    assert tampered_hash != manifest.canonical_input_hash


def test_replay_mismatch_reporting(monkeypatch):
    """Verify verify_historical_replay reports SCORE_MISMATCH cleanly when stored score diverges."""
    svc = ReplayService()
    orig_get = svc.store.get_account_record

    def spoofed_record(acct_id: str):
        rec = dict(orig_get(acct_id))
        rec["model_score"] = 0.123456  # mismatched stored score
        return rec

    monkeypatch.setattr(svc.store, "get_account_record", spoofed_record)
    inf_res = svc.verify_model_inference("ACCT_156301", tolerance=1e-6)
    assert inf_res["status"] == "SCORE_MISMATCH"
    assert inf_res["within_tolerance"] is False
    assert inf_res["abs_error"] > 0.5

    ok, msg = svc.verify_historical_replay("ACCT_156301")
    assert ok is False
    assert "SCORE_MISMATCH" in msg


def test_inference_verification_when_artifacts_unavailable(tmp_path, monkeypatch):
    """Verify graceful ARTIFACTS_UNAVAILABLE reporting when model artifacts are missing."""
    svc = ReplayService()
    empty_models = tmp_path / "missing_models"
    empty_models.mkdir()
    monkeypatch.setattr(settings, "models_dir", empty_models)

    inf_res = svc.verify_model_inference("ACCT_156301")
    assert inf_res["status"] == "ARTIFACTS_UNAVAILABLE"
    assert inf_res["within_tolerance"] is False
    assert inf_res["replayed_score"] is None

    ok, _ = svc.verify_historical_replay("ACCT_156301")
    assert ok is False
