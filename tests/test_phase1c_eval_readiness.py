"""
tests/test_phase1c_eval_readiness.py
Fast, deterministic, zero-PII automated verification for Phase 1C Milestone M5
(Scientific Evaluation Readiness, Leakage Controls & Structural-vs-ML Robustness Boundaries).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from scripts import phase1c_eval_diagnostics as diag
from src.ml.motifs.contracts import (
    AccountMotifAnalysisResult,
    CoverageStatus,
    DetectionStatus,
    HistoryCoverageReport,
    MotifRuleEvaluation,
    MotifType,
    RuleStatus,
)
from src.ml.motifs.motif_features import MOTIF_FEATURE_VERSION, extract_motif_summary_features
from src.schemas.sensitivity import (
    MaskingStrategy,
    RankStabilityStatus,
    RecommendationStability,
    SensitivityRunRequest,
)
from src.services.sensitivity import SensitivityService

ROOT_DIR = Path(__file__).resolve().parent.parent


def _synthetic_customer_grouped_df() -> pd.DataFrame:
    """
    Build a 30-account synthetic dataset across 24 unique customers including
    multi-account customers (one mixed-label customer owning both 0 and 1).
    """
    rows = [
        # Mixed-label 2-account customer
        {"account_id": "SYN_A00", "customer_id": "SYN_C_MIXED", "is_mule": 0},
        {"account_id": "SYN_A01", "customer_id": "SYN_C_MIXED", "is_mule": 1},
        # Positive 2-account customer
        {"account_id": "SYN_A02", "customer_id": "SYN_C_POS2", "is_mule": 1},
        {"account_id": "SYN_A03", "customer_id": "SYN_C_POS2", "is_mule": 1},
        # Negative 2-account customer
        {"account_id": "SYN_A04", "customer_id": "SYN_C_NEG2", "is_mule": 0},
        {"account_id": "SYN_A05", "customer_id": "SYN_C_NEG2", "is_mule": 0},
    ]
    # 7 more single-account positives + 17 single-account negatives
    for idx in range(6, 13):
        rows.append(
            {"account_id": f"SYN_A{idx:02d}", "customer_id": f"SYN_C{idx:02d}", "is_mule": 1}
        )
    for idx in range(13, 30):
        rows.append(
            {"account_id": f"SYN_A{idx:02d}", "customer_id": f"SYN_C{idx:02d}", "is_mule": 0}
        )
    return pd.DataFrame(rows)


def test_frozen_motif_catalog_and_sha256(tmp_path: Path):
    catalog_path = ROOT_DIR / "configs" / "motif_rules_v1.yaml"
    res = diag.check_frozen_motif_catalog(catalog_path)

    assert res["passed"] is True, res["errors"]
    assert res["sha256"] == diag.FROZEN_MOTIF_CATALOG_SHA256
    assert res["version"] == "1.0.0"
    assert res["episode_grouping_rule_version"] == "episode_v1.0"
    assert res["observation_cutoff_utc"] == "2025-06-30T23:59:59Z"
    assert res["rule_count"] == 6
    assert res["episode_gap_hours"] == diag.EXPECTED_EPISODE_GAPS
    assert res["rule_statuses"] == diag.EXPECTED_RULE_STATUSES
    assert res["motif_feature_version"] == "motif_v1.0"

    # Tampered catalog (changed rule status to VALIDATED and mismatched SHA-256) must fail
    tampered_text = catalog_path.read_text(encoding="utf-8").replace(
        'status: "EXPERIMENTAL"', 'status: "VALIDATED"', 1
    )
    tampered_path = tmp_path / "tampered_motif_rules.yaml"
    tampered_path.write_text(tampered_text, encoding="utf-8")

    tampered_res = diag.check_frozen_motif_catalog(tampered_path)
    assert tampered_res["passed"] is False
    assert any("SHA-256 mismatch" in e for e in tampered_res["errors"])
    assert any("VALIDATED" in e for e in tampered_res["errors"])

    # Threshold tampering (72h -> 48h) must fail even when expected_sha256 is None
    thresh_tampered_text = catalog_path.read_text(encoding="utf-8").replace(
        "FAN_IN: 72", "FAN_IN: 48", 1
    )
    thresh_tampered_path = tmp_path / "threshold_tampered_motif_rules.yaml"
    thresh_tampered_path.write_text(thresh_tampered_text, encoding="utf-8")

    thresh_res = diag.check_frozen_motif_catalog(
        thresh_tampered_path, expected_sha256=None
    )
    assert thresh_res["passed"] is False
    assert any("Episode gap hours mismatch" in e for e in thresh_res["errors"])

    # Rule time_window_hours tampering (24h -> 12h) must also fail when expected_sha256 is None
    win_tampered_text = catalog_path.read_text(encoding="utf-8").replace(
        "time_window_hours: 24", "time_window_hours: 12", 1
    )
    win_tampered_path = tmp_path / "window_tampered_motif_rules.yaml"
    win_tampered_path.write_text(win_tampered_text, encoding="utf-8")

    win_res = diag.check_frozen_motif_catalog(
        win_tampered_path, expected_sha256=None
    )
    assert win_res["passed"] is False
    assert any("time_window_hours mismatch" in e for e in win_res["errors"])


def test_stratified_group_kfold_disjoint_and_deterministic():
    df = _synthetic_customer_grouped_df()
    res = diag.verify_customer_grouped_splits(
        df, label_col="is_mule", group_col="customer_id", n_splits=5, random_state=42
    )

    assert res["passed"] is True
    assert res["n_splits"] == 5
    assert res["n_samples"] == len(df)
    assert res["max_group_overlap"] == 0
    assert res["coverage_ratio"] == 1.0
    assert res["deterministic"] is True
    assert all(size > 0 for size in res["fold_sizes"])
    assert sum(res["fold_sizes"]) == len(df)


def test_stratified_group_kfold_edge_cases_rejected():
    df = _synthetic_customer_grouped_df()

    # (a) Null customer_id must be rejected cleanly
    df_null = df.copy()
    df_null.loc[0, "customer_id"] = None
    with pytest.raises(ValueError, match="null"):
        diag.verify_customer_grouped_splits(df_null)

    # (b) n_unique_groups < n_splits (which silently produces empty folds in sklearn 1.1.3)
    df_few_groups = pd.DataFrame(
        {
            "account_id": [f"A{i}" for i in range(10)],
            "customer_id": [f"C{i % 3}" for i in range(10)],
            "is_mule": [i % 2 for i in range(10)],
        }
    )
    with pytest.raises(ValueError, match="n_unique_groups"):
        diag.verify_customer_grouped_splits(df_few_groups, n_splits=5)

    # (c) n_samples < n_splits
    df_tiny = df.iloc[:4].copy()
    with pytest.raises(ValueError, match="n_samples"):
        diag.verify_customer_grouped_splits(df_tiny, n_splits=5)

    # (d) Single class only
    df_one_class = df.copy()
    df_one_class["is_mule"] = 0
    with pytest.raises(ValueError, match="at least 2 classes"):
        diag.verify_customer_grouped_splits(df_one_class, n_splits=5)

    # (e) Manually tampered leaky fold assignment splitting SYN_C_MIXED across fold 0 and fold 1
    leaky_folds = [0, 1] + [(i % 5) for i in range(2, len(df))]
    with pytest.raises(ValueError, match="Customer group leakage"):
        diag.verify_customer_grouped_splits(df, fold_assignments=leaky_folds)


def test_train_test_leakage_boundary_checks():
    # Clean synthetic split with 1 shared customer across train and test
    train_df = pd.DataFrame(
        {
            "account_id": ["A1", "A2", "A3", "A4"],
            "is_mule": [1, 0, 0, 0],
        }
    )
    test_df = pd.DataFrame({"account_id": ["A5", "A6"]})
    linkage_df = pd.DataFrame(
        {
            "account_id": ["A1", "A2", "A3", "A4", "A5", "A6"],
            "customer_id": ["C1", "C2", "C3", "C4", "C1", "C6"],  # C1 shared
        }
    )

    clean = diag.check_train_test_leakage_boundaries(train_df, test_df, linkage_df)
    assert clean["passed"] is True
    assert clean["account_overlap_count"] == 0
    assert clean["shared_customer_ids_count"] == 1
    assert clean["shared_customer_train_positive_count"] == 1
    assert clean["holdout_untouched"] is False
    assert clean["shared_customer_disclosure_required"] is True

    # Leaky test_accounts containing is_mule column must fail
    leaky_label_test = test_df.assign(is_mule=[0, 1])
    bad_label = diag.check_train_test_leakage_boundaries(train_df, leaky_label_test, linkage_df)
    assert bad_label["passed"] is False
    assert any("forbidden" in e.lower() for e in bad_label["errors"])

    # Overlapping account_id between train and test must fail
    overlapping_test = pd.DataFrame({"account_id": ["A1", "A6"]})
    bad_overlap = diag.check_train_test_leakage_boundaries(train_df, overlapping_test, linkage_df)
    assert bad_overlap["passed"] is False
    assert bad_overlap["account_overlap_count"] == 1

    # Verify real repository parquet metadata & exact boundary invariants if present
    train_path = ROOT_DIR / "data" / "train_labels.parquet"
    test_path = ROOT_DIR / "data" / "test_accounts.parquet"
    link_path = ROOT_DIR / "data" / "customer_account_linkage.parquet"
    if train_path.exists() and test_path.exists() and link_path.exists():
        test_schema = pq.read_schema(test_path)
        assert test_schema.names == ["account_id"]
        assert "is_mule" not in test_schema.names

        real_res = diag.check_train_test_leakage_boundaries(
            pd.read_parquet(train_path, columns=["account_id", "is_mule"]),
            pd.read_parquet(test_path, columns=["account_id"]),
            pd.read_parquet(link_path, columns=["account_id", "customer_id"]),
        )
        assert real_res["passed"] is True
        assert real_res["train_accounts_count"] == 96091
        assert real_res["test_accounts_count"] == 64062
        assert real_res["account_overlap_count"] == 0
        assert real_res["shared_customer_ids_count"] == 343
        assert real_res["holdout_untouched"] is False


def test_forbidden_feature_column_guard():
    fcols_path = ROOT_DIR / "models" / "feature_cols.pkl"
    v4_path = ROOT_DIR / "features" / "all_features_v4.parquet"
    with open(fcols_path, "rb") as f:
        active_cols = pickle.load(f)

    all_v4_cols = pq.read_schema(v4_path).names if v4_path.exists() else None
    real_res = diag.check_forbidden_feature_columns(
        active_cols, all_feature_cols=all_v4_cols, expected_active_count=128
    )
    assert real_res["passed"] is True, real_res["errors"]
    assert real_res["active_feature_count"] == 128
    assert real_res["forbidden_found"] == []
    if all_v4_cols is not None:
        assert real_res["excluded_from_matrix_count"] == 19

    # Injecting forbidden freeze/hotspot/cp2 columns must fail
    for bad_col in ("f_account_frozen", "f_branch_is_hotspot", "f_cp2_max_mule_score"):
        injected = list(active_cols[:-1]) + [bad_col]
        bad_res = diag.check_forbidden_feature_columns(injected, expected_active_count=128)
        assert bad_res["passed"] is False
        assert bad_col in bad_res["forbidden_found"]

    # Safe exceptions remain allowed
    safe_res = diag.check_forbidden_feature_columns(
        ["f_txn_count", "f_branch_mule_rate_v2", "f_branch_is_hotspot_v2"],
        expected_active_count=None,
    )
    assert safe_res["passed"] is True

    # Additive motif_v1.0 feature extractor keeps UNSUPPORTED/INSUFFICIENT_HISTORY as None
    dummy_cov = HistoryCoverageReport()
    dummy_result = AccountMotifAnalysisResult(
        account_id="SYNTH_ACCT",
        catalogue_version="1.0.0",
        observation_cutoff="2025-06-30T23:59:59Z",
        direction_semantics_verified=False,
        coverage_status=CoverageStatus.COMPLETE,
        history_coverage=dummy_cov,
        rule_evaluations=[
            MotifRuleEvaluation(
                rule_id="MOTIF_FAN_IN_V1",
                rule_version="1.0.0",
                motif_type=MotifType.FAN_IN,
                rule_status=RuleStatus.EXPERIMENTAL,
                detection_status=DetectionStatus.UNSUPPORTED,
                candidate_count=0,
                reason="Direction unverified",
                limitations="Synthetic",
            ),
            MotifRuleEvaluation(
                rule_id="MOTIF_BURST_ACTIVITY_V1",
                rule_version="1.0.0",
                motif_type=MotifType.BURST_ACTIVITY,
                rule_status=RuleStatus.POLICY_ALIGNED,
                detection_status=DetectionStatus.INSUFFICIENT_HISTORY,
                candidate_count=0,
                reason="<60d history",
                limitations="Synthetic",
            ),
            MotifRuleEvaluation(
                rule_id="MOTIF_REPEATED_AMOUNT_V1",
                rule_version="1.0.0",
                motif_type=MotifType.REPEATED_AMOUNT_PATTERN,
                rule_status=RuleStatus.EXPERIMENTAL,
                detection_status=DetectionStatus.NOT_DETECTED,
                candidate_count=0,
                reason="None detected",
                limitations="Synthetic",
            ),
        ],
        generated_at="2026-11-26T00:00:00Z",
    )
    feat_dict = extract_motif_summary_features(dummy_result)
    assert feat_dict["motif_feature_version"] == MOTIF_FEATURE_VERSION == "motif_v1.0"
    assert feat_dict["m_fan_in_count"] is None
    assert feat_dict["m_burst_activity_count"] is None
    assert feat_dict["m_repeated_amount_count"] == 0


def test_sensitivity_service_structural_only_and_20pct_cliff(monkeypatch: pytest.MonkeyPatch):
    synth_txns = pd.DataFrame(
        [
            {
                "transaction_id": f"TX_{i:02d}",
                "account_id": "SYNTH_SENS_ACCT",
                "counterparty_id": f"CP_{i:02d}",
                "amount": 1000.0,
                "ts": f"2025-01-{i + 1:02d}T12:00:00Z",
            }
            for i in range(10)
        ]
    )

    svc = SensitivityService(max_cache_size=4)
    monkeypatch.setattr(
        svc.store,
        "get_account_record",
        lambda acct_id: {"account_id": acct_id, "model_score": 0.72, "risk_tier": "HIGH"},
    )
    monkeypatch.setattr(svc.store, "has_account", lambda acct_id: False)
    monkeypatch.setattr(
        svc.txn_mgr,
        "get_account_transactions",
        lambda acct_id, limit=2000: synth_txns.head(limit).copy(),
    )

    req = SensitivityRunRequest(
        strategies=[MaskingStrategy.RANDOM_EDGE_MASKING],
        masking_rates=[0.10, 0.20],
        seeds=[42],
    )
    resp = svc.run_sensitivity_analysis("SYNTH_SENS_ACCT", req)

    assert resp.ml_model_rescored is False
    assert resp.evaluation_scope == "STRUCTURAL_NETWORK_ONLY"
    assert "NOT re-executed" in resp.stability_scope_note
    assert len(resp.scenarios) == 2

    sc_10, sc_20 = resp.scenarios[0], resp.scenarios[1]
    assert sc_10.model_score_invariant is True
    assert sc_10.risk_score_delta == 0.0
    assert sc_10.simulated_risk_score == 0.72
    assert sc_10.degree_delta_pct == -10.0
    assert sc_10.volume_retention_pct == 90.0
    assert sc_10.rank_stability == RankStabilityStatus.STABLE
    assert sc_10.recommendation_stability == RecommendationStability.UNCHANGED

    # 20% cliff: vol retention is 80.0% (>=75.0%), yet abs(-20.0%) > 15.0% forces MODERATE_SHIFT
    assert sc_20.model_score_invariant is True
    assert sc_20.risk_score_delta == 0.0
    assert sc_20.simulated_risk_score == 0.72
    assert sc_20.degree_delta_pct == -20.0
    assert sc_20.volume_retention_pct == 80.0
    assert sc_20.rank_stability == RankStabilityStatus.MODERATE_SHIFT
    assert sc_20.recommendation_stability == RecommendationStability.ATTENUATED

    boundary_check = diag.check_sensitivity_claim_boundaries(resp)
    assert boundary_check["passed"] is True, boundary_check["errors"]
    assert boundary_check["saw_20pct_cliff_boundary"] is True


def test_diagnostics_cli_exit_zero_and_zero_pii(capsys: pytest.CaptureFixture[str]):
    exit_code = diag.main(["--skip-data"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["status"] == "PASS"
    assert payload["zero_untouched_holdout_disclosed"] is True
    assert payload["pii_exposed"] is False

    checks = payload["checks"]
    assert checks["frozen_motif_catalog"]["passed"] is True
    assert checks["protected_artifacts"]["passed"] is True
    assert checks["protected_artifacts"]["verified_count"] == 11
    assert checks["protected_artifacts"]["total_expected"] == 11
    assert checks["protected_artifacts"]["mismatches"] == []
    assert checks["protected_artifacts"]["missing"] == []
    assert all(
        item["matched"] is True
        for item in checks["protected_artifacts"]["artifacts"].values()
    )
    assert checks["model_registry_claims"]["passed"] is True
    assert checks["forbidden_feature_columns"]["passed"] is True
    assert checks["forbidden_feature_columns"]["safe_exceptions_present"] == []
    assert checks["sensitivity_claim_boundaries"]["passed"] is True
    assert checks["sensitivity_claim_boundaries"]["ml_model_rescored"] is False
    assert (
        checks["sensitivity_claim_boundaries"]["evaluation_scope"]
        == "STRUCTURAL_NETWORK_ONLY"
    )

    lowered = captured.out.lower()
    forbidden_tokens = (
        "customer_name",
        "phone_number",
        "email",
        "date_of_birth",
        "pan_number",
        "aadhaar",
        "masked_name",
        "masked_phone",
        "masked_address",
        "customer_id_list",
        "acct_",
        "cust_",
    )
    for token in forbidden_tokens:
        assert token not in lowered, f"Forbidden PII/ID token '{token}' found in CLI output"


def test_protected_artifacts_mismatch_and_audit_transparency_notes(tmp_path: Path):
    # Real repository artifacts must verify 11/11 and include the 3 ORIGINAL_REQUEST.md typo notes
    real_res = diag.check_protected_artifacts(ROOT_DIR)
    assert real_res["passed"] is True
    assert real_res["verified_count"] == 11
    assert real_res["mismatches"] == []
    notes = real_res["audit_transparency_notes"]
    assert set(notes.keys()) == {
        "models/xgb_models.pkl",
        "models/cb_models.pkl",
        "models/ensemble_weights.pkl",
    }
    assert "d718" in notes["models/xgb_models.pkl"]["prompt_transcribed_sha256"]
    assert "d178" in notes["models/xgb_models.pkl"]["verified_baseline_sha256"]
    assert "e402c" in notes["models/cb_models.pkl"]["prompt_transcribed_sha256"]
    assert "e432c" in notes["models/cb_models.pkl"]["verified_baseline_sha256"]
    assert "400c4" in notes["models/ensemble_weights.pkl"]["prompt_transcribed_sha256"]
    assert "402c4" in notes["models/ensemble_weights.pkl"]["verified_baseline_sha256"]

    # Tampered file in tmp_path must fail with mismatch reported
    tampered_file = tmp_path / "models" / "dummy_artifact.pkl"
    tampered_file.parent.mkdir(parents=True, exist_ok=True)
    tampered_file.write_bytes(b"original-bytes")
    expected_sha = diag.compute_sha256(tampered_file)

    tampered_file.write_bytes(b"tampered-bytes")
    mismatch_res = diag.check_protected_artifacts(
        tmp_path,
        expected_hashes={
            "models/dummy_artifact.pkl": expected_sha,
            "models/missing_artifact.pkl": expected_sha,
        },
    )
    assert mismatch_res["passed"] is False
    assert mismatch_res["verified_count"] == 0
    assert mismatch_res["mismatches"] == ["models/dummy_artifact.pkl"]
    assert mismatch_res["missing"] == ["models/missing_artifact.pkl"]

    # Explicit empty expected_hashes must not silently fall back to PROTECTED_ARTIFACT_SHA256S
    empty_res = diag.check_protected_artifacts(tmp_path, expected_hashes={})
    assert empty_res["passed"] is True
    assert empty_res["total_expected"] == 0


def test_model_registry_claims_boundaries(tmp_path: Path):
    reg_path = ROOT_DIR / "models" / "model_registry.json"
    real_res = diag.check_model_registry_claims(reg_path)
    assert real_res["passed"] is True, real_res["errors"]
    for key in (
        "validation_boundary",
        "external_generalization_status",
        "expert_validation_status",
        "sensitivity_extrapolation_status",
        "the_20pct_cliff_mechanism",
        "separation_of_concerns",
    ):
        assert key in real_res["governance_boundary_keys"]

    # Missing boundary wording / keys must fail
    reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
    reg_data["frozen_model_claims_and_governance_boundaries"]["external_generalization_status"] = (
        "Claimed externally validated"
    )
    del reg_data["frozen_model_claims_and_governance_boundaries"]["separation_of_concerns"]
    bad_reg_path = tmp_path / "bad_registry.json"
    bad_reg_path.write_text(json.dumps(reg_data), encoding="utf-8")

    bad_res = diag.check_model_registry_claims(bad_reg_path)
    assert bad_res["passed"] is False
    assert any("separation_of_concerns" in e for e in bad_res["errors"])
    assert any("UNVERIFIED" in e for e in bad_res["errors"])


def test_account_dimension_and_metrics_reconciliation():
    acct_dim_path = ROOT_DIR / "data" / "serving" / "account_dimension.parquet"
    metrics_path = ROOT_DIR / "output" / "metrics.json"
    if acct_dim_path.exists() and metrics_path.exists():
        dim_schema = pq.read_schema(acct_dim_path)
        for col in ("is_mule", "mule_flag_date", "alert_reason", "flagged_by_branch"):
            assert col not in dim_schema.names

        res = diag.check_account_dimension_and_metrics_reconciliation(ROOT_DIR)
        assert res["passed"] is True, res["errors"]
        assert res["account_dimension"]["num_rows"] == 160153
        assert res["account_dimension"]["null_customer_id"] == 0
        assert res["account_dimension"]["train_split_count"] == 96091
        assert res["account_dimension"]["test_split_count"] == 64062
        assert res["account_dimension"]["forbidden_label_cols_found"] == []
        assert res["metrics_reconciliation"]["auc_roc"] == 0.95078
        assert res["metrics_reconciliation"]["best_f1"] == 0.79628
        assert res["metrics_reconciliation"]["n_train"] == 96091
        assert res["metrics_reconciliation"]["n_features"] == 128
        assert res["metrics_reconciliation"]["registry_reconciled"] is True


def test_scientific_evaluation_doc_r5_completeness():
    doc_path = ROOT_DIR / "docs" / "phase1c_scientific_evaluation.md"
    text = doc_path.read_text(encoding="utf-8")

    # All 5 evaluation levels
    for level in ("Level 1:", "Level 2:", "Level 3:", "Level 4:", "Level 5:"):
        assert level in text, f"Missing evaluation level '{level}' in {doc_path.name}"

    # Frozen 72h / 168h thresholds and episode version
    assert "episode_v1.0" in text
    assert "72h" in text
    assert "168h" in text

    # Zero-untouched-holdout disclosure & no threshold tuning on all 96,091 accounts
    assert "No genuinely untouched labelled holdout exists in this repository" in text
    assert "96,091" in text
    assert "Never tune rule or model thresholds on all `96,091` accounts" in text

    # Structural network stability vs ML model robustness separation
    assert "STRUCTURAL_NETWORK_ONLY" in text
    assert "ml_model_rescored=False" in text
    assert "NOT ML model robustness" in text

    # Provenance reconciliation (account_dimension + output/metrics.json)
    assert "data/serving/account_dimension.parquet" in text
    assert "output/metrics.json" in text

    # All 3 ORIGINAL_REQUEST.md SHA-256 transcription typo disclosures
    for token in ("d718", "d178", "e402c", "e432c", "400c4", "402c4"):
        assert token in text, f"Missing SHA-256 transparency token '{token}' in {doc_path.name}"


def test_check_frozen_motif_catalog_rejects_non_mapping_yaml_without_attribute_error(
    tmp_path: Path,
):
    # Top-level YAML list must return passed=False without raising AttributeError
    list_yaml = tmp_path / "top_level_list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    list_res = diag.check_frozen_motif_catalog(list_yaml, expected_sha256=None)
    assert list_res["passed"] is False
    assert any("top-level mapping" in e for e in list_res["errors"])

    # Empty YAML must return passed=False without raising
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")
    empty_res = diag.check_frozen_motif_catalog(empty_yaml, expected_sha256=None)
    assert empty_res["passed"] is False

    # Non-mapping episode_grouping must return passed=False without raising AttributeError
    base_data = yaml.safe_load(
        (ROOT_DIR / "configs" / "motif_rules_v1.yaml").read_text(encoding="utf-8")
    )
    bad_ep_data = dict(base_data)
    bad_ep_data["episode_grouping"] = ["bad_list"]
    bad_ep_yaml = tmp_path / "bad_episode_grouping.yaml"
    bad_ep_yaml.write_text(yaml.safe_dump(bad_ep_data), encoding="utf-8")
    bad_ep_res = diag.check_frozen_motif_catalog(bad_ep_yaml, expected_sha256=None)
    assert bad_ep_res["passed"] is False
    assert any("episode_grouping" in e for e in bad_ep_res["errors"])

    # Non-mapping item inside rules list must return passed=False cleanly
    bad_rule_data = dict(base_data)
    bad_rule_data["rules"] = ["not_a_dict"]
    bad_rule_yaml = tmp_path / "bad_rule_item.yaml"
    bad_rule_yaml.write_text(yaml.safe_dump(bad_rule_data), encoding="utf-8")
    bad_rule_res = diag.check_frozen_motif_catalog(bad_rule_yaml, expected_sha256=None)
    assert bad_rule_res["passed"] is False
    assert any("rules[0]" in e for e in bad_rule_res["errors"])


def test_check_frozen_motif_catalog_rejects_missing_required_keys_when_sha_none(
    tmp_path: Path,
):
    catalog_text = (ROOT_DIR / "configs" / "motif_rules_v1.yaml").read_text(
        encoding="utf-8"
    )

    # Missing top-level 'version' must fail even with expected_sha256=None
    no_ver_data = yaml.safe_load(catalog_text)
    del no_ver_data["version"]
    no_ver_yaml = tmp_path / "missing_version.yaml"
    no_ver_yaml.write_text(yaml.safe_dump(no_ver_data), encoding="utf-8")
    no_ver_res = diag.check_frozen_motif_catalog(no_ver_yaml, expected_sha256=None)
    assert no_ver_res["passed"] is False
    assert any("version" in e for e in no_ver_res["errors"])

    # Missing episode_grouping.default_max_gap_hours must fail even with expected_sha256=None
    no_gap_data = yaml.safe_load(catalog_text)
    del no_gap_data["episode_grouping"]["default_max_gap_hours"]
    no_gap_yaml = tmp_path / "missing_default_max_gap.yaml"
    no_gap_yaml.write_text(yaml.safe_dump(no_gap_data), encoding="utf-8")
    no_gap_res = diag.check_frozen_motif_catalog(no_gap_yaml, expected_sha256=None)
    assert no_gap_res["passed"] is False
    assert any("default_max_gap_hours" in e for e in no_gap_res["errors"])

    # Missing rule time_window_hours must fail even with expected_sha256=None
    no_tw_data = yaml.safe_load(catalog_text)
    del no_tw_data["rules"][0]["time_window_hours"]
    no_tw_yaml = tmp_path / "missing_time_window.yaml"
    no_tw_yaml.write_text(yaml.safe_dump(no_tw_data), encoding="utf-8")
    no_tw_res = diag.check_frozen_motif_catalog(no_tw_yaml, expected_sha256=None)
    assert no_tw_res["passed"] is False
    assert any("time_window_hours" in e for e in no_tw_res["errors"])


def test_verify_customer_grouped_splits_rejects_fractional_float_and_non_binary_labels():
    # Fractional float labels [1.5, 0.5] must never silently truncate to [1, 0]
    df_frac = pd.DataFrame(
        {
            "account_id": [f"SYN_F{i:02d}" for i in range(10)],
            "customer_id": [f"SYN_FC{i:02d}" for i in range(10)],
            "is_mule": [1.5, 0.5] * 5,
        }
    )
    frac_res = diag.verify_customer_grouped_splits(
        df_frac, n_splits=5, raise_on_error=False
    )
    assert frac_res["passed"] is False
    assert any("fractional" in e.lower() for e in frac_res["errors"])

    with pytest.raises(ValueError, match="fractional"):
        diag.verify_customer_grouped_splits(df_frac, n_splits=5, raise_on_error=True)

    # Non-binary integers {0, 2} must be rejected
    df_non_bin = df_frac.assign(is_mule=[2, 0] * 5)
    non_bin_res = diag.verify_customer_grouped_splits(
        df_non_bin, n_splits=5, raise_on_error=False
    )
    assert non_bin_res["passed"] is False
    assert any("{0, 1}" in e for e in non_bin_res["errors"])

    # Non-finite float values (inf) must be rejected
    df_inf = df_frac.assign(is_mule=[float("inf"), 0.0] * 5)
    inf_res = diag.verify_customer_grouped_splits(
        df_inf, n_splits=5, raise_on_error=False
    )
    assert inf_res["passed"] is False

    # Exact integer-valued floats [1.0, 0.0] remain accepted
    df_exact_float = df_frac.assign(is_mule=[1.0, 0.0] * 5)
    exact_res = diag.verify_customer_grouped_splits(
        df_exact_float, n_splits=5, raise_on_error=False
    )
    assert exact_res["passed"] is True, exact_res["errors"]
