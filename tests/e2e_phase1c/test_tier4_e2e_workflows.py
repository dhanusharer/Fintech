"""
tests/e2e_phase1c/test_tier4_e2e_workflows.py
Tier 4 Opaque-Box E2E Tests: 6 Realistic End-to-End AML Investigation Scenarios (T4-01 .. T4-06),
including real-store spot checks via singleton_guard, CLI dry-run in tmp_path,
phase1c_eval_diagnostics.run_diagnostics(skip_data=True), and 11-artifact SHA-256 governance.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq
import pytest

from scripts import phase1c_eval_diagnostics as diag
from src.core.config import ROOT_DIR, settings
from src.data.store import account_store
from src.ml.motifs import DetectionStatus, MotifType, TemporalMotifDetector, extract_motif_summary_features
from src.ml.motifs.batch_runner import BatchConfig, run_batch
from src.ml.motifs.transaction_semantics import clear_footer_stats_cache
from src.schemas.motifs import CLAIM_BOUNDARY_DISCLAIMER
from src.schemas.sensitivity import SensitivityRunResponse
from src.services.motif_service import motif_service

from tests.e2e_phase1c.conftest import (
    ACCT_HIGH_LAYER,
    ACCT_LEFT_CENSOR,
    ACCT_NEG_AMBIG,
    ACCT_REP_CLUSTER,
    ACCT_RG1,
    ACCT_SIX_MOTIFS,
    ALL_SYNTHETIC_ACCOUNTS,
    E2EWorkspace,
    assert_no_pii_or_labels,
    copy_workspace_to_dir,
    verify_all_11_protected_artifacts_sha256,
)

pytestmark = [pytest.mark.tier4]


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m3
@pytest.mark.phase1c_m5
def test_t4_01_high_activity_multi_layer_mule_investigation(e2e_workspace: E2EWorkspace) -> None:
    """T4-01: Dossier summary -> paginated progressive motifs -> filter -> lossless ledger -> sensitivity."""
    # Step 1: Mount dossier via lightweight /motif-summary
    sum_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motif-summary")
    assert sum_res.status_code == 200
    assert len(sum_res.content) < 10_000
    summary = sum_res.json()
    assert summary["total_motifs"] == 113
    assert summary["total_episodes"] == 27
    assert_no_pii_or_labels(summary, context="t4_01_summary")

    # Step 2: Activate Temporal Motifs tab -> walk all pages with deduplication
    collected_motifs: List[Dict[str, Any]] = []
    collected_episodes: List[Dict[str, Any]] = []
    m_offset = 0
    e_offset = 0
    while True:
        page = e2e_workspace.client.get(
            f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
            params={
                "motifs_offset": m_offset,
                "motifs_limit": 25,
                "episodes_offset": e_offset,
                "episodes_limit": 25,
                "deduplicate_transaction_refs": True,
            },
        ).json()
        assert_no_pii_or_labels(page, context=f"t4_01_page_{m_offset}")
        collected_motifs.extend(page["motifs"])
        if page["episodes"]:
            collected_episodes.extend(page["episodes"])
        if not page["motifs_pagination"]["has_more"]:
            break
        m_offset = page["motifs_pagination"]["next_offset"]
        e_offset = page["episodes_pagination"]["next_offset"] or 27

    assert len(collected_motifs) == 113
    assert len({m["motif_id"] for m in collected_motifs}) == 113
    assert len(collected_episodes) == 27
    fan_out = [m for m in collected_motifs if m["motif_type"] == "FAN_OUT"]
    assert len(fan_out) == 1
    assert "TX_HL_FO_4" in fan_out[0]["supporting_transaction_ids"]

    # Step 3: Filter by RAPID_INFLOW_OUTFLOW
    rapid_page = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motif_type": "RAPID_INFLOW_OUTFLOW", "motifs_limit": 100},
    ).json()
    assert rapid_page["filtered_total_motifs"] == 105
    assert rapid_page["filtered_total_episodes"] == 21

    # Step 4: Inspect Evidence Ledger Section 2b lossless traceability
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/evidence-manifest").json()
    sec2b = [a for a in manifest["assertions"] if a["unit"] == "motif_episode"]
    assert len(sec2b) == 27
    assert sum(a["value"]["instance_count"] for a in sec2b) == 113
    assert_no_pii_or_labels(sec2b, context="t4_01_sec2b")

    # Step 5: Inspect Sensitivity claim boundaries
    sens = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/sensitivity-runs").json()
    assert sens["ml_model_rescored"] is False
    assert sens["evaluation_scope"] == "STRUCTURAL_NETWORK_ONLY"


@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m3
def test_t4_02_dormant_to_active_vs_left_censored_triage(e2e_workspace: E2EWorkspace) -> None:
    """T4-02: Left-censored account does not false-trigger dormancy; 6-motif account triggers & traces all 6."""
    lc_motifs = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_LEFT_CENSOR}/motifs").json()
    assert lc_motifs["history_coverage"]["left_censored"] is True
    lc_statuses = {ev["motif_type"]: ev["detection_status"] for ev in lc_motifs["rule_statuses"]}
    assert lc_statuses["DORMANT_TO_ACTIVE"] == "NOT_DETECTED"
    assert_no_pii_or_labels(lc_motifs, context="t4_02_left_censored")

    six_motifs = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs",
        params={"motifs_limit": 100, "episodes_limit": 100},
    ).json()
    assert six_motifs["disclaimer"] == CLAIM_BOUNDARY_DISCLAIMER
    assert {m["motif_type"] for m in six_motifs["motifs"]} == {mt.value for mt in MotifType}
    statuses = {ev["motif_type"]: ev["rule_status"] for ev in six_motifs["rule_statuses"]}
    assert statuses["FAN_IN"] == "EXPERIMENTAL"
    assert statuses["DORMANT_TO_ACTIVE"] == "POLICY_ALIGNED"

    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest").json()
    sec2b = [a for a in manifest["assertions"] if a["unit"] == "motif_episode"]
    assert len(sec2b) == six_motifs["total_episodes"]
    assert_no_pii_or_labels(sec2b, context="t4_02_six_motifs_sec2b")


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m4
def test_t4_03_degraded_storage_resilient_investigation(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T4-03: Corrupt Parquet partition triggers graceful PARTIAL coverage across API and Batch without crash."""
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    monkeypatch.setattr(settings, "data_dir", dest_data)
    from src.data.transactions import transaction_reader

    transaction_reader._dataset = None
    transaction_reader._initialized = False
    transaction_reader._cache.clear()
    transaction_reader.get_account_transactions(ACCT_SIX_MOTIFS, limit=500)

    bad_file = dest_data / "transactions" / "batch-9" / "part_corrupt.parquet"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"CORRUPT_PARQUET_BYTES")

    motif_service.clear_cache()
    clear_footer_stats_cache()

    sum_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motif-summary")
    mot_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs")
    ev_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest")
    assert sum_res.status_code == 200
    assert mot_res.status_code == 200
    assert ev_res.status_code == 200

    mot_json = mot_res.json()
    assert mot_json["coverage_status"] == "PARTIAL"
    assert any("part_corrupt.parquet" in fp for fp in mot_json["history_coverage"]["failed_partitions"])
    assert mot_json["total_motifs"] >= 6

    sec2b = [a for a in ev_res.json()["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")]
    assert all(a["value"]["coverage_status"] == "PARTIAL" for a in sec2b)
    assert_no_pii_or_labels(mot_json, context="t4_03_motifs")

    batch_manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "degraded_batch",
            transactions_dir=dest_data / "transactions",
            additional_dir=dest_data / "transactions_additional",
            account_predictions_path=dest_data / "serving" / "account_predictions.parquet",
            account_dimension_path=dest_data / "serving" / "account_dimension.parquet",
            target_accounts=[ACCT_SIX_MOTIFS, ACCT_RG1],
            execution_mode="sequential",
            max_workers=1,
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    rows = {r["account_id"]: r for r in pq.read_table(batch_manifest["output_parquet_path"]).to_pylist()}
    assert rows[ACCT_SIX_MOTIFS]["processing_status"] == "PARTIAL"
    assert rows[ACCT_RG1]["processing_status"] == "PARTIAL"
    assert "PARTITION_FAILURE" in Path(batch_manifest["failures_path"]).read_text(encoding="utf-8")


@pytest.mark.phase1c_m4
def test_t4_04_controlled_subset_dry_run_cli_interrupt_resume_audit(tmp_path: Path) -> None:
    """T4-04: End-to-end CLI dry-run benchmark verifying sequential == parallel == resumed parity & PII audit."""
    out_dir = tmp_path / "t4_dry_run"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "run_motif_batch_dry_run.py"),
            "--output-dir",
            str(out_dir),
            "--account-limit",
            "3",
            "--chunk-size-partitions",
            "200",
            "--max-workers",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out_dir / "dry_run_benchmark.json").read_text(encoding="utf-8"))
    assert report["determinism_verified"] is True
    assert report["resume_verified"] is True
    assert report["pii_audit"]["passed"] is True
    assert report["sequential_run"]["canonical_rows_sha256"] == report["parallel_run"]["canonical_rows_sha256"]
    assert report["sequential_run"]["canonical_rows_sha256"] == report["resume_run"]["canonical_rows_sha256"]
    assert_no_pii_or_labels(report, context="t4_04_dry_run_report")
    verify_all_11_protected_artifacts_sha256()


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m5
def test_t4_05_negative_reversal_and_ambiguous_direction_hygiene(e2e_workspace: E2EWorkspace) -> None:
    """T4-05: Negative reversals + BANK_INTEREST + txn_type='X' preserve UNSUPPORTED & None features."""
    res = TemporalMotifDetector().detect_for_account(ACCT_NEG_AMBIG, txn_files=e2e_workspace.txn_files)
    assert res.history_coverage.negative_postings_isolated == 2
    assert res.direction_semantics_verified is False
    eval_map = {ev.motif_type: ev.detection_status for ev in res.rule_evaluations}
    assert eval_map[MotifType.FAN_IN] == DetectionStatus.UNSUPPORTED
    assert eval_map[MotifType.FAN_OUT] == DetectionStatus.UNSUPPORTED
    assert eval_map[MotifType.RAPID_INFLOW_OUTFLOW] == DetectionStatus.UNSUPPORTED

    feats = extract_motif_summary_features(res)
    assert feats["m_fan_in_count"] is None
    assert feats["m_fan_out_count"] is None
    assert feats["m_rapid_inflow_outflow_count"] is None
    assert feats["m_repeated_amount_count"] == 0
    assert_no_pii_or_labels(feats, context="t4_05_feats")


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m3
@pytest.mark.phase1c_m5
def test_t4_06_scientific_regulatory_audit_and_real_store_spot_check(
    singleton_guard,
) -> None:
    """T4-06: Governance diagnostics + real-store API spot checks + 11 protected SHA-256 verification."""
    # 1. Run scientific & leakage diagnostics (skip_data=True for fast E2E gate + explicit data leakage check)
    diag_res = diag.run_diagnostics(ROOT_DIR, skip_data=True)
    assert diag_res["status"] == "PASS", diag_res

    # 2. Verify all 11 protected artifacts match authoritative baseline verbatim
    verify_all_11_protected_artifacts_sha256()

    # 3. Read-only real-store spot checks via singleton_guard
    if not account_store.is_loaded:
        account_store.load()

    for real_aid in ("ACCT_156301", "ACCT_119961"):
        sum_res = singleton_guard.get(f"/api/v1/accounts/{real_aid}/motif-summary")
        mot_res = singleton_guard.get(
            f"/api/v1/accounts/{real_aid}/motifs",
            params={"motifs_limit": 25, "episodes_limit": 25, "deduplicate_transaction_refs": True},
        )
        ev_res = singleton_guard.get(f"/api/v1/accounts/{real_aid}/evidence-manifest")
        sens_res = singleton_guard.get(f"/api/v1/accounts/{real_aid}/sensitivity-runs")
        assert sum_res.status_code == 200
        assert mot_res.status_code == 200
        assert ev_res.status_code == 200
        assert sens_res.status_code == 200

        sum_json = sum_res.json()
        mot_json = mot_res.json()
        assert sum_json["total_motifs"] == mot_json["total_motifs"]
        assert sum_json["total_episodes"] == mot_json["total_episodes"]
        assert_no_pii_or_labels(sum_json, context=f"t4_06_real_summary_{real_aid}")
        assert_no_pii_or_labels(mot_json, context=f"t4_06_real_motifs_{real_aid}")
        sec2b = [a for a in ev_res.json()["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")]
        assert len(sec2b) == mot_json["total_episodes"]
        assert_no_pii_or_labels(sec2b, context=f"t4_06_real_sec2b_{real_aid}")

        sens_check = diag.check_sensitivity_claim_boundaries(SensitivityRunResponse(**sens_res.json()))
        assert sens_check["passed"] is True, sens_check["errors"]
