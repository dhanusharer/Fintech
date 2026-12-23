"""
tests/e2e_phase1c/test_tier2_boundaries_and_faults.py
Tier 2 Opaque-Box E2E Tests: Boundary, corner, negative, and fault-injection cases
(>= 5 cases per Feature F1-F12).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import phase1c_eval_diagnostics as diag
from src.core.config import ROOT_DIR, settings
from src.core.exceptions import DatasetUnavailableError, InvalidQueryError
from src.data.store import AccountStore
from src.ml.motifs import (
    CoverageStatus,
    DetectionStatus,
    MotifInstance,
    MotifType,
    NegativePostingClass,
    RuleStatus,
    TemporalMotifDetector,
    extract_motif_summary_features,
)
from src.ml.motifs.batch_runner import (
    BatchConfig,
    enumerate_account_universe,
    load_account_opening_dates,
    run_batch,
    validate_output_dir,
)
from src.ml.motifs.contracts import AccountMotifAnalysisResult, HistoryCoverageReport, MotifRuleEvaluation
from src.ml.motifs.transaction_semantics import (
    _read_account_id_row_group_bounds,
    clear_footer_stats_cache,
    find_candidate_partitions_by_footer,
    load_account_transactions_with_coverage,
    normalize_and_classify_transactions,
)
from src.services.motif_service import MotifService, motif_service

from tests.e2e_phase1c.conftest import (
    ACCT_BOUNDARY,
    ACCT_GAP168,
    ACCT_GAP72,
    ACCT_HIGH_LAYER,
    ACCT_LEFT_CENSOR,
    ACCT_LOW_ZERO,
    ACCT_NEG_AMBIG,
    ACCT_REP_CLUSTER,
    ACCT_RG1,
    ACCT_SHORT_HIST,
    ACCT_SIX_MOTIFS,
    ACCT_TAIL_ONLY,
    E2EWorkspace,
    PROTECTED_ARTIFACT_SHA256,
    assert_no_pii_or_labels,
    copy_workspace_to_dir,
    make_tx,
    sha256_file,
    verify_all_11_protected_artifacts_sha256,
)

pytestmark = [pytest.mark.tier2]


# ---------------------------------------------------------------------------
# F1: Partition Coverage & Full-Scan Equivalence Boundaries (R1)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m1
def test_t2_f01_01_cutoff_nanosecond_boundary(tmp_path: Path) -> None:
    clear_footer_stats_cache()
    p = tmp_path / "cutoff_ns.parquet"
    rows = [
        make_tx("TX_INC_END", "2025-06-30T23:59:59.000000Z", 1000.0, account_id="ACCT_CUT_NS"),
        make_tx("TX_EXC_US", "2025-06-30T23:59:59.000001Z", 1000.0, account_id="ACCT_CUT_NS"),
    ]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), p)

    raw_df, meta = load_account_transactions_with_coverage("ACCT_CUT_NS", txn_files=[str(p)])
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_CUT_NS", load_metadata=meta)
    assert clean_df["transaction_id"].tolist() == ["TX_INC_END"]
    assert cov.post_cutoff_excluded == 1


@pytest.mark.phase1c_m1
def test_t2_f01_02_timestamptz_parquet_utc_normalization(tmp_path: Path) -> None:
    clear_footer_stats_cache()
    p = tmp_path / "tstz.parquet"
    tbl = pa.table(
        {
            "transaction_id": pa.array(["TX_TZ_IN", "TX_TZ_OUT"], type=pa.string()),
            "account_id": pa.array(["ACCT_TSTZ", "ACCT_TSTZ"], type=pa.string()),
            "transaction_timestamp": pa.array(
                [
                    pd.Timestamp("2025-06-30T23:59:59Z").to_pydatetime(),
                    pd.Timestamp("2025-07-01T00:00:00Z").to_pydatetime(),
                ],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "mcc_code": pa.array([5411, 5411], type=pa.int64()),
            "channel": pa.array(["UPC", "UPC"], type=pa.string()),
            "amount": pa.array([500.0, 500.0], type=pa.float64()),
            "txn_type": pa.array(["C", "C"], type=pa.string()),
            "counterparty_id": pa.array(["CP_1", "CP_2"], type=pa.string()),
        }
    )
    pq.write_table(tbl, p)
    raw_df, meta = load_account_transactions_with_coverage("ACCT_TSTZ", txn_files=[str(p)])
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_TSTZ", load_metadata=meta)
    assert clean_df["transaction_id"].tolist() == ["TX_TZ_IN"]
    assert cov.post_cutoff_excluded == 1


@pytest.mark.phase1c_m1
def test_t2_f01_03_max_events_negative_and_zero_bounds(e2e_workspace: E2EWorkspace) -> None:
    with pytest.raises(ValueError, match="max_events must be non-negative"):
        load_account_transactions_with_coverage(ACCT_RG1, txn_files=e2e_workspace.txn_files, max_events=-1)

    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_RG1, txn_files=e2e_workspace.txn_files, max_events=0
    )
    assert len(raw_df) == 0
    assert meta.history_truncated is True
    _, cov, _ = normalize_and_classify_transactions(raw_df, ACCT_RG1, load_metadata=meta, history_truncated=True)
    assert cov.coverage_status == CoverageStatus.PARTIAL


@pytest.mark.phase1c_m1
def test_t2_f01_04_non_finite_zero_amounts_and_na_counterparty() -> None:
    df = pd.DataFrame(
        [
            make_tx("TX_NAN", "2025-05-01T10:00:00Z", float("nan"), cp=pd.NA, account_id="ACCT_NF"),
            make_tx("TX_INF", "2025-05-01T11:00:00Z", float("inf"), cp="", account_id="ACCT_NF"),
            make_tx("TX_NINF", "2025-05-01T12:00:00Z", float("-inf"), cp=None, account_id="ACCT_NF"),
            make_tx("TX_ZERO", "2025-05-01T13:00:00Z", 0.0, cp="CP_OK", account_id="ACCT_NF"),
        ]
    )
    clean_df, cov, _ = normalize_and_classify_transactions(df, "ACCT_NF")
    assert all(pc == NegativePostingClass.ZERO_OR_INVALID.value for pc in clean_df["flow_class"])
    assert cov.missing_counterparty_count == 3
    assert all(cp != "<NA>" for cp in clean_df["cp_clean"].tolist())


@pytest.mark.phase1c_m1
def test_t2_f01_05_ambiguous_direction_unsupported_rules(e2e_workspace: E2EWorkspace) -> None:
    res = TemporalMotifDetector().detect_for_account(ACCT_NEG_AMBIG, txn_files=e2e_workspace.txn_files)
    assert res.direction_semantics_verified is False
    by_type = {ev.motif_type: ev.detection_status for ev in res.rule_evaluations}
    for directional in (MotifType.FAN_IN, MotifType.FAN_OUT, MotifType.RAPID_INFLOW_OUTFLOW):
        assert by_type[directional] == DetectionStatus.UNSUPPORTED
    assert by_type[MotifType.REPEATED_AMOUNT_PATTERN] == DetectionStatus.NOT_DETECTED


# ---------------------------------------------------------------------------
# F2: Corrupt / Missing Metadata & Fallback Faults (R1)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m1
def test_t2_f02_01_inverted_footer_bounds_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_footer_stats_cache()
    p = tmp_path / "inverted.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame([make_tx("T_INV", "2025-05-01T10:00:00Z", 500.0, account_id="ACCT_INV")])),
        p,
    )

    fake_md = SimpleNamespace(
        num_row_groups=1,
        num_columns=8,
        schema=SimpleNamespace(
            to_arrow_schema=lambda: pq.read_schema(p),
            column=lambda idx: SimpleNamespace(name=pq.read_schema(p).field(idx).name),
        ),
        row_group=lambda _rg: SimpleNamespace(
            column=lambda _idx: SimpleNamespace(
                statistics=SimpleNamespace(has_min_max=True, min="ACCT_ZZZ", max="ACCT_AAA")
            )
        ),
    )
    monkeypatch.setattr(pq, "read_metadata", lambda _path: fake_md)
    has_stats, bounds = _read_account_id_row_group_bounds(str(p))
    assert has_stats is False and bounds == []
    cands, _, fb = find_candidate_partitions_by_footer("ACCT_MMM", [str(p)])
    assert fb == 1 and cands == [str(p)]


@pytest.mark.phase1c_m1
def test_t2_f02_02_missing_account_id_column_fallback(tmp_path: Path) -> None:
    clear_footer_stats_cache()
    p_missing = tmp_path / "batch-1" / "part_missing_aid.parquet"
    p_missing.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"transaction_id": ["TX_M1"], "amount": [100.0]}), p_missing)

    raw_df, meta = load_account_transactions_with_coverage(
        "ACCT_RG1", txn_files=[str(p_missing)], use_footer_pruning=True
    )
    assert len(raw_df) == 0
    assert meta.fallback_unindexed_partitions == 1
    assert any("part_missing_aid.parquet" in fp for fp in meta.failed_partitions)
    _, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_RG1", load_metadata=meta)
    assert cov.coverage_status == CoverageStatus.PARTIAL


@pytest.mark.phase1c_m1
def test_t2_f02_03_corrupt_data_pages_with_intact_footer_isolation(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    clear_footer_stats_cache()
    # Intact footer matching ACCT_RG1 bounds, but missing required 'amount' column so DuckDB fails after pruning
    p_bad_body = tmp_path / "batch-8" / "part_bad_payload.parquet"
    p_bad_body.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"transaction_id": ["TX_B1"], "account_id": [ACCT_RG1]}),
        p_bad_body,
        write_statistics=True,
    )
    has_stats, _ = _read_account_id_row_group_bounds(str(p_bad_body))
    assert has_stats is True

    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_RG1, txn_files=e2e_workspace.txn_files + [str(p_bad_body)], use_footer_pruning=True
    )
    _, cov, _ = normalize_and_classify_transactions(raw_df, ACCT_RG1, load_metadata=meta)
    assert len(raw_df) == 7
    assert any("part_bad_payload.parquet" in fp for fp in meta.failed_partitions)
    assert cov.coverage_status == CoverageStatus.PARTIAL


@pytest.mark.phase1c_m1
def test_t2_f02_04_digit_prefix_collision_in_transactions_additional(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    add_b9 = dest_data / "transactions_additional" / "batch-9"
    add_b9.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"transaction_id": ["TX_10"]}), add_b9 / "part_10.parquet")

    tx_b9 = dest_data / "transactions" / "batch-9"
    tx_b9.mkdir(parents=True, exist_ok=True)
    p1 = tx_b9 / "part_1.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame([make_tx("TX_P1", "2025-05-01T10:00:00Z", 500.0, account_id="ACCT_P1")])),
        p1,
    )
    monkeypatch.setattr(settings, "data_dir", dest_data)
    _, meta = load_account_transactions_with_coverage("ACCT_P1", txn_files=[str(p1)])
    assert meta.additional_enrichment_available is False


@pytest.mark.phase1c_m1
def test_t2_f02_05_corrupt_transactions_additional_does_not_block_primary(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    corrupt_add = dest_data / "transactions_additional" / "batch-2" / "part_0003.parquet"
    corrupt_add.parent.mkdir(parents=True, exist_ok=True)
    corrupt_add.write_bytes(b"CORRUPT_ADDITIONAL_BYTES")

    monkeypatch.setattr(settings, "data_dir", dest_data)
    res = TemporalMotifDetector().detect_for_account(
        ACCT_RG1, txn_files=[str(dest_data / "transactions" / "batch-2" / "part_0003.parquet")]
    )
    assert res.coverage_status == CoverageStatus.COMPLETE
    assert len(res.motifs) >= 1


# ---------------------------------------------------------------------------
# F3: Episode Grouping & Threshold Boundaries (R2)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m2
def test_t2_f03_01_exact_72h00m00s_merge_vs_72h00m01s_split(e2e_workspace: E2EWorkspace) -> None:
    res = TemporalMotifDetector().detect_for_account(ACCT_GAP72, txn_files=e2e_workspace.txn_files)
    burst_eps = sorted(
        [ep for ep in res.episodes if ep.motif_type == MotifType.BURST_ACTIVITY],
        key=lambda e: e.first_observed_at,
    )
    assert [ep.window_count for ep in burst_eps] == [2, 1]


@pytest.mark.phase1c_m2
def test_t2_f03_02_exact_168h00m00s_merge_vs_168h00m01s_split(e2e_workspace: E2EWorkspace) -> None:
    res = TemporalMotifDetector().detect_for_account(ACCT_GAP168, txn_files=e2e_workspace.txn_files)
    rep_eps = sorted(
        [ep for ep in res.episodes if ep.motif_type == MotifType.REPEATED_AMOUNT_PATTERN],
        key=lambda e: e.first_observed_at,
    )
    assert [ep.window_count for ep in rep_eps] == [2, 1]


@pytest.mark.phase1c_m2
def test_t2_f03_03_left_censored_opening_date_no_false_dormancy(e2e_workspace: E2EWorkspace) -> None:
    res = TemporalMotifDetector().detect_for_account(
        ACCT_LEFT_CENSOR, txn_files=e2e_workspace.txn_files, account_opening_date="2018-01-15"
    )
    assert res.history_coverage.left_censored is True
    dorm = [ev for ev in res.rule_evaluations if ev.motif_type == MotifType.DORMANT_TO_ACTIVE][0]
    assert dorm.detection_status == DetectionStatus.NOT_DETECTED


@pytest.mark.phase1c_m2
def test_t2_f03_04_insufficient_history_and_threshold_boundaries(e2e_workspace: E2EWorkspace) -> None:
    res_short = TemporalMotifDetector().detect_for_account(ACCT_SHORT_HIST, txn_files=e2e_workspace.txn_files)
    by_type = {ev.motif_type: ev.detection_status for ev in res_short.rule_evaluations}
    assert by_type[MotifType.BURST_ACTIVITY] == DetectionStatus.INSUFFICIENT_HISTORY
    assert by_type[MotifType.DORMANT_TO_ACTIVE] == DetectionStatus.INSUFFICIENT_HISTORY

    # RAPID_INFLOW_OUTFLOW ratio 0.749 vs 0.75 vs 1.501 & REPEATED_AMOUNT_PATTERN 499.99 vs 500.0
    det = TemporalMotifDetector()
    rows_below = [
        make_tx("R0", "2025-04-01T10:00:00Z", 500.0, "C", "CP0", account_id="ACCT_THR_B"),
        make_tx("R1", "2025-04-05T10:00:00Z", 500.0, "C", "CP1", account_id="ACCT_THR_B"),
        make_tx("R2", "2025-05-01T10:00:00Z", 10000.0, "C", "CP2", account_id="ACCT_THR_B"),
        make_tx("R3", "2025-05-01T12:00:00Z", 7490.0, "D", "CP3", account_id="ACCT_THR_B"),
    ] + [
        make_tx(f"RP_{i}", f"2025-06-01T1{i}:00:00Z", 499.99, "D", f"CP_RP_{i}", account_id="ACCT_THR_B")
        for i in range(5)
    ]
    res_below = det.detect_from_dataframe("ACCT_THR_B", pd.DataFrame(rows_below))
    assert not any(m.motif_type == MotifType.RAPID_INFLOW_OUTFLOW for m in res_below.motifs)
    assert not any(m.motif_type == MotifType.REPEATED_AMOUNT_PATTERN for m in res_below.motifs)

    rows_at = [
        make_tx("R0", "2025-04-01T10:00:00Z", 500.0, "C", "CP0", account_id="ACCT_THR_OK"),
        make_tx("R1", "2025-04-05T10:00:00Z", 500.0, "C", "CP1", account_id="ACCT_THR_OK"),
        make_tx("R2", "2025-05-01T10:00:00Z", 10000.0, "C", "CP2", account_id="ACCT_THR_OK"),
        make_tx("R3", "2025-05-01T12:00:00Z", 7500.0, "D", "CP3", account_id="ACCT_THR_OK"),
    ] + [
        make_tx(f"RP_{i}", f"2025-06-01T1{i}:00:00Z", 500.0, "D", f"CP_RP_{i}", account_id="ACCT_THR_OK")
        for i in range(5)
    ]
    res_at = det.detect_from_dataframe("ACCT_THR_OK", pd.DataFrame(rows_at))
    assert any(m.motif_type == MotifType.RAPID_INFLOW_OUTFLOW for m in res_at.motifs)
    assert any(m.motif_type == MotifType.REPEATED_AMOUNT_PATTERN for m in res_at.motifs)


@pytest.mark.phase1c_m2
def test_t2_f03_05_overlap_suppression_and_two_layer_id_truncation(e2e_workspace: E2EWorkspace) -> None:
    res = TemporalMotifDetector().detect_for_account(ACCT_REP_CLUSTER, txn_files=e2e_workspace.txn_files)
    # 500.0 vs 1000.0 in 2025-03-01 overlap -> only higher-ranked 1000.0 survives
    march_rep = [
        m
        for m in res.motifs
        if m.motif_type == MotifType.REPEATED_AMOUNT_PATTERN and m.window_start.startswith("2025-03-01")
    ]
    assert len(march_rep) == 1

    # Two 30-txn FAN_IN windows (>25 per instance, >50 per episode)
    fi_motifs = [m for m in res.motifs if m.motif_type == MotifType.FAN_IN]
    assert len(fi_motifs) == 2
    assert all(m.supporting_ids_truncated is True and len(m.supporting_transaction_ids) == 25 for m in fi_motifs)

    fi_eps = [ep for ep in res.episodes if ep.motif_type == MotifType.FAN_IN]
    assert len(fi_eps) == 1
    assert fi_eps[0].supporting_ids_truncated is True
    assert len(fi_eps[0].supporting_transaction_ids) == 50
    assert fi_eps[0].unique_transaction_count == 60


# ---------------------------------------------------------------------------
# F4: Evidence Ledger Edge Cases (R2)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m2
def test_t2_f04_01_zero_motif_account_in_evidence_manifest(e2e_workspace: E2EWorkspace) -> None:
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_LOW_ZERO}/evidence-manifest").json()
    motif_assertions = [a for a in manifest["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")]
    assert motif_assertions == []
    types = {a["assertion_type"] for a in manifest["assertions"]}
    assert "OBSERVED_FACT" in types and "MODEL_INFERENCE" in types


@pytest.mark.phase1c_m2
def test_t2_f04_02_orphan_motif_assertion_in_evidence_ledger(
    e2e_workspace: E2EWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.schemas.motifs import AccountMotifAnalysisResponse, MotifInstanceResponse
    from src.services.evidence_ledger import evidence_ledger_service

    orphan = MotifInstanceResponse(
        motif_id="MOTIF-ORPHAN-001",
        account_id=ACCT_LOW_ZERO,
        motif_type=MotifType.FAN_IN,
        rule_id="MOTIF_FAN_IN_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.EXPERIMENTAL,
        window_start="2025-05-01T10:00:00Z",
        window_end="2025-05-01T14:00:00Z",
        transaction_count=5,
        counterparty_count=5,
        total_inflow=15000.0,
        total_outflow=0.0,
        supporting_transaction_ids=["TX_O1", "TX_O2", "TX_O3", "TX_O4", "TX_O5"],
        total_supporting_events=5,
        supporting_ids_truncated=False,
        observation_cutoff="2025-06-30T23:59:59Z",
        detection_status=DetectionStatus.DETECTED,
        limitations="Derived indicator.",
        evidence_metadata={},
        generated_at="2026-11-27T00:00:00Z",
    )
    fake_full = AccountMotifAnalysisResponse(
        account_id=ACCT_LOW_ZERO,
        rule_catalogue_version="1.0.0",
        observation_cutoff="2025-06-30T23:59:59Z",
        direction_semantics_verified=True,
        history_coverage=HistoryCoverageReport(),
        total_motifs=1,
        total_episodes=0,
        motifs=[orphan],
        episodes=[],
        generated_at="2026-11-27T00:00:00Z",
    )
    monkeypatch.setattr(motif_service, "get_full_account_motifs", lambda _aid: fake_full)
    manifest = evidence_ledger_service.get_evidence_manifest(ACCT_LOW_ZERO)
    orphan_assertions = [a for a in manifest.assertions if a.unit == "motif_orphan_instance"]
    assert len(orphan_assertions) == 1
    assert orphan_assertions[0].claim_code == "MOTIF_INDICATOR_FAN_IN_MOTIF_MOTIF-ORPHAN-001"
    assert orphan_assertions[0].value["episode_id"] is None


@pytest.mark.phase1c_m2
def test_t2_f04_03_upstream_25_txn_truncation_honesty_in_ledger(e2e_workspace: E2EWorkspace) -> None:
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_REP_CLUSTER}/evidence-manifest").json()
    fi_eps = [a for a in manifest["assertions"] if a.get("value", {}).get("motif_type") == "FAN_IN"]
    assert len(fi_eps) == 1
    val = fi_eps[0]["value"]
    assert val["supporting_transaction_ids_truncated"] is True
    assert val["total_supporting_transaction_count"] == 60
    assert len(val["supporting_transaction_ids"]) == 55


@pytest.mark.phase1c_m2
def test_t2_f04_04_partial_coverage_propagation_to_section_2b(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    monkeypatch.setattr(settings, "data_dir", dest_data)
    # Prime transaction_reader on healthy batch-* before injecting corrupt partition
    from src.data.transactions import transaction_reader

    transaction_reader._dataset = None
    transaction_reader._initialized = False
    transaction_reader._cache.clear()
    transaction_reader.get_account_transactions(ACCT_SIX_MOTIFS, limit=500)

    corrupt = dest_data / "transactions" / "batch-9" / "part_corrupt.parquet"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"CORRUPT_DATA")

    motif_service.clear_cache()
    clear_footer_stats_cache()

    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest").json()
    motif_assertions = [a for a in manifest["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")]
    assert len(motif_assertions) > 0
    for a in motif_assertions:
        assert a["value"]["coverage_status"] == "PARTIAL"
        assert "coverage=PARTIAL" in a["description"]


@pytest.mark.phase1c_m2
def test_t2_f04_05_unknown_account_on_evidence_manifest_404(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.get("/api/v1/accounts/ACCT_UNKNOWN_XYZ/evidence-manifest")
    assert res.status_code == 404
    assert res.json()["error_type"] == "AccountNotFoundError"


# ---------------------------------------------------------------------------
# F5: API Bounds, Errors & Cache Eviction (R3)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m3
def test_t2_f05_01_unknown_account_on_motifs_and_summary_404(e2e_workspace: E2EWorkspace) -> None:
    for path in ("motifs", "motif-summary"):
        res = e2e_workspace.client.get(f"/api/v1/accounts/ACCT_UNKNOWN_XYZ/{path}")
        assert res.status_code == 404
        assert res.json()["error_type"] == "AccountNotFoundError"


@pytest.mark.phase1c_m3
def test_t2_f05_02_invalid_pagination_limits_and_negative_offsets(e2e_workspace: E2EWorkspace) -> None:
    bad_queries = [
        {"motifs_limit": 0},
        {"motifs_limit": -5},
        {"motifs_limit": 101},
        {"episodes_limit": 0},
        {"episodes_limit": 101},
        {"motifs_offset": -1},
        {"episodes_offset": -1},
    ]
    for params in bad_queries:
        res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs", params=params)
        assert res.status_code == 422

    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(ACCT_HIGH_LAYER, motifs_limit=101)
    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(ACCT_HIGH_LAYER, motifs_offset=-1)


@pytest.mark.phase1c_m3
def test_t2_f05_03_invalid_motif_type_and_max_events_bounds(e2e_workspace: E2EWorkspace) -> None:
    assert (
        e2e_workspace.client.get(
            f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs", params={"motif_type": "BAD_TYPE"}
        ).status_code
        == 422
    )
    for bad_max in (0, 500001):
        assert (
            e2e_workspace.client.get(
                f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs", params={"max_events": bad_max}
            ).status_code
            == 422
        )
        assert (
            e2e_workspace.client.get(
                f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motif-summary", params={"max_events": bad_max}
            ).status_code
            == 422
        )
    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(ACCT_HIGH_LAYER, motif_type="BAD_TYPE")


@pytest.mark.phase1c_m3
def test_t2_f05_04_out_of_range_offset_returns_empty_with_exact_totals(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 999, "episodes_offset": 999},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["motifs"] == []
    assert data["episodes"] == []
    assert data["total_motifs"] == 113
    assert data["total_episodes"] == 27
    assert data["motifs_pagination"]["returned"] == 0
    assert data["motifs_pagination"]["has_more"] is False
    assert data["motifs_pagination"]["next_offset"] is None


@pytest.mark.phase1c_m3
def test_t2_f05_05_lru_cache_eviction_and_deep_copy_isolation(e2e_workspace: E2EWorkspace) -> None:
    local_svc = MotifService(max_cache_size=2)
    r1 = local_svc.get_account_motifs(ACCT_SIX_MOTIFS, motifs_limit=5)
    orig_len = len(r1.motifs)
    r1.motifs.clear()

    r1_again = local_svc.get_account_motifs(ACCT_SIX_MOTIFS, motifs_limit=5)
    assert len(r1_again.motifs) == orig_len

    local_svc.get_account_motifs(ACCT_HIGH_LAYER, motifs_limit=5)
    local_svc.get_account_motifs(ACCT_REP_CLUSTER, motifs_limit=5)
    assert len(local_svc._cache) == 2
    assert (ACCT_SIX_MOTIFS, None) not in local_svc._cache


# ---------------------------------------------------------------------------
# F6: Frontend Progressive UI Error / Empty / Dedup / Partial Contracts (R3)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m3
def test_t2_f06_01_error_state_and_retry_contract(e2e_workspace: E2EWorkspace) -> None:
    err_res = e2e_workspace.client.get("/api/v1/accounts/ACCT_MISSING_UI/motifs")
    assert err_res.status_code == 404
    assert "error_type" in err_res.json()
    ui_src = (ROOT_DIR / "frontend" / "src" / "components" / "dossier" / "TemporalMotifsView.tsx").read_text(
        encoding="utf-8"
    )
    assert 'data-testid="motifs-error"' in ui_src
    assert "Retry Motif Query" in ui_src


@pytest.mark.phase1c_m3
def test_t2_f06_02_jump_to_motif_on_unloaded_later_page_contract(e2e_workspace: E2EWorkspace) -> None:
    # Request page 1 of episodes (25) with only 1 motif on page 1 -> later motifs are unloaded
    res = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 0, "motifs_limit": 1, "episodes_offset": 0, "episodes_limit": 25},
    ).json()
    loaded_motif_ids = {m["motif_id"] for m in res["motifs"]}
    unloaded_refs = [
        mid for ep in res["episodes"] for mid in ep["supporting_motif_ids"] if mid not in loaded_motif_ids
    ]
    assert len(unloaded_refs) > 0
    ui_src = (ROOT_DIR / "frontend" / "src" / "components" / "dossier" / "TemporalMotifsView.tsx").read_text(
        encoding="utf-8"
    )
    assert 'data-testid="motif-jump-notice"' in ui_src


@pytest.mark.phase1c_m3
def test_t2_f06_03_empty_motif_type_filter_result_contract(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_RG1}/motifs",
        params={"motif_type": "DORMANT_TO_ACTIVE"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["filtered_total_motifs"] == 0
    assert data["filtered_total_episodes"] == 0
    assert data["motifs"] == []
    assert data["episodes"] == []
    ui_src = (ROOT_DIR / "frontend" / "src" / "components" / "dossier" / "TemporalMotifsView.tsx").read_text(
        encoding="utf-8"
    )
    assert 'data-testid="empty-episodes-state"' in ui_src


@pytest.mark.phase1c_m3
def test_t2_f06_04_dedup_episode_page1_motif_page2_retains_refs(e2e_workspace: E2EWorkspace) -> None:
    # Request episodes page 0 (all 25) and motifs page 1 (offset=50, limit=10) with dedup=True:
    # Episodes whose motifs are NOT on the current motif slice MUST retain supporting_transaction_ids!
    res = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={
            "motifs_offset": 50,
            "motifs_limit": 10,
            "episodes_offset": 0,
            "episodes_limit": 25,
            "deduplicate_transaction_refs": True,
        },
    ).json()
    paged_mids = {m["motif_id"] for m in res["motifs"]}
    for ep in res["episodes"]:
        if not any(mid in paged_mids for mid in ep["supporting_motif_ids"]):
            assert len(ep["supporting_transaction_ids"]) > 0


@pytest.mark.phase1c_m3
def test_t2_f06_05_partial_coverage_badge_contract(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    bad = dest_data / "transactions" / "batch-9" / "part_bad.parquet"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"BAD_BYTES")
    monkeypatch.setattr(settings, "data_dir", dest_data)
    motif_service.clear_cache()
    clear_footer_stats_cache()

    res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs").json()
    assert res["coverage_status"] == "PARTIAL"
    ui_src = (ROOT_DIR / "frontend" / "src" / "components" / "dossier" / "TemporalMotifsView.tsx").read_text(
        encoding="utf-8"
    )
    assert 'data-testid="coverage-status-badge"' in ui_src


# ---------------------------------------------------------------------------
# F7: Batch Runner Faults & Guardrails (R4)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m4
def test_t2_f07_01_protected_path_write_refusal() -> None:
    for rel in ("data", "data/serving", "features", "models", "configs", "output", "src"):
        with pytest.raises(ValueError, match="protected directory"):
            validate_output_dir(ROOT_DIR / rel / "bad_sub")


@pytest.mark.phase1c_m4
def test_t2_f07_02_cutoff_mismatch_refusal(e2e_workspace: E2EWorkspace, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="observation_cutoff"):
        run_batch(
            BatchConfig(
                output_dir=tmp_path / "bad_cutoff",
                transactions_dir=e2e_workspace.txn_dir,
                additional_dir=e2e_workspace.data_dir / "transactions_additional",
                account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
                account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
                target_accounts=[ACCT_RG1],
                observation_cutoff="2025-07-01T00:00:00Z",
                execution_mode="sequential",
                max_workers=1,
            )
        )


@pytest.mark.phase1c_m4
def test_t2_f07_03_corrupt_and_unreadable_parquet_isolation_in_batch(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    (dest_data / "transactions" / "batch-9").mkdir(parents=True, exist_ok=True)
    (dest_data / "transactions" / "batch-9" / "part_bad_hdr.parquet").write_bytes(b"NOT_PARQUET")
    pq.write_table(
        pa.table({"account_id": [ACCT_RG1], "other_col": [1]}),
        dest_data / "transactions" / "batch-9" / "part_bad_schema.parquet",
    )

    manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "batch_corrupt",
            transactions_dir=dest_data / "transactions",
            additional_dir=dest_data / "transactions_additional",
            account_predictions_path=dest_data / "serving" / "account_predictions.parquet",
            account_dimension_path=dest_data / "serving" / "account_dimension.parquet",
            target_accounts=[ACCT_RG1, ACCT_SIX_MOTIFS],
            chunk_size_partitions=2,
            execution_mode="sequential",
            max_workers=1,
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    rows = {r["account_id"]: r for r in pq.read_table(manifest["output_parquet_path"]).to_pylist()}
    assert rows[ACCT_RG1]["processing_status"] == "PARTIAL"
    assert rows[ACCT_RG1]["failed_partitions_count"] >= 1
    fail_lines = [
        json.loads(line)
        for line in Path(manifest["failures_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(r["record_type"] == "PARTITION_FAILURE" and r["chunk_id"] == -1 for r in fail_lines)


@pytest.mark.phase1c_m4
def test_t2_f07_04_per_account_detector_exception_isolation(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig = TemporalMotifDetector.detect_from_dataframe

    def _boom(self, account_id: str, *args: Any, **kwargs: Any):
        if account_id == ACCT_RG1:
            raise RuntimeError("Injected failure on ACCT_RG1")
        return orig(self, account_id, *args, **kwargs)

    monkeypatch.setattr(TemporalMotifDetector, "detect_from_dataframe", _boom)
    manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "acct_fail",
            transactions_dir=e2e_workspace.txn_dir,
            additional_dir=e2e_workspace.data_dir / "transactions_additional",
            account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
            account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
            target_accounts=[ACCT_RG1, ACCT_SIX_MOTIFS],
            execution_mode="sequential",
            max_workers=1,
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    rows = {r["account_id"]: r for r in pq.read_table(manifest["output_parquet_path"]).to_pylist()}
    assert rows[ACCT_RG1]["processing_status"] == "FAILED"
    assert rows[ACCT_RG1]["m_total_detected_motifs"] is None
    assert rows[ACCT_SIX_MOTIFS]["processing_status"] == "OK"
    fail_text = Path(manifest["failures_path"]).read_text(encoding="utf-8")
    assert "ACCOUNT_FAILURE" in fail_text


@pytest.mark.phase1c_m4
def test_t2_f07_05_tampered_checkpoint_spillover_and_config_hash_mismatch(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    out_dir = tmp_path / "tamper_ckpt"
    base_cfg = dict(
        output_dir=out_dir,
        transactions_dir=e2e_workspace.txn_dir,
        additional_dir=e2e_workspace.data_dir / "transactions_additional",
        account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
        account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
        chunk_size_partitions=1,
        execution_mode="sequential",
        max_workers=1,
        generated_at_utc="2026-11-27T00:00:00Z",
        run_id="t_run",
    )
    m1 = run_batch(BatchConfig(target_accounts=[ACCT_HIGH_LAYER, ACCT_TAIL_ONLY], **base_cfg))

    # 1. Config hash mismatch on resume=True
    with pytest.raises(ValueError, match="config_hash mismatch"):
        run_batch(BatchConfig(target_accounts=[ACCT_HIGH_LAYER], resume=True, **base_cfg))

    # 2. Interrupt after chunk 0 across >=2 chunks, tamper chunk 1/last spillover shard -> raises ValueError on resume=True
    out_spill = tmp_path / "tamper_spill"
    spill_cfg = {**base_cfg, "output_dir": out_spill}
    multi_targets = [ACCT_BOUNDARY, ACCT_HIGH_LAYER, ACCT_TAIL_ONLY]

    class _Abort0(RuntimeError):
        pass

    with pytest.raises(_Abort0):
        run_batch(
            BatchConfig(
                target_accounts=multi_targets,
                on_chunk_complete=lambda cid, _ckpt: (_ for _ in ()).throw(_Abort0()) if cid == 0 else None,
                **spill_cfg,
            )
        )
    spill_files = sorted((out_spill / "runs" / "t_run" / "spillover").glob("*.parquet"))
    assert len(spill_files) >= 1
    spill_files[-1].write_bytes(b"TAMPERED_SPILLOVER")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_batch(BatchConfig(target_accounts=multi_targets, resume=True, **spill_cfg))

    # 3. force_restart=True cleanly recovers
    m2 = run_batch(BatchConfig(target_accounts=[ACCT_HIGH_LAYER, ACCT_TAIL_ONLY], force_restart=True, **spill_cfg))
    assert m2["canonical_rows_sha256"] == m1["canonical_rows_sha256"]


# ---------------------------------------------------------------------------
# F8: Dry-Run CLI Negative Guardrails (R4)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m4
def test_t2_f08_01_dry_run_refuses_output_inside_repo_root() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "run_motif_batch_dry_run.py"),
            "--output-dir",
            str(ROOT_DIR / "tmp_bad_dry"),
            "--account-limit",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "[DRY-RUN ERROR]" in proc.stderr


@pytest.mark.phase1c_m4
def test_t2_f08_02_dry_run_account_limit_out_of_bounds(tmp_path: Path) -> None:
    for bad_limit in ("0", "251"):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT_DIR / "scripts" / "run_motif_batch_dry_run.py"),
                "--output-dir",
                str(tmp_path / f"bad_{bad_limit}"),
                "--account-limit",
                bad_limit,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "[DRY-RUN ERROR]" in proc.stderr


@pytest.mark.phase1c_m4
def test_t2_f08_03_dry_run_accounts_over_250_cap(tmp_path: Path) -> None:
    too_many = ",".join(f"ACCT_{i:06d}" for i in range(251))
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "run_motif_batch_dry_run.py"),
            "--output-dir",
            str(tmp_path / "over_cap"),
            "--accounts",
            too_many,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "250" in proc.stderr


@pytest.mark.phase1c_m4
def test_t2_f08_04_dry_run_unknown_account_rejected(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "run_motif_batch_dry_run.py"),
            "--output-dir",
            str(tmp_path / "unknown_acct"),
            "--accounts",
            "ACCT_NONEXISTENT_999",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Unknown account_id" in proc.stderr


@pytest.mark.phase1c_m4
def test_t2_f08_05_invalid_execution_mode_in_batch_config(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="Unsupported execution_mode"):
        run_batch(
            BatchConfig(
                output_dir=tmp_path / "bad_mode",
                transactions_dir=e2e_workspace.txn_dir,
                additional_dir=e2e_workspace.data_dir / "transactions_additional",
                account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
                account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
                target_accounts=[ACCT_RG1],
                execution_mode="mpi",
            )
        )


# ---------------------------------------------------------------------------
# F9: Scientific Evaluation & Leakage Negative Tests (R5)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m5
def test_t2_f09_01_detect_modified_frozen_motif_threshold(tmp_path: Path) -> None:
    orig_text = (ROOT_DIR / "configs" / "motif_rules_v1.yaml").read_text(encoding="utf-8")
    tampered = tmp_path / "tampered_rules.yaml"
    tampered.write_text(orig_text.replace("FAN_IN: 72", "FAN_IN: 96", 1), encoding="utf-8")
    res = diag.check_frozen_motif_catalog(tampered)
    assert res["passed"] is False
    assert any("SHA-256 mismatch" in e for e in res["errors"])
    assert any("Episode gap hours mismatch" in e for e in res["errors"])


@pytest.mark.phase1c_m5
def test_t2_f09_02_detect_leaky_column_injection_in_feature_cols() -> None:
    with open(ROOT_DIR / "models" / "feature_cols.pkl", "rb") as f:
        feature_cols = list(pickle.load(f))
    res = diag.check_forbidden_feature_columns(
        feature_cols[:-1] + ["f_cp2_max_mule_score"], expected_active_count=128
    )
    assert res["passed"] is False
    assert "f_cp2_max_mule_score" in res["forbidden_found"]


@pytest.mark.phase1c_m5
def test_t2_f09_03_stratified_group_kfold_null_or_small_group_rejected() -> None:
    df_null = pd.DataFrame(
        {
            "account_id": [f"A{i}" for i in range(10)],
            "customer_id": [None] + [f"C{i}" for i in range(9)],
            "is_mule": [i % 2 for i in range(10)],
        }
    )
    with pytest.raises(ValueError, match="null"):
        diag.verify_customer_grouped_splits(df_null, n_splits=5)

    df_small = pd.DataFrame(
        {
            "account_id": [f"A{i}" for i in range(10)],
            "customer_id": [f"C{i % 3}" for i in range(10)],
            "is_mule": [i % 2 for i in range(10)],
        }
    )
    with pytest.raises(ValueError, match="n_unique_groups"):
        diag.verify_customer_grouped_splits(df_small, n_splits=5)


@pytest.mark.phase1c_m5
def test_t2_f09_04_cross_split_343_bridged_customers_check() -> None:
    train_df = pd.read_parquet(ROOT_DIR / "data" / "train_labels.parquet")
    test_df = pd.read_parquet(ROOT_DIR / "data" / "test_accounts.parquet")
    link_df = pd.read_parquet(ROOT_DIR / "data" / "customer_account_linkage.parquet")
    res = diag.check_train_test_leakage_boundaries(train_df, test_df, link_df)
    assert res["passed"] is True
    assert res["account_overlap_count"] == 0
    assert res["shared_customer_ids_count"] == 343
    assert res["holdout_untouched"] is False
    assert res["shared_customer_disclosure_required"] is True


@pytest.mark.phase1c_m5
def test_t2_f09_05_null_insufficient_vs_zero_motif_feature_distinction() -> None:
    evals_insuff = [
        MotifRuleEvaluation(
            rule_id=f"R_{mt.value}",
            motif_type=mt,
            rule_version="1.0.0",
            rule_status=RuleStatus.POLICY_ALIGNED,
            detection_status=DetectionStatus.INSUFFICIENT_HISTORY,
            reason="Insufficient observed history.",
            limitations="Derived behavioral indicator.",
        )
        for mt in MotifType
    ]
    res_insuff = AccountMotifAnalysisResult(
        account_id="A_INSUFF",
        catalogue_version="1.0.0",
        observation_cutoff="2025-06-30T23:59:59Z",
        direction_semantics_verified=False,
        history_coverage=HistoryCoverageReport(),
        rule_evaluations=evals_insuff,
        generated_at="2026-11-27T00:00:00Z",
    )
    feats_insuff = extract_motif_summary_features(res_insuff)
    assert feats_insuff["m_fan_in_count"] is None
    assert feats_insuff["m_burst_activity_count"] is None

    evals_not_det = [
        MotifRuleEvaluation(
            rule_id=f"R_{mt.value}",
            motif_type=mt,
            rule_version="1.0.0",
            rule_status=RuleStatus.POLICY_ALIGNED,
            detection_status=DetectionStatus.NOT_DETECTED,
            reason="Rule conditions not met.",
            limitations="Derived behavioral indicator.",
        )
        for mt in MotifType
    ]
    res_not_det = AccountMotifAnalysisResult(
        account_id="A_ZERO",
        catalogue_version="1.0.0",
        observation_cutoff="2025-06-30T23:59:59Z",
        direction_semantics_verified=True,
        history_coverage=HistoryCoverageReport(),
        rule_evaluations=evals_not_det,
        generated_at="2026-11-27T00:00:00Z",
    )
    feats_not_det = extract_motif_summary_features(res_not_det)
    assert feats_not_det["m_fan_in_count"] == 0
    assert feats_not_det["m_burst_activity_count"] == 0


# ---------------------------------------------------------------------------
# F10: Sensitivity Boundaries & 404/422 Rejection (R5)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m5
def test_t2_f10_01_deterministic_20pct_cliff_boundary() -> None:
    res = diag.verify_live_sensitivity_contract()
    assert res["passed"] is True, res["errors"]
    assert res["rate_10pct_rank_stability"] == "STABLE"
    assert res["rate_20pct_rank_stability"] == "MODERATE_SHIFT"
    assert res["ml_model_rescored"] is False
    assert res["evaluation_scope"] == "STRUCTURAL_NETWORK_ONLY"


@pytest.mark.phase1c_m5
def test_t2_f10_02_zero_counterparty_account_in_sensitivity(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    preds_path = dest_data / "serving" / "account_predictions.parquet"
    dim_path = dest_data / "serving" / "account_dimension.parquet"
    zero_id = "ACCT_ZERO_SENS"
    preds_df = pd.read_parquet(preds_path)
    dim_df = pd.read_parquet(dim_path)
    pd.concat([preds_df, pd.DataFrame([{**preds_df.iloc[0].to_dict(), "account_id": zero_id}])]).to_parquet(
        preds_path, index=False
    )
    pd.concat([dim_df, pd.DataFrame([{**dim_df.iloc[0].to_dict(), "account_id": zero_id}])]).to_parquet(
        dim_path, index=False
    )

    from src.data.store import account_store
    from src.data.transactions import transaction_reader

    monkeypatch.setattr(settings, "data_dir", dest_data)
    monkeypatch.setattr(settings, "serving_dir", dest_data / "serving")
    account_store._loaded = False
    account_store.load()
    transaction_reader._dataset = None
    transaction_reader._initialized = False
    transaction_reader._cache.clear()

    res = e2e_workspace.client.get(f"/api/v1/accounts/{zero_id}/sensitivity-runs")
    assert res.status_code == 200
    data = res.json()
    assert data["ml_model_rescored"] is False
    assert data["scenarios"][0]["baseline_degree"] == 0
    assert data["scenarios"][0]["masked_degree"] == 0
    assert data["scenarios"][0]["volume_retention_pct"] == 100.0


@pytest.mark.phase1c_m5
def test_t2_f10_03_missing_or_cross_account_sensitivity_run_id_404(e2e_workspace: E2EWorkspace) -> None:
    post = e2e_workspace.client.post(
        f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs",
        json={"strategies": ["RANDOM_EDGE_MASKING"], "masking_rates": [0.1], "seeds": [42]},
    ).json()
    run_id = post["run_id"]
    assert e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs/sens_unknown").status_code == 404
    assert e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_RG1}/sensitivity-runs/{run_id}").status_code == 404


@pytest.mark.phase1c_m5
def test_t2_f10_04_unknown_account_on_sensitivity_runs_404(e2e_workspace: E2EWorkspace) -> None:
    assert e2e_workspace.client.get("/api/v1/accounts/ACCT_NONE_999/sensitivity-runs").status_code == 404
    assert (
        e2e_workspace.client.post(
            "/api/v1/accounts/ACCT_NONE_999/sensitivity-runs",
            json={"strategies": ["RANDOM_EDGE_MASKING"], "masking_rates": [0.1], "seeds": [42]},
        ).status_code
        == 404
    )


@pytest.mark.phase1c_m5
def test_t2_f10_05_invalid_masking_strategy_422(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.post(
        f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs",
        json={"strategies": ["UNKNOWN_STRAT"], "masking_rates": [0.1], "seeds": [42]},
    )
    assert res.status_code == 422


# ---------------------------------------------------------------------------
# F11: Harness Isolation & Error Boundaries (R6)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m1
def test_t2_f11_01_empty_transaction_synthetic_account(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    preds_path = dest_data / "serving" / "account_predictions.parquet"
    dim_path = dest_data / "serving" / "account_dimension.parquet"
    empty_id = "ACCT_EMPTY_H"
    preds_df = pd.read_parquet(preds_path)
    dim_df = pd.read_parquet(dim_path)
    pd.concat([preds_df, pd.DataFrame([{**preds_df.iloc[0].to_dict(), "account_id": empty_id}])]).to_parquet(
        preds_path, index=False
    )
    pd.concat([dim_df, pd.DataFrame([{**dim_df.iloc[0].to_dict(), "account_id": empty_id}])]).to_parquet(
        dim_path, index=False
    )

    from src.data.store import account_store

    monkeypatch.setattr(settings, "data_dir", dest_data)
    monkeypatch.setattr(settings, "serving_dir", dest_data / "serving")
    account_store._loaded = False
    account_store.load()
    motif_service.clear_cache()

    res = e2e_workspace.client.get(f"/api/v1/accounts/{empty_id}/motifs")
    assert res.status_code == 200
    data = res.json()
    assert data["total_motifs"] == 0
    assert data["coverage_status"] == "COMPLETE"
    assert all(ev["detection_status"] == "INSUFFICIENT_HISTORY" for ev in data["rule_statuses"])


def test_t2_f11_02_cross_test_singleton_pollution_prevention(e2e_workspace: E2EWorkspace) -> None:
    motif_service.get_account_motifs(ACCT_SIX_MOTIFS, motifs_limit=5)
    assert len(motif_service._cache) >= 1
    assert settings.data_dir == e2e_workspace.data_dir


def test_t2_f11_03_temporary_scratch_hygiene(tmp_path: Path) -> None:
    assert ROOT_DIR not in tmp_path.parents
    assert ROOT_DIR != tmp_path


@pytest.mark.phase1c_m1
def test_t2_f11_04_missing_serving_parquet_raises_dataset_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing_serving = tmp_path / "missing_serving"
    missing_serving.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "serving_dir", missing_serving)
    store = AccountStore()
    with pytest.raises(DatasetUnavailableError):
        store.load()


@pytest.mark.phase1c_m3
def test_t2_f11_05_malformed_query_string_coercion_422(e2e_workspace: E2EWorkspace) -> None:
    assert (
        e2e_workspace.client.get(
            f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs", params={"motifs_limit": "abc"}
        ).status_code
        == 422
    )
    assert (
        e2e_workspace.client.get(
            f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs", params={"deduplicate_transaction_refs": "notabool"}
        ).status_code
        == 422
    )


# ---------------------------------------------------------------------------
# F12: Protected Artifacts & PII Detection Sensitivity (R6)
# ---------------------------------------------------------------------------


def test_t2_f12_01_detect_tampered_protected_artifact_hash(tmp_path: Path) -> None:
    verify_all_11_protected_artifacts_sha256()
    copy_reg = tmp_path / "model_registry.json"
    raw = (ROOT_DIR / "models" / "model_registry.json").read_bytes()
    copy_reg.write_bytes(raw[:-1] + (b"X" if raw[-1:] != b"X" else b"Y"))
    assert sha256_file(copy_reg) != PROTECTED_ARTIFACT_SHA256["models/model_registry.json"]


def test_t2_f12_02_pii_leak_detector_sensitivity() -> None:
    for bad_key in ("pan_number", "is_mule", "masked_name"):
        with pytest.raises(AssertionError, match="Forbidden PII/label token"):
            assert_no_pii_or_labels({bad_key: "leak_val"}, context="sensitivity_probe")


def test_t2_f12_03_error_response_pii_sanitization(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.get("/api/v1/accounts/ACCT_BAD_404/motifs")
    assert res.status_code == 404
    body = res.json()
    assert set(body.keys()) >= {"error_type", "message"}
    assert "Traceback" not in json.dumps(body)
    assert_no_pii_or_labels(body, context="404_envelope")


def test_t2_f12_04_original_request_sha256_typo_reconciliation() -> None:
    res = diag.check_protected_artifacts(ROOT_DIR)
    assert res["passed"] is True
    assert res["verified_count"] == 11
    assert "models/cb_models.pkl" in res["audit_transparency_notes"]
    assert res["artifacts"]["models/cb_models.pkl"]["actual_sha256"] == PROTECTED_ARTIFACT_SHA256["models/cb_models.pkl"]


@pytest.mark.phase1c_m4
def test_t2_f12_05_no_is_mule_in_batch_runner_projections(e2e_workspace: E2EWorkspace) -> None:
    universe = enumerate_account_universe(e2e_workspace.serving_dir / "account_predictions.parquet")
    assert len(universe) == 13
    opening_dates = load_account_opening_dates(
        e2e_workspace.serving_dir / "account_dimension.parquet", target_accounts=set(universe)
    )
    assert opening_dates[ACCT_LEFT_CENSOR] == "2018-01-15"
    assert_no_pii_or_labels({"universe": universe, "opening_dates": opening_dates}, context="batch_projections")
