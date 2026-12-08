"""
tests/test_temporal_motifs.py
Phase 1A & 1B unit tests covering all 6 motif types, data hygiene, negative/reversal isolation,
cutoff enforcement, unsupported semantics, Parquet footer pruning vs full scan equivalence,
coverage_status COMPLETE vs PARTIAL, episode grouping determinism & gap boundaries, and RuleStatus semantics.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.ml.motifs import (
    CoverageStatus,
    DetectionStatus,
    MotifInstance,
    MotifRuleDefinition,
    MotifType,
    RuleStatus,
    TemporalMotifDetector,
    extract_motif_summary_features,
    group_motifs_into_episodes,
)
from src.ml.motifs.contracts import HistoryCoverageReport
from src.ml.motifs.transaction_semantics import (
    find_candidate_partitions_by_footer,
    load_account_transactions_with_coverage,
)


FIXED_TS = "2026-11-25T00:00:00Z"


def _tx(
    tid: str,
    ts: str,
    amt: float,
    txn_type: str = "C",
    cp: str = "CP_001",
    channel: str = "UPC",
    account_id: str = "ACCT_SYN_001",
    mcc: int = 5411,
):
    return {
        "transaction_id": tid,
        "account_id": account_id,
        "transaction_timestamp": ts,
        "mcc_code": mcc,
        "channel": channel,
        "amount": amt,
        "txn_type": txn_type,
        "counterparty_id": cp,
    }


@pytest.fixture
def detector() -> TemporalMotifDetector:
    return TemporalMotifDetector()


def test_1_fan_in_pattern(detector: TemporalMotifDetector):
    rows = [
        _tx(f"T_IN_{i}", f"2025-05-10T1{i}:00:00", 5000.0, "C", f"CP_SRC_{i}")
        for i in range(6)
    ]
    rows.append(_tx("T_BASE", "2025-05-01T09:00:00", 500.0, "C", "CP_BASE"))
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    fan_in = [m for m in res.motifs if m.motif_type == MotifType.FAN_IN]
    assert len(fan_in) == 1
    assert fan_in[0].rule_status == RuleStatus.EXPERIMENTAL
    assert fan_in[0].counterparty_count >= 5
    assert fan_in[0].total_inflow == 30000.0
    assert fan_in[0].total_outflow == 0.0
    assert res.coverage_status == CoverageStatus.COMPLETE


def test_2_fan_out_pattern(detector: TemporalMotifDetector):
    rows = [_tx("T_BASE", "2025-05-01T09:00:00", 50000.0, "C", "CP_SEED")]
    rows.extend(
        _tx(f"T_OUT_{i}", f"2025-05-12T1{i}:00:00", 4000.0, "D", f"CP_DST_{i}")
        for i in range(6)
    )
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    fan_out = [m for m in res.motifs if m.motif_type == MotifType.FAN_OUT]
    assert len(fan_out) == 1
    assert fan_out[0].rule_status == RuleStatus.EXPERIMENTAL
    assert fan_out[0].counterparty_count == 6
    assert fan_out[0].total_outflow == 24000.0


def test_3_rapid_inflow_followed_by_outflow_disclaimer(detector: TemporalMotifDetector):
    rows = [
        _tx("T_BASE", "2025-05-01T09:00:00", 1000.0, "C", "CP_BASE"),
        _tx("T_CREDIT", "2025-05-15T10:00:00", 50000.0, "C", "CP_ORIGIN"),
        _tx("T_DEBIT_1", "2025-05-15T12:30:00", 25000.0, "D", "CP_OUT_1"),
        _tx("T_DEBIT_2", "2025-05-15T15:00:00", 20000.0, "D", "CP_OUT_2"),
    ]
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    rapid = [m for m in res.motifs if m.motif_type == MotifType.RAPID_INFLOW_OUTFLOW]
    assert len(rapid) == 1
    assert rapid[0].rule_status == RuleStatus.POLICY_ALIGNED
    assert rapid[0].total_inflow == 50000.0
    assert rapid[0].total_outflow == 45000.0
    assert rapid[0].evidence_metadata["funds_tracing_verified"] is False
    assert "does not prove" in rapid[0].limitations.lower()


def test_4_burst_activity_with_adequate_history(detector: TemporalMotifDetector):
    rows = [
        _tx(f"T_HIST_{i}", f"2025-03-{1 + i:02d}T10:00:00", 500.0, "C", f"CP_H_{i%3}")
        for i in range(20)
    ]
    rows.extend(
        _tx(f"T_BURST_{k}", f"2025-05-20T1{k}:00:00", 1500.0, "D", f"CP_B_{k}")
        for k in range(8)
    )
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    burst = [m for m in res.motifs if m.motif_type == MotifType.BURST_ACTIVITY]
    assert len(burst) == 1
    assert burst[0].rule_status == RuleStatus.POLICY_ALIGNED
    assert burst[0].transaction_count == 8


def test_5_dormant_to_active_and_left_censoring_distinction(detector: TemporalMotifDetector):
    rows = [
        _tx("T_PRE", "2025-01-01T10:00:00", 1000.0, "C", "CP_1"),
        _tx("T_ACT_1", "2025-05-05T10:00:00", 25000.0, "C", "CP_2"),
        _tx("T_ACT_2", "2025-05-06T12:00:00", 20000.0, "D", "CP_3"),
    ]
    res = detector.detect_from_dataframe(
        "ACCT_SYN_001", pd.DataFrame(rows), account_opening_date="2024-06-01", generated_at=FIXED_TS
    )
    dorm = [m for m in res.motifs if m.motif_type == MotifType.DORMANT_TO_ACTIVE]
    assert len(dorm) == 1
    assert dorm[0].rule_status == RuleStatus.POLICY_ALIGNED
    assert dorm[0].evidence_metadata["preceding_inactivity_gap_days"] >= 90.0

    left_rows = [
        _tx(f"T_L_{i}", f"2020-07-{2 + i*5:02d}T10:00:00", 1000.0, "C", "CP_L")
        for i in range(5)
    ] + [
        _tx(f"T_L2_{i}", f"2020-11-{10 + i:02d}T10:00:00", 1000.0, "C", "CP_L")
        for i in range(3)
    ]
    left_rows.extend([
        _tx("T_GAP_FILL_1", "2020-08-20T10:00:00", 200.0, "C", "CP_L"),
        _tx("T_GAP_FILL_2", "2020-09-25T10:00:00", 200.0, "C", "CP_L"),
        _tx("T_GAP_FILL_3", "2020-10-20T10:00:00", 200.0, "C", "CP_L"),
    ])
    res_left = detector.detect_from_dataframe(
        "ACCT_SYN_001", pd.DataFrame(left_rows), account_opening_date="2018-01-15", generated_at=FIXED_TS
    )
    assert res_left.history_coverage.left_censored is True
    assert not [m for m in res_left.motifs if m.motif_type == MotifType.DORMANT_TO_ACTIVE]


def test_6_repeated_amount_pattern_exploratory(detector: TemporalMotifDetector):
    rows = [_tx("T_BASE", "2025-04-01T10:00:00", 100.0, "C", "CP_0")]
    rows.extend(
        _tx(f"T_REP_{i}", f"2025-05-01T1{i}:00:00", 49500.0, "D", f"CP_R_{i}")
        for i in range(5)
    )
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    rep = [m for m in res.motifs if m.motif_type == MotifType.REPEATED_AMOUNT_PATTERN]
    assert len(rep) == 1
    assert rep[0].rule_status == RuleStatus.EXPERIMENTAL
    assert rep[0].transaction_count == 5
    assert "does not establish statutory structuring" in rep[0].limitations.lower()


def test_7_and_8_negative_postings_and_reversals_isolated(detector: TemporalMotifDetector):
    rows = [_tx("T_BASE", "2025-05-01T10:00:00", 10000.0, "C", "CP_POS_ONLY")]
    rows.extend(
        _tx(f"T_NEGC_{i}", f"2025-05-10T1{i}:00:00", -5000.0, "C", f"CP_N_{i}", "UPC")
        for i in range(5)
    )
    rows.extend(
        _tx(f"T_NEGD_{i}", f"2025-05-11T1{i}:00:00", -5000.0, "D", f"CP_ND_{i}", "UPD")
        for i in range(5)
    )
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    assert res.history_coverage.negative_postings_isolated == 10
    assert res.history_coverage.negative_postings_total_delta == -50000.0
    assert res.history_coverage.positive_inflow_count == 1
    assert res.history_coverage.positive_outflow_count == 0
    assert [m for m in res.motifs if m.motif_type in {MotifType.FAN_IN, MotifType.FAN_OUT}] == []


def test_9_10_11_duplicates_missing_timestamps_and_missing_counterparties(detector: TemporalMotifDetector):
    rows = [
        _tx("T_BASE", "2025-05-01T10:00:00", 1000.0, "C", "CP_1"),
        _tx("T_DUP", "2025-05-10T10:00:00", 5000.0, "C", "CP_1"),
        _tx("T_DUP", "2025-05-10T10:00:00", 5000.0, "C", "CP_2"),
        _tx("T_BAD_TS_1", None, 5000.0, "C", "CP_3"),
        _tx("T_BAD_TS_2", "not-a-timestamp", 5000.0, "C", "CP_4"),
        _tx("T_NO_CP_1", "2025-05-10T11:00:00", 5000.0, "C", None),
        _tx("T_NO_CP_2", "2025-05-10T12:00:00", 5000.0, "C", ""),
        _tx("T_SYS", "2025-05-10T13:00:00", 5000.0, "C", "BANK_INTEREST"),
    ]
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    cov = res.history_coverage
    assert cov.duplicate_ids_removed == 1
    assert cov.missing_timestamp_excluded == 2
    assert cov.excluded_events_total == 3
    assert cov.missing_counterparty_count == 2
    assert cov.system_counterparty_count == 1
    assert [m for m in res.motifs if m.motif_type == MotifType.FAN_IN] == []


def test_12_insufficient_history_distinguished_from_zero(detector: TemporalMotifDetector):
    rows = [
        _tx(f"T_{i}", f"2025-05-10T1{i}:00:00", 2000.0, "C", f"CP_{i}")
        for i in range(8)
    ] + [_tx("T_EARLY", "2025-05-08T10:00:00", 500.0, "D", "CP_X")]
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    by_type = {ev.motif_type: ev for ev in res.rule_evaluations}
    assert by_type[MotifType.BURST_ACTIVITY].detection_status == DetectionStatus.INSUFFICIENT_HISTORY
    assert by_type[MotifType.DORMANT_TO_ACTIVE].detection_status == DetectionStatus.INSUFFICIENT_HISTORY

    feats = extract_motif_summary_features(res)
    assert feats["m_burst_activity_count"] is None
    assert feats["m_dormant_to_active_count"] is None
    assert feats["m_fan_in_count"] == 1


def test_13_and_14_observation_cutoff_exact_vs_post_cutoff(detector: TemporalMotifDetector):
    rows = [_tx("T_BASE", "2025-06-20T10:00:00", 1000.0, "C", "CP_0")]
    rows.extend([
        _tx("T_EX_1", "2025-06-30T20:00:00", 5000.0, "C", "CP_A"),
        _tx("T_EX_2", "2025-06-30T21:00:00", 5000.0, "C", "CP_B"),
        _tx("T_EX_3", "2025-06-30T22:00:00", 5000.0, "C", "CP_C"),
        _tx("T_EX_4", "2025-06-30T23:00:00", 5000.0, "C", "CP_D"),
        _tx("T_EX_BOUNDARY", "2025-06-30 23:59:59", 5000.0, "C", "CP_E"),
        _tx("T_POST_1", "2025-07-01T00:00:00", 50000.0, "D", "CP_F"),
        _tx("T_POST_2", "2025-07-12T18:00:00", 50000.0, "C", "CP_G"),
    ])
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    assert res.history_coverage.post_cutoff_excluded == 2
    assert res.history_coverage.excluded_events_total == 2
    assert res.history_coverage.valid_events_retained == 6
    fan_in = [m for m in res.motifs if m.motif_type == MotifType.FAN_IN]
    assert len(fan_in) == 1
    assert "T_EX_BOUNDARY" in fan_in[0].supporting_transaction_ids
    assert "T_POST_1" not in fan_in[0].supporting_transaction_ids


def test_15_and_16_determinism_and_input_order_independence(detector: TemporalMotifDetector):
    rows = [_tx("T_BASE", "2025-05-01T09:00:00", 500.0, "C", "CP_BASE")] + [
        _tx(f"T_IN_{i}", f"2025-05-10T1{i}:00:00", 4000.0, "C", f"CP_{i}")
        for i in range(6)
    ] + [
        _tx("T_OUT_1", "2025-05-10T18:00:00", 12000.0, "D", "CP_OUT_1"),
        _tx("T_OUT_2", "2025-05-10T19:00:00", 10000.0, "D", "CP_OUT_2"),
    ]
    df_ordered = pd.DataFrame(rows)
    df_shuffled = df_ordered.sample(frac=1.0, random_state=99).reset_index(drop=True)

    r1 = detector.detect_from_dataframe("ACCT_SYN_001", df_ordered, generated_at=FIXED_TS)
    r2 = detector.detect_from_dataframe("ACCT_SYN_001", df_ordered, generated_at=FIXED_TS)
    r_shuf = detector.detect_from_dataframe("ACCT_SYN_001", df_shuffled, generated_at=FIXED_TS)

    assert r1.model_dump() == r2.model_dump()
    assert r1.model_dump() == r_shuf.model_dump()


def test_unsupported_direction_when_txn_type_unknown(detector: TemporalMotifDetector):
    rows = [
        _tx(f"T_U_{i}", f"2025-05-10T1{i}:00:00", 4000.0, "X", f"CP_{i}")
        for i in range(6)
    ]
    res = detector.detect_from_dataframe("ACCT_SYN_001", pd.DataFrame(rows), generated_at=FIXED_TS)
    assert res.direction_semantics_verified is False
    by_type = {ev.motif_type: ev for ev in res.rule_evaluations}
    assert by_type[MotifType.FAN_IN].detection_status == DetectionStatus.UNSUPPORTED
    assert by_type[MotifType.FAN_OUT].detection_status == DetectionStatus.UNSUPPORTED
    assert by_type[MotifType.RAPID_INFLOW_OUTFLOW].detection_status == DetectionStatus.UNSUPPORTED
    feats = extract_motif_summary_features(res)
    assert feats["m_direction_verified"] == 0
    assert feats["m_fan_in_count"] is None


def test_rule_status_truthful_classifications_and_reject_validated(detector: TemporalMotifDetector):
    assert {s.value for s in RuleStatus} == {
        "EXPERIMENTAL",
        "POLICY_ALIGNED",
        "INTERNALLY_TESTED",
        "DISABLED",
    }
    by_type = {r.motif_type: r.status for r in detector.rules}
    assert by_type[MotifType.FAN_IN] == RuleStatus.EXPERIMENTAL
    assert by_type[MotifType.FAN_OUT] == RuleStatus.EXPERIMENTAL
    assert by_type[MotifType.REPEATED_AMOUNT_PATTERN] == RuleStatus.EXPERIMENTAL
    assert by_type[MotifType.RAPID_INFLOW_OUTFLOW] == RuleStatus.POLICY_ALIGNED
    assert by_type[MotifType.BURST_ACTIVITY] == RuleStatus.POLICY_ALIGNED
    assert by_type[MotifType.DORMANT_TO_ACTIVE] == RuleStatus.POLICY_ALIGNED

    with pytest.raises(Exception):
        MotifRuleDefinition(
            rule_id="BAD_RULE",
            rule_version="1.0.0",
            motif_type=MotifType.BURST_ACTIVITY,
            status="validated",  # type: ignore[arg-type]
            time_window_hours=24,
            min_event_count=5,
            required_history_days=60,
            threshold_rationale="invalid claim",
            limitations="none",
        )


def test_partition_footer_pruning_equivalence_and_conservative_fallback(tmp_path: Path, monkeypatch):
    # Create 4 Parquet partitions:
    # - part_0001: ACCT_0001..ACCT_0004 (contains ACCT_0003)
    # - part_0002: ACCT_0005..ACCT_0008 (should be PRUNED for ACCT_0003)
    # - part_0003: ACCT_0001..ACCT_0020 (overlapping spillover containing ACCT_0003)
    # - part_0004: written WITHOUT statistics (must be conservatively included)
    tx_dir = tmp_path / "data" / "transactions" / "batch-1"
    tx_dir.mkdir(parents=True)

    p1 = tx_dir / "part_0001.parquet"
    p2 = tx_dir / "part_0002.parquet"
    p3 = tx_dir / "part_0003.parquet"
    p4 = tx_dir / "part_0004.parquet"

    df1 = pd.DataFrame([
        _tx("T_1", "2025-05-01T10:00:00", 1000.0, "C", "CP_1", account_id="ACCT_0001"),
        _tx("T_2", "2025-05-02T10:00:00", 2000.0, "C", "CP_2", account_id="ACCT_0003"),
        _tx("T_3", "2025-05-03T10:00:00", 3000.0, "D", "CP_3", account_id="ACCT_0004"),
    ])
    df2 = pd.DataFrame([
        _tx("T_4", "2025-05-04T10:00:00", 4000.0, "C", "CP_4", account_id="ACCT_0005"),
        _tx("T_5", "2025-05-05T10:00:00", 5000.0, "D", "CP_5", account_id="ACCT_0008"),
    ])
    df3 = pd.DataFrame([
        _tx("T_6", "2025-05-06T10:00:00", 6000.0, "C", "CP_6", account_id="ACCT_0001"),
        _tx("T_7", "2025-05-07T10:00:00", 7000.0, "D", "CP_7", account_id="ACCT_0003"),
        _tx("T_8", "2025-05-08T10:00:00", 8000.0, "C", "CP_8", account_id="ACCT_0020"),
    ])
    df4 = pd.DataFrame([
        _tx("T_9", "2025-05-09T10:00:00", 9000.0, "C", "CP_9", account_id="ACCT_0003"),
    ])

    pq.write_table(pa.Table.from_pandas(df1), p1, write_statistics=True)
    pq.write_table(pa.Table.from_pandas(df2), p2, write_statistics=True)
    pq.write_table(pa.Table.from_pandas(df3), p3, write_statistics=True)
    pq.write_table(pa.Table.from_pandas(df4), p4, write_statistics=False)

    all_files = [str(p1), str(p2), str(p3), str(p4)]
    cands, with_stats, fallback_cnt = find_candidate_partitions_by_footer("ACCT_0003", all_files)
    assert with_stats == 3
    assert fallback_cnt == 1
    assert cands == [str(p1), str(p3), str(p4)]

    # Equivalence between footer-pruned load and unpruned full scan
    df_pruned, meta_pruned = load_account_transactions_with_coverage(
        "ACCT_0003", txn_files=all_files, use_footer_pruning=True
    )
    df_full, meta_full = load_account_transactions_with_coverage(
        "ACCT_0003", txn_files=all_files, use_footer_pruning=False
    )

    assert sorted(df_pruned["transaction_id"].tolist()) == ["T_2", "T_7", "T_9"]
    assert sorted(df_pruned["transaction_id"].tolist()) == sorted(df_full["transaction_id"].tolist())
    assert meta_pruned.total_source_partitions == 4
    assert meta_pruned.candidate_partitions_matched == 3
    assert meta_pruned.files_scanned == 3
    assert meta_full.files_scanned == 4
    assert meta_pruned.fallback_unindexed_partitions == 1
    assert len(meta_pruned.partitions_with_rows) == 3

    # Also test default txn_files=None path via settings.data_dir override
    from src.core.config import settings
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    det = TemporalMotifDetector()
    res_auto = det.detect_for_account("ACCT_0003", generated_at=FIXED_TS)
    assert res_auto.coverage_status == CoverageStatus.COMPLETE
    assert res_auto.history_coverage.total_source_partitions == 4
    assert res_auto.history_coverage.candidate_partitions_matched == 3
    assert len(res_auto.partitions_examined) == 3
    assert res_auto.history_coverage.valid_events_retained == 3
    assert res_auto.history_coverage.additional_enrichment_available is False
    assert "missing transactions_additional enrichment" in (res_auto.history_coverage.additional_enrichment_note or "").lower()


def test_coverage_status_partial_on_max_events_and_corrupt_partition(tmp_path: Path):
    tx_dir = tmp_path / "batch-1"
    tx_dir.mkdir(parents=True)
    good_p = tx_dir / "part_good.parquet"
    bad_p = tx_dir / "part_bad.parquet"

    rows = [
        _tx(f"T_{i:02d}", f"2025-05-{1 + i:02d}T10:00:00", 1000.0 + i, "C", f"CP_{i}", account_id="ACCT_CAP")
        for i in range(10)
    ]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), good_p, write_statistics=True)
    bad_p.write_text("NOT_A_PARQUET_FILE", encoding="utf-8")

    det = TemporalMotifDetector()

    # 1. max_events cap triggers PARTIAL with explicit excluded_events_total
    res_cap = det.detect_for_account("ACCT_CAP", txn_files=[str(good_p)], max_events=4, generated_at=FIXED_TS)
    assert res_cap.coverage_status == CoverageStatus.PARTIAL
    assert res_cap.history_coverage.coverage_status == CoverageStatus.PARTIAL
    assert res_cap.history_coverage.history_truncated is True
    assert res_cap.history_coverage.truncation_limit == 4
    assert res_cap.history_coverage.raw_events_scanned == 10
    assert res_cap.history_coverage.valid_events_retained == 4
    assert res_cap.history_coverage.excluded_events_total == 6

    # 2. Corrupt file alongside valid file triggers PARTIAL without silently losing good partition rows
    res_corrupt = det.detect_for_account(
        "ACCT_CAP", txn_files=[str(good_p), str(bad_p)], generated_at=FIXED_TS
    )
    assert res_corrupt.coverage_status == CoverageStatus.PARTIAL
    assert res_corrupt.history_coverage.valid_events_retained == 10
    assert len(res_corrupt.history_coverage.failed_partitions) == 1
    assert "part_bad.parquet" in res_corrupt.history_coverage.failed_partitions[0]


def test_episode_grouping_gap_boundary_determinism_and_cap(detector: TemporalMotifDetector):
    # Build 25 daily baseline events over 90 days, plus 3 burst days:
    # Burst 1: 2025-05-01 00:00..12:00 (8 txns)
    # Burst 2: 2025-05-04 12:00..16:00 (starts EXACTLY 72.0h after Burst 1 end -> MUST MERGE)
    # Burst 3: 2025-05-07 16:00:01..20:00 (starts 72h + 1s after Burst 2 end -> SEPARATE EPISODE)
    base_dt = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    rows = [
        _tx(f"T_HIST_{i:02d}", (base_dt + timedelta(days=i * 3)).strftime("%Y-%m-%dT%H:%M:%SZ"), 500.0, "C", f"CP_H_{i%4}", account_id="ACCT_SYN_EP")
        for i in range(25)
    ]
    # Burst 1
    for k in range(8):
        ts = datetime(2025, 5, 1, 0, 0, 0, tzinfo=timezone.utc) + timedelta(hours=k)
        if k == 7:
            ts = datetime(2025, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        rows.append(_tx(f"T_B1_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 1000.0, "D", f"CP_B1_{k}", account_id="ACCT_SYN_EP"))
    # Burst 2 (exact 72h gap from 2025-05-01T12:00:00Z -> 2025-05-04T12:00:00Z)
    for k in range(8):
        ts = datetime(2025, 5, 4, 12, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=k * 30)
        if k == 7:
            ts = datetime(2025, 5, 4, 16, 0, 0, tzinfo=timezone.utc)
        rows.append(_tx(f"T_B2_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 1000.0, "D", f"CP_B2_{k}", account_id="ACCT_SYN_EP"))
    # Burst 3 (72h + 1s after 2025-05-04T16:00:00Z -> 2025-05-07T16:00:01Z)
    for k in range(8):
        ts = datetime(2025, 5, 7, 16, 0, 1, tzinfo=timezone.utc) + timedelta(minutes=k * 20)
        rows.append(_tx(f"T_B3_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 1000.0, "D", f"CP_B3_{k}", account_id="ACCT_SYN_EP"))

    df_ord = pd.DataFrame(rows)
    df_shuf = df_ord.sample(frac=1.0, random_state=7).reset_index(drop=True)
    res1 = detector.detect_from_dataframe("ACCT_SYN_EP", df_ord, generated_at=FIXED_TS)
    res2 = detector.detect_from_dataframe("ACCT_SYN_EP", df_shuf, generated_at=FIXED_TS)

    # Determinism across shuffled input
    assert res1.model_dump() == res2.model_dump()

    burst_motifs = [m for m in res1.motifs if m.motif_type == MotifType.BURST_ACTIVITY]
    burst_eps = [e for e in res1.episodes if e.motif_type == MotifType.BURST_ACTIVITY]

    # All original MotifInstance records preserved untouched
    assert len(burst_motifs) == 3
    assert len(burst_eps) == 2
    assert burst_eps[0].window_count == 2
    assert burst_eps[0].unique_transaction_count == 16
    assert burst_eps[0].first_observed_at == "2025-05-01T00:00:00Z"
    assert burst_eps[0].last_observed_at == "2025-05-04T16:00:00Z"
    assert burst_eps[0].max_gap_hours_applied == 72
    assert burst_eps[0].episode_grouping_rule_version == "episode_v1.0"
    assert burst_eps[0].episode_id.startswith("EP-")

    assert burst_eps[1].window_count == 1
    assert burst_eps[1].unique_transaction_count == 8
    assert burst_eps[1].first_observed_at == "2025-05-07T16:00:01Z"

    # Direct unit test of 50-transaction cap and motif-specific 168h gap on MotifEpisode
    cov = HistoryCoverageReport()
    m_a = MotifInstance(
        motif_id="MOTIF-AAA",
        account_id="ACCT_CAP_EP",
        motif_type=MotifType.DORMANT_TO_ACTIVE,
        rule_id="MOTIF_DORMANT_TO_ACTIVE_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.POLICY_ALIGNED,
        window_start="2025-01-01T00:00:00Z",
        window_end="2025-01-02T00:00:00Z",
        transaction_count=30,
        supporting_transaction_ids=[f"TX_A_{i:02d}" for i in range(30)],
        total_supporting_events=30,
        supporting_ids_truncated=True,
        observation_cutoff=cov.observation_cutoff,
        history_coverage=cov,
        limitations="test",
        generated_at=FIXED_TS,
    )
    m_b = MotifInstance(
        motif_id="MOTIF-BBB",
        account_id="ACCT_CAP_EP",
        motif_type=MotifType.DORMANT_TO_ACTIVE,
        rule_id="MOTIF_DORMANT_TO_ACTIVE_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.POLICY_ALIGNED,
        window_start="2025-01-07T00:00:00Z",  # 120h gap > 72h, <= 168h
        window_end="2025-01-08T00:00:00Z",
        transaction_count=30,
        supporting_transaction_ids=[f"TX_B_{i:02d}" for i in range(30)],
        total_supporting_events=30,
        supporting_ids_truncated=True,
        observation_cutoff=cov.observation_cutoff,
        history_coverage=cov,
        limitations="test",
        generated_at=FIXED_TS,
    )
    m_other = MotifInstance(
        motif_id="MOTIF-CCC",
        account_id="ACCT_CAP_EP",
        motif_type=MotifType.FAN_IN,
        rule_id="MOTIF_FAN_IN_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.EXPERIMENTAL,
        window_start="2025-01-01T00:00:00Z",
        window_end="2025-01-02T00:00:00Z",
        transaction_count=6,
        supporting_transaction_ids=[f"TX_C_{i:02d}" for i in range(6)],
        total_supporting_events=6,
        supporting_ids_truncated=False,
        observation_cutoff=cov.observation_cutoff,
        history_coverage=cov,
        limitations="test",
        generated_at=FIXED_TS,
    )
    eps = group_motifs_into_episodes(
        account_id="ACCT_CAP_EP",
        motifs=[m_a, m_b, m_other],
        max_gap_hours_by_motif={"DORMANT_TO_ACTIVE": 168, "FAN_IN": 72},
        max_supporting_transaction_ids=50,
    )
    dorm_eps = [e for e in eps if e.motif_type == MotifType.DORMANT_TO_ACTIVE]
    fan_eps = [e for e in eps if e.motif_type == MotifType.FAN_IN]
    assert len(dorm_eps) == 1
    assert dorm_eps[0].window_count == 2
    assert dorm_eps[0].unique_transaction_count == 60
    assert len(dorm_eps[0].supporting_transaction_ids) == 50
    assert dorm_eps[0].supporting_ids_truncated is True
    assert dorm_eps[0].max_gap_hours_applied == 168
    assert len(fan_eps) == 1
