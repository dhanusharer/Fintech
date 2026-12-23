"""
tests/test_phase1c_partition_coverage.py
Phase 1C (R1) deterministic unit & integration tests for:
1. Partition-boundary accounts & 2-row-group internal boundaries
2. Tail-partition overlap (part_0396), false-positive footer match, duplicates & UTC cutoff
3. Footer-statistics fallback (missing col, 0-row, 0-RG, partial RG, write_statistics=False, int64, nested, dict)
4. Full-scan equivalence (pruned vs unpruned vs independent DuckDB), mixed timestamps, quote paths, max_events=0/<0
5. Corrupt & schema-bad partitions (partial failure vs total failure -> PARTIAL without crash)
6. Incomplete transactions_additional enrichment (split, missing, digit-prefix safety, OSError resilience)
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.core.config import settings
from src.ml.motifs import (
    CoverageStatus,
    DetectionStatus,
    MotifType,
    NegativePostingClass,
    TemporalMotifDetector,
)
from src.ml.motifs.transaction_semantics import (
    REQUIRED_TXN_COLUMNS,
    _read_account_id_row_group_bounds,
    clear_footer_stats_cache,
    find_candidate_partitions_by_footer,
    load_account_transactions_with_coverage,
    normalize_and_classify_transactions,
)

FIXED_TS = "2026-11-26T00:00:00Z"


def _tx(
    tid: str,
    ts: str,
    amt: float,
    txn_type: str = "C",
    cp: str = "CP_001",
    channel: str = "UPC",
    account_id: str = "ACCT_SYN_001",
    mcc: int = 5411,
) -> Dict[str, object]:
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


def _write_parquet(path: Path, rows: List[Dict[str, object]], write_statistics: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, write_statistics=write_statistics)


@pytest.fixture(autouse=True)
def _clean_footer_cache():
    clear_footer_stats_cache()
    yield
    clear_footer_stats_cache()


# ---------------------------------------------------------------------------
# Group 1: Partition-Boundary & Multi-Row-Group Accounts
# ---------------------------------------------------------------------------


def test_partition_boundary_and_two_row_group_internal_split(tmp_path: Path, monkeypatch):
    tx_dir = tmp_path / "data" / "transactions" / "batch-1"
    tx_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    p1 = tx_dir / "part_0001.parquet"
    p2 = tx_dir / "part_0002.parquet"
    p3 = tx_dir / "part_0003.parquet"

    _write_parquet(
        p1,
        [
            _tx("T_1", "2025-05-01T10:00:00", 100.0, account_id="ACCT_0001"),
            _tx("T_2", "2025-05-02T10:00:00", 200.0, account_id="ACCT_0004"),
        ],
    )
    _write_parquet(
        p2,
        [
            _tx("T_3", "2025-05-03T10:00:00", 300.0, account_id="ACCT_0004"),
            _tx("T_4", "2025-05-04T10:00:00", 400.0, account_id="ACCT_0008"),
        ],
    )

    # 2-RG file with internal boundary split on ACCT_0012
    rg0_tbl = pa.Table.from_pandas(
        pd.DataFrame(
            [
                _tx("T_5", "2025-05-05T10:00:00", 500.0, account_id="ACCT_0009"),
                _tx("T_6", "2025-05-06T10:00:00", 600.0, account_id="ACCT_0010"),
                _tx("T_7", "2025-05-07T10:00:00", 700.0, account_id="ACCT_0012"),
            ]
        ),
        preserve_index=False,
    )
    rg1_tbl = pa.Table.from_pandas(
        pd.DataFrame(
            [
                _tx("T_8", "2025-05-08T10:00:00", 800.0, account_id="ACCT_0012"),
                _tx("T_9", "2025-05-09T10:00:00", 900.0, account_id="ACCT_0014"),
                _tx("T_10", "2025-05-10T10:00:00", 1000.0, account_id="ACCT_0015"),
            ]
        ),
        preserve_index=False,
    )
    with pq.ParquetWriter(p3, rg0_tbl.schema, write_statistics=True) as writer:
        writer.write_table(rg0_tbl)
        writer.write_table(rg1_tbl)

    all_files = [str(p1), str(p2), str(p3)]

    # Adjacent boundary account split across part_0001 and part_0002
    cands_b, with_stats, fb = find_candidate_partitions_by_footer("ACCT_0004", all_files)
    assert with_stats == 3 and fb == 0
    assert cands_b == [str(p1), str(p2)]
    df_b, meta_b = load_account_transactions_with_coverage("ACCT_0004", txn_files=all_files, use_footer_pruning=True)
    assert sorted(df_b["transaction_id"].tolist()) == ["T_2", "T_3"]
    assert meta_b.partitions_with_rows == ["batch-1/part_0001.parquet", "batch-1/part_0002.parquet"]

    # 2-RG internal boundary account split across RG0 & RG1
    has_stats, bounds = _read_account_id_row_group_bounds(str(p3))
    assert has_stats is True
    assert bounds == [("ACCT_0009", "ACCT_0012"), ("ACCT_0012", "ACCT_0015")]

    df_rg_split, meta_rg = load_account_transactions_with_coverage(
        "ACCT_0012", txn_files=all_files, use_footer_pruning=True
    )
    assert sorted(df_rg_split["transaction_id"].tolist()) == ["T_7", "T_8"]
    assert meta_rg.candidate_partitions_matched == 1
    assert meta_rg.partitions_examined == ["batch-1/part_0003.parquet"]

    # RG0-only, RG1-only, and pruned-out account
    df_rg0, _ = load_account_transactions_with_coverage("ACCT_0010", txn_files=all_files, use_footer_pruning=True)
    df_rg1, _ = load_account_transactions_with_coverage("ACCT_0014", txn_files=all_files, use_footer_pruning=True)
    cands_out, _, _ = find_candidate_partitions_by_footer("ACCT_0016", all_files)
    assert df_rg0["transaction_id"].tolist() == ["T_6"]
    assert df_rg1["transaction_id"].tolist() == ["T_9"]
    assert cands_out == []


# ---------------------------------------------------------------------------
# Group 2: Tail-Partition Overlap (part_0396), Duplicates & Cutoff
# ---------------------------------------------------------------------------


def test_tail_overlap_false_positive_duplicate_and_cutoff(tmp_path: Path, monkeypatch):
    b1 = tmp_path / "data" / "transactions" / "batch-1"
    b4 = tmp_path / "data" / "transactions" / "batch-4"
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    p1 = b1 / "part_0001.parquet"
    p2 = b1 / "part_0002.parquet"
    p3 = b1 / "part_0003.parquet"
    p396 = b4 / "part_0396.parquet"

    _write_parquet(p1, [_tx("T_1", "2025-05-01T10:00:00", 100.0, account_id="ACCT_0002")])
    _write_parquet(
        p2,
        [
            _tx("T_2", "2025-06-30T10:00:00", 200.0, account_id="ACCT_0005"),
            _tx("T_DUP", "2025-06-30T12:00:00", 250.0, account_id="ACCT_0005"),
        ],
    )
    _write_parquet(p3, [_tx("T_3", "2025-05-03T10:00:00", 300.0, account_id="ACCT_0010")])
    _write_parquet(
        p396,
        [
            _tx("T_4", "2025-05-04T10:00:00", 400.0, account_id="ACCT_0001"),
            _tx("T_DUP", "2025-06-30T12:00:00", 250.0, account_id="ACCT_0005"),
            _tx("T_BOUNDARY", "2025-06-30T23:59:59Z", 500.0, account_id="ACCT_0005"),
            _tx("T_POST", "2025-07-01T00:00:00Z", 600.0, account_id="ACCT_0005"),
            _tx("T_99", "2025-05-05T10:00:00", 700.0, account_id="ACCT_0099"),
        ],
    )

    all_files = [str(p1), str(p2), str(p3), str(p396)]

    # ACCT_0005 spans part_0002 & part_0396 with duplicate + exact cutoff + post-cutoff
    raw5, meta5 = load_account_transactions_with_coverage("ACCT_0005", txn_files=all_files, use_footer_pruning=True)
    clean5, cov5, _ = normalize_and_classify_transactions(raw5, "ACCT_0005", load_metadata=meta5)
    assert meta5.partitions_examined == ["batch-1/part_0002.parquet", "batch-4/part_0396.parquet"]
    assert meta5.partitions_with_rows == ["batch-1/part_0002.parquet", "batch-4/part_0396.parquet"]
    assert cov5.duplicate_ids_removed == 1
    assert cov5.post_cutoff_excluded == 1
    assert cov5.coverage_status == CoverageStatus.COMPLETE
    tids5 = clean5["transaction_id"].tolist()
    assert tids5 == ["T_2", "T_DUP", "T_BOUNDARY"]
    assert "T_POST" not in tids5

    # ACCT_0002 lies inside part_0396 bounds [ACCT_0001..ACCT_0099] but has 0 rows in part_0396
    raw2, meta2 = load_account_transactions_with_coverage("ACCT_0002", txn_files=all_files, use_footer_pruning=True)
    assert len(meta2.partitions_with_rows) < len(meta2.partitions_examined)
    assert meta2.partitions_examined == ["batch-1/part_0001.parquet", "batch-4/part_0396.parquet"]
    assert meta2.partitions_with_rows == ["batch-1/part_0001.parquet"]
    assert raw2["transaction_id"].tolist() == ["T_1"]


# ---------------------------------------------------------------------------
# Group 3: Footer-Statistics Fallback & Cache Hardening
# ---------------------------------------------------------------------------


def test_footer_statistics_fallback_variants_and_cache_safety(tmp_path: Path):
    # (a) Missing account_id column
    p_missing_col = tmp_path / "missing_col.parquet"
    pq.write_table(pa.table({"transaction_id": ["T1"], "amount": [10.0]}), p_missing_col)

    # (b) Empty 0-row Parquet
    p_zero_row = tmp_path / "zero_row.parquet"
    empty_schema = pa.schema(
        [
            ("transaction_id", pa.string()),
            ("account_id", pa.string()),
            ("transaction_timestamp", pa.string()),
            ("mcc_code", pa.int64()),
            ("channel", pa.string()),
            ("amount", pa.float64()),
            ("txn_type", pa.string()),
            ("counterparty_id", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist([], schema=empty_schema), p_zero_row)

    # (c) Empty 0-RG Parquet
    p_zero_rg = tmp_path / "zero_rg.parquet"
    with pq.ParquetWriter(p_zero_rg, empty_schema):
        pass

    # (d) Partial RG stats (RG0 valid, RG1 all-NULL account_id)
    p_partial_rg = tmp_path / "partial_rg.parquet"
    t_rg0 = pa.table({"transaction_id": ["T1"], "account_id": ["ACCT_0001"]})
    t_rg1 = pa.table({"transaction_id": ["T2"], "account_id": pa.array([None], type=pa.string())})
    with pq.ParquetWriter(p_partial_rg, t_rg0.schema, write_statistics=True) as writer:
        writer.write_table(t_rg0)
        writer.write_table(t_rg1)

    # (e) write_statistics=False
    p_no_stats = tmp_path / "no_stats.parquet"
    _write_parquet(
        p_no_stats,
        [_tx("T_NS", "2025-05-01T10:00:00", 10.0, account_id="ACCT_0002")],
        write_statistics=False,
    )

    # (f) int64 account_id column (must NOT falsely prune "2" against min=1, max=10)
    p_int64 = tmp_path / "int64_acct.parquet"
    pq.write_table(pa.table({"transaction_id": ["T_I1", "T_I2", "T_I3"], "account_id": [1, 2, 10]}), p_int64)

    # (g) Nested struct column before account_id (column index mismatch guard)
    p_nested = tmp_path / "nested_acct.parquet"
    nested_tbl = pa.table(
        {
            "meta": pa.array([{"a": 1, "b": 2}], type=pa.struct([("a", pa.int64()), ("b", pa.int64())])),
            "account_id": pa.array(["ACCT_0002"], type=pa.string()),
        }
    )
    pq.write_table(nested_tbl, p_nested, write_statistics=True)

    # (h) Dictionary-encoded string account_id (valid string bounds)
    p_dict = tmp_path / "dict_acct.parquet"
    dict_tbl = pa.table(
        {
            "transaction_id": ["T_D1"],
            "account_id": pa.array(["ACCT_0005"], type=pa.dictionary(pa.int32(), pa.string())),
        }
    )
    pq.write_table(dict_tbl, p_dict, write_statistics=True)

    fallback_files = [
        str(p_missing_col),
        str(p_zero_row),
        str(p_zero_rg),
        str(p_partial_rg),
        str(p_no_stats),
        str(p_int64),
        str(p_nested),
    ]
    for fp in fallback_files:
        has_stats, bounds = _read_account_id_row_group_bounds(fp)
        assert has_stats is False, f"Expected conservative fallback for {fp}"
        assert bounds == []

    has_dict_stats, dict_bounds = _read_account_id_row_group_bounds(str(p_dict))
    assert has_dict_stats is True
    assert dict_bounds == [("ACCT_0005", "ACCT_0005")]

    # Conservative inclusion for "2" across all fallback files + exclusion of non-matching p_dict
    cands, with_stats, fb = find_candidate_partitions_by_footer("2", fallback_files + [str(p_dict)])
    assert fb == len(fallback_files)
    assert with_stats == 1
    assert cands == fallback_files

    # Thread safety and cache clearing
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: find_candidate_partitions_by_footer("ACCT_0005", fallback_files + [str(p_dict)]),
                range(16),
            )
        )
    for c, ws, fbc in results:
        assert ws == 1 and fbc == len(fallback_files)
        assert str(p_dict) in c
    clear_footer_stats_cache()


# ---------------------------------------------------------------------------
# Group 4: Full-Scan Equivalence, Mixed Timestamps, Paths & Edge Cases
# ---------------------------------------------------------------------------


def test_full_scan_equivalence_mixed_timestamps_quote_path_and_max_events_zero(
    tmp_path: Path, monkeypatch
):
    data_dir = tmp_path / "data"
    q_dir = data_dir / "transactions" / "batch-1" / "dir'with_quote"
    q_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", data_dir)

    p1 = data_dir / "transactions" / "batch-1" / "part_0001.parquet"
    p2 = q_dir / "part'0002.parquet"
    p3 = data_dir / "transactions" / "batch-4" / "part_0396.parquet"
    p_unidx = data_dir / "transactions" / "batch-1" / "part_unindexed.parquet"

    _write_parquet(
        p1,
        [
            _tx("T_Z", "2025-06-30T23:59:59Z", 100.0, account_id="ACCT_EQ"),
            _tx("T_OFFSET", "2025-07-01T05:29:59+05:30", 200.0, account_id="ACCT_EQ"),  # == 23:59:59Z
            _tx("T_POST", "2025-07-01T00:00:00Z", 300.0, account_id="ACCT_EQ"),
        ],
    )
    _write_parquet(
        p2,
        [
            _tx("T_Q", "2025-06-15T08:00:00", 400.0, account_id="ACCT_EQ"),
            _tx("T_OTHER", "2025-06-15T09:00:00", 50.0, account_id="ACCT_OTHER"),
        ],
    )
    # Partition using Arrow timestamp('us', tz='UTC')
    p3.parent.mkdir(parents=True, exist_ok=True)
    ts_tbl = pa.table(
        {
            "transaction_id": pa.array(["T_PA_UTC"], type=pa.string()),
            "account_id": pa.array(["ACCT_EQ"], type=pa.string()),
            "transaction_timestamp": pa.array(
                [pd.Timestamp("2025-06-20T12:00:00Z").to_pydatetime()],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "mcc_code": pa.array([5411], type=pa.int64()),
            "channel": pa.array(["UPC"], type=pa.string()),
            "amount": pa.array([500.0], type=pa.float64()),
            "txn_type": pa.array(["C"], type=pa.string()),
            "counterparty_id": pa.array(["CP_PA"], type=pa.string()),
        }
    )
    pq.write_table(ts_tbl, p3, write_statistics=True)

    _write_parquet(
        p_unidx,
        [_tx("T_UNIDX", "2025-06-10T10:00:00", 600.0, account_id="ACCT_EQ")],
        write_statistics=False,
    )

    all_files = [str(p1), str(p2), str(p3), str(p_unidx)]

    raw_pruned, meta_pruned = load_account_transactions_with_coverage(
        "ACCT_EQ", txn_files=all_files, use_footer_pruning=True
    )
    clean_pruned, cov_pruned, _ = normalize_and_classify_transactions(
        raw_pruned, "ACCT_EQ", load_metadata=meta_pruned
    )

    raw_full, meta_full = load_account_transactions_with_coverage(
        "ACCT_EQ", txn_files=all_files, use_footer_pruning=False
    )
    clean_full, cov_full, _ = normalize_and_classify_transactions(
        raw_full, "ACCT_EQ", load_metadata=meta_full
    )

    # Independent DuckDB full-partition query
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        ddb_df = con.execute(
            "SELECT * FROM read_parquet(?, filename=false) WHERE account_id = ?",
            [[Path(f).as_posix() for f in all_files], "ACCT_EQ"],
        ).df()
    finally:
        con.close()
    clean_ddb, cov_ddb, _ = normalize_and_classify_transactions(ddb_df, "ACCT_EQ")

    def _multiset(df: pd.DataFrame) -> Counter:
        return Counter(
            zip(df["transaction_id"].tolist(), df["ts_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist())
        )

    assert meta_pruned.total_raw_rows == 6
    assert cov_pruned.post_cutoff_excluded == 1
    assert cov_pruned.valid_events_retained == 5
    assert cov_pruned.coverage_status == CoverageStatus.COMPLETE
    assert _multiset(clean_pruned) == _multiset(clean_full) == _multiset(clean_ddb)
    assert cov_pruned.post_cutoff_excluded == cov_full.post_cutoff_excluded == cov_ddb.post_cutoff_excluded

    # Empty txn_files=[]
    raw_empty, meta_empty = load_account_transactions_with_coverage("ACCT_EQ", txn_files=[])
    clean_empty, cov_empty, _ = normalize_and_classify_transactions(raw_empty, "ACCT_EQ", load_metadata=meta_empty)
    assert raw_empty.empty
    assert clean_empty.empty
    assert list(clean_empty.columns)[: len(REQUIRED_TXN_COLUMNS)] == REQUIRED_TXN_COLUMNS
    assert cov_empty.coverage_status == CoverageStatus.COMPLETE
    assert meta_empty.additional_enrichment_available is None

    # Nonexistent account against files (with 1 unindexed fallback partition)
    raw_miss, meta_miss = load_account_transactions_with_coverage(
        "ACCT_MISSING", txn_files=all_files, use_footer_pruning=True
    )
    clean_miss, cov_miss, _ = normalize_and_classify_transactions(raw_miss, "ACCT_MISSING", load_metadata=meta_miss)
    assert raw_miss.empty and clean_miss.empty
    assert list(clean_miss.columns)[: len(REQUIRED_TXN_COLUMNS)] == REQUIRED_TXN_COLUMNS
    assert cov_miss.coverage_status == CoverageStatus.COMPLETE
    assert meta_miss.fallback_unindexed_partitions == 1
    assert any("lacking parquet account_id min/max statistics" in n.lower() for n in cov_miss.coverage_notes)

    # max_events=0 must return 0 rows with history_truncated=True and PARTIAL
    raw_zero, meta_zero = load_account_transactions_with_coverage(
        "ACCT_EQ", txn_files=all_files, max_events=0, use_footer_pruning=True
    )
    clean_zero, cov_zero, _ = normalize_and_classify_transactions(
        raw_zero,
        "ACCT_EQ",
        raw_events_scanned=meta_zero.total_raw_rows,
        history_truncated=meta_zero.history_truncated,
        truncation_limit=0,
        load_metadata=meta_zero,
    )
    assert raw_zero.empty
    assert clean_zero.empty
    assert meta_zero.history_truncated is True
    assert meta_zero.total_raw_rows == 6
    assert cov_zero.coverage_status == CoverageStatus.PARTIAL
    assert cov_zero.excluded_events_total == 6

    # Negative max_events raises ValueError
    with pytest.raises(ValueError, match="non-negative"):
        load_account_transactions_with_coverage("ACCT_EQ", txn_files=all_files, max_events=-1)


# ---------------------------------------------------------------------------
# Group 5: Corrupt & Schema-Bad Partitions
# ---------------------------------------------------------------------------


def test_corrupt_and_schema_bad_partitions_preserve_partial_coverage(tmp_path: Path, monkeypatch):
    tx_dir = tmp_path / "data" / "transactions" / "batch-1"
    tx_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    p_good = tx_dir / "part_good.parquet"
    p_corrupt = tx_dir / "part_corrupt.parquet"
    p_bad_schema = tx_dir / "part_bad_schema.parquet"

    _write_parquet(
        p_good,
        [
            _tx("T_G1", "2025-05-01T10:00:00", 1000.0, account_id="ACCT_FAULT"),
            _tx("T_G2", "2025-05-02T10:00:00", 2000.0, account_id="ACCT_FAULT"),
        ],
    )
    p_corrupt.write_text("CORRUPT_PARQUET_BYTES", encoding="utf-8")
    # Schema-bad: has account_id bounds matching ACCT_FAULT, but lacks 'amount' column
    pq.write_table(
        pa.table({"transaction_id": ["T_B1"], "account_id": ["ACCT_FAULT"]}),
        p_bad_schema,
        write_statistics=True,
    )

    # (a) Mixed valid + corrupt + schema-bad
    raw_mix, meta_mix = load_account_transactions_with_coverage(
        "ACCT_FAULT",
        txn_files=[str(p_good), str(p_corrupt), str(p_bad_schema)],
        use_footer_pruning=True,
    )
    clean_mix, cov_mix, _ = normalize_and_classify_transactions(raw_mix, "ACCT_FAULT", load_metadata=meta_mix)
    assert sorted(clean_mix["transaction_id"].tolist()) == ["T_G1", "T_G2"]
    assert cov_mix.coverage_status == CoverageStatus.PARTIAL
    assert meta_mix.failed_partitions == [
        "batch-1/part_bad_schema.parquet",
        "batch-1/part_corrupt.parquet",
    ]
    assert any("failed reading 2 partition(s)" in n.lower() for n in cov_mix.coverage_notes)

    # (b) ALL candidate partitions corrupt/schema-bad -> PARTIAL, 0 rows, detector finishes cleanly
    det = TemporalMotifDetector()
    res_all_bad = det.detect_for_account(
        "ACCT_FAULT",
        txn_files=[str(p_corrupt), str(p_bad_schema)],
        generated_at=FIXED_TS,
    )
    assert res_all_bad.coverage_status == CoverageStatus.PARTIAL
    assert res_all_bad.history_coverage.valid_events_retained == 0
    assert res_all_bad.history_coverage.failed_partitions == [
        "batch-1/part_bad_schema.parquet",
        "batch-1/part_corrupt.parquet",
    ]
    assert all(ev.detection_status == DetectionStatus.INSUFFICIENT_HISTORY for ev in res_all_bad.rule_evaluations)


# ---------------------------------------------------------------------------
# Group 6: Incomplete transactions_additional Enrichment Metadata
# ---------------------------------------------------------------------------


def test_transactions_additional_enrichment_split_prefix_and_oserror(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    tx_b4 = data_dir / "transactions" / "batch-4"
    add_b4 = data_dir / "transactions_additional" / "batch-4"
    tx_b4.mkdir(parents=True)
    add_b4.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", data_dir)

    p309 = tx_b4 / "part_0309.parquet"
    p310 = tx_b4 / "part_0310.parquet"
    p311 = tx_b4 / "part_0311.parquet"
    p1 = tx_b4 / "part_1.parquet"

    _write_parquet(p309, [_tx("T_309", "2025-05-01T10:00:00", 100.0, account_id="ACCT_ENRICH")])
    _write_parquet(p310, [_tx("T_310", "2025-05-02T10:00:00", 200.0, account_id="ACCT_ENRICH")])
    _write_parquet(p311, [_tx("T_311", "2025-05-03T10:00:00", 300.0, account_id="ACCT_MISS")])
    _write_parquet(p1, [_tx("T_1", "2025-05-04T10:00:00", 400.0, account_id="ACCT_PREFIX")])

    # Exact match for part_0309 + split a/b for part_0310 + unrelated part_10 (must NOT match part_1)
    _write_parquet(add_b4 / "part_0309.parquet", [{"transaction_id": "T_309"}])
    _write_parquet(add_b4 / "part_0310a.parquet", [{"transaction_id": "T_310"}])
    _write_parquet(add_b4 / "part_0310b.parquet", [{"transaction_id": "T_310B"}])
    _write_parquet(add_b4 / "part_10.parquet", [{"transaction_id": "T_10"}])

    # (a) Exact + split a/b -> available True
    _, meta_ok = load_account_transactions_with_coverage(
        "ACCT_ENRICH", txn_files=[str(p309), str(p310)], use_footer_pruning=True
    )
    assert meta_ok.additional_enrichment_available is True

    # (b) Missing part_0311 -> available False citing part_0311
    _, meta_miss = load_account_transactions_with_coverage(
        "ACCT_MISS", txn_files=[str(p311)], use_footer_pruning=True
    )
    assert meta_miss.additional_enrichment_available is False
    assert "batch-4/part_0311.parquet" in (meta_miss.additional_enrichment_note or "")

    # (c) Digit-prefix non-collision: part_1 must NOT match part_10
    _, meta_prefix = load_account_transactions_with_coverage(
        "ACCT_PREFIX", txn_files=[str(p1)], use_footer_pruning=True
    )
    assert meta_prefix.additional_enrichment_available is False
    assert "batch-4/part_1.parquet" in (meta_prefix.additional_enrichment_note or "")

    # (d) transactions_additional directory absent -> False without crash
    for f in add_b4.glob("*.parquet"):
        f.unlink()
    add_b4.rmdir()
    (data_dir / "transactions_additional").rmdir()
    _, meta_nodir = load_account_transactions_with_coverage(
        "ACCT_ENRICH", txn_files=[str(p309)], use_footer_pruning=True
    )
    assert meta_nodir.additional_enrichment_available is False

    # (e) OSError resilience during enrichment inspection
    orig_exists = Path.exists

    def _raising_exists(self: Path) -> bool:
        if "transactions_additional" in str(self):
            raise OSError("Simulated permission denied")
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", _raising_exists)
    raw_os, meta_os = load_account_transactions_with_coverage(
        "ACCT_ENRICH", txn_files=[str(p309)], use_footer_pruning=True
    )
    assert len(raw_os) == 1
    assert meta_os.additional_enrichment_available is False
    assert "unable to verify transactions_additional enrichment" in (meta_os.additional_enrichment_note or "").lower()


# ---------------------------------------------------------------------------
# Group 7: Hardening & Fault Edge Cases (a-f)
# ---------------------------------------------------------------------------


def test_corrupt_row_group_data_with_intact_footer_falls_back_to_partial(tmp_path: Path, monkeypatch):
    tx_dir = tmp_path / "data" / "transactions" / "batch-1"
    tx_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    p_good = tx_dir / "part_0001.parquet"
    p_corrupt_rg = tx_dir / "part_0002.parquet"

    _write_parquet(
        p_good,
        [
            _tx("T_GOOD_1", "2025-05-01T10:00:00", 100.0, account_id="ACCT_RG_FAULT"),
            _tx("T_GOOD_2", "2025-05-02T10:00:00", 200.0, account_id="ACCT_RG_FAULT"),
        ],
    )

    # Write a multi-row compressed Parquet file, then overwrite row-group data bytes before the footer
    corrupt_rows = [
        _tx(f"T_BAD_{i:03d}", f"2025-05-03T10:{i % 60:02d}:00", 300.0 + i, account_id="ACCT_RG_FAULT")
        for i in range(50)
    ]
    _write_parquet(p_corrupt_rg, corrupt_rows, write_statistics=True)

    raw_bytes = bytearray(p_corrupt_rg.read_bytes())
    footer_len = int.from_bytes(raw_bytes[-8:-4], "little")
    footer_start = len(raw_bytes) - 8 - footer_len
    assert footer_start > 32
    for idx in range(4, footer_start):
        raw_bytes[idx] ^= 0xFF
    p_corrupt_rg.write_bytes(bytes(raw_bytes))

    # Footer statistics remain intact so pruning includes part_0002 as a candidate
    has_stats, bounds = _read_account_id_row_group_bounds(str(p_corrupt_rg))
    assert has_stats is True
    assert bounds == [("ACCT_RG_FAULT", "ACCT_RG_FAULT")]

    raw_df, meta = load_account_transactions_with_coverage(
        "ACCT_RG_FAULT",
        txn_files=[str(p_good), str(p_corrupt_rg)],
        use_footer_pruning=True,
    )
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_RG_FAULT", load_metadata=meta)

    assert sorted(clean_df["transaction_id"].tolist()) == ["T_GOOD_1", "T_GOOD_2"]
    assert meta.failed_partitions == ["batch-1/part_0002.parquet"]
    assert cov.coverage_status == CoverageStatus.PARTIAL
    assert any("failed reading 1 partition(s)" in n.lower() for n in cov.coverage_notes)


def test_missing_account_id_column_end_to_end_pruned_and_unpruned(tmp_path: Path, monkeypatch):
    tx_dir = tmp_path / "data" / "transactions" / "batch-1"
    tx_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    p_good = tx_dir / "part_0001.parquet"
    p_missing_col = tx_dir / "part_0002.parquet"

    _write_parquet(
        p_good,
        [
            _tx("T_OK_1", "2025-05-01T10:00:00", 500.0, account_id="ACCT_MISS_COL"),
            _tx("T_OK_2", "2025-05-02T10:00:00", 600.0, account_id="ACCT_MISS_COL"),
        ],
    )
    pq.write_table(
        pa.table({"transaction_id": ["T_NOCOL"], "amount": [100.0]}),
        p_missing_col,
        write_statistics=True,
    )

    all_files = [str(p_good), str(p_missing_col)]

    for use_pruning, expected_fallback in [(True, 1), (False, 0)]:
        clear_footer_stats_cache()
        raw_df, meta = load_account_transactions_with_coverage(
            "ACCT_MISS_COL", txn_files=all_files, use_footer_pruning=use_pruning
        )
        clean_df, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_MISS_COL", load_metadata=meta)
        assert sorted(clean_df["transaction_id"].tolist()) == ["T_OK_1", "T_OK_2"]
        assert meta.fallback_unindexed_partitions == expected_fallback
        assert meta.failed_partitions == ["batch-1/part_0002.parquet"]
        assert cov.coverage_status == CoverageStatus.PARTIAL
        assert cov.failed_partitions == ["batch-1/part_0002.parquet"]


def test_multi_rg_partial_stats_with_target_only_in_unindexed_rg1(tmp_path: Path, monkeypatch):
    tx_dir = tmp_path / "data" / "transactions" / "batch-1"
    tx_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    p_multi = tx_dir / "part_0001.parquet"
    rg0_tbl = pa.Table.from_pandas(
        pd.DataFrame(
            [
                _tx("T_RG0_1", "2025-05-01T10:00:00", 100.0, account_id="ACCT_0001"),
                _tx("T_RG0_2", "2025-05-02T10:00:00", 200.0, account_id="ACCT_0003"),
            ]
        ),
        preserve_index=False,
    )
    rg1_tbl = pa.Table.from_pandas(
        pd.DataFrame(
            [
                _tx("T_RG1_99", "2025-05-03T10:00:00", 900.0, account_id="ACCT_0099"),
            ]
        ),
        preserve_index=False,
    )
    with pq.ParquetWriter(p_multi, rg0_tbl.schema, write_statistics=True) as writer:
        writer.write_table(rg0_tbl)
        writer.write_table(rg1_tbl)

    real_md = pq.read_metadata(p_multi)

    class _NoStats:
        has_min_max = False
        min = None
        max = None

    class _ColProxy:
        def __init__(self, real_col, strip_stats: bool):
            self._real = real_col
            self.statistics = _NoStats() if strip_stats else real_col.statistics

    class _RGProxy:
        def __init__(self, real_rg, acct_col_idx: int, strip_stats: bool):
            self._real = real_rg
            self._acct_col_idx = acct_col_idx
            self._strip_stats = strip_stats

        def column(self, idx: int):
            return _ColProxy(self._real.column(idx), self._strip_stats and idx == self._acct_col_idx)

    class _MetaProxy:
        def __init__(self, md):
            self._md = md
            self.schema = md.schema
            self.num_row_groups = md.num_row_groups
            self.num_columns = md.num_columns
            self._acct_idx = md.schema.to_arrow_schema().get_field_index("account_id")

        def row_group(self, idx: int):
            return _RGProxy(self._md.row_group(idx), self._acct_idx, strip_stats=(idx == 1))

    monkeypatch.setattr(pq, "read_metadata", lambda _path: _MetaProxy(real_md))

    has_stats, bounds = _read_account_id_row_group_bounds(str(p_multi))
    assert has_stats is False
    assert bounds == []

    raw_df, meta = load_account_transactions_with_coverage(
        "ACCT_0099", txn_files=[str(p_multi)], use_footer_pruning=True
    )
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_0099", load_metadata=meta)

    assert meta.fallback_unindexed_partitions == 1
    assert meta.candidate_partitions_matched == 1
    assert clean_df["transaction_id"].tolist() == ["T_RG1_99"]
    assert cov.coverage_status == CoverageStatus.COMPLETE


def test_inverted_footer_bounds_rejected_and_conservatively_included(tmp_path: Path, monkeypatch):
    p_inv = tmp_path / "part_inverted.parquet"
    _write_parquet(
        p_inv,
        [_tx("T_INV", "2025-05-01T10:00:00", 100.0, account_id="ACCT_0050")],
        write_statistics=True,
    )
    real_md = pq.read_metadata(p_inv)

    class _InvertedStats:
        has_min_max = True
        min = b"ACCT_9999"
        max = b"ACCT_0001"

    class _ColProxy:
        def __init__(self, real_col, invert: bool):
            self._real = real_col
            self.statistics = _InvertedStats() if invert else real_col.statistics

    class _RGProxy:
        def __init__(self, real_rg, acct_col_idx: int):
            self._real = real_rg
            self._acct_col_idx = acct_col_idx

        def column(self, idx: int):
            return _ColProxy(self._real.column(idx), idx == self._acct_col_idx)

    class _MetaProxy:
        def __init__(self, md):
            self._md = md
            self.schema = md.schema
            self.num_row_groups = md.num_row_groups
            self.num_columns = md.num_columns
            self._acct_idx = md.schema.to_arrow_schema().get_field_index("account_id")

        def row_group(self, idx: int):
            return _RGProxy(self._md.row_group(idx), self._acct_idx)

    monkeypatch.setattr(pq, "read_metadata", lambda _path: _MetaProxy(real_md))

    has_stats, bounds = _read_account_id_row_group_bounds(str(p_inv))
    assert has_stats is False
    assert bounds == []

    cands, with_stats, fb = find_candidate_partitions_by_footer("ACCT_0050", [str(p_inv)])
    assert with_stats == 0
    assert fb == 1
    assert cands == [str(p_inv)]


def test_corrupt_transactions_additional_file_does_not_affect_primary_detection(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    tx_b1 = data_dir / "transactions" / "batch-1"
    add_b1 = data_dir / "transactions_additional" / "batch-1"
    tx_b1.mkdir(parents=True)
    add_b1.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", data_dir)

    p1 = tx_b1 / "part_0001.parquet"
    rows = [_tx("T_BASE", "2025-05-01T09:00:00", 500.0, "C", "CP_BASE", account_id="ACCT_ADD_CORRUPT")] + [
        _tx(f"T_IN_{i}", f"2025-05-10T1{i}:00:00", 5000.0, "C", f"CP_SRC_{i}", account_id="ACCT_ADD_CORRUPT")
        for i in range(6)
    ]
    _write_parquet(p1, rows, write_statistics=True)

    # Write non-Parquet corrupt bytes to paired transactions_additional file
    (add_b1 / "part_0001.parquet").write_bytes(b"CORRUPT_ADDITIONAL_BYTES_NOT_PARQUET")

    raw_df, meta = load_account_transactions_with_coverage(
        "ACCT_ADD_CORRUPT", txn_files=[str(p1)], use_footer_pruning=True
    )
    assert len(raw_df) == 7
    assert meta.failed_partitions == []
    assert meta.additional_enrichment_available is True

    det = TemporalMotifDetector()
    res = det.detect_for_account("ACCT_ADD_CORRUPT", txn_files=[str(p1)], generated_at=FIXED_TS)
    assert res.coverage_status == CoverageStatus.COMPLETE
    fan_in = [m for m in res.motifs if m.motif_type == MotifType.FAN_IN]
    assert len(fan_in) == 1
    assert fan_in[0].total_inflow == 30000.0


def test_utc_raw_df_timezone_pd_na_counterparty_nonfinite_amount_and_fractional_cutoff(tmp_path: Path, monkeypatch):
    tx_dir = tmp_path / "data" / "transactions" / "batch-1"
    tx_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    p_tz = tx_dir / "part_0001.parquet"
    tz_tbl = pa.table(
        {
            "transaction_id": pa.array(["T_TZ_1"], type=pa.string()),
            "account_id": pa.array(["ACCT_UTC_EDGE"], type=pa.string()),
            "transaction_timestamp": pa.array(
                [pd.Timestamp("2025-06-30T23:59:59Z").to_pydatetime()],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "mcc_code": pa.array([5411], type=pa.int64()),
            "channel": pa.array(["UPC"], type=pa.string()),
            "amount": pa.array([100.0], type=pa.float64()),
            "txn_type": pa.array(["C"], type=pa.string()),
            "counterparty_id": pa.array(["CP_1"], type=pa.string()),
        }
    )
    pq.write_table(tz_tbl, p_tz, write_statistics=True)

    raw_df, _ = load_account_transactions_with_coverage(
        "ACCT_UTC_EDGE", txn_files=[str(p_tz)], use_footer_pruning=True
    )
    assert str(raw_df["transaction_timestamp"].dt.tz) == "UTC"

    # Synthetic frame exercising pd.NA counterparty_id, +/-inf amounts, and fractional ISO cutoff
    edge_df = pd.DataFrame(
        [
            {
                "transaction_id": "T_BOUNDARY_EXACT",
                "account_id": "ACCT_UTC_EDGE",
                "transaction_timestamp": "2025-06-30T23:59:59.000000Z",
                "mcc_code": 5411,
                "channel": "UPC",
                "amount": float("inf"),
                "txn_type": "C",
                "counterparty_id": pd.NA,
            },
            {
                "transaction_id": "T_NEG_INF",
                "account_id": "ACCT_UTC_EDGE",
                "transaction_timestamp": "2025-06-30T23:59:58.000000Z",
                "mcc_code": 5411,
                "channel": "UPD",
                "amount": float("-inf"),
                "txn_type": "D",
                "counterparty_id": "CP_VALID",
            },
            {
                "transaction_id": "T_FRAC_POST",
                "account_id": "ACCT_UTC_EDGE",
                "transaction_timestamp": "2025-06-30T23:59:59.000001Z",
                "mcc_code": 5411,
                "channel": "UPC",
                "amount": 500.0,
                "txn_type": "C",
                "counterparty_id": "CP_POST",
            },
        ]
    )

    clean_df, cov, _ = normalize_and_classify_transactions(edge_df, "ACCT_UTC_EDGE")
    assert cov.post_cutoff_excluded == 1
    assert cov.valid_events_retained == 2
    assert clean_df["transaction_id"].tolist() == ["T_NEG_INF", "T_BOUNDARY_EXACT"]
    assert cov.missing_counterparty_count == 1
    assert clean_df.loc[clean_df["transaction_id"] == "T_BOUNDARY_EXACT", "cp_clean"].iloc[0] is None
    assert cov.negative_postings_isolated == 0
    assert cov.positive_inflow_count == 0
    assert cov.positive_outflow_count == 0
    assert clean_df["flow_class"].tolist() == [
        NegativePostingClass.ZERO_OR_INVALID.value,
        NegativePostingClass.ZERO_OR_INVALID.value,
    ]
