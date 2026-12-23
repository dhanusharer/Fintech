"""
tests/test_phase1c_batch_runner.py
Comprehensive synthetic unit & integration tests for Phase 1C out-of-core batch runner
and controlled dry-run CLI guardrails.
Zero dependency on the 8 GB corpus; zero customer PII or is_mule exposure.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.core.config import ROOT_DIR, settings
from src.ml.motifs.batch_runner import (
    BatchConfig,
    MOTIF_FEATURES_ARROW_SCHEMA,
    build_or_load_footer_catalog,
    run_batch,
    select_stratified_dry_run_accounts,
    validate_catalog_path,
    validate_output_dir,
)
from src.ml.motifs.motif_detector import TemporalMotifDetector
from src.ml.motifs.motif_features import extract_motif_summary_features
from scripts.run_motif_batch_dry_run import main as dry_run_cli_main


def _txn(
    tid: str,
    aid: str,
    ts: Any,
    amount: float,
    txn_type: str = "C",
    cp: str = "CP_001",
    mcc: Optional[int] = 5411,
    channel: str = "UPI",
) -> Dict[str, Any]:
    return {
        "transaction_id": tid,
        "account_id": aid,
        "transaction_timestamp": ts,
        "mcc_code": mcc,
        "channel": channel,
        "amount": amount,
        "txn_type": txn_type,
        "counterparty_id": cp,
    }


def _write_txn_parquet(path: Path, rows: List[Dict[str, Any]], sort_by_acct: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = list(rows)
    if sort_by_acct:
        data.sort(key=lambda r: (str(r["account_id"]), str(r["transaction_timestamp"]), str(r["transaction_id"])))
    schema = pa.schema(
        [
            pa.field("transaction_id", pa.string()),
            pa.field("account_id", pa.string()),
            pa.field("transaction_timestamp", pa.string()),
            pa.field("mcc_code", pa.int64()),
            pa.field("channel", pa.string()),
            pa.field("amount", pa.float64()),
            pa.field("txn_type", pa.string()),
            pa.field("counterparty_id", pa.string()),
        ]
    )
    tbl = pa.Table.from_pylist(data, schema=schema)
    pq.write_table(tbl, path)


def _write_serving_tables(
    base_dir: Path,
    account_ids: List[str],
    opening_dates: Optional[Dict[str, str]] = None,
) -> TuplePaths:
    preds_path = base_dir / "serving" / "account_predictions.parquet"
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    pred_rows = [{"account_id": aid, "model_score": 0.1, "risk_tier": "LOW"} for aid in account_ids]
    pq.write_table(pa.Table.from_pylist(pred_rows), preds_path)

    dim_path = base_dir / "serving" / "account_dimension.parquet"
    dim_rows = [
        {
            "account_id": aid,
            "account_opening_date": (opening_dates or {}).get(aid, "2020-01-01"),
            "customer_id": f"CUST_{idx:04d}",
            "masked_name": f"Person_{idx}",
            "masked_phone": f"99999{idx:05d}",
            "masked_address": f"{idx} Secret St",
            "customer_age": 35,
            "gender": "M",
            "is_mule": idx % 2,
        }
        for idx, aid in enumerate(account_ids)
    ]
    pq.write_table(pa.Table.from_pylist(dim_rows), dim_path)
    return preds_path, dim_path


TuplePaths = tuple[Path, Path]


def _fan_in_txns(aid: str, prefix: str, start_hour: int = 10) -> List[Dict[str, Any]]:
    return [
        _txn(f"{prefix}_1", aid, f"2024-06-01T{start_hour:02d}:00:00Z", 5000.0, "C", f"CP_{prefix}_A"),
        _txn(f"{prefix}_2", aid, f"2024-06-01T{start_hour + 1:02d}:00:00Z", 6000.0, "C", f"CP_{prefix}_B"),
        _txn(f"{prefix}_3", aid, f"2024-06-01T{start_hour + 2:02d}:00:00Z", 7000.0, "C", f"CP_{prefix}_C"),
        _txn(f"{prefix}_4", aid, f"2024-06-01T{start_hour + 3:02d}:00:00Z", 8000.0, "C", f"CP_{prefix}_D"),
        _txn(f"{prefix}_5", aid, f"2024-06-01T{start_hour + 4:02d}:00:00Z", 9000.0, "C", f"CP_{prefix}_E"),
    ]


# ---------------------------------------------------------------------------
# 1. Guardrails & Cutoff Validation
# ---------------------------------------------------------------------------


def test_validate_output_dir_and_catalog_path_reject_protected_directories(tmp_path: Path) -> None:
    protected_targets = [
        ROOT_DIR / "data",
        ROOT_DIR / "data" / "serving",
        ROOT_DIR / "data" / "serving" / "sub",
        ROOT_DIR / "features",
        ROOT_DIR / "features" / "sub",
        ROOT_DIR / "models",
        ROOT_DIR / "configs",
        ROOT_DIR / "output",
        ROOT_DIR / "src",
        settings.data_dir,
        settings.serving_dir,
        settings.models_dir,
        settings.config_dir,
        settings.output_dir,
    ]
    for bad in protected_targets:
        with pytest.raises(ValueError, match="protected directory"):
            validate_output_dir(bad)
        with pytest.raises(ValueError, match="protected directory"):
            validate_catalog_path(bad / "footer_catalog.json")

    allowed = validate_output_dir(tmp_path / "batch_out")
    assert allowed == (tmp_path / "batch_out").resolve()

    # run_batch must also reject a protected catalog_path even when output_dir is safe
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"
    _write_txn_parquet(tx_dir / "batch-1" / "part_0001.parquet", _fan_in_txns("ACCT_0001", "T1"))
    preds_path, dim_path = _write_serving_tables(tmp_path, ["ACCT_0001"])

    with pytest.raises(ValueError, match="protected directory"):
        run_batch(
            BatchConfig(
                output_dir=tmp_path / "safe_out",
                transactions_dir=tx_dir,
                additional_dir=add_dir,
                account_predictions_path=preds_path,
                account_dimension_path=dim_path,
                catalog_path=ROOT_DIR / "data" / "serving" / "bad_catalog.json",
                execution_mode="sequential",
                max_workers=1,
            )
        )


def test_observation_cutoff_mismatch_vs_yaml_raises(tmp_path: Path) -> None:
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"
    _write_txn_parquet(tx_dir / "batch-1" / "part_0001.parquet", _fan_in_txns("ACCT_0001", "T1"))
    preds_path, dim_path = _write_serving_tables(tmp_path, ["ACCT_0001"])

    with pytest.raises(ValueError, match="does not match motif catalog observation_cutoff_utc"):
        run_batch(
            BatchConfig(
                output_dir=tmp_path / "out",
                transactions_dir=tx_dir,
                additional_dir=add_dir,
                account_predictions_path=preds_path,
                account_dimension_path=dim_path,
                observation_cutoff="2024-12-31T23:59:59Z",
                execution_mode="sequential",
                max_workers=1,
            )
        )


# ---------------------------------------------------------------------------
# 2. Footer Catalog Caching, Enrichment Collision & Fallbacks
# ---------------------------------------------------------------------------


def test_footer_catalog_cache_invalidation_and_hardening_fallbacks(tmp_path: Path) -> None:
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"
    cat_path = tmp_path / "catalog" / "footer_catalog.json"

    p1 = tx_dir / "batch-1" / "part_1.parquet"
    p2 = tx_dir / "batch-1" / "part_0002.parquet"
    _write_txn_parquet(p1, _fan_in_txns("ACCT_0001", "T1"))
    _write_txn_parquet(p2, _fan_in_txns("ACCT_0002", "T2"))

    # Enrichment for part_10 MUST NOT falsely satisfy part_1
    add_p10 = add_dir / "batch-1" / "part_10.parquet"
    add_p10.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"transaction_id": ["X"]}), add_p10)

    # Edge-case Parquets:
    # (a) int64 account_id -> must fall back to has_stats=False / unindexed
    p_int = tx_dir / "batch-1" / "part_0003_int.parquet"
    pq.write_table(
        pa.table(
            {
                "transaction_id": pa.array(["TI_1"], type=pa.string()),
                "account_id": pa.array([10], type=pa.int64()),
                "transaction_timestamp": pa.array(["2024-06-01T10:00:00Z"], type=pa.string()),
                "mcc_code": pa.array([5411], type=pa.int64()),
                "channel": pa.array(["UPI"], type=pa.string()),
                "amount": pa.array([100.0], type=pa.float64()),
                "txn_type": pa.array(["C"], type=pa.string()),
                "counterparty_id": pa.array(["CP1"], type=pa.string()),
            }
        ),
        p_int,
    )

    # (b) nested struct before account_id (md.num_columns != len(arrow_schema)) -> unindexed
    p_struct = tx_dir / "batch-1" / "part_0004_struct.parquet"
    pq.write_table(
        pa.table(
            {
                "meta": pa.array([{"a": 1, "b": 2}], type=pa.struct([("a", pa.int64()), ("b", pa.int64())])),
                "transaction_id": pa.array(["TS_1"], type=pa.string()),
                "account_id": pa.array(["ACCT_0003"], type=pa.string()),
                "transaction_timestamp": pa.array(["2024-06-01T10:00:00Z"], type=pa.string()),
                "mcc_code": pa.array([5411], type=pa.int64()),
                "channel": pa.array(["UPI"], type=pa.string()),
                "amount": pa.array([100.0], type=pa.float64()),
                "txn_type": pa.array(["C"], type=pa.string()),
                "counterparty_id": pa.array(["CP1"], type=pa.string()),
            }
        ),
        p_struct,
    )

    # (c) missing statistics -> unindexed
    p_nostats = tx_dir / "batch-1" / "part_0005_nostats.parquet"
    pq.write_table(
        pa.table(
            {
                "transaction_id": ["TN_1"],
                "account_id": ["ACCT_0004"],
                "transaction_timestamp": ["2024-06-01T10:00:00Z"],
                "mcc_code": [5411],
                "channel": ["UPI"],
                "amount": [100.0],
                "txn_type": ["C"],
                "counterparty_id": ["CP1"],
            }
        ),
        p_nostats,
        write_statistics=False,
    )

    # Cold scan
    cat1 = build_or_load_footer_catalog(cat_path, transactions_dir=tx_dir, additional_dir=add_dir)
    assert cat1.total_files == 5
    assert cat1.cache_hits == 0
    assert cat1.cache_recomputed == 5
    by_label = {e.label: e for e in cat1.entries}
    assert by_label["batch-1/part_1.parquet"].enrichment_available is False
    assert by_label["batch-1/part_0003_int.parquet"].has_stats is False
    assert by_label["batch-1/part_0003_int.parquet"].partition_role == "unindexed"
    assert by_label["batch-1/part_0004_struct.parquet"].has_stats is False
    assert by_label["batch-1/part_0004_struct.parquet"].partition_role == "unindexed"
    assert by_label["batch-1/part_0005_nostats.parquet"].has_stats is False
    assert by_label["batch-1/part_0005_nostats.parquet"].partition_role == "unindexed"

    # Warm scan (zero pq.read_metadata calls, all hits)
    cat2 = build_or_load_footer_catalog(cat_path, transactions_dir=tx_dir, additional_dir=add_dir)
    assert cat2.cache_hits == 5
    assert cat2.cache_recomputed == 0
    assert cat2.cache_dropped == 0

    # Add enrichment for part_1 -> warm hit updates enrichment_available & rewrites catalog_path
    add_p1 = add_dir / "batch-1" / "part_1.parquet"
    pq.write_table(pa.table({"transaction_id": ["Y"]}), add_p1)
    cat3 = build_or_load_footer_catalog(cat_path, transactions_dir=tx_dir, additional_dir=add_dir)
    assert cat3.cache_hits == 5
    assert {e.label: e for e in cat3.entries}["batch-1/part_1.parquet"].enrichment_available is True
    persisted = json.loads(cat_path.read_text(encoding="utf-8"))
    assert {e["label"]: e["enrichment_available"] for e in persisted["entries"]}["batch-1/part_1.parquet"] is True

    # Modify p2 & delete p_nostats -> 1 recomputed, 1 dropped
    _write_txn_parquet(p2, _fan_in_txns("ACCT_0002", "T2") + [_txn("T2_EXTRA", "ACCT_0002", "2024-06-04T10:00:00Z", 100.0)])
    p_nostats.unlink()
    cat4 = build_or_load_footer_catalog(cat_path, transactions_dir=tx_dir, additional_dir=add_dir)
    assert cat4.total_files == 4
    assert cat4.cache_recomputed == 1
    assert cat4.cache_dropped == 1


# ---------------------------------------------------------------------------
# 3. Determinism, Non-Lexical Partition Order, Workers & Parity
# ---------------------------------------------------------------------------


def test_deterministic_batch_output_across_workers_and_non_lexical_partitions(tmp_path: Path) -> None:
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"

    # Non-lexical partition labels:
    # part_10 holds ACCT_0001..ACCT_0002 (sorts lexicographically BEFORE part_9!)
    # part_9 holds ACCT_0002..ACCT_0004 (sorts lexicographically AFTER part_10, yet has HIGHER account_ids!)
    # With chunk_size_partitions=1, chunk 0 owns part_10, chunk 1 owns part_9 (split ACCT_0002),
    # and ACCT_0002 must pull prefix rows from part_10!
    part_10_rows = _fan_in_txns("ACCT_0001", "A1") + _fan_in_txns("ACCT_0002", "A2_P10")[:2]
    part_9_rows = _fan_in_txns("ACCT_0002", "A2_P9")[2:] + _fan_in_txns("ACCT_0004", "A4")[:3]
    # 2-RG internal split on ACCT_0004 & boundary to ACCT_0005
    part_11_path = tx_dir / "batch-1" / "part_11.parquet"
    part_11_path.parent.mkdir(parents=True, exist_ok=True)
    rg1_tbl = pa.Table.from_pylist(_fan_in_txns("ACCT_0004", "A4")[3:] + _fan_in_txns("ACCT_0005", "A5")[:2])
    rg2_tbl = pa.Table.from_pylist(_fan_in_txns("ACCT_0005", "A5")[2:] + _fan_in_txns("ACCT_0006", "A6"))
    with pq.ParquetWriter(part_11_path, rg1_tbl.schema) as writer:
        writer.write_table(rg1_tbl)
        writer.write_table(rg2_tbl)

    # Overlapping tail partition (spans ACCT_0001..ACCT_0099)
    tail_rows = [
        _txn("A2_TAIL", "ACCT_0002", "2024-06-03T12:00:00Z", 9500.0, "C", "CP_A2_TAIL"),
        *_fan_in_txns("ACCT_0099", "A99"),
    ]

    _write_txn_parquet(tx_dir / "batch-1" / "part_10.parquet", part_10_rows)
    _write_txn_parquet(tx_dir / "batch-1" / "part_9.parquet", part_9_rows)
    _write_txn_parquet(tx_dir / "batch-4" / "part_0396.parquet", tail_rows)

    all_accounts = ["ACCT_0001", "ACCT_0002", "ACCT_0004", "ACCT_0005", "ACCT_0006", "ACCT_0099"]
    preds_path, dim_path = _write_serving_tables(
        tmp_path,
        all_accounts,
        opening_dates={"ACCT_0001": "2019-01-01", "ACCT_0002": "2023-01-01"},
    )

    pinned_ts = "2026-11-27T00:00:00Z"
    m_seq = run_batch(
        BatchConfig(
            output_dir=tmp_path / "out_seq",
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc=pinned_ts,
        )
    )
    m_thr = run_batch(
        BatchConfig(
            output_dir=tmp_path / "out_thr",
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=2,
            execution_mode="thread",
            generated_at_utc=pinned_ts,
        )
    )
    m_proc = run_batch(
        BatchConfig(
            output_dir=tmp_path / "out_proc",
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=2,
            execution_mode="process",
            generated_at_utc=pinned_ts,
        )
    )

    assert m_seq["canonical_rows_sha256"] == m_thr["canonical_rows_sha256"] == m_proc["canonical_rows_sha256"]
    assert m_seq["total_accounts_output"] == len(all_accounts)
    assert m_proc["max_worker_peak_heap_mb"] is not None
    assert m_proc["max_worker_rss_mb"] is not None
    assert m_proc["output_parquet_bytes"] > 0
    assert m_proc["run_dir_disk_bytes"] > 0

    rows_seq = pq.read_table(m_seq["output_parquet_path"]).to_pylist()
    assert [r["account_id"] for r in rows_seq] == sorted(all_accounts)

    # Shuffled row order in input partitions must produce identical canonical_rows_sha256
    tx_shuf = tmp_path / "tx_shuf"
    rng = random.Random(42)
    p10_shuf = list(part_10_rows)
    p9_shuf = list(part_9_rows)
    rng.shuffle(p10_shuf)
    rng.shuffle(p9_shuf)
    _write_txn_parquet(tx_shuf / "batch-1" / "part_10.parquet", p10_shuf, sort_by_acct=False)
    _write_txn_parquet(tx_shuf / "batch-1" / "part_9.parquet", p9_shuf, sort_by_acct=False)
    _write_txn_parquet(tx_shuf / "batch-1" / "part_11.parquet", _fan_in_txns("ACCT_0004", "A4")[3:] + _fan_in_txns("ACCT_0005", "A5") + _fan_in_txns("ACCT_0006", "A6"), sort_by_acct=False)
    _write_txn_parquet(tx_shuf / "batch-4" / "part_0396.parquet", tail_rows, sort_by_acct=False)
    m_shuf = run_batch(
        BatchConfig(
            output_dir=tmp_path / "out_shuf",
            transactions_dir=tx_shuf,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=2,
            execution_mode="thread",
            generated_at_utc=pinned_ts,
        )
    )
    assert m_shuf["canonical_rows_sha256"] == m_seq["canonical_rows_sha256"]

    # Feature parity check vs TemporalMotifDetector.detect_from_dataframe on ACCT_0002 (spans part_10, part_9, part_0396)
    import pandas as pd

    a2_df = pd.DataFrame(
        [r for r in (part_10_rows + part_9_rows + tail_rows) if r["account_id"] == "ACCT_0002"]
    )
    det = TemporalMotifDetector()
    ref_res = det.detect_from_dataframe(
        account_id="ACCT_0002",
        raw_df=a2_df,
        account_opening_date="2023-01-01",
        generated_at=pinned_ts,
        raw_events_scanned=len(a2_df),
    )
    ref_feats = extract_motif_summary_features(ref_res)
    row_a2 = next(r for r in rows_seq if r["account_id"] == "ACCT_0002")
    for k, v in ref_feats.items():
        assert row_a2[k] == v, f"Mismatch on ACCT_0002 feature {k}: {row_a2[k]} != {v}"


# ---------------------------------------------------------------------------
# 4. Tail Overlap, TIMESTAMPTZ Spillover, Target Filtering & Zero-Row Account
# ---------------------------------------------------------------------------


def test_part_0396_tail_overlap_dedup_cutoff_and_timestamptz_spillover(tmp_path: Path) -> None:
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"

    # Sequential partition: ACCT_0001..ACCT_0004
    seq_rows = _fan_in_txns("ACCT_0001", "S1") + [
        _txn("DUP_1", "ACCT_0004", "2024-06-01T10:00:00Z", 5000.0, "C", "CP_A"),
        _txn("S4_2", "ACCT_0004", "2024-06-01T11:00:00Z", 6000.0, "C", "CP_B"),
    ]
    _write_txn_parquet(tx_dir / "batch-1" / "part_0001.parquet", seq_rows)

    # Overlapping part_0396 with TIMESTAMPTZ, nullable mcc_code, duplicate DUP_1,
    # post-cutoff txn, tail-only ACCT_0099, and ACCT_OUTSIDE_UNIVERSE (must NOT leak!)
    tail_schema = pa.schema(
        [
            pa.field("transaction_id", pa.string()),
            pa.field("account_id", pa.string()),
            pa.field("transaction_timestamp", pa.timestamp("us", tz="UTC")),
            pa.field("mcc_code", pa.int64()),
            pa.field("channel", pa.string()),
            pa.field("amount", pa.float64()),
            pa.field("txn_type", pa.string()),
            pa.field("counterparty_id", pa.string()),
        ]
    )
    tail_rows = [
        _txn("DUP_1", "ACCT_0004", datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc), 5000.0, "C", "CP_A", mcc=None),
        _txn("T4_3", "ACCT_0004", datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc), 7000.0, "C", "CP_C", mcc=5999),
        _txn("T4_4", "ACCT_0004", datetime(2024, 6, 1, 13, 0, 0, tzinfo=timezone.utc), 8000.0, "C", "CP_D", mcc=5411),
        _txn("T4_5", "ACCT_0004", datetime(2024, 6, 1, 14, 0, 0, tzinfo=timezone.utc), 9000.0, "C", "CP_E", mcc=5411),
        _txn("T4_POST", "ACCT_0004", datetime(2025, 7, 1, 0, 0, 0, tzinfo=timezone.utc), 9999.0, "C", "CP_POST", mcc=5411),
        _txn("T99_1", "ACCT_0099", datetime(2024, 6, 5, 10, 0, 0, tzinfo=timezone.utc), 3000.0, "C", "CP_Z", mcc=5411),
        _txn("OUT_1", "ACCT_OUTSIDE_UNIVERSE", datetime(2024, 6, 5, 10, 0, 0, tzinfo=timezone.utc), 3000.0, "C", "CP_OUT", mcc=5411),
    ]
    tail_path = tx_dir / "batch-4" / "part_0396.parquet"
    tail_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(tail_rows, schema=tail_schema), tail_path)

    # Universe intentionally excludes ACCT_OUTSIDE_UNIVERSE and includes zero-row ACCT_MISSING
    universe = ["ACCT_0001", "ACCT_0004", "ACCT_0099", "ACCT_MISSING"]
    preds_path, dim_path = _write_serving_tables(tmp_path, universe)

    manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "out",
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    rows = {r["account_id"]: r for r in pq.read_table(manifest["output_parquet_path"]).to_pylist()}
    assert set(rows.keys()) == set(universe)
    assert "ACCT_OUTSIDE_UNIVERSE" not in rows

    # ACCT_0004: 2 seq + 5 tail = 7 raw, minus 1 duplicate (DUP_1), minus 1 post-cutoff (T4_POST) => 5 valid events
    assert rows["ACCT_0004"]["m_valid_events"] == 5
    assert rows["ACCT_0004"]["m_fan_in_count"] >= 1
    assert rows["ACCT_0004"]["processing_status"] == "OK"

    # ACCT_0099: tail-only
    assert rows["ACCT_0099"]["m_valid_events"] == 1
    assert rows["ACCT_0099"]["processing_status"] == "OK"

    # ACCT_MISSING: 0 rows -> OK with 0 valid events
    assert rows["ACCT_MISSING"]["m_valid_events"] == 0
    assert rows["ACCT_MISSING"]["processing_status"] == "OK"


# ---------------------------------------------------------------------------
# 5. Checkpoint Recovery, Idempotent Writes & Tamper Detection
# ---------------------------------------------------------------------------


def test_checkpoint_recovery_idempotent_writes_and_shard_tamper_recompute(tmp_path: Path) -> None:
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"
    _write_txn_parquet(tx_dir / "batch-1" / "part_0001.parquet", _fan_in_txns("ACCT_0001", "P1"))
    _write_txn_parquet(tx_dir / "batch-1" / "part_0002.parquet", _fan_in_txns("ACCT_0002", "P2"))
    _write_txn_parquet(tx_dir / "batch-1" / "part_0003.parquet", _fan_in_txns("ACCT_0003", "P3"))
    _write_txn_parquet(
        tx_dir / "batch-4" / "part_0396.parquet",
        _fan_in_txns("ACCT_0001", "T1", start_hour=16) + [_txn("T3_TAIL", "ACCT_0003", "2024-06-02T10:00:00Z", 5000.0)],
    )

    accounts = ["ACCT_0001", "ACCT_0002", "ACCT_0003"]
    preds_path, dim_path = _write_serving_tables(tmp_path, accounts)
    out_dir = tmp_path / "out_ckpt"
    pinned_ts = "2026-11-27T00:00:00Z"

    # Baseline clean run
    base_manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "out_base",
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc=pinned_ts,
        )
    )

    # Empty latest_run_id.txt guard
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest_run_id.txt").write_text("   \n", encoding="utf-8")

    # Simulate crash after chunk 0 completes
    seen_chunks: List[int] = []

    def _crash_after_first(cid: int, _info: Dict[str, Any]) -> None:
        seen_chunks.append(cid)
        if len(seen_chunks) >= 1:
            raise RuntimeError("Simulated mid-batch failure")

    with pytest.raises(RuntimeError, match="Simulated mid-batch failure"):
        run_batch(
            BatchConfig(
                output_dir=out_dir,
                transactions_dir=tx_dir,
                additional_dir=add_dir,
                account_predictions_path=preds_path,
                account_dimension_path=dim_path,
                chunk_size_partitions=1,
                max_workers=1,
                execution_mode="sequential",
                generated_at_utc=pinned_ts,
                run_id="ckpt_run",
                on_chunk_complete=_crash_after_first,
            )
        )

    run_dir = out_dir / "runs" / "ckpt_run"
    assert (run_dir / "plan.json").exists()
    assert (run_dir / "checkpoint.json").exists()
    # Zero leftover atomic .tmp.* files
    assert not list(out_dir.rglob("*.tmp.*"))

    # Resume using empty-guarded latest_run_id.txt (no explicit run_id)
    resumed = run_batch(
        BatchConfig(
            output_dir=out_dir,
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=2,
            execution_mode="process",
            generated_at_utc=pinned_ts,
            resume=True,
        )
    )
    assert resumed["run_id"] == "ckpt_run"
    assert resumed["chunks_skipped_from_checkpoint"] == [0]
    assert resumed["chunks_executed"] == [1, 2]
    assert resumed["canonical_rows_sha256"] == base_manifest["canonical_rows_sha256"]

    # Corrupt shard 1 -> SHA-256 mismatch must force chunk 1 recompute cleanly
    shard1 = run_dir / "shards" / "chunk_0001.parquet"
    shard1.write_bytes(b"TAMPERED_SHARD")
    recomputed = run_batch(
        BatchConfig(
            output_dir=out_dir,
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=1,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc=pinned_ts,
            run_id="ckpt_run",
            resume=True,
        )
    )
    assert recomputed["chunks_executed"] == [1]
    assert recomputed["chunks_skipped_from_checkpoint"] == [0, 2]
    assert recomputed["canonical_rows_sha256"] == base_manifest["canonical_rows_sha256"]

    # Corrupt spillover shard -> resume must fail loudly (not silently skip!)
    spill_c0 = run_dir / "spillover" / "chunk_0000.parquet"
    shard0 = run_dir / "shards" / "chunk_0000.parquet"
    shard0.unlink()  # force chunk 0 to re-execute
    spill_c0.write_bytes(b"TAMPERED_SPILLOVER")
    with pytest.raises(ValueError, match="Spillover shard SHA-256 mismatch"):
        run_batch(
            BatchConfig(
                output_dir=out_dir,
                transactions_dir=tx_dir,
                additional_dir=add_dir,
                account_predictions_path=preds_path,
                account_dimension_path=dim_path,
                chunk_size_partitions=1,
                max_workers=1,
                execution_mode="sequential",
                generated_at_utc=pinned_ts,
                run_id="ckpt_run",
                resume=True,
            )
        )

    # Missing spillover shard -> FileNotFoundError
    spill_c0.unlink()
    with pytest.raises(FileNotFoundError, match="Missing Stage 1 spillover shard"):
        run_batch(
            BatchConfig(
                output_dir=out_dir,
                transactions_dir=tx_dir,
                additional_dir=add_dir,
                account_predictions_path=preds_path,
                account_dimension_path=dim_path,
                chunk_size_partitions=1,
                max_workers=1,
                execution_mode="sequential",
                generated_at_utc=pinned_ts,
                run_id="ckpt_run",
                resume=True,
            )
        )

    # Config hash mismatch on resume raises ValueError and preserves latest_run_id.txt unless force_restart=True
    with pytest.raises(ValueError, match="Checkpoint config_hash mismatch"):
        run_batch(
            BatchConfig(
                output_dir=out_dir,
                transactions_dir=tx_dir,
                additional_dir=add_dir,
                account_predictions_path=preds_path,
                account_dimension_path=dim_path,
                chunk_size_partitions=2,
                max_workers=1,
                execution_mode="sequential",
                generated_at_utc=pinned_ts,
                run_id="ckpt_run",
                resume=True,
            )
        )
    assert (out_dir / "latest_run_id.txt").read_text(encoding="utf-8").strip() == "ckpt_run"

    restarted = run_batch(
        BatchConfig(
            output_dir=out_dir,
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=2,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc=pinned_ts,
            run_id="ckpt_run",
            force_restart=True,
        )
    )
    assert restarted["reused_plan"] is False
    assert restarted["canonical_rows_sha256"] == base_manifest["canonical_rows_sha256"]


# ---------------------------------------------------------------------------
# 6. Partial Partition & Account Failure Isolation
# ---------------------------------------------------------------------------


def test_partial_partition_and_account_failure_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"

    _write_txn_parquet(
        tx_dir / "batch-1" / "part_0001.parquet",
        _fan_in_txns("ACCT_0001", "H1") + _fan_in_txns("ACCT_0002", "H2"),
    )
    # Corrupt header Parquet
    bad_header = tx_dir / "batch-1" / "part_0002_bad.parquet"
    bad_header.write_bytes(b"NOT_A_PARQUET_FILE")

    # Intact footer, corrupt body / wrong schema column type that fails DuckDB read
    # Write a Parquet with valid footer covering ACCT_0001..ACCT_0003 but missing required columns
    bad_body = tx_dir / "batch-1" / "part_0003_badcols.parquet"
    pq.write_table(pa.table({"account_id": ["ACCT_0001", "ACCT_0003"], "other_col": [1, 2]}), bad_body)

    accounts = ["ACCT_0001", "ACCT_0002", "ACCT_0003"]
    preds_path, dim_path = _write_serving_tables(tmp_path, accounts)

    orig_detect = TemporalMotifDetector.detect_from_dataframe

    def _flaky_detect(self, account_id: str, *args, **kwargs):
        if account_id == "ACCT_0002":
            raise RuntimeError("Injected detector failure on ACCT_0002")
        return orig_detect(self, account_id, *args, **kwargs)

    monkeypatch.setattr(TemporalMotifDetector, "detect_from_dataframe", _flaky_detect)

    manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "out_fail",
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            chunk_size_partitions=2,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    rows = {r["account_id"]: r for r in pq.read_table(manifest["output_parquet_path"]).to_pylist()}
    assert set(rows.keys()) == set(accounts)

    # ACCT_0001 saw corrupt partitions -> PARTIAL
    assert rows["ACCT_0001"]["processing_status"] == "PARTIAL"
    assert rows["ACCT_0001"]["coverage_status"] == "PARTIAL"
    assert rows["ACCT_0001"]["failed_partitions_count"] >= 1

    # ACCT_0002 raised inside detector -> FAILED with None feature counts
    assert rows["ACCT_0002"]["processing_status"] == "FAILED"
    assert rows["ACCT_0002"]["m_total_detected_motifs"] is None

    # Failures JSONL contains both PARTITION_FAILURE and ACCOUNT_FAILURE
    fail_lines = [
        json.loads(line)
        for line in Path(manifest["failures_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rec_types = {rec["record_type"] for rec in fail_lines}
    assert "PARTITION_FAILURE" in rec_types
    assert "ACCOUNT_FAILURE" in rec_types


# ---------------------------------------------------------------------------
# 7. Zero PII / Label Exposure & Dry-Run CLI Guardrails
# ---------------------------------------------------------------------------


def test_zero_pii_and_no_label_exposure_in_batch_artifacts(tmp_path: Path) -> None:
    tx_dir = tmp_path / "tx"
    add_dir = tmp_path / "add"
    _write_txn_parquet(tx_dir / "batch-1" / "part_0001.parquet", _fan_in_txns("ACCT_0001", "P1"))
    preds_path, dim_path = _write_serving_tables(tmp_path, ["ACCT_0001"])

    out_dir = tmp_path / "out_pii"
    manifest = run_batch(
        BatchConfig(
            output_dir=out_dir,
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            execution_mode="sequential",
            max_workers=1,
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )

    tbl = pq.read_table(manifest["output_parquet_path"])
    assert tbl.schema == MOTIF_FEATURES_ARROW_SCHEMA

    forbidden = re.compile(
        r"(masked_name|masked_phone|masked_address|customer_id|customer_age|gender|is_mule|Person_0|9999900000|Secret St|CUST_0000)",
        re.IGNORECASE,
    )
    for col in tbl.schema.names:
        assert not forbidden.search(col)

    for artifact in [
        Path(manifest["catalog_path"]),
        Path(manifest["checkpoint_path"]),
        Path(manifest["failures_path"]),
        out_dir / "batch_manifest.json",
        out_dir / "runs" / manifest["run_id"] / "plan.json",
    ]:
        text = artifact.read_text(encoding="utf-8")
        assert not forbidden.search(text), f"Forbidden PII/label token leaked into {artifact}"


def test_dry_run_selector_and_cli_guardrails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Dry-run account limit"):
        select_stratified_dry_run_accounts(limit=0)
    with pytest.raises(ValueError, match="Dry-run account limit"):
        select_stratified_dry_run_accounts(limit=251)

    # CLI refuses output inside repo root
    rc_repo = dry_run_cli_main(["--output-dir", str(ROOT_DIR / "tmp_bad_dry_run"), "--account-limit", "5"])
    assert rc_repo == 2

    # CLI refuses > 250 accounts
    rc_limit = dry_run_cli_main(["--output-dir", str(tmp_path / "dry"), "--account-limit", "251"])
    assert rc_limit == 2

    too_many = ",".join(f"ACCT_{i:06d}" for i in range(251))
    rc_accts = dry_run_cli_main(["--output-dir", str(tmp_path / "dry"), "--accounts", too_many])
    assert rc_accts == 2
