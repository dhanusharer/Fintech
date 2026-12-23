"""
tests/test_phase2a_temporal_pipeline.py
Comprehensive Phase 2A Stage I synthetic and pipeline invariant tests covering:
- Event schema, forbidden fields, and numeric/categorical dimensions
- Chronological ordering and identical-timestamp tie-breaking
- Strict UTC observation cutoff enforcement
- Negative posting separation and cross-direction timer isolation
- Unknown transaction types and missing/system counterparties
- Missing optional enrichment decoupling (no raw IP/lat/lon leakage)
- Long histories, windowing strategies, padding masks, and non-silent truncation
- Zero event loss, repeated-execution determinism, and partition-order independence
- Fold manifest determinism, StratifiedGroupKFold parity, and customer fold isolation
- Fold-local scaler/vocab fitting with <UNK> handling and empty/left-censored histories
"""
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import pytest

from src.ml.motifs.contracts import CoverageStatus, NegativePostingClass
from src.ml.motifs.transaction_semantics import DEFAULT_CUTOFF_UTC, clear_footer_stats_cache
from src.ml.temporal import (
    CORE_CATEGORICAL_COLS,
    CORE_NUMERIC_COLS,
    EventFeatureSpec,
    FoldLocalEventPreprocessor,
    SequenceValidationError,
    WindowingStrategy,
    build_canonical_fold_manifest,
    build_event_frame_from_dataframe,
    build_fold_manifest_from_frames,
    build_windowing_plan,
    compute_log_fourier_time_basis,
    encode_windowed_dataset,
    load_account_event_frame,
    save_pilot_artifacts,
    validate_event_frame,
    validate_no_forbidden_fields,
)
from src.ml.temporal.event_schema import MISSING_ID, PAD_ID, UNK_ID
from src.ml.temporal.sequence_dataset import AccountEventSequence, assert_safe_output_dir


def _synth_manifest():
    train_df = pd.DataFrame(
        [
            {"account_id": "SYN_A1", "is_mule": 0},
            {"account_id": "SYN_A2", "is_mule": 1},  # shares SYN_CUST_SHARED with SYN_A1
            {"account_id": "SYN_A3", "is_mule": 0},
            {"account_id": "SYN_A4", "is_mule": 1},
            {"account_id": "SYN_A5", "is_mule": 0},
            {"account_id": "SYN_A6", "is_mule": 1},
            {"account_id": "SYN_A7", "is_mule": 0},
            {"account_id": "SYN_A8", "is_mule": 0},
            {"account_id": "SYN_A9", "is_mule": 1},
            {"account_id": "SYN_A10", "is_mule": 0},
        ]
    )
    linkage_df = pd.DataFrame(
        [
            {"account_id": "SYN_A1", "customer_id": "SYN_CUST_SHARED"},
            {"account_id": "SYN_A2", "customer_id": "SYN_CUST_SHARED"},
            {"account_id": "SYN_A3", "customer_id": "SYN_C3"},
            {"account_id": "SYN_A4", "customer_id": "SYN_C4"},
            {"account_id": "SYN_A5", "customer_id": "SYN_C5"},
            {"account_id": "SYN_A6", "customer_id": "SYN_C6"},
            {"account_id": "SYN_A7", "customer_id": "SYN_C7"},
            {"account_id": "SYN_A8", "customer_id": "SYN_C8"},
            {"account_id": "SYN_A9", "customer_id": "SYN_C9"},
            {"account_id": "SYN_A10", "customer_id": "SYN_C10"},
            {"account_id": "SYN_TEST_1", "customer_id": "SYN_CUST_SHARED"},
        ]
    )
    test_df = pd.DataFrame([{"account_id": "SYN_TEST_1"}])
    return build_fold_manifest_from_frames(
        train_labels_df=train_df,
        linkage_df=linkage_df,
        test_accounts_df=test_df,
        n_splits=3,
        random_state=42,
        shuffle=True,
    )


def test_event_schema_and_forbidden_fields():
    spec_core = EventFeatureSpec(include_enrichment=False, fourier_num_bands=0)
    assert spec_core.numeric_dim == len(CORE_NUMERIC_COLS) == 19
    assert spec_core.categorical_dim == len(CORE_CATEGORICAL_COLS) == 5

    spec_full = EventFeatureSpec(include_enrichment=True, fourier_num_bands=8)
    assert spec_full.numeric_dim == 19 + 16 + 6
    assert spec_full.categorical_dim == 5 + 3

    for bad_col in ("is_mule", "customer_id", "account_id", "freeze_date", "ip_address", "latitude"):
        with pytest.raises(SequenceValidationError):
            validate_no_forbidden_fields(["log1p_abs_amount", bad_col])


def test_chronology_tie_break_cutoff_and_negative_posting_isolation():
    raw_df = pd.DataFrame(
        [
            # Deliberately unsorted + duplicate + post-cutoff + identical timestamp tie
            {
                "transaction_id": "TX_B",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2024-06-15T10:00:00Z",
                "mcc_code": 5411,
                "channel": "UPD",
                "amount": 2500.0,
                "txn_type": "D",
                "counterparty_id": "CP_100",
            },
            {
                "transaction_id": "TX_A",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2024-06-15T10:00:00Z",
                "mcc_code": 5411,
                "channel": "UPC",
                "amount": 5000.0,
                "txn_type": "C",
                "counterparty_id": "CP_101",
            },
            {
                "transaction_id": "TX_NEG",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2024-06-15T12:00:00Z",
                "mcc_code": 5411,
                "channel": "UPD",
                "amount": -1200.0,
                "txn_type": "D",
                "counterparty_id": "CP_101",
            },
            {
                "transaction_id": "TX_AFTER_NEG",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2024-06-15T13:00:00Z",
                "mcc_code": 5411,
                "channel": "IPM",
                "amount": 1000.0,
                "txn_type": "D",
                "counterparty_id": "ACCT_999",
            },
            {
                "transaction_id": "TX_CUTOFF_EXACT",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2025-06-30T23:59:59Z",
                "mcc_code": 5999,
                "channel": "STD",
                "amount": 50.0,
                "txn_type": "C",
                "counterparty_id": "BANK_INTEREST",
            },
            {
                "transaction_id": "TX_POST_CUTOFF",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2025-06-30T23:59:59.500Z",
                "mcc_code": 5999,
                "channel": "UPC",
                "amount": 99999.0,
                "txn_type": "C",
                "counterparty_id": "CP_BAD",
            },
            # Duplicate transaction_id should deduplicate cleanly
            {
                "transaction_id": "TX_A",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2024-06-15T10:00:00Z",
                "mcc_code": 5411,
                "channel": "UPC",
                "amount": 5000.0,
                "txn_type": "C",
                "counterparty_id": "CP_101",
            },
        ]
    )

    event_df, cov = build_event_frame_from_dataframe(
        raw_df=raw_df,
        account_id="SYN_A1",
        account_opening_date="2018-01-10",
    )
    validate_event_frame(event_df, cov, EventFeatureSpec())

    assert cov.left_censored is True
    assert cov.original_event_count == 7
    assert cov.events_retained == 5
    assert cov.post_cutoff_excluded == 1
    assert cov.duplicate_ids_removed == 1
    assert cov.negative_postings_count == 1
    assert cov.system_counterparty_count == 1

    # Tie-breaker order: TX_A before TX_B at 2024-06-15T10:00:00Z
    assert event_df["transaction_id"].tolist() == [
        "TX_A",
        "TX_B",
        "TX_NEG",
        "TX_AFTER_NEG",
        "TX_CUTOFF_EXACT",
    ]
    assert event_df.loc[0, "is_first_event"] == 1.0
    assert event_df.loc[1, "is_first_event"] == 0.0
    assert event_df.loc[1, "dt_prev_sec"] == 0.0  # simultaneous tie distinguished by is_first_event

    # Negative posting is strictly isolated and NEVER advances positive outflow timer
    assert event_df.loc[2, "flow_class"] == NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value
    assert event_df.loc[2, "is_negative_posting"] == 1.0
    assert event_df.loc[2, "signed_log1p_amount"] < 0.0
    # TX_AFTER_NEG at 13:00 should measure dt_since_last_outflow from TX_B (10:00, 3h=10800s), NOT TX_NEG (12:00, 1h=3600s)
    expected_3h = np.float32(np.log1p(10800.0))
    assert np.isclose(event_df.loc[3, "delta_since_last_outflow_log1p"], expected_3h, atol=1e-5)
    assert event_df.loc[4, "counterparty_type"] == "SYSTEM"


def test_unknown_txn_type_missing_counterparty_and_missing_enrichment():
    raw_df = pd.DataFrame(
        [
            {
                "transaction_id": "TX_UNK",
                "account_id": "SYN_A2",
                "transaction_timestamp": "2024-07-01T08:00:00Z",
                "mcc_code": None,
                "channel": "MYSTERY_CH",
                "amount": 100.0,
                "txn_type": "X",
                "counterparty_id": pd.NA,
            },
            {
                "transaction_id": "TX_OK",
                "account_id": "SYN_A2",
                "transaction_timestamp": "2024-07-01T09:00:00Z",
                "mcc_code": 6011,
                "channel": "ATW",
                "amount": 200.0,
                "txn_type": "D",
                "counterparty_id": "CP_5",
            },
        ]
    )
    # Only TX_OK has optional enrichment; TX_UNK lacks enrichment row completely
    enr_df = pd.DataFrame(
        [
            {
                "transaction_id": "TX_OK",
                "mnemonic_code": "ATW",
                "latitude": 12.97,
                "longitude": 77.59,
                "ip_address": "10.0.0.1",
                "balance_after_transaction": 4800.0,
                "part_transaction_type": "CI",
                "atm_deposit_channel_code": None,
                "transaction_sub_type": "normal",
            }
        ]
    )
    event_df, cov = build_event_frame_from_dataframe(
        raw_df=raw_df,
        account_id="SYN_A2",
        include_enrichment=True,
        enrichment_df=enr_df,
    )
    spec = EventFeatureSpec(include_enrichment=True)
    validate_event_frame(event_df, cov, spec)

    assert cov.ambiguous_direction_count == 1
    assert cov.missing_counterparty_count == 1
    assert cov.enrichment_rows_matched == 1
    assert event_df.loc[0, "flow_class"] == NegativePostingClass.AMBIGUOUS_DIRECTION.value
    assert event_df.loc[0, "counterparty_type"] == "MISSING"
    assert event_df.loc[0, "counterparty_available"] == 0.0
    assert event_df.loc[0, "enrichment_row_available"] == 0.0
    assert event_df.loc[1, "enrichment_row_available"] == 1.0
    assert event_df.loc[1, "geo_available"] == 1.0
    assert event_df.loc[1, "ip_available"] == 1.0
    assert "ip_address" not in event_df.columns
    assert "latitude" not in event_df.columns


def test_windowing_strategies_empty_and_no_silent_truncation():
    empty_plan = build_windowing_plan(0)
    assert empty_plan.chunks == []
    assert empty_plan.history_truncated is False

    # Long sequence: 600 events with max_seq_len=256, stride=192 -> 3 chunks covering [0..256), [192..448), [344..600) or [384..600)
    plan_ov = build_windowing_plan(600, WindowingStrategy.FULL_OVERLAPPING_CHUNKS, max_seq_len=256, stride=192)
    assert plan_ov.history_truncated is False
    assert plan_ov.events_retained == 600
    assert plan_ov.events_excluded == 0
    assert plan_ov.historical_coverage_ratio == 1.0
    covered = set()
    for ch in plan_ov.chunks:
        covered.update(range(ch.start_idx, ch.end_idx_excl))
    assert covered == set(range(600))

    # Recent fixed window MUST report truncation explicitly
    plan_rec = build_windowing_plan(600, WindowingStrategy.RECENT_FIXED_WINDOW, max_seq_len=256)
    assert plan_rec.history_truncated is True
    assert plan_rec.events_retained == 256
    assert plan_rec.events_excluded == 344
    assert plan_rec.truncation_reason is not None

    # Time-bounded chunks
    ts_sec = [float(i * 86400) for i in range(10)]
    plan_tb = build_windowing_plan(10, WindowingStrategy.TIME_BOUNDED_CHUNKS, max_seq_len=256, ts_sec=ts_sec, time_window_days=3)
    assert len(plan_tb.chunks) >= 3
    assert plan_tb.events_retained == 10


def test_fold_manifest_fold_local_preprocessing_and_determinism(tmp_path: Path):
    manifest = _synth_manifest()
    # SYN_A1 and SYN_A2 share SYN_CUST_SHARED -> must be in the exact same fold
    rec1 = manifest.get_account("SYN_A1")
    rec2 = manifest.get_account("SYN_A2")
    rec_test = manifest.get_account("SYN_TEST_1")
    assert rec1 is not None and rec2 is not None and rec_test is not None
    assert rec1.fold_id == rec2.fold_id
    assert rec_test.fold_id is None and rec_test.has_cross_split_customer_bridge is True

    # Build a long sequence (>300 events -> 2 chunks) for SYN_A1, small for SYN_A3, empty for SYN_A4
    def _make_seq(aid: str, n: int, channel: str, mcc: int) -> AccountEventSequence:
        rows = [
            {
                "transaction_id": f"{aid}_T{i:04d}",
                "account_id": aid,
                "transaction_timestamp": f"2024-{(i // 28) % 12 + 1:02d}-{(i % 28) + 1:02d}T10:00:00Z",
                "mcc_code": mcc,
                "channel": channel,
                "amount": 100.0 + float(i * 10),
                "txn_type": "C" if i % 2 == 0 else "D",
                "counterparty_id": f"CP_{i % 5}",
            }
            for i in range(n)
        ]
        raw = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["transaction_id","account_id","transaction_timestamp","mcc_code","channel","amount","txn_type","counterparty_id"])
        df, cov = build_event_frame_from_dataframe(raw, aid)
        return AccountEventSequence(account_id=aid, event_df=df, coverage=cov)

    seqs: Dict[str, AccountEventSequence] = {
        "SYN_A1": _make_seq("SYN_A1", 310, "UPC", 5411),
        "SYN_A3": _make_seq("SYN_A3", 12, "UPD", 5812),
        "SYN_A4": _make_seq("SYN_A4", 0, "UPC", 5411),
        "SYN_TEST_1": _make_seq("SYN_TEST_1", 8, "UNSEEN_VAL_CHANNEL", 9999),
    }

    # Fit preprocessor ONLY on train-fold accounts (SYN_A1, SYN_A3) excluding SYN_TEST_1
    prep = FoldLocalEventPreprocessor(fold_id=1, include_fourier_time=True)
    prep.fit([seqs["SYN_A1"].event_df, seqs["SYN_A3"].event_df])
    assert prep.n_train_accounts == 2
    assert prep.n_train_events == 322
    assert "UNSEEN_VAL_CHANNEL" not in prep.vocabs["channel"]
    assert "9999" not in prep.vocabs["mcc_code"]

    # Round-trip JSON serialization must preserve exact SHA-256
    prep_rt = FoldLocalEventPreprocessor.from_dict(prep.to_dict())
    assert prep_rt.artifact_sha256 == prep.artifact_sha256

    batch1 = encode_windowed_dataset(seqs, manifest, prep, max_seq_len=256, stride=192)
    batch2 = encode_windowed_dataset(seqs, manifest, prep_rt, max_seq_len=256, stride=192)
    assert batch1.dataset_sha256 == batch2.dataset_sha256

    # SYN_A1 produced 2 chunks (256 + 118 valid); SYN_A3 1 chunk (12 valid); SYN_A4 0 chunks; SYN_TEST_1 1 chunk (8 valid)
    assert batch1.numeric_tensor.shape[0] == 4
    assert batch1.numeric_tensor.shape[1] == 256
    # Same-account chunks preserve identical customer fold
    a1_chunks = [c for c in batch1.chunk_refs if c.account_id == "SYN_A1"]
    assert len(a1_chunks) == 2
    assert a1_chunks[0].fold_id == a1_chunks[1].fold_id == rec1.fold_id

    # Unknown validation/test channel and MCC map cleanly to UNK_ID (1)
    test_idx = [i for i, c in enumerate(batch1.chunk_refs) if c.account_id == "SYN_TEST_1"][0]
    ch_col_idx = CORE_CATEGORICAL_COLS.index("channel")
    mcc_col_idx = CORE_CATEGORICAL_COLS.index("mcc_code")
    assert np.all(batch1.categorical_tensor[test_idx, :8, ch_col_idx] == UNK_ID)
    assert np.all(batch1.categorical_tensor[test_idx, :8, mcc_col_idx] == UNK_ID)
    # Padded tail has PAD_ID=0 and mask=False
    assert np.all(batch1.categorical_tensor[test_idx, 8:, :] == PAD_ID)
    assert not np.any(batch1.attention_mask[test_idx, 8:])

    # Save pilot artifacts to tmp_path and verify protected path guard
    saved = save_pilot_artifacts(batch1, tmp_path / "pilot_out", manifest)
    assert Path(saved["npz"]).exists()
    with pytest.raises(ValueError):
        assert_safe_output_dir(Path("models/evil_out"))


def test_partition_order_independence_on_parquet_parts(tmp_path: Path):
    clear_footer_stats_cache()
    p1 = tmp_path / "part_a.parquet"
    p2 = tmp_path / "part_b.parquet"
    df1 = pd.DataFrame(
        [
            {
                "transaction_id": "T2",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2024-03-02T10:00:00Z",
                "mcc_code": 5411,
                "channel": "UPC",
                "amount": 300.0,
                "txn_type": "C",
                "counterparty_id": "CP_1",
            }
        ]
    )
    df2 = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "account_id": "SYN_A1",
                "transaction_timestamp": "2024-03-01T10:00:00Z",
                "mcc_code": 5411,
                "channel": "UPD",
                "amount": 150.0,
                "txn_type": "D",
                "counterparty_id": "CP_2",
            }
        ]
    )
    df1.to_parquet(p1, index=False)
    df2.to_parquet(p2, index=False)

    ev_ab, _ = load_account_event_frame("SYN_A1", txn_files=[str(p1), str(p2)], use_footer_pruning=False)
    ev_ba, _ = load_account_event_frame("SYN_A1", txn_files=[str(p2), str(p1)], use_footer_pruning=False)
    assert ev_ab["transaction_id"].tolist() == ["T1", "T2"]
    assert ev_ab["transaction_id"].tolist() == ev_ba["transaction_id"].tolist()
    assert np.allclose(ev_ab["log1p_abs_amount"].to_numpy(), ev_ba["log1p_abs_amount"].to_numpy())


def test_canonical_fold_manifest_reproduces_gbdt_split():
    manifest = build_canonical_fold_manifest()
    assert len(manifest.records_by_account) == 160153
    assert len(manifest.shared_customer_ids_train_test) == 343
    expected_vals = {1: 19228, 2: 19212, 3: 19212, 4: 19215, 5: 19224}
    for fid, exp_cnt in expected_vals.items():
        assert manifest.fold_summary[fid]["val_accounts"] == exp_cnt


def test_log_fourier_basis_shape_and_bounds():
    dt = np.array([0.0, 60.0, 3600.0, 86400.0])
    basis = compute_log_fourier_time_basis(dt)
    assert basis.shape == (4, 16)
    assert basis.dtype == np.float32
    assert np.all(basis >= -1.0) and np.all(basis <= 1.0)


def test_enrichment_resolves_across_mismatched_partition_names(tmp_path: Path):
    tx_dir = tmp_path / "transactions" / "batch-2"
    add_dir = tmp_path / "transactions_additional"
    (add_dir / "batch-1").mkdir(parents=True, exist_ok=True)
    tx_dir.mkdir(parents=True, exist_ok=True)

    tx_file = tx_dir / "part_0150.parquet"
    pd.DataFrame(
        [
            {
                "transaction_id": "TXN_0150000100",
                "account_id": "SYN_ENR",
                "transaction_timestamp": "2024-05-01T10:00:00Z",
                "mcc_code": 5411,
                "channel": "UPC",
                "amount": 1000.0,
                "txn_type": "C",
                "counterparty_id": "CP_1",
            }
        ]
    ).to_parquet(tx_file, index=False)

    # Stored in batch-1/part_0099.parquet (different batch & part number, matched by transaction_id bounds)
    pd.DataFrame(
        [
            {
                "transaction_id": "TXN_0150000100",
                "mnemonic_code": "UPC",
                "latitude": 19.07,
                "longitude": 72.87,
                "ip_address": "192.168.1.10",
                "balance_after_transaction": 12500.0,
                "part_transaction_type": "CI",
                "atm_deposit_channel_code": None,
                "transaction_sub_type": "normal",
            }
        ]
    ).to_parquet(add_dir / "batch-1" / "part_0099.parquet", index=False)

    ev_df, cov = load_account_event_frame(
        "SYN_ENR",
        txn_files=[str(tx_file)],
        use_footer_pruning=False,
        include_enrichment=True,
        additional_dir=add_dir,
    )
    assert cov.enrichment_rows_matched == 1
    assert ev_df.loc[0, "enrichment_row_available"] == 1.0
    assert ev_df.loc[0, "balance_available"] == 1.0
    assert ev_df.loc[0, "part_transaction_type"] == "CI"


def test_batched_multi_account_loader_matches_single_account(tmp_path: Path):
    from src.ml.temporal.sequence_builder import load_batch_account_event_frames

    tx_file = tmp_path / "part_batch.parquet"
    pd.DataFrame(
        [
            {
                "transaction_id": "TX_B1",
                "account_id": "ACCT_X1",
                "transaction_timestamp": "2024-06-01T10:00:00Z",
                "mcc_code": 5411,
                "channel": "UPC",
                "amount": 500.0,
                "txn_type": "C",
                "counterparty_id": "CP_1",
            },
            {
                "transaction_id": "TX_B2",
                "account_id": "ACCT_X2",
                "transaction_timestamp": "2024-06-02T11:00:00Z",
                "mcc_code": 5812,
                "channel": "UPD",
                "amount": 200.0,
                "txn_type": "D",
                "counterparty_id": "CP_2",
            },
        ]
    ).to_parquet(tx_file, index=False)

    batched = load_batch_account_event_frames(
        ["ACCT_X1", "ACCT_X2", "ACCT_X_EMPTY"],
        txn_files=[str(tx_file)],
        use_footer_pruning=False,
        include_enrichment=True,
        additional_dir=tmp_path / "no_add",
    )
    assert len(batched["ACCT_X1"][0]) == 1
    assert len(batched["ACCT_X2"][0]) == 1
    assert len(batched["ACCT_X_EMPTY"][0]) == 0
    assert "enrichment_row_available" in batched["ACCT_X_EMPTY"][0].columns

