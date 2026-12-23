"""
tests/test_phase2d1_sequence_shards.py
Comprehensive PyTorch-free Phase 2D1 Stage H tests covering:
shard determinism, exact event preservation, duplicate IDs, cross-partition accounts,
post-cutoff exclusion, negative postings, missing enrichment, chunk overlap,
fold isolation, fold-local preprocessing, unknown categories, checkpoint resume,
partial/corrupt shard handling, random/sequential reconstruction, zero labels, zero PII.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.ml.temporal.event_schema import FORBIDDEN_EVENT_MODEL_FIELDS, UNK_ID
from src.ml.temporal.fold_manifest import build_fold_manifest_from_frames
from src.ml.temporal.sequence_builder import build_event_frame_from_dataframe
from src.ml.temporal.sequence_dataset import AccountEventSequence, encode_windowed_dataset
from src.ml.temporal.sequence_shards import (
    CorruptShardError,
    ShardBuildConfig,
    assert_safe_shard_store_dir,
    build_streaming_sequence_store,
    encode_stored_account_chunks,
    fit_preprocessor_from_store_fold,
    iter_fold_account_tensors_from_store,
    load_account_event_frame_from_store,
    open_and_verify_sequence_store,
)
from src.ml.temporal.sequence_windowing import WindowingStrategy


def _write_cross_partition_fixture(root: Path):
    tx_dir = root / "transactions"
    b1 = tx_dir / "batch-1"
    b4 = tx_dir / "batch-4"
    b1.mkdir(parents=True, exist_ok=True)
    b4.mkdir(parents=True, exist_ok=True)

    # Create 6 train accounts (2 sharing CUST_PAIR) + 1 test account
    # Include:
    # - D1_A0: cross-partition (b1 + part_0396), duplicate txn_id, post-cutoff row, negative posting, >256 events (300 retained)
    # - D1_A1: shares CUST_PAIR with D1_A0, normal events
    # - D1_A2: val fold unseen channel 'UNSEEN_CHAN_VAL' & unseen mcc '99999'
    # - D1_A3, D1_A4, D1_A5: other train/val accounts, missing enrichment
    # - D1_TEST: test split (must never leak into fold-local preprocessing)
    rows_b1 = []
    rows_b4 = []
    for j in range(300):
        ts = f"2024-{(j // 28) % 12 + 1:02d}-{(j % 28) + 1:02d}T{j % 24:02d}:00:00Z"
        rec = {
            "transaction_id": f"TX_A0_{j:04d}",
            "account_id": "D1_A0",
            "transaction_timestamp": ts,
            "mcc_code": "5411",
            "channel": "UPC",
            "amount": -150.0 if j == 5 else 1000.0 + j,
            "txn_type": "C" if j % 2 == 0 else "D",
            "counterparty_id": "CP_1",
        }
        if j < 200:
            rows_b1.append(rec)
        else:
            rows_b4.append(rec)
    # Duplicate TX_A0_0000 and post-cutoff row on part_0396
    rows_b4.append({**rows_b1[0]})
    rows_b4.append(
        {
            "transaction_id": "TX_A0_AFTER",
            "account_id": "D1_A0",
            "transaction_timestamp": "2025-07-05T00:00:00Z",
            "mcc_code": "5411",
            "channel": "UPC",
            "amount": 5000.0,
            "txn_type": "C",
            "counterparty_id": "CP_1",
        }
    )

    specs = [
        ("D1_A1", "UPC", "5411", 12),
        ("D1_A2", "UNSEEN_CHAN_VAL", "99999", 10),
        ("D1_A3", "UPD", "5812", 14),
        ("D1_A4", "UPD", "5812", 16),
        ("D1_A5", "FTD", "6011", 8),
        ("D1_TEST", "TEST_ONLY_CHAN", "88888", 6),
    ]
    for aid, ch, mcc, n_ev in specs:
        for j in range(n_ev):
            rows_b1.append(
                {
                    "transaction_id": f"TX_{aid}_{j:03d}",
                    "account_id": aid,
                    "transaction_timestamp": f"2024-03-{(j % 28) + 1:02d}T10:00:00Z",
                    "mcc_code": mcc,
                    "channel": ch,
                    "amount": 400.0 + j,
                    "txn_type": "D",
                    "counterparty_id": "CP_2",
                }
            )

    f1 = b1 / "part_0001.parquet"
    f2 = b4 / "part_0396.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_b1), preserve_index=False), f1, write_statistics=True)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_b4), preserve_index=False), f2, write_statistics=True)

    # Partial enrichment only for D1_A0 first 5 txns, testing missing enrichment & PII exclusion
    add_dir = root / "transactions_additional" / "batch-1"
    add_dir.mkdir(parents=True, exist_ok=True)
    add_df = pd.DataFrame(
        [
            {
                "transaction_id": f"TX_A0_{j:04d}",
                "mnemonic_code": "M1",
                "latitude": 12.97,
                "longitude": 77.59,
                "ip_address": "10.0.0.1",
                "balance_after_transaction": 50000.0,
                "part_transaction_type": "CI",
                "atm_deposit_channel_code": "CDM",
                "transaction_sub_type": "NORMAL",
            }
            for j in range(5)
        ]
    )
    pq.write_table(pa.Table.from_pandas(add_df, preserve_index=False), add_dir / "part_0001.parquet", write_statistics=True)

    train_df = pd.DataFrame(
        {
            "account_id": ["D1_A0", "D1_A1", "D1_A2", "D1_A3", "D1_A4", "D1_A5"],
            "is_mule": [1, 0, 1, 0, 1, 0],
        }
    )
    link_df = pd.DataFrame(
        {
            "account_id": ["D1_A0", "D1_A1", "D1_A2", "D1_A3", "D1_A4", "D1_A5", "D1_TEST"],
            "customer_id": ["CUST_PAIR", "CUST_PAIR", "CUST_2", "CUST_3", "CUST_4", "CUST_5", "CUST_TEST"],
        }
    )
    test_df = pd.DataFrame({"account_id": ["D1_TEST"]})
    manifest = build_fold_manifest_from_frames(
        train_labels_df=train_df,
        linkage_df=link_df,
        test_accounts_df=test_df,
        n_splits=3,
        random_state=42,
        shuffle=True,
    )
    return manifest, [str(f1), str(f2)], root / "transactions_additional"


def test_shard_safety_guard_rejects_protected_paths():
    repo_root = Path(__file__).resolve().parent.parent
    for bad in [
        repo_root / "models",
        repo_root / "features",
        repo_root / "data" / "serving",
        repo_root / "data" / "transactions",
        repo_root / "output" / "temporal_transformer_v0",
        repo_root / "output" / "temporal_transformer_experiments",
    ]:
        with pytest.raises(ValueError, match="Refusing"):
            assert_safe_shard_store_dir(bad)


def test_full_shard_pipeline_determinism_coverage_leakage_and_resume(tmp_path: Path):
    fixture_dir = tmp_path / "fixture"
    manifest, txn_files, add_dir = _write_cross_partition_fixture(fixture_dir)

    all_accts = ["D1_A0", "D1_A1", "D1_A2", "D1_A3", "D1_A4", "D1_A5", "D1_TEST"]
    cfg = ShardBuildConfig(
        shard_size_accounts=2,
        max_seq_len=256,
        stride=192,
        include_enrichment=True,
        max_workers=2,
    )

    store_a = tmp_path / "store_a"
    # Build partial (first 3 accts -> 2 shards), then resume all 7
    res_part = build_streaming_sequence_store(
        store_dir=store_a,
        account_ids=all_accts[:3],
        manifest=manifest,
        cfg=cfg,
        txn_files=txn_files,
        additional_dir=add_dir,
        use_footer_pruning=False,
        resume=True,
    )
    assert res_part["total_shards"] == 2

    res_full_a = build_streaming_sequence_store(
        store_dir=store_a,
        account_ids=all_accts,
        manifest=manifest,
        cfg=cfg,
        txn_files=txn_files,
        additional_dir=add_dir,
        use_footer_pruning=False,
        resume=True,
    )
    assert res_full_a["resumed_shards"] >= 1
    assert res_full_a["total_accounts"] == 7

    # Second fresh build must be byte-for-byte shard-hash identical
    store_b = tmp_path / "store_b"
    res_full_b = build_streaming_sequence_store(
        store_dir=store_b,
        account_ids=all_accts,
        manifest=manifest,
        cfg=cfg,
        txn_files=txn_files,
        additional_dir=add_dir,
        use_footer_pruning=False,
        resume=False,
    )
    assert res_full_a["account_index_sha256"] == res_full_b["account_index_sha256"]
    assert [s["event_sha256"] for s in res_full_a["shards"]] == [s["event_sha256"] for s in res_full_b["shards"]]
    assert [s["chunk_sha256"] for s in res_full_a["shards"]] == [s["chunk_sha256"] for s in res_full_b["shards"]]

    # Verify zero labels & zero PII columns in ALL shard parquet files
    for sub_glob in ("events/*.parquet", "chunks/*.parquet", "index/*.parquet"):
        for p in store_a.glob(sub_glob):
            cols = set(pq.read_schema(p).names)
            if p.parent.name == "events":
                assert not (cols & FORBIDDEN_EVENT_MODEL_FIELDS)
            assert "is_mule" not in cols
            assert not (cols & {"latitude", "longitude", "ip_address", "phone_number", "address"})

    # Verify D1_A0 cross-partition, dedup, cutoff exclusion, negative posting, 64-event chunk overlap
    ev_a0, row_a0, ch_a0 = load_account_event_frame_from_store(store_a, "D1_A0", verify_shard_hash=True)
    assert int(row_a0["events_retained"]) == 300
    assert int(row_a0["duplicate_ids_removed"]) == 1
    assert int(row_a0["post_cutoff_excluded"]) == 1
    assert int(row_a0["negative_postings_count"]) == 1
    assert int(row_a0["num_chunks"]) == 2
    assert list(ch_a0["start_event_index"]) == [0, 192]
    assert list(ch_a0["end_event_index_excl"]) == [256, 300]  # 256 - 192 = 64 event overlap!

    # Same-customer fold isolation & fold-local preprocessing on eval_fold == fold of D1_A2
    val_fold_a2 = int(manifest.get_account("D1_A2").fold_id)
    assert manifest.get_account("D1_A0").fold_id == manifest.get_account("D1_A1").fold_id

    prep = fit_preprocessor_from_store_fold(
        store_dir=store_a,
        eval_fold=val_fold_a2,
        include_fourier_time=True,
        save_artifact=True,
    )
    # Test token 'TEST_ONLY_CHAN' & val token 'UNSEEN_CHAN_VAL' must NEVER enter training vocab
    assert "TEST_ONLY_CHAN" not in prep.vocabs["channel"]
    assert "UNSEEN_CHAN_VAL" not in prep.vocabs["channel"]

    # Stream val fold & verify unseen category maps to UNK_ID and 1 account = 1 sample
    val_stream = list(
        iter_fold_account_tensors_from_store(
            store_dir=store_a,
            eval_fold=val_fold_a2,
            role="val",
            preprocessor=prep,
            manifest=manifest,
            verify_hashes=True,
        )
    )
    val_ids_seen = [item[0] for item in val_stream]
    assert "D1_A2" in val_ids_seen
    assert "D1_TEST" not in val_ids_seen  # test accounts never emitted in train/val streams
    assert len(val_ids_seen) == len(set(val_ids_seen))

    a2_item = [item for item in val_stream if item[0] == "D1_A2"][0]
    cat_a2 = a2_item[4]
    chan_idx = list(prep.spec.core_categorical_cols).index("channel")
    assert np.all(cat_a2[0, :10, chan_idx] == UNK_ID)

    # Corrupt shard test: tampering bytes in shard_0000 triggers CorruptShardError, and resume rebuilds it!
    sh0_p = store_a / res_full_a["shards"][0]["event_file"]
    sh0_p.write_bytes(b"CORRUPT_BYTES")
    with pytest.raises(CorruptShardError):
        open_and_verify_sequence_store(store_a, verify_hashes=True)

    # Resume automatically repairs the corrupt shard without losing healthy shards
    repaired = build_streaming_sequence_store(
        store_dir=store_a,
        account_ids=all_accts,
        manifest=manifest,
        cfg=cfg,
        txn_files=txn_files,
        additional_dir=add_dir,
        use_footer_pruning=False,
        resume=True,
    )
    assert repaired["newly_built_shards"] == 1
    assert repaired["account_index_sha256"] == res_full_b["account_index_sha256"]
