"""
tests/test_phase2d1_pytorch_loader.py
PyTorch-isolated Stage H tests verifying end-to-end streaming micro-batches
from compressed Phase 2D1 shards through HierarchicalTemporalTransformer with
strict account-level loss equivalence (no chunk-count loss weighting).
"""
from __future__ import annotations

import torch
from pathlib import Path

from src.ml.temporal.pytorch_shard_loader import (
    benchmark_streaming_gpu_input,
    iter_shard_microbatches,
)
from src.ml.temporal.sequence_shards import (
    ShardBuildConfig,
    build_streaming_sequence_store,
    fit_preprocessor_from_store_fold,
)
from tests.test_phase2d1_sequence_shards import _write_cross_partition_fixture


def test_pytorch_shard_streaming_accounts_and_loss_parity(tmp_path: Path):
    fixture_dir = tmp_path / "fixture"
    manifest, txn_files, add_dir = _write_cross_partition_fixture(fixture_dir)

    all_accts = ["D1_A0", "D1_A1", "D1_A2", "D1_A3", "D1_A4", "D1_A5", "D1_TEST"]
    store_dir = tmp_path / "store"
    build_streaming_sequence_store(
        store_dir=store_dir,
        account_ids=all_accts,
        manifest=manifest,
        cfg=ShardBuildConfig(shard_size_accounts=2, include_enrichment=True),
        txn_files=txn_files,
        additional_dir=add_dir,
        use_footer_pruning=False,
        resume=False,
    )
    prep = fit_preprocessor_from_store_fold(store_dir=store_dir, eval_fold=1, include_fourier_time=True)

    train_batches = list(
        iter_shard_microbatches(
            store_dir=store_dir,
            eval_fold=1,
            role="train",
            preprocessor=prep,
            manifest=manifest,
            micro_batch_accounts=2,
            shuffle_shards=False,
        )
    )
    streamed_ids = [s.account_id for b in train_batches for s in b]
    assert "D1_TEST" not in streamed_ids
    assert len(streamed_ids) == len(set(streamed_ids))

    bench = benchmark_streaming_gpu_input(
        store_dir=store_dir,
        eval_fold=1,
        preprocessor=prep,
        manifest=manifest,
        micro_batch_accounts=2,
        grad_accum_steps=2,
        use_amp=torch.cuda.is_available(),
    )
    assert bench["one_loss_term_per_account_verified"] is True
    assert bench["train_accounts_streamed"] == len(streamed_ids)
    assert bench["accounts_per_sec"] > 0.0
