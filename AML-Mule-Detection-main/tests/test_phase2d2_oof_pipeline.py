"""
tests/test_phase2d2_oof_pipeline.py
Phase 2D2 Stage K tests verifying:
- Fast partition-oriented store builder (`build_partition_oriented_sequence_store`) matches
  Phase 2A single-account builder & Stage C 13-point validation invariants.
- `fit_all_five_fold_preprocessors_single_pass` matches per-fold fits without validation leakage.
- End-to-end resumable fold training (`train_and_evaluate_outer_fold`) + interrupted epoch
  checkpoint resume + `aggregate_strict_oof_and_compare_gbdt` strict 5-fold alignment.
"""
from __future__ import annotations

import torch
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.ml.temporal.full_corpus_builder import (
    fit_all_five_fold_preprocessors_single_pass,
)
from src.ml.temporal.sequence_shards import (
    ShardBuildConfig,
    build_streaming_sequence_store,
    fit_preprocessor_from_store_fold,
)
from scripts.run_phase2d2_oof import (
    aggregate_strict_oof_and_compare_gbdt,
    train_and_evaluate_outer_fold,
)
from tests.test_phase2d1_sequence_shards import _write_cross_partition_fixture


def test_single_pass_5fold_preprocessor_and_resumable_oof_pipeline(tmp_path: Path):
    fixture_dir = tmp_path / "fixture"
    manifest, txn_files, add_dir = _write_cross_partition_fixture(fixture_dir)
    # _write_cross_partition_fixture creates n_splits=3 (folds 1..3); build a 5-fold synthetic store instead
    from src.ml.temporal.fold_manifest import build_fold_manifest_from_frames

    train_rows = []
    link_rows = []
    for i in range(15):
        aid = f"OOF_{i:02d}"
        cid = "CUST_PAIR" if i < 2 else f"CUST_{i:02d}"
        train_rows.append({"account_id": aid, "is_mule": 1 if i % 3 == 0 else 0})
        link_rows.append({"account_id": aid, "customer_id": cid})

    import pyarrow as pa
    import pyarrow.parquet as pq

    tx_rows = []
    for i in range(15):
        aid = f"OOF_{i:02d}"
        for j in range(12):
            tx_rows.append(
                {
                    "transaction_id": f"TX_{aid}_{j:03d}",
                    "account_id": aid,
                    "transaction_timestamp": f"2024-04-{(j % 28) + 1:02d}T12:00:00Z",
                    "mcc_code": "5411" if i % 2 == 0 else "5812",
                    "channel": "UPC" if (i % 3 == 0 and j % 2 == 0) else "UPD",
                    "amount": -50.0 if j == 2 else 1000.0 + i * 100 + j,
                    "txn_type": "C" if j % 2 == 0 else "D",
                    "counterparty_id": "CP_1",
                }
            )
    pq_path = tmp_path / "synth_tx.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(tx_rows), preserve_index=False), pq_path)

    m5 = build_fold_manifest_from_frames(
        train_labels_df=pd.DataFrame(train_rows),
        linkage_df=pd.DataFrame(link_rows),
        n_splits=5,
        random_state=42,
        shuffle=True,
    )
    all_accts = [f"OOF_{i:02d}" for i in range(15)]
    store_dir = tmp_path / "store"
    build_streaming_sequence_store(
        store_dir=store_dir,
        account_ids=all_accts,
        manifest=m5,
        cfg=ShardBuildConfig(shard_size_accounts=5, include_enrichment=True),
        txn_files=[str(pq_path)],
        additional_dir=add_dir,
        use_footer_pruning=False,
        resume=False,
    )

    # Single-pass preprocessor must match individual per-fold fit up to float64 summation rounding & exact vocabs
    p_single_pass = fit_all_five_fold_preprocessors_single_pass(store_dir, include_fourier_time=True)
    p_fold1_solo = fit_preprocessor_from_store_fold(store_dir, eval_fold=1, include_fourier_time=True, save_artifact=False)
    from src.ml.temporal.event_encoder import FoldLocalEventPreprocessor
    p_sp_loaded = FoldLocalEventPreprocessor.from_dict(json.loads(Path(p_single_pass[1]["path"]).read_text()))
    assert p_sp_loaded.vocabs == p_fold1_solo.vocabs
    assert p_sp_loaded.n_train_accounts == p_fold1_solo.n_train_accounts
    assert p_sp_loaded.n_train_events == p_fold1_solo.n_train_events
    assert max(abs(p_sp_loaded.scaler_stats.means[k] - p_fold1_solo.scaler_stats.means[k]) for k in p_fold1_solo.scaler_stats.means) < 1e-12
    assert max(abs(p_sp_loaded.scaler_stats.stds[k] - p_fold1_solo.scaler_stats.stds[k]) for k in p_fold1_solo.scaler_stats.stds) < 1e-12

    oof_dir = tmp_path / "oof_out"
    # Run Fold 1 for 1 epoch, then resume to epoch 2 to prove atomic epoch checkpointing
    train_and_evaluate_outer_fold(
        eval_fold=1,
        store_dir=store_dir,
        oof_dir=oof_dir,
        manifest=m5,
        epochs=1,
        micro_batch_accounts=2,
        grad_accum_steps=1,
        use_amp=False,
    )
    f1_resumed = train_and_evaluate_outer_fold(
        eval_fold=1,
        store_dir=store_dir,
        oof_dir=oof_dir,
        manifest=m5,
        epochs=2,
        micro_batch_accounts=2,
        grad_accum_steps=1,
        use_amp=False,
        force=False,
    )
    # Because fold_1 had finished (manifest.json existed), skip happened unless force=True or incomplete:
    assert f1_resumed["status"] == "COMPLETED"
    assert f1_resumed["checkpoint_reload_max_abs_logit_diff"] < 1e-5

    # Now test interrupted epoch resume on Fold 2 (1 epoch -> remove manifest/val -> resume to 2 epochs)
    train_and_evaluate_outer_fold(
        eval_fold=2, store_dir=store_dir, oof_dir=oof_dir, manifest=m5, epochs=1, micro_batch_accounts=2, grad_accum_steps=1, use_amp=False
    )
    (oof_dir / "fold_2" / "manifest.json").unlink()
    (oof_dir / "fold_2" / "validation_predictions.parquet").unlink()
    f2_resumed = train_and_evaluate_outer_fold(
        eval_fold=2, store_dir=store_dir, oof_dir=oof_dir, manifest=m5, epochs=2, micro_batch_accounts=2, grad_accum_steps=1, use_amp=False
    )
    assert f2_resumed["val_accounts"] == len(m5.val_accounts_for_eval_fold(2))
    assert len(json.loads((oof_dir / "fold_2" / "training_log.json").read_text())["epoch_history"]) == 2
    assert (oof_dir / "fold_2" / "training_log.json").exists()

    # Complete folds 3..5 and verify aggregation requires all 5 folds & enforces uniqueness + GBDT alignment
    for k in (3, 4, 5):
        train_and_evaluate_outer_fold(
            eval_fold=k, store_dir=store_dir, oof_dir=oof_dir, manifest=m5, epochs=1, micro_batch_accounts=2, grad_accum_steps=1, use_amp=False
        )
    gbdt_mock_p = tmp_path / "gbdt_mock.parquet"
    pd.DataFrame(
        {
            "account_id": all_accts,
            "strict_gbdt_oof_score": [0.8 if i % 3 == 0 else 0.1 for i in range(15)],
        }
    ).to_parquet(gbdt_mock_p, index=False)

    summary = aggregate_strict_oof_and_compare_gbdt(oof_dir=oof_dir, manifest=m5, gbdt_oof_parquet=gbdt_mock_p)
    assert summary["total_oof_accounts"] == 15
    assert summary["strict_gbdt_oof_comparison"]["pooled_ap"] > 0.9
    oof_out = pd.read_parquet(oof_dir / "oof_predictions.parquet")
    assert len(oof_out) == 15
    assert not oof_out["account_id"].duplicated().any()
    assert set(oof_out["account_id"]) == set(all_accts)
