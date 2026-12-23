"""
tests/test_phase2b_temporal_transformer.py
Phase 2B Stage K test suite covering HierarchicalTemporalTransformer,
padding invariance, attention masks, account-level MIL aggregation,
GPU/CPU consistency, checkpoint round-trip, fold isolation, empty/missing
enrichment handling, zero label/cutoff leakage, and TemporalStatisticalBaseline.
"""
from __future__ import annotations

import torch
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import pytest

from src.ml.temporal import (
    EventFeatureSpec,
    FoldLocalEventPreprocessor,
    WindowingStrategy,
    build_event_frame_from_dataframe,
    build_fold_manifest_from_frames,
    encode_windowed_dataset,
)
from src.ml.temporal.sequence_dataset import AccountEventSequence
from src.ml.temporal.temporal_baseline import TemporalStatisticalBaseline
from src.ml.temporal.temporal_trainer import (
    TemporalTrainerConfig,
    load_transformer_checkpoint,
    predict_accounts,
    prepare_account_samples,
    split_samples_for_eval_fold,
    train_hierarchical_transformer,
)
from src.ml.temporal.transformer_model import (
    HierarchicalTemporalTransformer,
    TemporalTransformerConfig,
)


def _build_synthetic_pipeline(include_enrichment: bool = True):
    train_rows = []
    link_rows = []
    seqs: Dict[str, AccountEventSequence] = {}

    for i in range(12):
        aid = f"SYN_B_{i:02d}"
        # First 2 accounts share a customer to verify customer-level fold isolation
        cid = "SYN_CUST_PAIR" if i < 2 else f"SYN_CUST_{i:02d}"
        label = 1 if i in (0, 1, 4, 7, 10) else 0
        train_rows.append({"account_id": aid, "is_mule": label})
        link_rows.append({"account_id": aid, "customer_id": cid})

        if i == 11:
            # Empty transaction history edge case
            raw = pd.DataFrame(
                columns=[
                    "transaction_id",
                    "account_id",
                    "transaction_timestamp",
                    "mcc_code",
                    "channel",
                    "amount",
                    "txn_type",
                    "counterparty_id",
                ]
            )
        else:
            n_tx = 320 if i in (0, 4) else 18
            rows = []
            for j in range(n_tx):
                # Include one post-cutoff row on account 0 to confirm cutoff filtering
                ts = (
                    "2025-07-05T10:00:00Z"
                    if (i == 0 and j == n_tx - 1)
                    else f"2024-{(j // 28) % 12 + 1:02d}-{(j % 28) + 1:02d}T{j % 24:02d}:00:00Z"
                )
                rows.append(
                    {
                        "transaction_id": f"{aid}_TX_{j:04d}",
                        "account_id": aid,
                        "transaction_timestamp": ts,
                        "mcc_code": 5411 if j % 2 == 0 else 5812,
                        "channel": "UPC" if label == 1 and j % 3 == 0 else "UPD",
                        "amount": -250.0 if (j == 3) else (1500.0 + float(j * 15)),
                        "txn_type": "C" if j % 2 == 0 else "D",
                        "counterparty_id": f"CP_{j % 4}" if j != 5 else None,
                    }
                )
            raw = pd.DataFrame(rows)

        ev_df, cov = build_event_frame_from_dataframe(
            raw_df=raw,
            account_id=aid,
            include_enrichment=include_enrichment,
            enrichment_df=pd.DataFrame(columns=["transaction_id"]) if include_enrichment else None,
        )
        seqs[aid] = AccountEventSequence(account_id=aid, event_df=ev_df, coverage=cov)

    manifest = build_fold_manifest_from_frames(
        train_labels_df=pd.DataFrame(train_rows),
        linkage_df=pd.DataFrame(link_rows),
        n_splits=3,
        random_state=42,
        shuffle=True,
    )

    eval_fold = 1
    train_frames = [
        seqs[aid].event_df
        for aid in sorted(seqs.keys())
        if manifest.get_account(aid).fold_id != eval_fold
    ]
    prep = FoldLocalEventPreprocessor(
        fold_id=eval_fold,
        include_enrichment=include_enrichment,
        include_fourier_time=True,
    ).fit(train_frames)

    batch = encode_windowed_dataset(
        sequences_by_account=seqs,
        manifest=manifest,
        preprocessor=prep,
        strategy=WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
        max_seq_len=256,
        stride=192,
    )
    return manifest, seqs, prep, batch, eval_fold


def test_model_dimensions_padding_invariance_and_masks():
    manifest, _, prep, batch, _ = _build_synthetic_pipeline(include_enrichment=True)
    assert batch.numeric_tensor.shape[1:] == (256, 41)
    assert batch.categorical_tensor.shape[1:] == (256, 8)

    vocab_sizes = {c: len(v) for c, v in prep.vocabs.items()}
    cfg = TemporalTransformerConfig(
        numeric_dim=41,
        categorical_cols=list(prep.spec.core_categorical_cols) + list(prep.spec.enrichment_categorical_cols),
        vocab_sizes=vocab_sizes,
    )
    model = HierarchicalTemporalTransformer(cfg)
    model.eval()
    counts = model.count_parameters()
    assert 400_000 <= counts["total_parameters"] <= 750_000

    # Padding embedding row 0 must stay zero vector
    for emb in model.event_embed.cat_embeddings:
        assert torch.all(emb.weight[0] == 0.0)

    # Pick a short chunk (valid_len < 256) and inject huge noise into padded slots
    short_idx = [i for i, r in enumerate(batch.chunk_refs) if r.valid_length < 50][0]
    ref = batch.chunk_refs[short_idx]
    vlen = ref.valid_length

    num_clean = torch.from_numpy(batch.numeric_tensor[short_idx : short_idx + 1].copy())
    cat_clean = torch.from_numpy(batch.categorical_tensor[short_idx : short_idx + 1].copy()).long()
    msk = torch.from_numpy(batch.attention_mask[short_idx : short_idx + 1].copy())

    num_noisy = num_clean.clone()
    cat_noisy = cat_clean.clone()
    num_noisy[0, vlen:, :] = 9999.0
    cat_noisy[0, vlen:, :] = 2  # non-pad index hidden behind mask=False

    with torch.no_grad():
        vec_clean, w_clean = model.encode_chunks(num_clean, cat_clean, msk)
        vec_noisy, w_noisy = model.encode_chunks(num_noisy, cat_noisy, msk)

    assert torch.allclose(vec_clean, vec_noisy, atol=1e-6)
    assert torch.allclose(w_clean, w_noisy, atol=1e-6)
    # Padded token weights must be exact zero; valid weights sum to 1.0
    assert torch.all(w_clean[0, vlen:] == 0.0)
    assert torch.isclose(w_clean[0, :vlen].sum(), torch.tensor(1.0), atol=1e-5)


def test_account_level_aggregation_empty_sequence_and_missing_enrichment():
    manifest, _, prep, batch, _ = _build_synthetic_pipeline(include_enrichment=False)
    assert batch.numeric_tensor.shape[1:] == (256, 35)
    assert batch.categorical_tensor.shape[1:] == (256, 5)

    vocab_sizes = {c: len(v) for c, v in prep.vocabs.items()}
    cfg = TemporalTransformerConfig(
        numeric_dim=35,
        categorical_cols=list(prep.spec.core_categorical_cols),
        vocab_sizes=vocab_sizes,
    )
    model = HierarchicalTemporalTransformer(cfg)
    model.eval()

    all_samples, _ = prepare_account_samples(batch, manifest)
    # Account SYN_B_00 has >256 events -> >=2 chunks pooled into ONE logit; SYN_B_11 has 0 chunks
    s0 = [s for s in all_samples if s.account_id == "SYN_B_00"][0]
    s_empty = [s for s in all_samples if s.account_id == "SYN_B_11"][0]
    assert s0.numeric_chunks.shape[0] >= 2
    assert s_empty.numeric_chunks.shape[0] == 0

    preds = predict_accounts(model, [s0, s_empty], device=torch.device("cpu"), use_amp=False)
    assert set(preds.keys()) == {"SYN_B_00", "SYN_B_11"}
    assert len(preds["SYN_B_00"]["chunk_attention_weights"]) == s0.numeric_chunks.shape[0]
    assert abs(sum(preds["SYN_B_00"]["chunk_attention_weights"]) - 1.0) < 1e-4
    assert preds["SYN_B_11"]["num_chunks"] == 0
    assert np.isfinite(preds["SYN_B_11"]["logit"])


def test_fold_isolation_training_backprop_checkpoint_and_gpu_parity(tmp_path: Path):
    manifest, seqs, prep, batch, eval_fold = _build_synthetic_pipeline(include_enrichment=True)
    all_samples, _ = prepare_account_samples(batch, manifest)
    train_s, val_s = split_samples_for_eval_fold(all_samples, eval_fold=eval_fold)

    # Customer SYN_CUST_PAIR owns SYN_B_00 and SYN_B_01 -> both must land in the exact same fold
    pair_folds = {s.fold_id for s in all_samples if s.customer_id == "SYN_CUST_PAIR"}
    assert len(pair_folds) == 1
    assert not ({s.customer_id for s in train_s} & {s.customer_id for s in val_s})

    # Corrupted split must raise customer-leakage error
    with pytest.raises(AssertionError):
        split_samples_for_eval_fold(all_samples + [val_s[0].__class__(**{**val_s[0].__dict__, "fold_id": eval_fold + 1})], eval_fold=eval_fold)

    vocab_sizes = {c: len(v) for c, v in prep.vocabs.items()}
    model_cfg = TemporalTransformerConfig(
        numeric_dim=41,
        categorical_cols=list(prep.spec.core_categorical_cols) + list(prep.spec.enrichment_categorical_cols),
        vocab_sizes=vocab_sizes,
    )
    ckpt_path = tmp_path / "ckpt_test.pt"
    trainer_cfg = TemporalTrainerConfig(
        seed=42,
        eval_fold=eval_fold,
        epochs=3,
        patience=2,
        micro_batch_accounts=2,
        grad_accum_steps=2,
        use_amp=torch.cuda.is_available(),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    res = train_hierarchical_transformer(
        train_samples=train_s,
        val_samples=val_s,
        model_cfg=model_cfg,
        trainer_cfg=trainer_cfg,
        checkpoint_path=ckpt_path,
        manifest_sha256=manifest.manifest_sha256,
        preprocessor_sha256=prep.artifact_sha256,
    )
    assert ckpt_path.exists()
    assert len(res["history"]) >= 1
    assert np.isfinite(res["history"][0]["train_loss"])

    # Checkpoint reload & CPU vs GPU deterministic consistency
    reloaded_cpu, meta = load_transformer_checkpoint(ckpt_path, map_location="cpu")
    preds_cpu_1 = predict_accounts(reloaded_cpu, val_s, device=torch.device("cpu"), use_amp=False)
    preds_cpu_2 = predict_accounts(reloaded_cpu, val_s, device=torch.device("cpu"), use_amp=False)
    for s in val_s:
        assert abs(preds_cpu_1[s.account_id]["logit"] - preds_cpu_2[s.account_id]["logit"]) < 1e-6

    if torch.cuda.is_available():
        reloaded_gpu = reloaded_cpu.to("cuda")
        preds_gpu = predict_accounts(reloaded_gpu, val_s, device=torch.device("cuda"), use_amp=False)
        for s in val_s:
            assert abs(preds_cpu_1[s.account_id]["logit"] - preds_gpu[s.account_id]["logit"]) < 1e-4

    # Temporal statistical baseline end-to-end
    tr_ids = [s.account_id for s in train_s]
    va_ids = [s.account_id for s in val_s]
    base = TemporalStatisticalBaseline(random_state=42).fit(
        [seqs[a] for a in tr_ids], [s.label for s in train_s]
    )
    va_probs = base.predict_proba([seqs[a] for a in va_ids])
    assert va_probs.shape == (len(va_ids),)
    assert np.all((va_probs >= 0.0) & (va_probs <= 1.0))

    # Ensure post-cutoff event on SYN_B_00 was excluded cleanly
    assert seqs["SYN_B_00"].coverage.post_cutoff_excluded == 1
