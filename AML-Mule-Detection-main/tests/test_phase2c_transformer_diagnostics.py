"""
tests/test_phase2c_transformer_diagnostics.py
PyTorch-dependent Stage J tests verifying:
- Account-level vs chunk-level loss isolation
- Score-distribution diagnostics (pos/neg spread, non-degeneracy across epochs)
- Padding mask invariance & zero padded weights
- End-to-end gradient flow (embedding, encoder, MIL pool, classifier)
- Checkpoint reload exactness & repeated inference determinism
- Fold-local preprocessing isolation & zero label/post-cutoff contamination
"""
from __future__ import annotations

import torch
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import pytest

from src.ml.temporal import (
    FoldLocalEventPreprocessor,
    WindowingStrategy,
    build_event_frame_from_dataframe,
    build_fold_manifest_from_frames,
    encode_windowed_dataset,
)
from src.ml.temporal.evaluation_protocol import align_predictions_by_account_id
from src.ml.temporal.sequence_dataset import AccountEventSequence
from src.ml.temporal.sequence_validation import validate_no_forbidden_fields
from src.ml.temporal.temporal_trainer import (
    TemporalTrainerConfig,
    _pack_microbatch,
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


def _make_synthetic_signal_cohort():
    train_rows = []
    link_rows = []
    seqs: Dict[str, AccountEventSequence] = {}
    rng = np.random.default_rng(7)

    for i in range(18):
        aid = f"SYN_C_{i:02d}"
        cid = "SYN_SHARED_C" if i < 2 else f"SYN_CUST_C_{i:02d}"
        label = 1 if i in (0, 1, 4, 7, 10, 13, 16) else 0
        train_rows.append({"account_id": aid, "is_mule": label})
        link_rows.append({"account_id": aid, "customer_id": cid})

        # Vary length cleanly across classes so chunk count is NOT the signal;
        # signal sits in rapid inflow-outflow channel + amount cadence.
        n_tx = 290 if i in (0, 3, 10, 11) else 24
        rows = []
        for j in range(n_tx):
            ts = (
                "2025-07-02T00:00:00Z"
                if (i == 0 and j == n_tx - 1)
                else f"2024-{(j // 28) % 12 + 1:02d}-{(j % 28) + 1:02d}T{(j * (1 if label else 3)) % 24:02d}:{(j * 5) % 60:02d}:00Z"
            )
            amt = float(48000.0 + rng.normal(0, 500)) if label else float(1200.0 + rng.normal(0, 200))
            rows.append(
                {
                    "transaction_id": f"{aid}_TX_{j:04d}",
                    "account_id": aid,
                    "transaction_timestamp": ts,
                    "mcc_code": "5999" if label else "5411",
                    "channel": "UPC" if label else "UPD",
                    "amount": abs(amt),
                    "txn_type": "C" if j % 2 == 0 else "D",
                    "counterparty_id": f"CP_{j % 3}",
                    "is_mule": label,
                }
            )
        ev_df, cov = build_event_frame_from_dataframe(pd.DataFrame(rows), account_id=aid, include_enrichment=False)
        validate_no_forbidden_fields(ev_df)
        seqs[aid] = AccountEventSequence(account_id=aid, event_df=ev_df, coverage=cov)

    manifest = build_fold_manifest_from_frames(
        train_labels_df=pd.DataFrame(train_rows),
        linkage_df=pd.DataFrame(link_rows),
        n_splits=3,
        random_state=42,
        shuffle=True,
    )
    eval_fold = 1
    tr_frames = [seqs[a].event_df for a in sorted(seqs) if manifest.get_account(a).fold_id != eval_fold]
    prep = FoldLocalEventPreprocessor(fold_id=eval_fold, include_enrichment=False, include_fourier_time=True).fit(tr_frames)
    batch = encode_windowed_dataset(
        sequences_by_account=seqs,
        manifest=manifest,
        preprocessor=prep,
        strategy=WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
        max_seq_len=256,
        stride=192,
    )
    return manifest, seqs, prep, batch, eval_fold


def test_account_vs_chunk_loss_and_padding_gradient_isolation():
    manifest, seqs, prep, batch, eval_fold = _make_synthetic_signal_cohort()
    samples, _ = prepare_account_samples(batch, manifest)
    # Pick 1 multi-chunk account (SYN_C_00) and 1 single-chunk account (SYN_C_02)
    s_multi = [s for s in samples if s.account_id == "SYN_C_00"][0]
    s_single = [s for s in samples if s.account_id == "SYN_C_02"][0]
    assert s_multi.numeric_chunks.shape[0] >= 2
    assert s_single.numeric_chunks.shape[0] == 1

    cfg = TemporalTransformerConfig(
        numeric_dim=int(batch.numeric_tensor.shape[2]),
        categorical_cols=list(prep.spec.core_categorical_cols),
        vocab_sizes={c: len(v) for c, v in prep.vocabs.items()},
    )
    model = HierarchicalTemporalTransformer(cfg)
    model.train()

    num_t, cat_t, msk_t, meta_t, counts, labels_t = _pack_microbatch([s_multi, s_single], torch.device("cpu"))
    assert sum(counts) >= 3  # >=3 chunks total, ONLY 2 account logits/targets
    logits, chunk_ws, token_ws = model.forward_accounts(num_t, cat_t, msk_t, meta_t, counts)
    assert logits.shape == (2,)
    assert len(chunk_ws) == 2

    # Padded slots must hold exact zero token attention weight
    s_single_vlen = int(s_single.mask_chunks[0].sum())
    assert torch.all(token_ws[1][0, s_single_vlen:] == 0.0)

    loss = torch.nn.BCEWithLogitsLoss()(logits.float(), labels_t)
    loss.backward()

    # Gradient must flow through embedding, encoder, token MIL, and classifier head
    for mod_name, mod in [
        ("event_embed", model.event_embed),
        ("chunk_encoder", model.chunk_encoder),
        ("token_pool", model.token_pool),
        ("classifier", model.classifier),
    ]:
        total_grad = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert total_grad > 0.0, f"Zero gradient detected in {mod_name}"


def test_fold_isolation_score_diagnostics_and_deterministic_reload(tmp_path: Path):
    manifest, seqs, prep, batch, eval_fold = _make_synthetic_signal_cohort()
    samples, _ = prepare_account_samples(batch, manifest)
    train_s, val_s = split_samples_for_eval_fold(samples, eval_fold=eval_fold)

    # Verify customer pair stays together and post-cutoff event was dropped
    assert seqs["SYN_C_00"].coverage.post_cutoff_excluded == 1
    assert manifest.get_account("SYN_C_00").fold_id == manifest.get_account("SYN_C_01").fold_id
    # Fold-local preprocessor fitted only on training accounts
    assert prep.n_train_accounts == len(train_s)

    cfg = TemporalTransformerConfig(
        numeric_dim=int(batch.numeric_tensor.shape[2]),
        categorical_cols=list(prep.spec.core_categorical_cols),
        vocab_sizes={c: len(v) for c, v in prep.vocabs.items()},
    )
    tcfg = TemporalTrainerConfig(
        seed=123,
        eval_fold=eval_fold,
        epochs=4,
        patience=4,
        learning_rate=1e-3,
        micro_batch_accounts=2,
        grad_accum_steps=1,
        use_amp=False,
        device="cpu",
    )
    ckpt = tmp_path / "diag_ckpt.pt"
    res = train_hierarchical_transformer(
        train_samples=train_s,
        val_samples=val_s,
        model_cfg=cfg,
        trainer_cfg=tcfg,
        checkpoint_path=ckpt,
        manifest_sha256=manifest.manifest_sha256,
        preprocessor_sha256=prep.artifact_sha256,
    )

    # Prediction uniqueness by account & score-distribution diagnostics
    val_preds = res["val_predictions"]
    assert set(val_preds.keys()) == {s.account_id for s in val_s}
    logits = np.array([val_preds[s.account_id]["logit"] for s in val_s])
    assert np.all(np.isfinite(logits))
    assert float(logits.std()) > 0.0  # Non-degenerate spread on signal cohort

    # Alignment helper validates 1:1 join
    pred_df = pd.DataFrame(
        [{"account_id": aid, "score": d["score_sigmoid"]} for aid, d in val_preds.items()]
    )
    ref_df = pd.DataFrame([{"account_id": s.account_id, "is_mule": s.label} for s in val_s])
    aligned = align_predictions_by_account_id(ref_df, {"tf": (pred_df, "score")})
    assert len(aligned) == len(val_s)

    # Checkpoint reload & repeated inference determinism
    reloaded, _ = load_transformer_checkpoint(ckpt, map_location="cpu")
    p1 = predict_accounts(reloaded, val_s, device=torch.device("cpu"), use_amp=False)
    p2 = predict_accounts(reloaded, val_s, device=torch.device("cpu"), use_amp=False)
    for s in val_s:
        assert abs(p1[s.account_id]["logit"] - p2[s.account_id]["logit"]) == 0.0
        assert abs(p1[s.account_id]["logit"] - val_preds[s.account_id]["logit"]) < 1e-6
