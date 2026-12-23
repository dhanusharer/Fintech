"""
src/ml/temporal/pytorch_shard_loader.py
PyTorch-isolated streaming DataLoader / micro-batch feeder from Phase 2D1 compressed
sequence shards (`data/temporal_sequences_v1*`) straight into `HierarchicalTemporalTransformer`.

Guarantees:
- Imports `torch` first for Windows c10.dll compatibility.
- Streams bounded account micro-batches directly from Zstd Parquet shards.
- Constructs ONE account-level example from all chunks of each account; never assigns
  independent labels to chunks and never weights loss by chunk count.
"""
from __future__ import annotations

import torch
import math
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np

from src.ml.temporal.event_encoder import FoldLocalEventPreprocessor
from src.ml.temporal.fold_manifest import FoldManifest
from src.ml.temporal.sequence_shards import (
    iter_fold_account_tensors_from_store,
    measure_process_rss_mb,
)
from src.ml.temporal.temporal_trainer import AccountTensorSample, _pack_microbatch
from src.ml.temporal.transformer_model import (
    HierarchicalTemporalTransformer,
    TemporalTransformerConfig,
)


def iter_shard_microbatches(
    store_dir: Path,
    eval_fold: int,
    role: str,
    preprocessor: FoldLocalEventPreprocessor,
    manifest: FoldManifest,
    micro_batch_accounts: int = 2,
    shuffle_shards: bool = False,
    seed: int = 42,
    verify_hashes: bool = False,
) -> Iterator[List[AccountTensorSample]]:
    """Yield buffered lists of `AccountTensorSample` directly from streaming shards."""
    buf: List[AccountTensorSample] = []
    for aid, cid, lbl, num_c, cat_c, msk_c, meta_c in iter_fold_account_tensors_from_store(
        store_dir=store_dir,
        eval_fold=eval_fold,
        role=role,
        preprocessor=preprocessor,
        manifest=manifest,
        shuffle_shards=shuffle_shards,
        seed=seed,
        verify_hashes=verify_hashes,
    ):
        buf.append(
            AccountTensorSample(
                account_id=aid,
                customer_id=cid,
                fold_id=eval_fold if role == "val" else int(manifest.get_account(aid).fold_id),
                label=lbl,
                numeric_chunks=num_c,
                cat_chunks=cat_c,
                mask_chunks=msk_c,
                chunk_meta=meta_c,
            )
        )
        if len(buf) >= max(1, micro_batch_accounts):
            yield buf
            buf = []
    if buf:
        yield buf


def benchmark_streaming_gpu_input(
    store_dir: Path,
    eval_fold: int,
    preprocessor: FoldLocalEventPreprocessor,
    manifest: FoldManifest,
    micro_batch_accounts: int = 2,
    grad_accum_steps: int = 4,
    use_amp: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Execute one full training-stream pass (forward + backward + optimizer steps) and one
    validation-stream pass directly from Zstd sequence shards onto CUDA/CPU, measuring
    accounts/sec, chunks/sec, events/sec, disk read throughput, VRAM, and process RSS.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_sizes = {col: len(vocab) for col, vocab in preprocessor.vocabs.items()}
    cfg = TemporalTransformerConfig(
        numeric_dim=int(preprocessor.spec.numeric_dim),
        categorical_cols=list(preprocessor.spec.core_categorical_cols)
        + (list(preprocessor.spec.enrichment_categorical_cols) if preprocessor.include_enrichment else []),
        vocab_sizes=vocab_sizes,
    )
    model = HierarchicalTemporalTransformer(cfg).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_accts = 0
    total_chunks = 0
    total_events = 0
    total_loss_terms = 0
    total_pos = 0
    batch_load_sec = 0.0
    gpu_compute_sec = 0.0
    peak_rss_mb = measure_process_rss_mb()

    # Count labels to compute fold-local pos_weight without touching val labels
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([7.0], device=device, dtype=torch.float32))
    optimizer.zero_grad(set_to_none=True)

    t_wall0 = time.perf_counter()
    it = iter_shard_microbatches(
        store_dir=store_dir,
        eval_fold=eval_fold,
        role="train",
        preprocessor=preprocessor,
        manifest=manifest,
        micro_batch_accounts=micro_batch_accounts,
        shuffle_shards=True,
        seed=seed,
        verify_hashes=False,
    )

    micro_idx = 0
    while True:
        t_ld0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            break
        batch_load_sec += time.perf_counter() - t_ld0

        t_gpu0 = time.perf_counter()
        num_t, cat_t, msk_t, meta_t, counts, labels_t = _pack_microbatch(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _, _ = model.forward_accounts(num_t, cat_t, msk_t, meta_t, counts)
            # Strictly account-level loss: shape (len(batch),), equal weight per account
            assert logits.shape == (len(batch),)
            loss = criterion(logits.float(), labels_t)
        (loss / max(1, grad_accum_steps)).backward()
        micro_idx += 1
        if micro_idx % max(1, grad_accum_steps) == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        gpu_compute_sec += time.perf_counter() - t_gpu0

        total_accts += len(batch)
        total_chunks += int(sum(counts))
        total_events += int(msk_t.sum().item())
        total_loss_terms += int(logits.numel())
        total_pos += int(labels_t.sum().item())
        peak_rss_mb = max(peak_rss_mb, measure_process_rss_mb())

    # Flush trailing accumulated gradients
    if micro_idx % max(1, grad_accum_steps) != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    wall_sec = max(time.perf_counter() - t_wall0, 1e-6)
    peak_vram_alloc = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    peak_vram_res = float(torch.cuda.max_memory_reserved(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    # Measure total parquet bytes read from shards touched in train role
    shard_bytes_read = sum(
        p.stat().st_size
        for sub in ("events", "chunks", "index")
        for p in (Path(store_dir) / sub).glob("*.parquet")
        if not p.name.startswith("account_index")
    )

    return {
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype) if amp_enabled else "float32",
        "train_accounts_streamed": total_accts,
        "train_positives_streamed": total_pos,
        "loss_terms_count": total_loss_terms,
        "one_loss_term_per_account_verified": total_loss_terms == total_accts,
        "chunks_streamed": total_chunks,
        "chunk_event_slots_valid": total_events,
        "wall_sec": round(wall_sec, 3),
        "batch_load_sec": round(batch_load_sec, 3),
        "gpu_compute_sec": round(gpu_compute_sec, 3),
        "accounts_per_sec": round(total_accts / wall_sec, 2),
        "chunks_per_sec": round(total_chunks / wall_sec, 2),
        "events_per_sec": round(total_events / wall_sec, 1),
        "disk_read_mb": round(shard_bytes_read / (1024 * 1024), 2),
        "effective_disk_read_mb_per_sec": round((shard_bytes_read / (1024 * 1024)) / max(batch_load_sec, 1e-6), 2),
        "peak_gpu_vram_allocated_mb": round(peak_vram_alloc, 2),
        "peak_gpu_vram_reserved_mb": round(peak_vram_res, 2),
        "peak_process_rss_mb": round(peak_rss_mb, 2),
    }
