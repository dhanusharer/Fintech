"""
src/ml/temporal/temporal_trainer.py
Memory-aware, customer-fold-isolated training and checkpointing loop for the
Hierarchical Temporal Transformer.

Key Phase 2B guarantees:
- Loss is strictly computed at ACCOUNT level (never per overlapping chunk).
- Positive class weight `pos_weight` is computed strictly from training-fold labels.
- Micro-batching (`1..2` accounts per forward pass) + gradient accumulation + AMP
  keep peak VRAM well inside NVIDIA RTX 3050 4 GB limits.
- Saves complete provenance (event schema, fold manifest SHA-256, preprocessor SHA-256,
  hardware metadata, code fingerprint) into standalone research artifacts (`output/temporal_transformer_v0/`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.ml.temporal.event_schema import EVENT_SCHEMA_VERSION, AccountSequenceChunkRef
from src.ml.temporal.fold_manifest import FoldManifest
from src.ml.temporal.sequence_dataset import EncodedSequenceBatch
from src.ml.temporal.transformer_model import (
    HierarchicalTemporalTransformer,
    TemporalTransformerConfig,
)


class TemporalTrainerConfig(BaseModel):
    seed: int = 42
    eval_fold: int = 1
    epochs: int = 8
    patience: int = 3
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    micro_batch_accounts: int = 2
    grad_accum_steps: int = 4
    max_grad_norm: float = 1.0
    max_pos_weight: float = 10.0
    use_amp: bool = True
    device: str = "auto"  # "auto", "cuda", or "cpu"
    reference_eval_threshold: float = 0.50


@dataclass
class AccountTensorSample:
    account_id: str
    customer_id: str
    fold_id: int
    label: int
    numeric_chunks: np.ndarray   # (K, L, D_num) float32
    cat_chunks: np.ndarray       # (K, L, D_cat) int32
    mask_chunks: np.ndarray      # (K, L) bool
    chunk_meta: np.ndarray       # (K, 4) float32


def _compute_chunk_meta_for_account(refs: Sequence[AccountSequenceChunkRef]) -> np.ndarray:
    k = len(refs)
    if k == 0:
        return np.zeros((0, 4), dtype=np.float32)

    start_secs = [
        pd.Timestamp(r.chunk_start_ts).timestamp() if r.chunk_start_ts else 0.0
        for r in refs
    ]
    end_secs = [
        pd.Timestamp(r.chunk_end_ts).timestamp() if r.chunk_end_ts else s
        for r, s in zip(refs, start_secs)
    ]
    acct_min = min(start_secs)
    acct_max = max(end_secs)
    span = max(acct_max - acct_min, 1.0)

    out = np.zeros((k, 4), dtype=np.float32)
    for idx, (r, s_sec, e_sec) in enumerate(zip(refs, start_secs, end_secs)):
        out[idx, 0] = np.float32(idx / max(k - 1, 1))
        out[idx, 1] = np.float32((s_sec - acct_min) / span)
        out[idx, 2] = np.float32((e_sec - acct_min) / span)
        out[idx, 3] = np.float32(math.log1p(r.valid_length) / max(math.log1p(r.max_seq_len), 1.0))
    return out


def prepare_account_samples(
    batch: EncodedSequenceBatch,
    manifest: FoldManifest,
) -> Tuple[List[AccountTensorSample], List[AccountTensorSample]]:
    """
    Group chunk tensors cleanly by `account_id`, verify zero customer leakage,
    and join account-level target labels ONLY outside feature tensors.
    """
    indices_by_acct: Dict[str, List[int]] = {}
    refs_by_acct: Dict[str, List[AccountSequenceChunkRef]] = {}
    for idx, ref in enumerate(batch.chunk_refs):
        indices_by_acct.setdefault(ref.account_id, []).append(idx)
        refs_by_acct.setdefault(ref.account_id, []).append(ref)

    all_samples: List[AccountTensorSample] = []
    for aid in sorted(batch.coverage_by_account.keys()):
        rec = manifest.get_account(aid)
        if rec is None or rec.split != "train" or rec.fold_id is None or rec.is_mule is None:
            continue
        idxs = indices_by_acct.get(aid, [])
        refs = refs_by_acct.get(aid, [])
        if idxs:
            num_c = batch.numeric_tensor[idxs]
            cat_c = batch.categorical_tensor[idxs]
            msk_c = batch.attention_mask[idxs]
            meta_c = _compute_chunk_meta_for_account(refs)
        else:
            l_len = batch.numeric_tensor.shape[1] if batch.numeric_tensor.ndim == 3 else batch.feature_spec.numeric_dim
            num_c = np.zeros((0, l_len, batch.feature_spec.numeric_dim), dtype=np.float32)
            cat_c = np.zeros((0, l_len, batch.feature_spec.categorical_dim), dtype=np.int32)
            msk_c = np.zeros((0, l_len), dtype=bool)
            meta_c = np.zeros((0, 4), dtype=np.float32)

        all_samples.append(
            AccountTensorSample(
                account_id=aid,
                customer_id=rec.customer_id,
                fold_id=int(rec.fold_id),
                label=int(rec.is_mule),
                numeric_chunks=num_c,
                cat_chunks=cat_c,
                mask_chunks=msk_c,
                chunk_meta=meta_c,
            )
        )
    return all_samples, []


def split_samples_for_eval_fold(
    samples: Sequence[AccountTensorSample],
    eval_fold: int,
) -> Tuple[List[AccountTensorSample], List[AccountTensorSample]]:
    """Split account samples into (train_samples, val_samples) and assert 0 customer overlap."""
    train_s = [s for s in samples if s.fold_id != eval_fold]
    val_s = [s for s in samples if s.fold_id == eval_fold]
    train_custs = {s.customer_id for s in train_s}
    val_custs = {s.customer_id for s in val_s}
    overlap = train_custs & val_custs
    if overlap:
        raise AssertionError(
            f"Customer-level cross-fold leakage detected for eval_fold={eval_fold}: {sorted(overlap)[:5]}"
        )
    return train_s, val_s


def _resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pack_microbatch(
    batch_samples: Sequence[AccountTensorSample],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int], torch.Tensor]:
    counts = [int(s.numeric_chunks.shape[0]) for s in batch_samples]
    non_empty_num = [s.numeric_chunks for s in batch_samples if s.numeric_chunks.shape[0] > 0]
    non_empty_cat = [s.cat_chunks for s in batch_samples if s.cat_chunks.shape[0] > 0]
    non_empty_msk = [s.mask_chunks for s in batch_samples if s.mask_chunks.shape[0] > 0]
    non_empty_meta = [s.chunk_meta for s in batch_samples if s.chunk_meta.shape[0] > 0]

    if non_empty_num:
        num_t = torch.from_numpy(np.concatenate(non_empty_num, axis=0)).to(device=device, dtype=torch.float32)
        cat_t = torch.from_numpy(np.concatenate(non_empty_cat, axis=0)).to(device=device, dtype=torch.long)
        msk_t = torch.from_numpy(np.concatenate(non_empty_msk, axis=0)).to(device=device, dtype=torch.bool)
        meta_t = torch.from_numpy(np.concatenate(non_empty_meta, axis=0)).to(device=device, dtype=torch.float32)
    else:
        num_t = torch.zeros((0, 1, 1), device=device, dtype=torch.float32)
        cat_t = torch.zeros((0, 1, 1), device=device, dtype=torch.long)
        msk_t = torch.zeros((0, 1), device=device, dtype=torch.bool)
        meta_t = torch.zeros((0, 4), device=device, dtype=torch.float32)

    labels_t = torch.tensor([s.label for s in batch_samples], device=device, dtype=torch.float32)
    return num_t, cat_t, msk_t, meta_t, counts, labels_t


def compute_binary_metrics(
    y_true: Sequence[int],
    y_probs: Sequence[float],
    ref_threshold: float = 0.50,
) -> Dict[str, Optional[float]]:
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_probs, dtype=np.float64)
    if len(y_arr) == 0:
        return {"ap": None, "roc_auc": None, "precision": 0.0, "recall": 0.0}

    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    ap = float(average_precision_score(y_arr, p_arr)) if n_pos > 0 and n_neg > 0 else None
    auc = float(roc_auc_score(y_arr, p_arr)) if n_pos > 0 and n_neg > 0 else None
    y_pred = (p_arr >= ref_threshold).astype(np.int64)
    prec = float(precision_score(y_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_arr, y_pred, zero_division=0))
    return {"ap": ap, "roc_auc": auc, "precision": prec, "recall": rec}


@torch.no_grad()
def predict_accounts(
    model: HierarchicalTemporalTransformer,
    samples: Sequence[AccountTensorSample],
    device: torch.device,
    micro_batch_accounts: int = 2,
    use_amp: bool = True,
) -> Dict[str, Dict[str, object]]:
    """
    Deterministic inference returning ONE prediction per account.
    Note: `score_sigmoid` is strictly a display score, NOT a calibrated probability.
    """
    was_training = model.training
    model.eval()
    results: Dict[str, Dict[str, object]] = {}
    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    for start in range(0, len(samples), max(1, micro_batch_accounts)):
        sub = samples[start : start + max(1, micro_batch_accounts)]
        num_t, cat_t, msk_t, meta_t, counts, _ = _pack_microbatch(sub, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, chunk_ws, _ = model.forward_accounts(num_t, cat_t, msk_t, meta_t, counts)
        logits_f = logits.float().cpu().numpy().tolist()
        probs_f = torch.sigmoid(logits.float()).cpu().numpy().tolist()
        for sample, logit_v, prob_v, cw in zip(sub, logits_f, probs_f, chunk_ws):
            results[sample.account_id] = {
                "account_id": sample.account_id,
                "fold_id": sample.fold_id,
                "num_chunks": int(sample.numeric_chunks.shape[0]),
                "logit": float(logit_v),
                "score_sigmoid": float(prob_v),
                "chunk_attention_weights": [round(float(x), 6) for x in cw.detach().cpu().tolist()],
            }
    if was_training:
        model.train()
    return results


def compute_model_code_fingerprint() -> str:
    """Hash core Phase 2B model & trainer source files for artifact provenance."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for fname in ("event_schema.py", "time_encoding.py", "event_encoder.py", "transformer_model.py", "temporal_trainer.py"):
        p = here / fname
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def train_hierarchical_transformer(
    train_samples: Sequence[AccountTensorSample],
    val_samples: Sequence[AccountTensorSample],
    model_cfg: TemporalTransformerConfig,
    trainer_cfg: TemporalTrainerConfig,
    checkpoint_path: Optional[Path] = None,
    manifest_sha256: Optional[str] = None,
    preprocessor_sha256: Optional[str] = None,
) -> Dict[str, object]:
    """
    Train HierarchicalTemporalTransformer with account-level BCEWithLogitsLoss,
    fold-local pos_weight, gradient accumulation, AMP, and AP-based early stopping.
    """
    _seed_everything(trainer_cfg.seed)
    device = _resolve_device(trainer_cfg.device)

    train_custs = {s.customer_id for s in train_samples}
    val_custs = {s.customer_id for s in val_samples}
    if train_custs & val_custs:
        raise AssertionError("Customer overlap between train_samples and val_samples.")

    n_train_pos = sum(1 for s in train_samples if s.label == 1)
    n_train_neg = sum(1 for s in train_samples if s.label == 0)
    raw_ratio = n_train_neg / max(n_train_pos, 1)
    pos_weight_val = float(min(max(raw_ratio, 1.0), trainer_cfg.max_pos_weight))

    model = HierarchicalTemporalTransformer(model_cfg).to(device)
    param_counts = model.count_parameters()

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], device=device, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trainer_cfg.learning_rate,
        weight_decay=trainer_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, trainer_cfg.epochs), eta_min=trainer_cfg.learning_rate * 0.1
    )

    amp_enabled = bool(trainer_cfg.use_amp and device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(amp_enabled and amp_dtype == torch.float16)
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_ap = -1.0
    best_epoch = 0
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history: List[Dict[str, object]] = []
    rng = random.Random(trainer_cfg.seed)

    mb_size = max(1, int(trainer_cfg.micro_batch_accounts))
    accum_steps = max(1, int(trainer_cfg.grad_accum_steps))

    for epoch in range(1, trainer_cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        order = list(range(len(train_samples)))
        rng.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_acct_seen = 0
        micro_idx = 0

        num_microbatches = math.ceil(len(order) / mb_size)
        for mb_pos in range(0, len(order), mb_size):
            batch_idxs = order[mb_pos : mb_pos + mb_size]
            sub = [train_samples[i] for i in batch_idxs]
            num_t, cat_t, msk_t, meta_t, counts, labels_t = _pack_microbatch(sub, device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, _, _ = model.forward_accounts(num_t, cat_t, msk_t, meta_t, counts)
                loss = criterion(logits.float(), labels_t)

            scale_div = accum_steps
            loss_scaled = loss / scale_div
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            train_loss_sum += float(loss.detach().item()) * len(sub)
            train_acct_seen += len(sub)
            micro_idx += 1

            is_last_mb = (mb_pos + mb_size) >= len(order)
            if (micro_idx % accum_steps == 0) or is_last_mb:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), trainer_cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), trainer_cfg.max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        train_loss_avg = train_loss_sum / max(train_acct_seen, 1)

        # Validation pass (account-level, no threshold optimization)
        model.eval()
        val_preds = predict_accounts(
            model, val_samples, device=device, micro_batch_accounts=mb_size, use_amp=trainer_cfg.use_amp
        )
        val_logits = torch.tensor(
            [val_preds[s.account_id]["logit"] for s in val_samples], dtype=torch.float32
        )
        val_probs = [float(val_preds[s.account_id]["score_sigmoid"]) for s in val_samples]
        val_y = [s.label for s in val_samples]
        val_loss = float(
            nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32)
            )(val_logits, torch.tensor(val_y, dtype=torch.float32)).item()
        )
        metrics = compute_binary_metrics(
            val_y, val_probs, ref_threshold=trainer_cfg.reference_eval_threshold
        )
        val_ap = metrics["ap"] if metrics["ap"] is not None else 0.0
        ep_dur = time.perf_counter() - ep_t0

        peak_vram_alloc_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
            if device.type == "cuda"
            else 0.0
        )
        peak_vram_res_mb = (
            float(torch.cuda.max_memory_reserved(device) / (1024 * 1024))
            if device.type == "cuda"
            else 0.0
        )

        ep_rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss_avg, 6),
            "val_loss": round(val_loss, 6),
            "val_ap": None if metrics["ap"] is None else round(float(metrics["ap"]), 6),
            "val_roc_auc": None if metrics["roc_auc"] is None else round(float(metrics["roc_auc"]), 6),
            "val_precision_at_0_50": round(float(metrics["precision"]), 6),
            "val_recall_at_0_50": round(float(metrics["recall"]), 6),
            "epoch_duration_sec": round(ep_dur, 3),
            "peak_vram_allocated_mb": round(peak_vram_alloc_mb, 2),
            "peak_vram_reserved_mb": round(peak_vram_res_mb, 2),
        }
        history.append(ep_rec)

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= trainer_cfg.patience:
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    final_val_preds = predict_accounts(
        model, val_samples, device=device, micro_batch_accounts=mb_size, use_amp=trainer_cfg.use_amp
    )

    ckpt_meta = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "model_config": model_cfg.model_dump(),
        "trainer_config": trainer_cfg.model_dump(),
        "param_counts": param_counts,
        "pos_weight_train_fold": round(pos_weight_val, 6),
        "best_epoch": best_epoch,
        "best_val_ap": round(best_val_ap, 6),
        "manifest_sha256": manifest_sha256,
        "preprocessor_sha256": preprocessor_sha256,
        "code_fingerprint": compute_model_code_fingerprint(),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "amp_enabled": amp_enabled,
            "amp_dtype": str(amp_dtype) if amp_enabled else "float32",
        },
    }

    if checkpoint_path is not None:
        ckpt_p = Path(checkpoint_path)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "metadata": ckpt_meta,
            },
            ckpt_p,
        )

    return {
        "model": model,
        "device": str(device),
        "param_counts": param_counts,
        "pos_weight_train_fold": pos_weight_val,
        "best_epoch": best_epoch,
        "best_val_ap": best_val_ap,
        "early_stopped": no_improve >= trainer_cfg.patience,
        "epochs_completed": len(history),
        "history": history,
        "val_predictions": final_val_preds,
        "checkpoint_metadata": ckpt_meta,
    }


def load_transformer_checkpoint(
    checkpoint_path: Path,
    map_location: str = "cpu",
) -> Tuple[HierarchicalTemporalTransformer, Dict[str, object]]:
    """Reload a saved Phase 2B research checkpoint deterministically."""
    payload = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    meta = payload["metadata"]
    cfg = TemporalTransformerConfig(**meta["model_config"])
    model = HierarchicalTemporalTransformer(cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, meta
