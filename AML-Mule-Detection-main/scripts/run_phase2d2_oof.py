"""
scripts/run_phase2d2_oof.py
Resumable Five-Fold Hierarchical Temporal Transformer OOF Trainer & Strict Evaluator.

Strict Phase 2D2 Governance:
- Reads canonical compressed shards from `data/temporal_sequences_v1/` (never duplicates data).
- Fits/loads fold-isolated `FoldLocalEventPreprocessor` (outer training folds only).
- Trains strictly with account-level BCEWithLogitsLoss & outer-train-only `pos_weight`.
- Uses fixed predeclared training schedule (`epochs=6`, `micro_batch_accounts=8`, `grad_accum=1`,
  `lr=3e-4`, `weight_decay=1e-2`, `dropout=0.15`) so outer validation never influences
  early stopping or hyperparameters; outer validation fold runs inference ONLY ONCE at completion.
- Supports single-fold execution (`--fold k`), crash-safe per-epoch checkpointing & resume,
  pre-fold free VRAM & RAM checks, deterministic checkpoint reload audit, and strict OOF
  comparison against the reconciled 5-fold GBDT OOF predictions (`--evaluate-oof`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.temporal.evaluation_protocol import (
    align_predictions_by_account_id,
    evaluate_predictions_cohort,
)
from src.ml.temporal.event_encoder import FoldLocalEventPreprocessor
from src.ml.temporal.event_schema import EVENT_SCHEMA_VERSION
from src.ml.temporal.fold_manifest import FoldManifest, build_canonical_fold_manifest
from src.ml.temporal.pytorch_shard_loader import iter_shard_microbatches
from src.ml.temporal.sequence_shards import (
    _replace_with_retry,
    measure_process_rss_mb,
    open_and_verify_sequence_store,
)
from src.ml.temporal.temporal_trainer import (
    _pack_microbatch,
    compute_binary_metrics,
    compute_model_code_fingerprint,
    load_transformer_checkpoint,
)
from src.ml.temporal.transformer_model import (
    HierarchicalTemporalTransformer,
    TemporalTransformerConfig,
)


EXPECTED_MANIFEST_SHA256 = "65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554"
DEFAULT_STORE_DIR = ROOT_DIR / "data" / "temporal_sequences_v1"
DEFAULT_OOF_DIR = ROOT_DIR / "output" / "temporal_transformer_oof_v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _replace_with_retry(tmp, path)


def _atomic_torch_save(payload: Dict[str, object], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    _replace_with_retry(tmp, path)
    return _sha256_file(path)


def _query_free_vram_mb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_val_stream(
    model: HierarchicalTemporalTransformer,
    store_dir: Path,
    eval_fold: int,
    preprocessor: FoldLocalEventPreprocessor,
    manifest: FoldManifest,
    device: torch.device,
    micro_batch_accounts: int,
    use_amp: bool,
) -> pd.DataFrame:
    """Deterministic single-pass streaming inference strictly over outer `eval_fold`."""
    was_training = model.training
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    rows: List[Dict[str, object]] = []
    with torch.no_grad():
        for batch in iter_shard_microbatches(
            store_dir=store_dir,
            eval_fold=eval_fold,
            role="val",
            preprocessor=preprocessor,
            manifest=manifest,
            micro_batch_accounts=micro_batch_accounts,
            shuffle_shards=False,
            verify_hashes=False,
        ):
            num_t, cat_t, msk_t, meta_t, counts, _ = _pack_microbatch(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, _, _ = model.forward_accounts(num_t, cat_t, msk_t, meta_t, counts)
            logits_f = logits.float().cpu().numpy().tolist()
            probs_f = torch.sigmoid(logits.float()).cpu().numpy().tolist()
            for sample, l_v, p_v in zip(batch, logits_f, probs_f):
                rows.append(
                    {
                        "account_id": sample.account_id,
                        "customer_id": sample.customer_id,
                        "fold_id": eval_fold,
                        "label": int(sample.label),
                        "num_chunks": int(sample.numeric_chunks.shape[0]),
                        "temporal_transformer_logit": float(l_v),
                        "temporal_transformer_score": float(p_v),
                        "model_version": model.cfg.model_version,
                        "feature_schema_version": EVENT_SCHEMA_VERSION,
                        "fold_manifest_hash": manifest.manifest_sha256,
                        "score_disclaimer": "Uncalibrated research sequence score; do not promote without separate calibration.",
                    }
                )
    if was_training:
        model.train()
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("account_id").reset_index(drop=True)
    return df


def train_and_evaluate_outer_fold(
    eval_fold: int,
    store_dir: Path,
    oof_dir: Path,
    manifest: FoldManifest,
    epochs: int = 6,
    micro_batch_accounts: int = 8,
    grad_accum_steps: int = 1,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.15,
    max_pos_weight: float = 10.0,
    seed: int = 42,
    use_amp: bool = True,
    min_free_vram_mb: float = 1024.0,
    max_train_rss_mb: float = 3584.0,
    force: bool = False,
) -> Dict[str, object]:
    """
    Train & evaluate one outer fold (`eval_fold in 1..5`) cleanly from compressed shards,
    supporting atomic epoch-level checkpoint/resume without inspecting outer val during training.
    """
    fold_dir = oof_dir / f"fold_{eval_fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = fold_dir / "manifest.json"
    val_pred_p = fold_dir / "validation_predictions.parquet"
    ckpt_best_p = fold_dir / "checkpoint_best.pt"
    ckpt_last_p = fold_dir / "checkpoint_last.pt"
    state_p = fold_dir / "fold_state.json"

    if (not force) and manifest_p.exists() and val_pred_p.exists() and ckpt_best_p.exists():
        m_exist = json.loads(manifest_p.read_text(encoding="utf-8"))
        if _sha256_file(ckpt_best_p) == m_exist.get("checkpoint_sha256"):
            print(f"[Fold {eval_fold}] Already completed & hash-verified; skipping.", flush=True)
            return m_exist

    store_meta = open_and_verify_sequence_store(store_dir, verify_hashes=False)
    prep_src = store_dir / "fold_preprocessors" / f"preprocessor_fold_{eval_fold}.json"
    if not prep_src.exists():
        raise FileNotFoundError(f"Missing fold {eval_fold} preprocessor: {prep_src}")
    prep_text = prep_src.read_text(encoding="utf-8")
    prep = FoldLocalEventPreprocessor.from_dict(json.loads(prep_text))
    (fold_dir / "preprocessor.json").write_text(prep_text, encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        free_vram = _query_free_vram_mb()
        if free_vram is not None and free_vram < min_free_vram_mb:
            raise RuntimeError(
                f"Insufficient free GPU VRAM before Fold {eval_fold}: {free_vram:.1f} MiB < {min_free_vram_mb:.1f} MiB"
            )

    vocab_sizes = {col: len(vocab) for col, vocab in prep.vocabs.items()}
    model_cfg = TemporalTransformerConfig(
        numeric_dim=int(prep.spec.numeric_dim),
        categorical_cols=list(prep.spec.core_categorical_cols)
        + (list(prep.spec.enrichment_categorical_cols) if prep.include_enrichment else []),
        vocab_sizes=vocab_sizes,
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=256,
        dropout=dropout,
        max_seq_len=int(store_meta["windowing"]["max_seq_len"]),
        chunk_microbatch_size=16,
        use_grad_checkpointing=False,
    )
    trainer_cfg = {
        "eval_fold": eval_fold,
        "epochs": epochs,
        "micro_batch_accounts": micro_batch_accounts,
        "grad_accum_steps": grad_accum_steps,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_grad_norm": 1.0,
        "max_pos_weight": max_pos_weight,
        "seed": seed + eval_fold,
        "use_amp": bool(use_amp and device.type == "cuda"),
        "early_stopping_rule": "fixed_schedule_outer_train_only",
    }
    _atomic_write_json(
        fold_dir / "config.json",
        {"model_config": model_cfg.model_dump(), "trainer_config": trainer_cfg},
    )

    # Outer training-only pos_weight
    train_accts = manifest.train_accounts_for_eval_fold(eval_fold)
    n_pos = sum(1 for a in train_accts if manifest.label_for(a) == 1)
    n_neg = len(train_accts) - n_pos
    pos_weight_val = float(min(max(n_neg / max(n_pos, 1), 1.0), max_pos_weight))

    _seed_everything(int(trainer_cfg["seed"]))
    model = HierarchicalTemporalTransformer(model_cfg).to(device)
    param_counts = model.count_parameters()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.1
    )
    amp_enabled = bool(trainer_cfg["use_amp"])
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    start_epoch = 1
    epoch_history: List[Dict[str, object]] = []
    if (not force) and state_p.exists() and ckpt_last_p.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        if _sha256_file(ckpt_last_p) == st.get("ckpt_last_sha256"):
            resume_blob = torch.load(ckpt_last_p, map_location=device, weights_only=False)
            model.load_state_dict(resume_blob["model_state_dict"])
            optimizer.load_state_dict(resume_blob["optimizer_state_dict"])
            scheduler.load_state_dict(resume_blob["scheduler_state_dict"])
            start_epoch = int(st["last_completed_epoch"]) + 1
            epoch_history = list(st.get("epoch_history", []))
            print(f"[Fold {eval_fold}] Resuming from epoch {start_epoch}/{epochs}", flush=True)
        else:
            raise RuntimeError(f"Fold {eval_fold} resume checkpoint hash mismatch; aborting.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    peak_rss_mb = measure_process_rss_mb()
    t_fold0 = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_loss_sum = 0.0
        train_accts_seen = 0
        grad_norms: List[float] = []
        tr_probs_ep: List[float] = []
        tr_y_ep: List[int] = []
        micro_idx = 0

        for batch in iter_shard_microbatches(
            store_dir=store_dir,
            eval_fold=eval_fold,
            role="train",
            preprocessor=prep,
            manifest=manifest,
            micro_batch_accounts=micro_batch_accounts,
            shuffle_shards=True,
            seed=int(trainer_cfg["seed"]) + epoch,
            verify_hashes=False,
        ):
            num_t, cat_t, msk_t, meta_t, counts, labels_t = _pack_microbatch(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, _, _ = model.forward_accounts(num_t, cat_t, msk_t, meta_t, counts)
                loss = criterion(logits.float(), labels_t)
            (loss / max(1, grad_accum_steps)).backward()

            with torch.no_grad():
                train_loss_sum += float(loss.detach().item()) * len(batch)
                train_accts_seen += len(batch)
                tr_probs_ep.extend(torch.sigmoid(logits.detach().float()).cpu().numpy().tolist())
                tr_y_ep.extend([s.label for s in batch])

            micro_idx += 1
            if micro_idx % max(1, grad_accum_steps) == 0:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                grad_norms.append(gn)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if micro_idx % max(1, grad_accum_steps) != 0:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            grad_norms.append(gn)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        tr_metrics = compute_binary_metrics(tr_y_ep, tr_probs_ep, ref_threshold=0.50)
        ep_dur = time.perf_counter() - t_ep0
        pk_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
        rss_now = measure_process_rss_mb()
        peak_rss_mb = max(peak_rss_mb, rss_now)
        if rss_now > max_train_rss_mb:
            raise RuntimeError(f"Training RSS ({rss_now:.1f} MiB) exceeded max_train_rss_mb ({max_train_rss_mb:.1f})")

        ep_rec = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_loss": round(train_loss_sum / max(train_accts_seen, 1), 6),
            "train_ap": round(float(tr_metrics["ap"] or 0.0), 6),
            "train_roc_auc": round(float(tr_metrics["roc_auc"] or 0.0), 6),
            "mean_grad_norm": round(float(np.mean(grad_norms)), 4),
            "epoch_duration_sec": round(ep_dur, 3),
            "peak_vram_allocated_mb": round(pk_vram, 2),
            "rss_mb": round(rss_now, 2),
        }
        epoch_history.append(ep_rec)

        last_sha = _atomic_torch_save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
            },
            ckpt_last_p,
        )
        _atomic_write_json(
            state_p,
            {"last_completed_epoch": epoch, "ckpt_last_sha256": last_sha, "epoch_history": epoch_history},
        )
        print(
            f"[Fold {eval_fold} Ep {epoch}/{epochs}] loss={ep_rec['train_loss']:.4f} "
            f"tr_ap={ep_rec['train_ap']:.4f} tr_auc={ep_rec['train_roc_auc']:.4f} "
            f"dur={ep_rec['epoch_duration_sec']}s vram={ep_rec['peak_vram_allocated_mb']}MB",
            flush=True,
        )

    # Save final fold checkpoint & run strictly once outer-fold OOF inference + reload verification
    ckpt_meta = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "model_config": model_cfg.model_dump(),
        "trainer_config": trainer_cfg,
        "param_counts": param_counts,
        "pos_weight_train_fold": round(pos_weight_val, 6),
        "best_epoch": epochs,
        "manifest_sha256": manifest.manifest_sha256,
        "preprocessor_sha256": prep.artifact_sha256,
        "store_manifest_sha256": _sha256_file(store_dir / "manifest.json"),
        "code_fingerprint": compute_model_code_fingerprint(),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "amp_dtype": str(amp_dtype) if amp_enabled else "float32",
        },
    }
    best_sha = _atomic_torch_save({"model_state_dict": model.state_dict(), "metadata": ckpt_meta}, ckpt_best_p)

    val_df = _predict_val_stream(
        model=model,
        store_dir=store_dir,
        eval_fold=eval_fold,
        preprocessor=prep,
        manifest=manifest,
        device=device,
        micro_batch_accounts=micro_batch_accounts,
        use_amp=amp_enabled,
    )
    reloaded, _ = load_transformer_checkpoint(ckpt_best_p, map_location=str(device))
    reloaded = reloaded.to(device)
    val_df_reload = _predict_val_stream(
        model=reloaded,
        store_dir=store_dir,
        eval_fold=eval_fold,
        preprocessor=prep,
        manifest=manifest,
        device=device,
        micro_batch_accounts=micro_batch_accounts,
        use_amp=amp_enabled,
    )
    reload_diff = float(
        np.max(
            np.abs(
                val_df["temporal_transformer_logit"].to_numpy()
                - val_df_reload["temporal_transformer_logit"].to_numpy()
            )
        )
    )
    val_tmp = val_pred_p.with_suffix(".parquet.tmp")
    val_df.to_parquet(val_tmp, index=False)
    _replace_with_retry(val_tmp, val_pred_p)

    fold_metrics = evaluate_predictions_cohort(
        y_true=val_df["label"].to_numpy(),
        y_score=val_df["temporal_transformer_score"].to_numpy(),
        fold_ids=val_df["fold_id"].to_numpy(),
        operating_thresholds=(0.46, 0.50),
        is_calibrated_probability=False,
    )
    _atomic_write_json(fold_dir / "training_log.json", {"epoch_history": epoch_history, "val_metrics": fold_metrics})

    fold_manifest = {
        "eval_fold": eval_fold,
        "status": "COMPLETED",
        "train_accounts": len(train_accts),
        "val_accounts": int(len(val_df)),
        "val_positives": int(val_df["label"].sum()),
        "checkpoint_sha256": best_sha,
        "preprocessor_sha256": prep.artifact_sha256,
        "fold_manifest_sha256": manifest.manifest_sha256,
        "store_manifest_sha256": ckpt_meta["store_manifest_sha256"],
        "code_fingerprint": ckpt_meta["code_fingerprint"],
        "checkpoint_reload_max_abs_logit_diff": reload_diff,
        "fold_duration_sec": round(time.perf_counter() - t_fold0, 2),
        "peak_vram_allocated_mb": max((h["peak_vram_allocated_mb"] for h in epoch_history), default=0.0),
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "val_metrics": fold_metrics,
        "runtime": ckpt_meta["runtime"],
    }
    _atomic_write_json(manifest_p, fold_manifest)
    return fold_manifest


def aggregate_strict_oof_and_compare_gbdt(
    oof_dir: Path,
    manifest: FoldManifest,
    gbdt_oof_parquet: Optional[Path] = None,
) -> Dict[str, object]:
    """
    Assemble strict 5-fold OOF predictions (requiring all 5 completed folds cleanly),
    enforce 96,091 unique accounts without duplicates or omissions, and align against
    strict 5-fold GBDT OOF predictions by `account_id`.
    """
    fold_dfs: List[pd.DataFrame] = []
    fold_manifests: Dict[str, object] = {}
    for k in range(1, 6):
        f_dir = oof_dir / f"fold_{k}"
        vp = f_dir / "validation_predictions.parquet"
        mp = f_dir / "manifest.json"
        if not (vp.exists() and mp.exists()):
            raise RuntimeError(f"Cannot finalize 5-fold OOF: missing completed outputs for fold_{k}")
        fold_dfs.append(pd.read_parquet(vp))
        fold_manifests[f"fold_{k}"] = json.loads(mp.read_text(encoding="utf-8"))

    oof_df = pd.concat(fold_dfs, ignore_index=True).sort_values("account_id").reset_index(drop=True)
    expected_ids = set(manifest.train_accounts_for_eval_fold(0))
    if len(oof_df) != len(expected_ids) or set(oof_df["account_id"].astype(str)) != expected_ids:
        raise AssertionError(f"OOF cohort mismatch: rows={len(oof_df)}, expected={len(expected_ids)}")
    if oof_df["account_id"].duplicated().any():
        raise AssertionError("Duplicate account_id detected in OOF predictions")

    oof_path = oof_dir / "oof_predictions.parquet"
    oof_df.to_parquet(oof_path, index=False)

    tf_eval = evaluate_predictions_cohort(
        y_true=oof_df["label"].to_numpy(),
        y_score=oof_df["temporal_transformer_score"].to_numpy(),
        fold_ids=oof_df["fold_id"].to_numpy(),
        operating_thresholds=(0.46, 0.50),
        is_calibrated_probability=False,
    )

    gbdt_eval = None
    if gbdt_oof_parquet is not None and gbdt_oof_parquet.exists():
        g_df = pd.read_parquet(gbdt_oof_parquet)
        ref = oof_df[["account_id", "label", "fold_id"]].rename(columns={"label": "is_mule"})
        aligned = align_predictions_by_account_id(
            ref,
            {
                "transformer": (oof_df, "temporal_transformer_score"),
                "gbdt_strict_oof": (g_df, "strict_gbdt_oof_score"),
            },
        )
        gbdt_eval = evaluate_predictions_cohort(
            y_true=aligned["is_mule"].to_numpy(),
            y_score=aligned["score_gbdt_strict_oof"].to_numpy(),
            fold_ids=aligned["fold_id"].to_numpy(),
            operating_thresholds=(0.46, 0.50),
            is_calibrated_probability=True,
        )

    summary = {
        "status": "ALL_5_FOLDS_COMPLETE",
        "total_oof_accounts": int(len(oof_df)),
        "transformer_oof_evaluation": tf_eval,
        "strict_gbdt_oof_comparison": gbdt_eval,
        "fold_summaries": fold_manifests,
    }
    _atomic_write_json(oof_dir / "evaluation_summary.json", summary)
    _atomic_write_json(
        oof_dir / "run_manifest.json",
        {
            "oof_parquet_sha256": _sha256_file(oof_path),
            "fold_manifest_sha256": manifest.manifest_sha256,
            "completed_folds": [1, 2, 3, 4, 5],
        },
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run resumable 5-fold Phase 2D2 OOF training & evaluation.")
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE_DIR)
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR)
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5], default=None)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--evaluate-oof", action="store_true")
    parser.add_argument("--gbdt-oof-parquet", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--micro-batch-accounts", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = build_canonical_fold_manifest(ROOT_DIR)
    if manifest.manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Fold manifest hash mismatch: {manifest.manifest_sha256}")

    if args.fold is not None:
        res = train_and_evaluate_outer_fold(
            eval_fold=args.fold,
            store_dir=args.store_dir,
            oof_dir=args.oof_dir,
            manifest=manifest,
            epochs=args.epochs,
            micro_batch_accounts=args.micro_batch_accounts,
            grad_accum_steps=args.grad_accum_steps,
            force=args.force,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif args.all_folds:
        for k in range(1, 6):
            train_and_evaluate_outer_fold(
                eval_fold=k,
                store_dir=args.store_dir,
                oof_dir=args.oof_dir,
                manifest=manifest,
                epochs=args.epochs,
                micro_batch_accounts=args.micro_batch_accounts,
                grad_accum_steps=args.grad_accum_steps,
                force=args.force,
            )

    if args.evaluate_oof:
        summary = aggregate_strict_oof_and_compare_gbdt(
            oof_dir=args.oof_dir,
            manifest=manifest,
            gbdt_oof_parquet=args.gbdt_oof_parquet,
        )
        print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
