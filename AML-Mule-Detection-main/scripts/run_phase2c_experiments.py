"""
scripts/run_phase2c_experiments.py
Controlled Phase 2C Large-Cohort & One-Variable-at-a-Time Stabilization Runner.

Strict Phase 2C Guarantees:
- Never overwrites Phase 2B pilot outputs (`output/temporal_transformer_v0/`).
- Never touches `test_accounts` or any of the 11 protected model/serving/feature artifacts.
- Excludes the 32 Phase 2B exploratory validation accounts from the fresh Fold-1
  validation slice (`256` accounts) so exploratory observations are cleanly separated.
- Selects Stage F hyperparameters strictly via inner validation (Fold 2 held out inside
  Folds 2..5 training accounts) before any fresh Fold-1 evaluation.
- Stores full Stage I reproducibility metadata under `output/temporal_transformer_experiments/`.
"""
from __future__ import annotations

import torch
import argparse
import hashlib
import json
import math
import pickle
import platform
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.temporal import (
    EVENT_SCHEMA_VERSION,
    FoldLocalEventPreprocessor,
    WindowingStrategy,
    build_account_sequences_from_source,
    build_canonical_fold_manifest,
    encode_windowed_dataset,
)
from src.ml.temporal.temporal_baseline import TemporalStatisticalBaseline
from src.ml.temporal.temporal_trainer import (
    AccountTensorSample,
    TemporalTrainerConfig,
    _pack_microbatch,
    compute_binary_metrics,
    compute_model_code_fingerprint,
    load_transformer_checkpoint,
    predict_accounts,
    prepare_account_samples,
    split_samples_for_eval_fold,
)
from src.ml.temporal.transformer_model import (
    HierarchicalTemporalTransformer,
    TemporalTransformerConfig,
)


EXPECTED_MANIFEST_SHA256 = "65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554"
EXPERIMENTS_ROOT = ROOT_DIR / "output" / "temporal_transformer_experiments"
PILOT_VAL_PARQUET = ROOT_DIR / "output" / "temporal_transformer_v0" / "val_predictions.parquet"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def select_unbiased_cohort_1024(
    manifest,
    excluded_val_accounts: Set[str],
    eval_fold: int = 1,
    n_train_target: int = 768,
    n_val_target: int = 256,
    target_pos_rate: float = 0.125,
    seed: int = 2026,
) -> Dict[str, List[str]]:
    """
    Deterministically select a customer-grouped stratified 1,024-account cohort
    (768 train across Folds 2..5, 256 fresh val on Fold 1) without forced anchor bias.
    """
    rng = random.Random(seed)
    cust_to_accts: Dict[str, List[str]] = {}
    for aid, rec in manifest.records_by_account.items():
        if rec.split == "train":
            cust_to_accts.setdefault(rec.customer_id, []).append(aid)

    def _fill_split(
        is_val: bool,
        n_pos_goal: int,
        n_neg_goal: int,
    ) -> List[str]:
        picked: List[str] = []
        seen: Set[str] = set()
        pos_pool = sorted(
            aid
            for aid, r in manifest.records_by_account.items()
            if r.split == "train"
            and ((r.fold_id == eval_fold) if is_val else (r.fold_id != eval_fold))
            and r.is_mule == 1
            and (aid not in excluded_val_accounts if is_val else True)
        )
        neg_pool = sorted(
            aid
            for aid, r in manifest.records_by_account.items()
            if r.split == "train"
            and ((r.fold_id == eval_fold) if is_val else (r.fold_id != eval_fold))
            and r.is_mule == 0
            and (aid not in excluded_val_accounts if is_val else True)
        )
        rng.shuffle(pos_pool)
        rng.shuffle(neg_pool)

        pos_cnt, neg_cnt = 0, 0

        def _add_cust(aid: str) -> None:
            nonlocal pos_cnt, neg_cnt
            rec = manifest.get_account(aid)
            if rec is None:
                return
            siblings = sorted(cust_to_accts.get(rec.customer_id, [aid]))
            if is_val and any(s in excluded_val_accounts for s in siblings):
                return
            for sib in siblings:
                if sib not in seen:
                    seen.add(sib)
                    picked.append(sib)
                    sr = manifest.get_account(sib)
                    if sr and sr.is_mule == 1:
                        pos_cnt += 1
                    else:
                        neg_cnt += 1

        for aid in pos_pool:
            if pos_cnt >= n_pos_goal:
                break
            _add_cust(aid)
        for aid in neg_pool:
            if neg_cnt >= n_neg_goal:
                break
            _add_cust(aid)
        return sorted(picked)

    n_tr_pos = int(round(n_train_target * target_pos_rate))
    n_tr_neg = n_train_target - n_tr_pos
    n_va_pos = int(round(n_val_target * target_pos_rate))
    n_va_neg = n_val_target - n_va_pos

    tr_accts = _fill_split(False, n_tr_pos, n_tr_neg)
    va_accts = _fill_split(True, n_va_pos, n_va_neg)

    tr_custs = {manifest.get_account(a).customer_id for a in tr_accts}
    va_custs = {manifest.get_account(a).customer_id for a in va_accts}
    if tr_custs & va_custs:
        raise AssertionError("Customer overlap detected in cohort selection.")
    if set(va_accts) & excluded_val_accounts:
        raise AssertionError("Excluded exploratory Phase 2B validation accounts leaked into fresh val cohort.")

    return {"train_accounts": tr_accts, "val_accounts": va_accts, "all_accounts": sorted(tr_accts + va_accts)}


def prepare_cohort_cache(cache_dir: Path, seed: int = 2026) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    seq_cache_path = cache_dir / "sequences_1024.pkl"
    meta_path = cache_dir / "cohort_1024_manifest.json"
    if seq_cache_path.exists() and meta_path.exists():
        return meta_path

    manifest = build_canonical_fold_manifest(ROOT_DIR)
    if manifest.manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Manifest hash mismatch: {manifest.manifest_sha256}")

    excl_val: Set[str] = set()
    if PILOT_VAL_PARQUET.exists():
        excl_val = set(pd.read_parquet(PILOT_VAL_PARQUET, columns=["account_id"])["account_id"].astype(str))

    cohort = select_unbiased_cohort_1024(
        manifest=manifest,
        excluded_val_accounts=excl_val,
        eval_fold=1,
        n_train_target=768,
        n_val_target=256,
        target_pos_rate=0.125,
        seed=seed,
    )
    all_accts = cohort["all_accounts"]

    dim_df = pd.read_parquet(
        ROOT_DIR / "data" / "serving" / "account_dimension.parquet",
        columns=["account_id", "account_opening_date"],
    )
    dim_sub = dim_df[dim_df["account_id"].isin(all_accts)]
    opening_dates = dict(zip(dim_sub["account_id"].astype(str), dim_sub["account_opening_date"].astype(str)))

    tracemalloc.start()
    t0 = time.perf_counter()
    sequences = build_account_sequences_from_source(
        account_ids=all_accts,
        opening_dates=opening_dates,
        include_enrichment=True,
    )
    load_sec = time.perf_counter() - t0
    _, peak_heap = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    failed = sorted({p for s in sequences.values() for p in s.coverage.failed_partitions})
    if failed:
        raise RuntimeError(f"Failed partitions during 1024 cohort load: {failed}")

    with open(seq_cache_path, "wb") as f:
        pickle.dump(sequences, f, protocol=pickle.HIGHEST_PROTOCOL)

    fold_dist = {}
    for aid in all_accts:
        r = manifest.get_account(aid)
        fold_dist[str(r.fold_id)] = fold_dist.get(str(r.fold_id), 0) + 1

    meta_payload = {
        "cohort_id": "phase2c_unbiased_1024_v1",
        "manifest_sha256": manifest.manifest_sha256,
        "seed": seed,
        "excluded_exploratory_val_count": len(excl_val),
        "total_accounts": len(all_accts),
        "train_accounts": cohort["train_accounts"],
        "val_accounts": cohort["val_accounts"],
        "train_count": len(cohort["train_accounts"]),
        "train_positives": sum(1 for a in cohort["train_accounts"] if manifest.label_for(a) == 1),
        "val_count": len(cohort["val_accounts"]),
        "val_positives": sum(1 for a in cohort["val_accounts"] if manifest.label_for(a) == 1),
        "fold_distribution": dict(sorted(fold_dist.items())),
        "total_events_retained": sum(sequences[a].coverage.events_retained for a in all_accts),
        "data_load_sec": round(load_sec, 3),
        "peak_load_heap_mb": round(peak_heap / (1024 * 1024), 2),
        "seq_cache_bytes": seq_cache_path.stat().st_size,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    return meta_path


def run_single_experiment(
    exp_id: str,
    sequences: Dict,
    manifest,
    train_ids: List[str],
    val_ids: List[str],
    eval_fold: int,
    model_cfg_kwargs: Dict[str, object],
    trainer_cfg: TemporalTrainerConfig,
    warmup_epochs: int = 0,
    gbdt_oof_map: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    out_dir = EXPERIMENTS_ROOT / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    subset_seqs = {aid: sequences[aid] for aid in (train_ids + val_ids)}
    preprocessor = FoldLocalEventPreprocessor(
        fold_id=eval_fold,
        include_enrichment=True,
        include_fourier_time=True,
    ).fit([sequences[aid].event_df for aid in train_ids])

    encoded = encode_windowed_dataset(
        sequences_by_account=subset_seqs,
        manifest=manifest,
        preprocessor=preprocessor,
        strategy=WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
        max_seq_len=256,
        stride=192,
    )
    all_samples, _ = prepare_account_samples(encoded, manifest)
    train_s = [s for s in all_samples if s.account_id in set(train_ids)]
    val_s = [s for s in all_samples if s.account_id in set(val_ids)]
    if {s.customer_id for s in train_s} & {s.customer_id for s in val_s}:
        raise AssertionError(f"Customer overlap in {exp_id}")

    vocab_sizes = {col: len(vocab) for col, vocab in preprocessor.vocabs.items()}
    model_cfg = TemporalTransformerConfig(
        numeric_dim=int(encoded.numeric_tensor.shape[2]),
        categorical_cols=list(preprocessor.spec.core_categorical_cols)
        + list(preprocessor.spec.enrichment_categorical_cols),
        vocab_sizes=vocab_sizes,
        **model_cfg_kwargs,
    )

    random.seed(trainer_cfg.seed)
    np.random.seed(trainer_cfg.seed)
    torch.manual_seed(trainer_cfg.seed)
    torch.cuda.manual_seed_all(trainer_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_pos = sum(1 for s in train_s if s.label == 1)
    n_neg = sum(1 for s in train_s if s.label == 0)
    pos_weight_val = float(min(max(n_neg / max(n_pos, 1), 1.0), trainer_cfg.max_pos_weight))

    model = HierarchicalTemporalTransformer(model_cfg).to(device)
    param_counts = model.count_parameters()
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], device=device, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trainer_cfg.learning_rate,
        weight_decay=trainer_cfg.weight_decay,
    )

    def lr_lambda(ep_idx: int) -> float:
        # ep_idx: 0-based inside step
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        remain = max(1, trainer_cfg.epochs - warmup_epochs)
        prog = min(1.0, float(max(0, ep_idx - warmup_epochs)) / float(remain))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    amp_enabled = bool(trainer_cfg.use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rng = random.Random(trainer_cfg.seed)
    mb_size = max(1, int(trainer_cfg.micro_batch_accounts))
    accum_steps = max(1, int(trainer_cfg.grad_accum_steps))

    best_val_ap = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: List[Dict[str, object]] = []

    for epoch in range(1, trainer_cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        order = list(range(len(train_s)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_seen = 0
        step_grad_norms: List[float] = []
        micro_idx = 0

        for mb_pos in range(0, len(order), mb_size):
            sub = [train_s[i] for i in order[mb_pos : mb_pos + mb_size]]
            num_t, cat_t, msk_t, meta_t, counts, labels_t = _pack_microbatch(sub, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, _, _ = model.forward_accounts(num_t, cat_t, msk_t, meta_t, counts)
                loss = criterion(logits.float(), labels_t)
            (loss / accum_steps).backward()
            train_loss_sum += float(loss.detach().item()) * len(sub)
            train_seen += len(sub)
            micro_idx += 1
            if (micro_idx % accum_steps == 0) or ((mb_pos + mb_size) >= len(order)):
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), trainer_cfg.max_grad_norm))
                step_grad_norms.append(gn)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        model.eval()
        tr_preds = predict_accounts(model, train_s, device=device, micro_batch_accounts=mb_size, use_amp=trainer_cfg.use_amp)
        va_preds = predict_accounts(model, val_s, device=device, micro_batch_accounts=mb_size, use_amp=trainer_cfg.use_amp)

        tr_m = compute_binary_metrics([s.label for s in train_s], [tr_preds[s.account_id]["score_sigmoid"] for s in train_s])
        va_m = compute_binary_metrics([s.label for s in val_s], [va_preds[s.account_id]["score_sigmoid"] for s in val_s])
        va_logits = np.array([va_preds[s.account_id]["logit"] for s in val_s], dtype=np.float64)
        va_loss = float(
            torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val]))(
                torch.tensor(va_logits, dtype=torch.float32),
                torch.tensor([s.label for s in val_s], dtype=torch.float32),
            ).item()
        )
        ep_dur = time.perf_counter() - ep_t0
        pk_alloc = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
        va_ap = float(va_m["ap"] or 0.0)

        history.append(
            {
                "epoch": epoch,
                "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                "train_loss": round(train_loss_sum / max(train_seen, 1), 6),
                "val_loss": round(va_loss, 6),
                "train_ap": round(float(tr_m["ap"] or 0.0), 6),
                "train_roc_auc": round(float(tr_m["roc_auc"] or 0.0), 6),
                "val_ap": round(va_ap, 6),
                "val_roc_auc": round(float(va_m["roc_auc"] or 0.0), 6),
                "val_logit_mean": round(float(va_logits.mean()), 5),
                "val_logit_std": round(float(va_logits.std()), 5),
                "mean_grad_norm": round(float(np.mean(step_grad_norms)), 4),
                "epoch_duration_sec": round(ep_dur, 3),
                "peak_vram_allocated_mb": round(pk_alloc, 2),
            }
        )
        if va_ap > best_val_ap:
            best_val_ap = va_ap
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= trainer_cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_val_preds = predict_accounts(model, val_s, device=device, micro_batch_accounts=mb_size, use_amp=trainer_cfg.use_amp)

    ckpt_path = out_dir / "checkpoint_best.pt"
    ckpt_meta = {
        "exp_id": exp_id,
        "schema_version": EVENT_SCHEMA_VERSION,
        "model_config": model_cfg.model_dump(),
        "trainer_config": trainer_cfg.model_dump(),
        "warmup_epochs": warmup_epochs,
        "param_counts": param_counts,
        "pos_weight_train_fold": round(pos_weight_val, 6),
        "best_epoch": best_epoch,
        "best_val_ap": round(best_val_ap, 6),
        "manifest_sha256": manifest.manifest_sha256,
        "preprocessor_sha256": preprocessor.artifact_sha256,
        "dataset_sha256": encoded.dataset_sha256,
        "code_fingerprint": compute_model_code_fingerprint(),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "amp_dtype": str(amp_dtype) if amp_enabled else "float32",
        },
    }
    torch.save({"model_state_dict": model.state_dict(), "metadata": ckpt_meta}, ckpt_path)
    ckpt_sha = _sha256_file(ckpt_path)

    # Reload verification
    reloaded, _ = load_transformer_checkpoint(ckpt_path, map_location="cuda")
    reloaded = reloaded.to(device)
    reloaded_preds = predict_accounts(reloaded, val_s, device=device, micro_batch_accounts=mb_size, use_amp=trainer_cfg.use_amp)
    reload_diff = max(abs(float(final_val_preds[s.account_id]["logit"]) - float(reloaded_preds[s.account_id]["logit"])) for s in val_s)

    # Statistical baseline on EXACT same train/val splits
    y_tr = [s.label for s in train_s]
    y_va = [s.label for s in val_s]
    stat_b = TemporalStatisticalBaseline(random_state=trainer_cfg.seed).fit([sequences[s.account_id] for s in train_s], y_tr)
    stat_va_probs = stat_b.predict_proba([sequences[s.account_id] for s in val_s])
    stat_m = compute_binary_metrics(y_va, stat_va_probs)

    tf_va_probs = [float(final_val_preds[s.account_id]["score_sigmoid"]) for s in val_s]
    tf_m = compute_binary_metrics(y_va, tf_va_probs)

    # GBDT comparison ONLY when strict OOF map is provided for eval_fold=1
    gbdt_m = None
    if gbdt_oof_map is not None:
        gbdt_probs = [float(gbdt_oof_map[s.account_id]) for s in val_s]
        gbdt_m = compute_binary_metrics(y_va, gbdt_probs)

    preprocessor.save_json(out_dir / f"preprocessor_fold_{eval_fold}.json")
    (out_dir / "model_config.json").write_text(json.dumps(model_cfg.model_dump(), indent=2) + "\n", encoding="utf-8")

    rows = []
    for idx, s in enumerate(val_s):
        row = {
            "account_id": s.account_id,
            "fold_id": eval_fold,
            "is_mule_ref": s.label,
            "num_chunks": int(s.numeric_chunks.shape[0]),
            "transformer_logit": float(final_val_preds[s.account_id]["logit"]),
            "transformer_score_sigmoid": float(final_val_preds[s.account_id]["score_sigmoid"]),
            "stat_baseline_score": float(stat_va_probs[idx]),
        }
        if gbdt_oof_map is not None:
            row["strict_gbdt_oof_score"] = float(gbdt_oof_map[s.account_id])
        rows.append(row)
    pd.DataFrame(rows).to_parquet(out_dir / "val_predictions.parquet", index=False)

    payload = {
        "exp_id": exp_id,
        "eval_fold": eval_fold,
        "manifest_sha256": manifest.manifest_sha256,
        "preprocessor_sha256": preprocessor.artifact_sha256,
        "dataset_sha256": encoded.dataset_sha256,
        "checkpoint_sha256": ckpt_sha,
        "code_fingerprint": ckpt_meta["code_fingerprint"],
        "runtime": ckpt_meta["runtime"],
        "param_counts": param_counts,
        "pos_weight_train_fold": pos_weight_val,
        "train_accounts": len(train_s),
        "train_positives": int(sum(y_tr)),
        "val_accounts": len(val_s),
        "val_positives": int(sum(y_va)),
        "val_prevalence": round(float(np.mean(y_va)), 5),
        "total_chunks": int(encoded.numeric_tensor.shape[0]),
        "best_epoch": best_epoch,
        "best_val_ap": best_val_ap,
        "checkpoint_reload_max_abs_logit_diff": float(reload_diff),
        "peak_gpu_vram_allocated_mb": max(h["peak_vram_allocated_mb"] for h in history),
        "transformer_metrics": tf_m,
        "statistical_baseline_metrics": stat_m,
        "strict_gbdt_oof_metrics": gbdt_m,
        "epoch_history": history,
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2C Stage E/F experiments.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-experiments", action="store_true")
    parser.add_argument("--gbdt-oof-parquet", type=Path, default=None)
    args = parser.parse_args()

    cache_dir = EXPERIMENTS_ROOT / "_cache"
    meta_path = prepare_cohort_cache(cache_dir=cache_dir, seed=2026)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"Prepared cohort cache: {meta['total_accounts']} accts, {meta['total_events_retained']} events, load={meta['data_load_sec']}s")
    if args.prepare_only and not args.run_experiments:
        return 0

    manifest = build_canonical_fold_manifest(ROOT_DIR)
    with open(cache_dir / "sequences_1024.pkl", "rb") as f:
        sequences = pickle.load(f)

    train_ids: List[str] = meta["train_accounts"]
    val_ids: List[str] = meta["val_accounts"]

    gbdt_map: Optional[Dict[str, float]] = None
    if args.gbdt_oof_parquet is not None and args.gbdt_oof_parquet.exists():
        gdf = pd.read_parquet(args.gbdt_oof_parquet)
        gbdt_map = dict(zip(gdf["account_id"].astype(str), gdf["strict_fold1_oof_score"].astype(float)))

    # Inner-validation split strictly inside Folds 2..5 training accounts (Fold 2 held out)
    inner_train_ids = [a for a in train_ids if manifest.get_account(a).fold_id != 2]
    inner_val_ids = [a for a in train_ids if manifest.get_account(a).fold_id == 2]

    base_model_kwargs = {
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 3,
        "d_ff": 256,
        "dropout": 0.15,
        "max_seq_len": 256,
        "chunk_microbatch_size": 16,
        "use_grad_checkpointing": False,
    }

    summary = {}

    # 1. Stage F Inner-Fold-2 Ablations (One Variable at a Time)
    inner_configs = [
        ("exp01_inner_baseline", dict(base_model_kwargs), TemporalTrainerConfig(seed=42, eval_fold=2, epochs=8, patience=4, learning_rate=3e-4, weight_decay=1e-2, micro_batch_accounts=2, grad_accum_steps=4, max_pos_weight=10.0), 0),
        ("exp02_inner_lr_1e4", dict(base_model_kwargs), TemporalTrainerConfig(seed=42, eval_fold=2, epochs=8, patience=4, learning_rate=1e-4, weight_decay=1e-2, micro_batch_accounts=2, grad_accum_steps=4, max_pos_weight=10.0), 1),
        ("exp03_inner_dropout_030", {**base_model_kwargs, "dropout": 0.30}, TemporalTrainerConfig(seed=42, eval_fold=2, epochs=8, patience=4, learning_rate=3e-4, weight_decay=1e-2, micro_batch_accounts=2, grad_accum_steps=4, max_pos_weight=10.0), 0),
        ("exp04_inner_grad_accum_1", dict(base_model_kwargs), TemporalTrainerConfig(seed=42, eval_fold=2, epochs=8, patience=4, learning_rate=3e-4, weight_decay=1e-2, micro_batch_accounts=2, grad_accum_steps=1, max_pos_weight=10.0), 0),
        ("exp05_inner_unweighted_bce", dict(base_model_kwargs), TemporalTrainerConfig(seed=42, eval_fold=2, epochs=8, patience=4, learning_rate=3e-4, weight_decay=1e-2, micro_batch_accounts=2, grad_accum_steps=4, max_pos_weight=1.0), 0),
    ]

    best_inner_id = "exp01_inner_baseline"
    best_inner_ap = -1.0
    for eid, mkw, tcfg, warm in inner_configs:
        res = run_single_experiment(
            exp_id=eid,
            sequences=sequences,
            manifest=manifest,
            train_ids=inner_train_ids,
            val_ids=inner_val_ids,
            eval_fold=2,
            model_cfg_kwargs=mkw,
            trainer_cfg=tcfg,
            warmup_epochs=warm,
            gbdt_oof_map=None,
        )
        summary[eid] = {
            "tf_ap": res["transformer_metrics"]["ap"],
            "tf_auc": res["transformer_metrics"]["roc_auc"],
            "stat_ap": res["statistical_baseline_metrics"]["ap"],
            "stat_auc": res["statistical_baseline_metrics"]["roc_auc"],
            "best_epoch": res["best_epoch"],
            "vram_mb": res["peak_gpu_vram_allocated_mb"],
        }
        print(f"[{eid}] tf_ap={summary[eid]['tf_ap']:.4f} tf_auc={summary[eid]['tf_auc']:.4f} stat_ap={summary[eid]['stat_ap']:.4f}")
        if (summary[eid]["tf_ap"] or 0.0) > best_inner_ap:
            best_inner_ap = float(summary[eid]["tf_ap"] or 0.0)
            best_inner_id = eid

    # 2. Fresh Fold-1 Evaluation: Stage E Baseline vs Best Inner Config
    # Always evaluate default baseline on Fold 1 cleanly
    f1_base = run_single_experiment(
        exp_id="exp06_stage_e_fold1_baseline",
        sequences=sequences,
        manifest=manifest,
        train_ids=train_ids,
        val_ids=val_ids,
        eval_fold=1,
        model_cfg_kwargs=dict(base_model_kwargs),
        trainer_cfg=TemporalTrainerConfig(seed=42, eval_fold=1, epochs=8, patience=4, learning_rate=3e-4, weight_decay=1e-2, micro_batch_accounts=2, grad_accum_steps=4, max_pos_weight=10.0),
        warmup_epochs=0,
        gbdt_oof_map=gbdt_map,
    )
    summary["exp06_stage_e_fold1_baseline"] = {
        "tf_ap": f1_base["transformer_metrics"]["ap"],
        "tf_auc": f1_base["transformer_metrics"]["roc_auc"],
        "stat_ap": f1_base["statistical_baseline_metrics"]["ap"],
        "stat_auc": f1_base["statistical_baseline_metrics"]["roc_auc"],
        "gbdt_oof_ap": None if f1_base["strict_gbdt_oof_metrics"] is None else f1_base["strict_gbdt_oof_metrics"]["ap"],
        "gbdt_oof_auc": None if f1_base["strict_gbdt_oof_metrics"] is None else f1_base["strict_gbdt_oof_metrics"]["roc_auc"],
        "best_epoch": f1_base["best_epoch"],
        "vram_mb": f1_base["peak_gpu_vram_allocated_mb"],
    }

    if best_inner_id != "exp01_inner_baseline":
        win_tuple = [c for c in inner_configs if c[0] == best_inner_id][0]
        win_tcfg = win_tuple[2].model_copy(update={"eval_fold": 1})
        f1_best = run_single_experiment(
            exp_id="exp07_stage_e_fold1_best_inner",
            sequences=sequences,
            manifest=manifest,
            train_ids=train_ids,
            val_ids=val_ids,
            eval_fold=1,
            model_cfg_kwargs=win_tuple[1],
            trainer_cfg=win_tcfg,
            warmup_epochs=win_tuple[3],
            gbdt_oof_map=gbdt_map,
        )
        summary["exp07_stage_e_fold1_best_inner"] = {
            "selected_from": best_inner_id,
            "tf_ap": f1_best["transformer_metrics"]["ap"],
            "tf_auc": f1_best["transformer_metrics"]["roc_auc"],
            "stat_ap": f1_best["statistical_baseline_metrics"]["ap"],
            "stat_auc": f1_best["statistical_baseline_metrics"]["roc_auc"],
            "gbdt_oof_ap": None if f1_best["strict_gbdt_oof_metrics"] is None else f1_best["strict_gbdt_oof_metrics"]["ap"],
            "gbdt_oof_auc": None if f1_best["strict_gbdt_oof_metrics"] is None else f1_best["strict_gbdt_oof_metrics"]["roc_auc"],
            "best_epoch": f1_best["best_epoch"],
            "vram_mb": f1_best["peak_gpu_vram_allocated_mb"],
        }

    (EXPERIMENTS_ROOT / "experiments_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
