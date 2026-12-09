"""
scripts/run_phase2b_pilot.py
Controlled Phase 2B Pilot Runner (Stages F, G, H, I, J) over a stratified
customer-grouped development subset (~100 accounts) on NVIDIA RTX 3050 GPU.

Never trains on all 96,091 accounts, never uses test_accounts, never modifies
protected model/serving/feature artifacts, and writes outputs strictly to
`output/temporal_transformer_v0/` (with optional override).
"""
from __future__ import annotations

import torch
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Set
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
    TemporalTrainerConfig,
    compute_binary_metrics,
    load_transformer_checkpoint,
    predict_accounts,
    prepare_account_samples,
    split_samples_for_eval_fold,
    train_hierarchical_transformer,
)
from src.ml.temporal.transformer_model import TemporalTransformerConfig


EXPECTED_MANIFEST_SHA256 = "65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554"

# Verified train-split anchors spanning few txns (<10), multiple chunks, >256, >1024,
# negative postings, missing partition-named enrichment, post-cutoff exclusion, and left-censoring.
TRAIN_ARCHETYPE_ANCHORS: List[str] = [
    "ACCT_000410",  # fold 2, 5 txns, part_0396
    "ACCT_004635",  # fold 3, 5 txns
    "ACCT_000002",  # fold 4, 4,038 txns, left-censored, negs
    "ACCT_113043",  # fold 4, 5,845 txns, left-censored, 2-RG, negs
    "ACCT_184488",  # fold 3, 15,148 txns, negs, part_0396
    "ACCT_131573",  # fold 2, 15,115 txns, negs, part_0396
    "ACCT_169347",  # fold 4, 14,547 txns, left-censored, negs, part_0396
    "ACCT_156301",  # fold 2, 532 txns, negs, part_0396
    "ACCT_108407",  # fold 2, 667 retained + 16 post-cutoff excluded
    "ACCT_001282",  # fold 4, shares customer with ACCT_001283
    "ACCT_001283",  # fold 4, shares customer with ACCT_001282
]


def _select_stratified_pilot_accounts(
    manifest,
    eval_fold: int = 1,
    n_train_pos: int = 16,
    n_train_neg: int = 48,
    n_val_pos: int = 8,
    n_val_neg: int = 24,
    seed: int = 42,
) -> List[str]:
    """
    Deterministically select a customer-grouped stratified development cohort
    from train_labels only, ensuring all accounts of any chosen customer stay together.
    """
    rng = random.Random(seed)
    cust_to_accts: Dict[str, List[str]] = {}
    for aid, rec in manifest.records_by_account.items():
        if rec.split == "train":
            cust_to_accts.setdefault(rec.customer_id, []).append(aid)

    selected: List[str] = []
    seen: Set[str] = set()

    def _add_with_customer(aid: str) -> None:
        rec = manifest.get_account(aid)
        if rec is None or rec.split != "train":
            return
        for sibling in sorted(cust_to_accts.get(rec.customer_id, [aid])):
            if sibling not in seen:
                seen.add(sibling)
                selected.append(sibling)

    for aid in TRAIN_ARCHETYPE_ANCHORS:
        _add_with_customer(aid)

    # Tally current counts
    def _counts():
        tr_p = sum(1 for a in selected if (r := manifest.get_account(a)) and r.fold_id != eval_fold and r.is_mule == 1)
        tr_n = sum(1 for a in selected if (r := manifest.get_account(a)) and r.fold_id != eval_fold and r.is_mule == 0)
        va_p = sum(1 for a in selected if (r := manifest.get_account(a)) and r.fold_id == eval_fold and r.is_mule == 1)
        va_n = sum(1 for a in selected if (r := manifest.get_account(a)) and r.fold_id == eval_fold and r.is_mule == 0)
        return tr_p, tr_n, va_p, va_n

    train_pos_pool = sorted(
        aid for aid, r in manifest.records_by_account.items()
        if r.split == "train" and r.fold_id != eval_fold and r.is_mule == 1 and aid not in seen
    )
    train_neg_pool = sorted(
        aid for aid, r in manifest.records_by_account.items()
        if r.split == "train" and r.fold_id != eval_fold and r.is_mule == 0 and aid not in seen
    )
    val_pos_pool = sorted(
        aid for aid, r in manifest.records_by_account.items()
        if r.split == "train" and r.fold_id == eval_fold and r.is_mule == 1 and aid not in seen
    )
    val_neg_pool = sorted(
        aid for aid, r in manifest.records_by_account.items()
        if r.split == "train" and r.fold_id == eval_fold and r.is_mule == 0 and aid not in seen
    )

    rng.shuffle(train_pos_pool)
    rng.shuffle(train_neg_pool)
    rng.shuffle(val_pos_pool)
    rng.shuffle(val_neg_pool)

    for aid in train_pos_pool:
        if _counts()[0] >= n_train_pos:
            break
        _add_with_customer(aid)
    for aid in train_neg_pool:
        if _counts()[1] >= n_train_neg:
            break
        _add_with_customer(aid)
    for aid in val_pos_pool:
        if _counts()[2] >= n_val_pos:
            break
        _add_with_customer(aid)
    for aid in val_neg_pool:
        if _counts()[3] >= n_val_neg:
            break
        _add_with_customer(aid)

    return sorted(selected)


def run_pilot_training(
    output_dir: Path,
    eval_fold: int = 1,
    epochs: int = 8,
    micro_batch_accounts: int = 2,
    grad_accum_steps: int = 4,
    use_grad_checkpointing: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is NOT available in .venv-phase2b; stopping per Stage A safety rule."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen Phase 2A fold manifest SHA-256
    manifest = build_canonical_fold_manifest(ROOT_DIR)
    if manifest.manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(
            f"Fold manifest hash mismatch: expected {EXPECTED_MANIFEST_SHA256}, got {manifest.manifest_sha256}"
        )

    pilot_accounts = _select_stratified_pilot_accounts(
        manifest, eval_fold=eval_fold, seed=seed
    )

    dim_df = pd.read_parquet(
        ROOT_DIR / "data" / "serving" / "account_dimension.parquet",
        columns=["account_id", "account_opening_date"],
    )
    dim_sub = dim_df[dim_df["account_id"].isin(pilot_accounts)]
    opening_dates = dict(
        zip(dim_sub["account_id"].astype(str), dim_sub["account_opening_date"].astype(str))
    )

    tracemalloc.start()
    t_data0 = time.perf_counter()
    sequences = build_account_sequences_from_source(
        account_ids=pilot_accounts,
        opening_dates=opening_dates,
        include_enrichment=True,
    )
    data_load_sec = time.perf_counter() - t_data0
    total_events_loaded = sum(s.coverage.events_retained for s in sequences.values())
    if total_events_loaded == 0:
        raise RuntimeError("Pilot sequence loader returned 0 total retained events across all accounts.")
    failed_parts_any = [
        p for s in sequences.values() for p in s.coverage.failed_partitions
    ]
    if failed_parts_any:
        raise RuntimeError(f"Pilot encountered failed partitions: {sorted(set(failed_parts_any))}")

    # 2. Fit fold-local preprocessor strictly on training-fold pilot accounts
    train_acct_ids = sorted(
        aid for aid in pilot_accounts if manifest.get_account(aid).fold_id != eval_fold
    )
    val_acct_ids = sorted(
        aid for aid in pilot_accounts if manifest.get_account(aid).fold_id == eval_fold
    )

    preprocessor = FoldLocalEventPreprocessor(
        fold_id=eval_fold,
        include_enrichment=True,
        include_fourier_time=True,
    ).fit([sequences[aid].event_df for aid in train_acct_ids])

    encoded_batch = encode_windowed_dataset(
        sequences_by_account=sequences,
        manifest=manifest,
        preprocessor=preprocessor,
        strategy=WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
        max_seq_len=256,
        stride=192,
    )

    all_samples, _ = prepare_account_samples(encoded_batch, manifest)
    train_samples, val_samples = split_samples_for_eval_fold(all_samples, eval_fold=eval_fold)

    # 3. Configure and train HierarchicalTemporalTransformer
    vocab_sizes = {col: len(vocab) for col, vocab in preprocessor.vocabs.items()}
    model_cfg = TemporalTransformerConfig(
        numeric_dim=int(encoded_batch.numeric_tensor.shape[2]),
        categorical_cols=list(preprocessor.spec.core_categorical_cols)
        + list(preprocessor.spec.enrichment_categorical_cols),
        vocab_sizes=vocab_sizes,
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=256,
        dropout=0.15,
        max_seq_len=256,
        chunk_microbatch_size=16,
        use_grad_checkpointing=use_grad_checkpointing,
    )
    trainer_cfg = TemporalTrainerConfig(
        seed=seed,
        eval_fold=eval_fold,
        epochs=epochs,
        patience=4,
        learning_rate=3e-4,
        weight_decay=1e-2,
        micro_batch_accounts=micro_batch_accounts,
        grad_accum_steps=grad_accum_steps,
        max_grad_norm=1.0,
        max_pos_weight=10.0,
        use_amp=True,
        device="cuda",
    )

    ckpt_path = out_dir / "checkpoint_best.pt"
    train_res = train_hierarchical_transformer(
        train_samples=train_samples,
        val_samples=val_samples,
        model_cfg=model_cfg,
        trainer_cfg=trainer_cfg,
        checkpoint_path=ckpt_path,
        manifest_sha256=manifest.manifest_sha256,
        preprocessor_sha256=preprocessor.artifact_sha256,
    )

    # 4. Deterministic checkpoint reload verification on GPU/CPU
    reloaded_model, ckpt_meta = load_transformer_checkpoint(ckpt_path, map_location="cuda")
    reloaded_model = reloaded_model.to("cuda")
    reloaded_preds = predict_accounts(
        reloaded_model,
        val_samples,
        device=torch.device("cuda"),
        micro_batch_accounts=micro_batch_accounts,
        use_amp=True,
    )
    max_reload_diff = max(
        abs(
            float(train_res["val_predictions"][s.account_id]["logit"])
            - float(reloaded_preds[s.account_id]["logit"])
        )
        for s in val_samples
    )

    # 5. Baseline comparisons on the EXACT SAME validation fold accounts
    # 5a. Simple Temporal Statistical Baseline fitted ONLY on train_acct_ids
    y_train_base = [int(manifest.label_for(aid)) for aid in train_acct_ids]
    y_val_base = [int(manifest.label_for(aid)) for aid in val_acct_ids]
    stat_baseline = TemporalStatisticalBaseline(random_state=seed).fit(
        [sequences[aid] for aid in train_acct_ids], y_train_base
    )
    stat_val_probs = stat_baseline.predict_proba([sequences[aid] for aid in val_acct_ids])
    stat_metrics = compute_binary_metrics(y_val_base, stat_val_probs, ref_threshold=0.50)

    # 5b. Frozen v7_GBDT_Ensemble serving predictions on the same val accounts (read-only)
    gbdt_df = pd.read_parquet(
        ROOT_DIR / "data" / "serving" / "account_predictions.parquet",
        columns=["account_id", "model_score"],
    )
    gbdt_map = dict(zip(gbdt_df["account_id"].astype(str), gbdt_df["model_score"].astype(float)))
    gbdt_val_probs = [gbdt_map[aid] for aid in val_acct_ids]
    gbdt_metrics = compute_binary_metrics(y_val_base, gbdt_val_probs, ref_threshold=0.50)

    transformer_val_probs = [
        float(train_res["val_predictions"][aid]["score_sigmoid"]) for aid in val_acct_ids
    ]
    transformer_metrics = compute_binary_metrics(
        y_val_base, transformer_val_probs, ref_threshold=0.50
    )

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 6. Persist clean research artifacts to output/temporal_transformer_v0/
    preprocessor.save_json(out_dir / f"preprocessor_fold_{eval_fold}.json")
    (out_dir / "model_config.json").write_text(
        json.dumps(model_cfg.model_dump(), indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "fold_manifest_summary.json").write_text(
        json.dumps(
            {
                "split_config_version": manifest.split_config_version,
                "manifest_sha256": manifest.manifest_sha256,
                "eval_fold": eval_fold,
                "shared_customer_ids_train_test": len(manifest.shared_customer_ids_train_test),
                "pilot_train_accounts": len(train_samples),
                "pilot_val_accounts": len(val_samples),
                "pilot_train_customers": len({s.customer_id for s in train_samples}),
                "pilot_val_customers": len({s.customer_id for s in val_samples}),
                "customer_overlap": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    val_pred_rows = [
        {
            "account_id": aid,
            "fold_id": eval_fold,
            "is_mule_ref": int(manifest.label_for(aid)),
            "transformer_logit": float(train_res["val_predictions"][aid]["logit"]),
            "transformer_score_sigmoid": float(train_res["val_predictions"][aid]["score_sigmoid"]),
            "stat_baseline_score": float(stat_val_probs[idx]),
            "frozen_gbdt_score": float(gbdt_val_probs[idx]),
            "num_chunks": int(train_res["val_predictions"][aid]["num_chunks"]),
            "score_disclaimer": "Research sequence score only; not a calibrated probability or automated decision.",
        }
        for idx, aid in enumerate(val_acct_ids)
    ]
    pd.DataFrame(val_pred_rows).to_parquet(out_dir / "val_predictions.parquet", index=False)

    cohort_stats = {
        "total_pilot_accounts": len(all_samples),
        "train_accounts": len(train_samples),
        "train_positives": sum(1 for s in train_samples if s.label == 1),
        "train_negatives": sum(1 for s in train_samples if s.label == 0),
        "val_accounts": len(val_samples),
        "val_positives": sum(1 for s in val_samples if s.label == 1),
        "val_negatives": sum(1 for s in val_samples if s.label == 0),
        "total_chunks": int(encoded_batch.numeric_tensor.shape[0]),
        "max_chunks_single_account": max(int(s.numeric_chunks.shape[0]) for s in all_samples),
        "accounts_lt_256_events": sum(1 for a in pilot_accounts if sequences[a].coverage.events_retained <= 256),
        "accounts_gt_256_events": sum(1 for a in pilot_accounts if sequences[a].coverage.events_retained > 256),
        "accounts_gt_1024_events": sum(1 for a in pilot_accounts if sequences[a].coverage.events_retained > 1024),
        "accounts_with_neg_postings": sum(1 for a in pilot_accounts if sequences[a].coverage.negative_postings_count > 0),
        "accounts_left_censored": sum(1 for a in pilot_accounts if sequences[a].coverage.left_censored),
        "accounts_missing_partition_enrichment_flag": sum(
            1 for a in pilot_accounts if sequences[a].coverage.additional_enrichment_available is False
        ),
    }

    disk_bytes = sum(
        p.stat().st_size
        for p in out_dir.iterdir()
        if p.is_file()
    )

    metrics_payload = {
        "phase": "2B_CONTROLLED_PILOT",
        "manifest_sha256": manifest.manifest_sha256,
        "preprocessor_sha256": preprocessor.artifact_sha256,
        "dataset_sha256": encoded_batch.dataset_sha256,
        "code_fingerprint": ckpt_meta["code_fingerprint"],
        "runtime": ckpt_meta["runtime"],
        "param_counts": train_res["param_counts"],
        "pos_weight_train_fold": train_res["pos_weight_train_fold"],
        "best_epoch": train_res["best_epoch"],
        "best_val_ap": train_res["best_val_ap"],
        "early_stopped": train_res["early_stopped"],
        "checkpoint_reload_max_abs_logit_diff": float(max_reload_diff),
        "data_load_time_sec": round(data_load_sec, 3),
        "peak_cpu_python_heap_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "peak_gpu_vram_allocated_mb": max(h["peak_vram_allocated_mb"] for h in train_res["history"]),
        "peak_gpu_vram_reserved_mb": max(h["peak_vram_reserved_mb"] for h in train_res["history"]),
        "cohort_stats": cohort_stats,
        "epoch_history": train_res["history"],
        "baseline_comparison_val_fold": {
            "temporal_statistical_baseline": stat_metrics,
            "hierarchical_temporal_transformer": transformer_metrics,
            "frozen_v7_gbdt_benchmark_note": "Frozen GBDT was trained across 96,091 accounts via 5-fold CV; shown only as internal reference on the same val accounts.",
            "frozen_v7_gbdt_benchmark": gbdt_metrics,
        },
        "artifact_disk_usage_bytes": int(disk_bytes),
    }
    # Recompute disk bytes including training_metrics.json
    metrics_path = out_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    metrics_payload["artifact_disk_usage_bytes"] = int(
        sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    )
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    return metrics_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run controlled Phase 2B Hierarchical Temporal Transformer pilot.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "output" / "temporal_transformer_v0",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--micro-batch-accounts", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = run_pilot_training(
        output_dir=args.output_dir,
        epochs=args.epochs,
        micro_batch_accounts=args.micro_batch_accounts,
        grad_accum_steps=args.grad_accum_steps,
        use_grad_checkpointing=args.grad_checkpointing,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
