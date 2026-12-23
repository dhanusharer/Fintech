"""
scripts/run_phase2d1_pipeline.py
Phase 2D1 Controlled 1,024-Account Streaming Shard Pilot, Phase 2A Equivalence Verifier,
GPU Input Benchmark, and Full-Corpus Storage/Runtime Estimator.

Writes sequence shards ONLY to `data/temporal_sequences_v1_pilot_1024/` and telemetry JSON
to `output/temporal_transformer_experiments/phase2d1_pilot_metrics.json`.
Never runs full 96,091-account training and never touches protected artifacts.
"""
from __future__ import annotations

import torch
import argparse
import gc
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.temporal import (
    FoldLocalEventPreprocessor,
    WindowingStrategy,
    build_canonical_fold_manifest,
    encode_windowed_dataset,
)
from src.ml.temporal.pytorch_shard_loader import benchmark_streaming_gpu_input
from src.ml.temporal.sequence_shards import (
    ShardBuildConfig,
    build_streaming_sequence_store,
    check_resource_preflight,
    encode_stored_account_chunks,
    fit_preprocessor_from_store_fold,
    load_account_event_frame_from_store,
    open_and_verify_sequence_store,
)


EXPECTED_MANIFEST_SHA256 = "65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554"
COHORT_META_PATH = ROOT_DIR / "output" / "temporal_transformer_experiments" / "_cache" / "cohort_1024_manifest.json"
PHASE2C_SEQ_CACHE = ROOT_DIR / "output" / "temporal_transformer_experiments" / "_cache" / "sequences_1024.pkl"
PILOT_STORE_DIR = ROOT_DIR / "data" / "temporal_sequences_v1_pilot_1024"
METRICS_OUT_PATH = ROOT_DIR / "output" / "temporal_transformer_experiments" / "phase2d1_pilot_metrics.json"


def _query_gpu_util_snapshot() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unavailable"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2D1 1,024-account shard pilot & GPU benchmark.")
    parser.add_argument("--store-dir", type=Path, default=PILOT_STORE_DIR)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--live-duckdb-rebuild", action="store_true", help="Also build 1 contiguous live-DuckDB shard to measure contiguous partition I/O throughput directly.")
    parser.add_argument("--gpu-bench-only", action="store_true", help="Run ONLY the Stage F GPU streaming benchmark cleanly on existing pilot shards (isolated RSS measurement).")
    args = parser.parse_args()

    manifest = build_canonical_fold_manifest(ROOT_DIR)
    if manifest.manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Fold manifest SHA mismatch: {manifest.manifest_sha256}")

    cohort_meta = json.loads(COHORT_META_PATH.read_text(encoding="utf-8"))
    train_ids: List[str] = cohort_meta["train_accounts"]
    val_ids: List[str] = cohort_meta["val_accounts"]
    all_accts: List[str] = sorted(train_ids + val_ids)

    if args.gpu_bench_only:
        prep_store = FoldLocalEventPreprocessor.from_dict(
            json.loads((args.store_dir / "fold_preprocessors" / "preprocessor_fold_1.json").read_text(encoding="utf-8"))
        )
        gpu_before = _query_gpu_util_snapshot()
        bench = benchmark_streaming_gpu_input(
            store_dir=args.store_dir,
            eval_fold=1,
            preprocessor=prep_store,
            manifest=manifest,
            micro_batch_accounts=2,
            grad_accum_steps=4,
            use_amp=True,
            seed=42,
        )
        gpu_after = _query_gpu_util_snapshot()
        existing = json.loads(METRICS_OUT_PATH.read_text(encoding="utf-8"))
        existing["gpu_streaming_input_benchmark"] = bench
        existing["gpu_snapshot_before"] = gpu_before
        existing["gpu_snapshot_after"] = gpu_after
        est = existing["full_corpus_estimates_96091"]
        est["est_peak_ram_mb_during_streaming"] = round(
            max(existing["live_contiguous_256_duckdb_benchmark"]["peak_rss_mb"], bench["peak_process_rss_mb"]), 1
        )
        est["est_peak_vram_mb"] = bench["peak_gpu_vram_allocated_mb"]
        train_accts_per_fold = 96091.0 * 0.8
        est_sec_ep = train_accts_per_fold / max(bench["accounts_per_sec"], 1e-6)
        est["est_training_epoch_minutes_per_fold"] = round(est_sec_ep / 60.0, 1)
        est["est_hours_per_fold_at_6epochs"] = round((est_sec_ep * 6.0) / 3600.0, 1)
        est["est_total_5fold_oof_hours_at_6epochs"] = round(((est_sec_ep * 6.0) / 3600.0) * 5.0, 1)
        METRICS_OUT_PATH.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(existing, indent=2))
        return 0

    dim_df = pd.read_parquet(
        ROOT_DIR / "data" / "serving" / "account_dimension.parquet",
        columns=["account_id", "account_opening_date"],
    )
    cfg = ShardBuildConfig(
        shard_size_accounts=args.shard_size,
        max_seq_len=256,
        stride=192,
        windowing_strategy=WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
        include_enrichment=True,
        compression="zstd",
        compression_level=3,
        max_workers=1,
        max_ram_mb=2048.0,
        min_free_disk_gb=8.0,
        max_store_gb=18.0,
    )
    preflight = check_resource_preflight(args.store_dir, cfg, estimated_store_gb=0.25)

    # 1. Live Contiguous DuckDB Benchmark FIRST (clean low-RAM baseline before loading any cache)
    contiguous_accts = sorted(
        aid for aid, rec in manifest.records_by_account.items() if rec.split == "train"
    )[:256]
    cont_dir = ROOT_DIR / "data" / "temporal_sequences_v1_contiguous_bench"
    if cont_dir.exists():
        shutil.rmtree(cont_dir)
    cont_dim = dim_df[dim_df["account_id"].isin(contiguous_accts)]
    cont_opening = dict(zip(cont_dim["account_id"].astype(str), cont_dim["account_opening_date"].astype(str)))
    live_cont_res = build_streaming_sequence_store(
        store_dir=cont_dir,
        account_ids=contiguous_accts,
        manifest=manifest,
        cfg=cfg,
        opening_dates=cont_opening,
        resume=False,
    )
    shutil.rmtree(cont_dir, ignore_errors=True)
    gc.collect()

    # 2. Rebuild / Verify 1,024-account Pilot Store (fresh shard-size=128 with checkpoint resume)
    if args.store_dir.exists():
        shutil.rmtree(args.store_dir)

    dim_sub = dim_df[dim_df["account_id"].isin(all_accts)]
    opening_dates = dict(zip(dim_sub["account_id"].astype(str), dim_sub["account_opening_date"].astype(str)))

    with open(PHASE2C_SEQ_CACHE, "rb") as f:
        phase2a_sequences = pickle.load(f)

    # First build half cleanly, then resume all 1,024!
    partial_res = build_streaming_sequence_store(
        store_dir=args.store_dir,
        account_ids=all_accts[:512],
        manifest=manifest,
        cfg=ShardBuildConfig(**{**cfg.__dict__, "max_ram_mb": 3072.0}),  # Allow in-memory comparison cache
        opening_dates=opening_dates,
        resume=True,
        preloaded_sequences=phase2a_sequences,
    )
    full_pilot_res = build_streaming_sequence_store(
        store_dir=args.store_dir,
        account_ids=all_accts,
        manifest=manifest,
        cfg=ShardBuildConfig(**{**cfg.__dict__, "max_ram_mb": 3072.0}),
        opening_dates=opening_dates,
        resume=True,
        preloaded_sequences=phase2a_sequences,
    )
    verified_manifest = open_and_verify_sequence_store(args.store_dir, verify_hashes=True)

    # 3. Fold-Local Preprocessing Equivalence vs Phase 2A (Fold 1)
    prep_store = fit_preprocessor_from_store_fold(
        store_dir=args.store_dir,
        eval_fold=1,
        include_fourier_time=True,
        save_artifact=True,
    )
    prep_phase2a = FoldLocalEventPreprocessor(
        fold_id=1, include_enrichment=True, include_fourier_time=True
    ).fit([phase2a_sequences[aid].event_df for aid in train_ids])

    mean_max_diff = max(
        abs(prep_store.scaler_stats.means[k] - prep_phase2a.scaler_stats.means[k])
        for k in prep_phase2a.scaler_stats.means
    )
    std_max_diff = max(
        abs(prep_store.scaler_stats.stds[k] - prep_phase2a.scaler_stats.stds[k])
        for k in prep_phase2a.scaler_stats.stds
    )
    vocab_exact_match = prep_store.vocabs == prep_phase2a.vocabs
    prep_sha_exact_match = prep_store.artifact_sha256 == prep_phase2a.artifact_sha256

    # 4. Verify Phase 2A Chunk/Event Tensor Equivalence across sample & full 1,024 accounts
    p2a_batch = encode_windowed_dataset(
        sequences_by_account={a: phase2a_sequences[a] for a in all_accts},
        manifest=manifest,
        preprocessor=prep_phase2a,
        strategy=WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
        max_seq_len=256,
        stride=192,
    )
    sample_check_ids = all_accts[::40][:25]
    max_num_tensor_diff = 0.0
    max_cat_tensor_diff = 0
    max_mask_diff = 0
    for aid in sample_check_ids:
        ev_s, idx_row, ch_s = load_account_event_frame_from_store(args.store_dir, aid, verify_shard_hash=True)
        n_c, c_c, m_c, _ = encode_stored_account_chunks(ev_s, ch_s, prep_store, max_seq_len=256)
        p2a_idxs = [i for i, r in enumerate(p2a_batch.chunk_refs) if r.account_id == aid]
        if p2a_idxs:
            max_num_tensor_diff = max(max_num_tensor_diff, float(np.max(np.abs(n_c - p2a_batch.numeric_tensor[p2a_idxs]))))
            max_cat_tensor_diff = max(max_cat_tensor_diff, int(np.max(np.abs(c_c - p2a_batch.categorical_tensor[p2a_idxs]))))
            max_mask_diff = max(max_mask_diff, int(np.max(np.abs(m_c.astype(int) - p2a_batch.attention_mask[p2a_idxs].astype(int)))))
        assert int(idx_row["events_retained"]) == phase2a_sequences[aid].coverage.events_retained
    total_chunks_matched = verified_manifest["total_chunks"] == int(p2a_batch.numeric_tensor.shape[0])

    # Free Phase 2C in-memory caches completely before Stage F GPU streaming benchmark!
    del phase2a_sequences, p2a_batch, prep_phase2a
    gc.collect()

    # 5. Stage F GPU Training-Input Streaming Benchmark in .venv-phase2b
    gpu_before = _query_gpu_util_snapshot()
    bench = benchmark_streaming_gpu_input(
        store_dir=args.store_dir,
        eval_fold=1,
        preprocessor=prep_store,
        manifest=manifest,
        micro_batch_accounts=2,
        grad_accum_steps=4,
        use_amp=True,
        seed=42,
    )
    gpu_after = _query_gpu_util_snapshot()

    # 6. Stage G Extrapolated Estimates to Full 96,091 Corpus (CLEARLY LABELED AS ESTIMATES)
    scale_factor_accts = 96091.0 / max(verified_manifest["total_accounts"], 1)
    # Compute contiguous vs representative storage ratios cleanly
    pilot_bytes = verified_manifest["total_storage_bytes"]
    cont_bytes = live_cont_res["total_storage_bytes"]
    est_storage_from_pilot_gb = (pilot_bytes * scale_factor_accts) / (1024.0 ** 3)
    est_storage_from_cont_gb = (cont_bytes * (96091.0 / 256.0)) / (1024.0 ** 3)

    live_cont_accts_per_sec = 256.0 / max(live_cont_res["build_wall_sec"], 1e-6)
    est_shard_build_hours_contiguous = (96091.0 / max(live_cont_accts_per_sec, 1e-6)) / 3600.0

    # Per fold = 76,873 train accts; 6 epochs average per fold (empirical Phase 2C best_epoch 5..7)
    train_accts_per_fold = 96091.0 * 0.8
    epochs_per_fold_est = 6.0
    est_sec_per_epoch_fold = train_accts_per_fold / max(bench["accounts_per_sec"], 1e-6)
    est_hours_per_fold = (est_sec_per_epoch_fold * epochs_per_fold_est) / 3600.0
    est_hours_5folds = est_hours_per_fold * 5.0

    report_payload = {
        "phase": "2D1_STREAMING_SHARDS_AND_OOF_PIPELINE",
        "preflight": preflight,
        "pilot_store_dir": str(args.store_dir),
        "checkpoint_resume_test": {
            "partial_shards_built_first": 0 if partial_res is None else partial_res["total_shards"],
            "resumed_shards_on_second_pass": full_pilot_res["resumed_shards"],
            "newly_built_on_resume": full_pilot_res["newly_built_shards"],
            "total_shards_final": full_pilot_res["total_shards"],
        },
        "pilot_1024_store_summary": {
            "total_accounts": verified_manifest["total_accounts"],
            "total_events_retained": verified_manifest["total_events_retained"],
            "total_chunks": verified_manifest["total_chunks"],
            "total_storage_bytes": verified_manifest["total_storage_bytes"],
            "total_storage_mb": round(verified_manifest["total_storage_bytes"] / (1024 * 1024), 2),
            "bytes_per_event_zstd": round(verified_manifest["total_storage_bytes"] / max(verified_manifest["total_events_retained"], 1), 2),
            "build_wall_sec_from_cache": full_pilot_res["build_wall_sec"],
            "peak_rss_mb": full_pilot_res["peak_rss_mb"],
            "fold_manifest_sha256": verified_manifest["fold_manifest_sha256"],
        },
        "live_contiguous_256_duckdb_benchmark": {
            "accounts": live_cont_res["total_accounts"],
            "events_retained": live_cont_res["total_events_retained"],
            "chunks": live_cont_res["total_chunks"],
            "storage_bytes": live_cont_res["total_storage_bytes"],
            "storage_mb": round(live_cont_res["total_storage_bytes"] / (1024 * 1024), 2),
            "wall_sec": live_cont_res["build_wall_sec"],
            "accounts_per_sec": round(live_cont_accts_per_sec, 2),
            "peak_rss_mb": live_cont_res["peak_rss_mb"],
        },
        "phase2a_equivalence": {
            "mean_max_abs_diff": mean_max_diff,
            "std_max_abs_diff": std_max_diff,
            "vocab_exact_match": vocab_exact_match,
            "preprocessor_sha256_exact_match": prep_sha_exact_match,
            "preprocessor_sha256": prep_store.artifact_sha256,
            "spot_checked_accounts": len(sample_check_ids),
            "max_numeric_tensor_diff": max_num_tensor_diff,
            "max_cat_tensor_diff": max_cat_tensor_diff,
            "max_mask_diff": max_mask_diff,
            "total_chunks_matched": total_chunks_matched,
        },
        "gpu_streaming_input_benchmark": bench,
        "gpu_snapshot_before": gpu_before,
        "gpu_snapshot_after": gpu_after,
        "full_corpus_estimates_96091": {
            "is_estimate": True,
            "est_store_size_gb_from_1024_pilot": round(est_storage_from_pilot_gb, 2),
            "est_store_size_gb_from_contiguous_256": round(est_storage_from_cont_gb, 2),
            "est_per_fold_preprocessor_kb": round((args.store_dir / "fold_preprocessors" / "preprocessor_fold_1.json").stat().st_size / 1024.0, 2),
            "est_5fold_preprocessors_total_kb": round(5.0 * (args.store_dir / "fold_preprocessors" / "preprocessor_fold_1.json").stat().st_size / 1024.0, 2),
            "est_contiguous_shard_build_hours": round(est_shard_build_hours_contiguous, 2),
            "est_training_epoch_minutes_per_fold": round(est_sec_per_epoch_fold / 60.0, 1),
            "est_hours_per_fold_at_6epochs": round(est_hours_per_fold, 1),
            "est_total_5fold_oof_hours_at_6epochs": round(est_hours_5folds, 1),
            "est_peak_ram_mb_during_streaming": round(max(live_cont_res["peak_rss_mb"], bench["peak_process_rss_mb"]), 1),
            "est_peak_vram_mb": bench["peak_gpu_vram_allocated_mb"],
            "est_checkpoint_restart_overhead_sec_per_shard": round(live_cont_res["build_wall_sec"], 2),
        },
    }
    METRICS_OUT_PATH.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
