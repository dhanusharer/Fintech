"""
scripts/run_phase2d2_store.py
Stage B + Stage C + Stage E runner for MULE-X Phase 2D2:
Builds `data/temporal_sequences_v1/` across all 96,091 labelled accounts,
verifies the 13-point Stage C validation gate, and fits all 5 isolated fold
preprocessors in one streaming pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.temporal.fold_manifest import build_canonical_fold_manifest
from src.ml.temporal.full_corpus_builder import (
    build_partition_oriented_sequence_store,
    fit_all_five_fold_preprocessors_single_pass,
    run_stage_c_full_store_validation,
)
from src.ml.temporal.sequence_shards import ShardBuildConfig


EXPECTED_MANIFEST_SHA256 = "65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554"
DEFAULT_STORE_DIR = ROOT_DIR / "data" / "temporal_sequences_v1"
SUMMARY_PATH = ROOT_DIR / "output" / "temporal_transformer_oof_v1" / "store_validation_summary.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & validate full 96,091-account Phase 2D2 sequence store.")
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE_DIR)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    manifest = build_canonical_fold_manifest(ROOT_DIR)
    if manifest.manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Fold manifest mismatch: {manifest.manifest_sha256}")

    train_accounts = manifest.train_accounts_for_eval_fold(0)  # all 96,091 labelled train accounts
    assert len(train_accounts) == 96091

    if not args.skip_build:
        dim_df = pd.read_parquet(
            ROOT_DIR / "data" / "serving" / "account_dimension.parquet",
            columns=["account_id", "account_opening_date"],
        )
        dim_sub = dim_df[dim_df["account_id"].isin(train_accounts)]
        opening_dates = dict(zip(dim_sub["account_id"].astype(str), dim_sub["account_opening_date"].astype(str)))

        cfg = ShardBuildConfig(
            shard_size_accounts=args.shard_size,
            max_seq_len=256,
            stride=192,
            include_enrichment=True,
            compression="zstd",
            compression_level=3,
            max_workers=1,
            max_ram_mb=2048.0,
            min_free_disk_gb=8.0,
            max_store_gb=18.0,
        )
        build_meta = build_partition_oriented_sequence_store(
            store_dir=args.store_dir,
            account_ids=train_accounts,
            manifest=manifest,
            cfg=cfg,
            opening_dates=opening_dates,
            resume=not args.no_resume,
            progress_every_shards=5,
        )
        print(
            f"[Stage B Complete] shards={build_meta['total_shards']} accts={build_meta['total_accounts']} "
            f"events={build_meta['total_events_retained']} bytes={build_meta['total_storage_bytes']} "
            f"wall={build_meta['build_wall_sec']}s",
            flush=True,
        )

    print("[Stage C] Running 13-point full-store validation gate...", flush=True)
    val_summary = run_stage_c_full_store_validation(args.store_dir, manifest)

    print("[Stage E] Fitting all 5 isolated outer-fold preprocessors in single streaming pass...", flush=True)
    prep_summary = fit_all_five_fold_preprocessors_single_pass(args.store_dir, include_fourier_time=True)

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined = {
        "stage_c_validation": val_summary,
        "stage_e_fold_preprocessors": prep_summary,
    }
    SUMMARY_PATH.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(combined, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
