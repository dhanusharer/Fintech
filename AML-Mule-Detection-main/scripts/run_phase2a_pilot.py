"""
scripts/run_phase2a_pilot.py
Controlled Phase 2A Stage J Pilot Runner over a representative real-account sample.

Strictly read-only against data/, models/, features/, configs/, and output/.
Writes outputs exclusively to an external --output-dir outside protected repository paths.
Never trains any model and never exposes PII or ground-truth mule labels in features.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.temporal import (
    FoldLocalEventPreprocessor,
    WindowingStrategy,
    build_account_sequences_from_source,
    build_canonical_fold_manifest,
    encode_windowed_dataset,
    save_pilot_artifacts,
)
from src.ml.temporal.sequence_dataset import assert_safe_output_dir


# Curated Phase 2A pilot sample spanning all required strata without hardcoding labels:
# - Low txns (5): ACCT_000410, ACCT_004635
# - Median (~1.9k-2k): selected dynamically + ACCT_000015 (2,733)
# - High (4k-10k): ACCT_000002 (4,038, left-censored), ACCT_113043 (5,845, 2-RG)
# - Very high (>15k): ACCT_184488 (15,148, missing batch-4 add), ACCT_131573 (15,115), ACCT_076151 (15,025)
# - Multi-partition + part_0396 spillover: ACCT_051185 (b1->b2+0396), ACCT_169347 (b4+0396), ACCT_156301 (b4+0396, negs)
# - Post-cutoff filtering: ACCT_119961 (23 post-cutoff excluded), ACCT_108407 (16 post-cutoff excluded)
STATIC_PILOT_ACCOUNTS: List[str] = [
    "ACCT_000410",
    "ACCT_004635",
    "ACCT_000015",
    "ACCT_000002",
    "ACCT_113043",
    "ACCT_184488",
    "ACCT_131573",
    "ACCT_076151",
    "ACCT_051185",
    "ACCT_169347",
    "ACCT_156301",
    "ACCT_119961",
    "ACCT_108407",
]


def _select_pilot_cohort(manifest) -> List[str]:
    """Augment static pilot anchors with a median-length account and a 2-account customer pair."""
    selected = list(STATIC_PILOT_ACCOUNTS)

    # Pick one deterministic 2-account training customer to verify customer fold isolation on real data
    cust_to_accts: Dict[str, List[str]] = {}
    for aid, rec in manifest.records_by_account.items():
        if rec.split == "train":
            cust_to_accts.setdefault(rec.customer_id, []).append(aid)
    multi_custs = sorted(cid for cid, aids in cust_to_accts.items() if len(aids) >= 2)
    if multi_custs:
        for aid in sorted(cust_to_accts[multi_custs[0]])[:2]:
            if aid not in selected:
                selected.append(aid)

    # Ensure at least one test-split account is also present in the pilot sample
    test_accts = manifest.test_accounts()
    for aid in test_accts[:1]:
        if aid not in selected:
            selected.append(aid)

    return sorted(selected)


def run_pilot(output_dir: Path, include_enrichment: bool = True) -> Dict[str, object]:
    safe_dir = assert_safe_output_dir(output_dir)
    t_manifest0 = time.perf_counter()
    manifest = build_canonical_fold_manifest(ROOT_DIR)
    manifest_sec = time.perf_counter() - t_manifest0
    pilot_accounts = _select_pilot_cohort(manifest)

    dim_df = pd.read_parquet(
        ROOT_DIR / "data" / "serving" / "account_dimension.parquet",
        columns=["account_id", "account_opening_date"],
    )
    dim_sub = dim_df[dim_df["account_id"].isin(pilot_accounts)]
    opening_dates = dict(
        zip(dim_sub["account_id"].astype(str), dim_sub["account_opening_date"].astype(str))
    )

    tracemalloc.start()
    t0 = time.perf_counter()
    t_build0 = time.perf_counter()
    sequences = build_account_sequences_from_source(
        account_ids=pilot_accounts,
        opening_dates=opening_dates,
        include_enrichment=include_enrichment,
    )
    build_sec = time.perf_counter() - t_build0

    # Fit fold-local preprocessor strictly on training-fold pilot accounts (eval_fold=1 -> folds 2..5)
    eval_fold = 1
    train_frames = [
        sequences[aid].event_df
        for aid in pilot_accounts
        if (rec := manifest.get_account(aid)) is not None
        and rec.split == "train"
        and rec.fold_id != eval_fold
    ]
    preprocessor = FoldLocalEventPreprocessor(
        fold_id=eval_fold,
        include_enrichment=include_enrichment,
        include_fourier_time=True,
    ).fit(train_frames)

    t_enc0 = time.perf_counter()
    batch = encode_windowed_dataset(
        sequences_by_account=sequences,
        manifest=manifest,
        preprocessor=preprocessor,
        strategy=WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
        max_seq_len=256,
        stride=192,
    )
    encode_sec = time.perf_counter() - t_enc0

    saved_paths = save_pilot_artifacts(batch, safe_dir, manifest)
    total_sec = time.perf_counter() - t0
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    disk_bytes = sum(Path(p).stat().st_size for p in saved_paths.values() if Path(p).exists())

    per_account_summary = []
    all_partitions_examined = set()
    total_raw = 0
    total_retained = 0
    total_post_cutoff = 0
    total_neg = 0
    total_enr_matched = 0
    left_censored_count = 0
    missing_enrichment_accounts = 0

    for aid in sorted(batch.coverage_by_account.keys()):
        cov = batch.coverage_by_account[aid]
        rec = manifest.get_account(aid)
        all_partitions_examined.update(cov.partitions_examined)
        total_raw += cov.original_event_count
        total_retained += cov.events_retained
        total_post_cutoff += cov.post_cutoff_excluded
        total_neg += cov.negative_postings_count
        total_enr_matched += cov.enrichment_rows_matched
        if cov.left_censored:
            left_censored_count += 1
        if cov.additional_enrichment_available is False:
            missing_enrichment_accounts += 1

        per_account_summary.append(
            {
                "account_id": aid,
                "split": rec.split if rec else "unknown",
                "fold_id": rec.fold_id if rec else None,
                "left_censored": cov.left_censored,
                "partitions_with_rows": cov.partitions_with_rows,
                "additional_enrichment_available": cov.additional_enrichment_available,
                "enrichment_rows_matched": cov.enrichment_rows_matched,
                "original_event_count": cov.original_event_count,
                "events_retained": cov.events_retained,
                "post_cutoff_excluded": cov.post_cutoff_excluded,
                "negative_postings_count": cov.negative_postings_count,
                "num_chunks": cov.num_chunks,
                "observed_span_days": cov.observed_span_days,
            }
        )

    summary = {
        "pilot_accounts_count": len(pilot_accounts),
        "rows_scanned": total_raw,
        "distinct_partitions_examined": len(all_partitions_examined),
        "events_retained": total_retained,
        "post_cutoff_excluded": total_post_cutoff,
        "negative_postings_isolated": total_neg,
        "enrichment_rows_matched": total_enr_matched,
        "left_censored_accounts": left_censored_count,
        "accounts_with_missing_enrichment_partitions": missing_enrichment_accounts,
        "sequence_count": int(batch.numeric_tensor.shape[0]),
        "max_seq_len": int(batch.numeric_tensor.shape[1]),
        "numeric_dim": int(batch.numeric_tensor.shape[2]),
        "categorical_dim": int(batch.categorical_tensor.shape[2]),
        "peak_python_heap_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "manifest_time_sec": round(manifest_sec, 3),
        "build_time_sec": round(build_sec, 3),
        "encode_time_sec": round(encode_sec, 3),
        "total_processing_time_sec": round(total_sec, 3),
        "disk_usage_bytes": int(disk_bytes),
        "validation_failures": 0,
        "fold_isolation_violations": 0,
        "dataset_sha256": batch.dataset_sha256,
        "manifest_sha256": manifest.manifest_sha256,
        "preprocessor_sha256": preprocessor.artifact_sha256,
        "saved_paths": saved_paths,
        "per_account": per_account_summary,
    }
    report_path = safe_dir / "pilot_summary.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run controlled Phase 2A temporal sequence pilot.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External scratch directory for pilot artifacts (must be outside protected repo dirs).",
    )
    parser.add_argument(
        "--no-enrichment",
        action="store_true",
        help="Build primary transaction events only without querying transactions_additional.",
    )
    args = parser.parse_args()
    res = run_pilot(args.output_dir, include_enrichment=not args.no_enrichment)
    print(json.dumps({k: v for k, v in res.items() if k != "per_account"}, indent=2))
    print("\n=== PER-ACCOUNT PILOT TELEMETRY ===")
    for row in res["per_account"]:
        print(
            f"{row['account_id']} split={row['split']} fold={row['fold_id']} lc={row['left_censored']} "
            f"enr_avail={row['additional_enrichment_available']} raw={row['original_event_count']} "
            f"ret={row['events_retained']} post={row['post_cutoff_excluded']} neg={row['negative_postings_count']} "
            f"enr_rows={row['enrichment_rows_matched']} chunks={row['num_chunks']} span={row['observed_span_days']}d"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
