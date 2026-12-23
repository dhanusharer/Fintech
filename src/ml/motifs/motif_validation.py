"""
src/ml/motifs/motif_validation.py
Controlled pilot runner and performance telemetry helper for Phase 1B.
Does not execute an unbounded 396-partition full-dataset materialization.
"""
import time
import tracemalloc
from typing import Any, Dict, List, Optional

from src.data.store import account_store
from src.ml.motifs.motif_detector import TemporalMotifDetector
from src.ml.motifs.transaction_semantics import load_account_transactions_with_coverage


def run_controlled_pilot(
    account_ids: List[str],
    txn_files: Optional[List[str]] = None,
    detector: Optional[TemporalMotifDetector] = None,
) -> Dict[str, Any]:
    """
    Execute bounded motif detection across a small controlled pilot sample and capture
    query latency, detection latency, peak Python heap memory, partitions examined, motif counts, and episode counts.
    When txn_files is None, automatically applies cached Parquet-footer account_id pruning across the 396 primary files.
    """
    if not account_store.is_loaded:
        account_store.load()

    det = detector or TemporalMotifDetector()
    per_account: List[Dict[str, Any]] = []
    source_files_configured = len(txn_files) if txn_files is not None else 0

    tracemalloc.start()
    try:
        for aid in account_ids:
            opening_date = None
            if account_store.has_account(aid):
                opening_date = account_store.get_account_record(aid).get("account_opening_date")

            t0 = time.perf_counter()
            raw_df, load_meta = load_account_transactions_with_coverage(
                account_id=aid,
                txn_files=txn_files,
            )
            t_query = time.perf_counter() - t0
            source_files_configured = max(source_files_configured, load_meta.total_source_partitions)

            t1 = time.perf_counter()
            res = det.detect_from_dataframe(
                account_id=aid,
                raw_df=raw_df,
                account_opening_date=str(opening_date) if opening_date else None,
                raw_events_scanned=load_meta.total_raw_rows,
                history_truncated=load_meta.history_truncated,
                load_metadata=load_meta,
            )
            t_detect = time.perf_counter() - t1

            ep_by_type: Dict[str, int] = {}
            for ep in res.episodes:
                ep_by_type[ep.motif_type.value] = ep_by_type.get(ep.motif_type.value, 0) + 1

            per_account.append(
                {
                    "account_id": aid,
                    "coverage_status": res.coverage_status.value,
                    "total_source_partitions": res.history_coverage.total_source_partitions,
                    "candidate_partitions_matched": res.history_coverage.candidate_partitions_matched,
                    "partitions_examined": res.partitions_examined,
                    "partitions_with_rows": res.history_coverage.partitions_with_rows,
                    "files_scanned": load_meta.files_scanned,
                    "raw_events": load_meta.total_raw_rows,
                    "valid_events": res.history_coverage.valid_events_retained,
                    "excluded_events_total": res.history_coverage.excluded_events_total,
                    "post_cutoff_excluded": res.history_coverage.post_cutoff_excluded,
                    "negative_postings_isolated": res.history_coverage.negative_postings_isolated,
                    "observed_span_days": res.history_coverage.observed_span_days,
                    "left_censored": res.history_coverage.left_censored,
                    "additional_enrichment_available": res.history_coverage.additional_enrichment_available,
                    "query_latency_sec": round(t_query, 4),
                    "detection_time_sec": round(t_detect, 4),
                    "motif_count": len(res.motifs),
                    "episode_count": len(res.episodes),
                    "episodes_by_type": ep_by_type,
                    "motifs_by_type": {
                        ev.motif_type.value: {
                            "status": ev.detection_status.value,
                            "rule_status": ev.rule_status.value,
                            "count": ev.candidate_count,
                        }
                        for ev in res.rule_evaluations
                    },
                }
            )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return {
        "pilot_accounts_count": len(account_ids),
        "source_files_configured": source_files_configured,
        "peak_memory_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        "accounts": per_account,
    }
