"""
src/ml/motifs/transaction_semantics.py
Out-of-core DuckDB / PyArrow transaction loader with Parquet-footer account_id pruning
and verified Stage A semantic classifier.
Never loads the entire transaction corpus into Pandas and never silently caps history.
"""
from dataclasses import dataclass, field
from glob import glob
import os
from pathlib import Path
import threading
from typing import Dict, Iterable, List, Optional, Set, Tuple
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.config import settings
from src.ml.motifs.contracts import (
    CoverageStatus,
    HistoryCoverageReport,
    NegativePostingClass,
)


REQUIRED_TXN_COLUMNS = [
    "transaction_id",
    "account_id",
    "transaction_timestamp",
    "mcc_code",
    "channel",
    "amount",
    "txn_type",
    "counterparty_id",
]

DEFAULT_CUTOFF_UTC = "2025-06-30T23:59:59Z"
DEFAULT_HISTORY_START_UTC = "2020-07-01T00:00:00Z"

# Cached Parquet footer account_id row-group min/max index keyed by (resolved_path, mtime_ns, size)
_FOOTER_STATS_CACHE: Dict[Tuple[str, int, int], Tuple[bool, List[Tuple[str, str]]]] = {}
_FOOTER_STATS_LOCK = threading.RLock()


def clear_footer_stats_cache() -> None:
    """Clear the cached Parquet footer account_id bounds index."""
    with _FOOTER_STATS_LOCK:
        _FOOTER_STATS_CACHE.clear()


@dataclass
class PartitionLoadMetadata:
    total_source_partitions: int = 0
    candidate_partitions_matched: int = 0
    partitions_examined: List[str] = field(default_factory=list)
    partitions_with_rows: List[str] = field(default_factory=list)
    failed_partitions: List[str] = field(default_factory=list)
    fallback_unindexed_partitions: int = 0
    files_scanned: int = 0
    total_raw_rows: int = 0
    history_truncated: bool = False
    additional_enrichment_available: Optional[bool] = None
    additional_enrichment_note: Optional[str] = None


def _decode_stat_value(val: object) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _parse_utc_timestamps(series: pd.Series) -> pd.Series:
    """Parse mixed ISO/space timestamps deterministically in UTC across Pandas 1.5 and 2.x."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce", utc=True)
    if int(pd.__version__.split(".")[0]) >= 2:
        return pd.to_datetime(series, format="mixed", errors="coerce", utc=True)
    return pd.to_datetime(series, errors="coerce", utc=True)


def _normalize_partition_label(file_path: str) -> str:
    p = Path(os.path.abspath(file_path))
    tx_root = Path(os.path.abspath(str(settings.data_dir / "transactions")))
    try:
        return p.relative_to(tx_root).as_posix()
    except Exception:
        return f"{p.parent.name}/{p.name}" if p.parent.name else p.name


def _read_account_id_row_group_bounds(file_path: str) -> Tuple[bool, List[Tuple[str, str]]]:
    """
    Inspect a Parquet file footer for per-row-group account_id min/max statistics.
    Returns (has_complete_stats, [(min_acct, max_acct), ...]).
    Falls back conservatively (False, []) if statistics are absent or metadata read fails.
    """
    abs_path = os.path.normcase(os.path.abspath(file_path))
    try:
        st_info = os.stat(abs_path)
        cache_key = (abs_path, int(st_info.st_mtime_ns), int(st_info.st_size))
    except OSError:
        return False, []

    with _FOOTER_STATS_LOCK:
        cached = _FOOTER_STATS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        md = pq.read_metadata(abs_path)
        arrow_schema = md.schema.to_arrow_schema()
        col_idx = arrow_schema.get_field_index("account_id")
        if col_idx < 0 or md.num_row_groups <= 0 or md.num_columns != len(arrow_schema):
            res = (False, [])
            with _FOOTER_STATS_LOCK:
                _FOOTER_STATS_CACHE[cache_key] = res
            return res

        field_type = arrow_schema.field(col_idx).type
        is_str_like = (
            pa.types.is_string(field_type)
            or pa.types.is_large_string(field_type)
            or pa.types.is_binary(field_type)
            or pa.types.is_large_binary(field_type)
            or (
                pa.types.is_dictionary(field_type)
                and (pa.types.is_string(field_type.value_type) or pa.types.is_large_string(field_type.value_type))
            )
        )
        if not is_str_like or md.schema.column(col_idx).name != "account_id":
            res = (False, [])
            with _FOOTER_STATS_LOCK:
                _FOOTER_STATS_CACHE[cache_key] = res
            return res

        bounds: List[Tuple[str, str]] = []
        for rg_idx in range(md.num_row_groups):
            col_meta = md.row_group(rg_idx).column(col_idx)
            stats = col_meta.statistics
            if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
                res = (False, [])
                with _FOOTER_STATS_LOCK:
                    _FOOTER_STATS_CACHE[cache_key] = res
                return res
            lo = _decode_stat_value(stats.min)
            hi = _decode_stat_value(stats.max)
            if lo > hi:
                res = (False, [])
                with _FOOTER_STATS_LOCK:
                    _FOOTER_STATS_CACHE[cache_key] = res
                return res
            bounds.append((lo, hi))

        res = (True, bounds)
        with _FOOTER_STATS_LOCK:
            _FOOTER_STATS_CACHE[cache_key] = res
        return res
    except Exception:
        return False, []


def find_candidate_partitions_by_footer(
    account_id: str,
    files: List[str],
) -> Tuple[List[str], int, int]:
    """
    Prune Parquet partitions using cached footer account_id row-group min/max bounds.
    Conservatively includes any partition lacking complete min/max statistics.
    Returns: (candidate_files, files_with_stats, fallback_unindexed_files).
    """
    candidates: List[str] = []
    with_stats = 0
    fallback_unindexed = 0
    target = str(account_id)

    for f in files:
        has_stats, bounds = _read_account_id_row_group_bounds(f)
        if not has_stats:
            candidates.append(f)
            fallback_unindexed += 1
            continue
        with_stats += 1
        if any(lo <= target <= hi for lo, hi in bounds):
            candidates.append(f)

    return candidates, with_stats, fallback_unindexed


def _check_additional_enrichment(partition_labels: List[str]) -> Tuple[Optional[bool], Optional[str]]:
    if not partition_labels:
        return (
            None,
            "No source partitions examined; transactions_additional enrichment applicability not evaluated.",
        )

    add_root = settings.data_dir / "transactions_additional"
    missing: List[str] = []
    try:
        for label in partition_labels:
            exact_path = add_root / label
            if exact_path.exists():
                continue
            rel = Path(label)
            parent_dir = add_root / rel.parent
            stem = rel.stem
            # Handle split additional partitions such as batch-4/part_0310a.parquet, part_0310b.parquet
            # without matching unrelated numeric suffixes (e.g., part_1 matching part_10).
            if parent_dir.exists() and any(
                (p.stem == stem or (p.stem.startswith(stem) and not p.stem[len(stem):][:1].isdigit()))
                for p in parent_dir.glob(f"{stem}*.parquet")
            ):
                continue
            missing.append(label)
    except OSError as exc:
        return (
            False,
            f"Unable to verify transactions_additional enrichment ({exc}); "
            "primary transaction schema remains complete for motif detection.",
        )

    if not missing:
        return (
            True,
            f"Matching transactions_additional files exist for all {len(partition_labels)} examined partition(s); "
            "motif rules rely strictly on primary transaction columns.",
        )
    return (
        False,
        f"Missing transactions_additional enrichment for {len(missing)}/{len(partition_labels)} examined "
        f"partition(s) ({', '.join(missing)}); primary transaction schema remains complete for motif detection.",
    )


def _query_duckdb_partitions(
    con: duckdb.DuckDBPyConnection,
    posix_files: List[str],
    account_id: str,
) -> pd.DataFrame:
    cols_sql = ", ".join(REQUIRED_TXN_COLUMNS)
    return con.execute(
        f"SELECT {cols_sql}, filename AS _source_file "
        "FROM read_parquet(?, filename=true) WHERE account_id = ?",
        [posix_files, account_id],
    ).df()


def load_account_transactions_with_coverage(
    account_id: str,
    txn_files: Optional[List[str]] = None,
    max_events: Optional[int] = None,
    use_footer_pruning: Optional[bool] = None,
) -> Tuple[pd.DataFrame, PartitionLoadMetadata]:
    """
    Stream all matching rows for a single account directly via DuckDB predicate pushdown,
    applying cached Parquet-footer account_id min/max pruning when txn_files is not explicitly provided.
    Returns (df, PartitionLoadMetadata). Never silently truncates; sets history_truncated=True
    only when max_events is explicitly provided and exceeded, and records failed partitions explicitly.
    """
    if max_events is not None and max_events < 0:
        raise ValueError("max_events must be non-negative")

    files = (
        sorted(txn_files)
        if txn_files is not None
        else sorted(glob(str(settings.data_dir / "transactions" / "batch-*" / "*.parquet")))
    )
    total_source = len(files)
    if not files:
        add_avail, add_note = _check_additional_enrichment([])
        return (
            pd.DataFrame(columns=REQUIRED_TXN_COLUMNS),
            PartitionLoadMetadata(
                total_source_partitions=0,
                additional_enrichment_available=add_avail,
                additional_enrichment_note=add_note,
            ),
        )

    should_prune = (txn_files is None) if use_footer_pruning is None else bool(use_footer_pruning)
    if should_prune:
        candidate_files, _, fallback_cnt = find_candidate_partitions_by_footer(account_id, files)
    else:
        candidate_files = files
        fallback_cnt = 0

    examined_labels = [_normalize_partition_label(f) for f in candidate_files]
    if not candidate_files:
        add_avail, add_note = _check_additional_enrichment([])
        return (
            pd.DataFrame(columns=REQUIRED_TXN_COLUMNS),
            PartitionLoadMetadata(
                total_source_partitions=total_source,
                candidate_partitions_matched=0,
                partitions_examined=[],
                partitions_with_rows=[],
                failed_partitions=[],
                fallback_unindexed_partitions=fallback_cnt,
                files_scanned=0,
                total_raw_rows=0,
                history_truncated=False,
                additional_enrichment_available=add_avail,
                additional_enrichment_note=add_note,
            ),
        )

    posix_candidates = [Path(p).as_posix() for p in candidate_files]
    failed_partitions: List[str] = []
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        try:
            df = _query_duckdb_partitions(con, posix_candidates, account_id)
        except Exception:
            # Per-partition fallback so one unreadable partition flags PARTIAL instead of losing valid partitions
            frames: List[pd.DataFrame] = []
            for raw_path, posix_path in zip(candidate_files, posix_candidates):
                try:
                    part_df = _query_duckdb_partitions(con, [posix_path], account_id)
                    if not part_df.empty:
                        frames.append(part_df)
                except Exception:
                    failed_partitions.append(_normalize_partition_label(raw_path))
            df = (
                pd.concat(frames, ignore_index=True)
                if frames
                else pd.DataFrame(columns=REQUIRED_TXN_COLUMNS + ["_source_file"])
            )
    finally:
        con.close()

    partitions_with_rows: List[str] = []
    if "_source_file" in df.columns:
        if not df.empty:
            unique_sources = df["_source_file"].dropna().unique().tolist()
            partitions_with_rows = sorted(
                {_normalize_partition_label(str(p)) for p in unique_sources}
            )
        df = df.drop(columns=["_source_file"])

    total_raw = len(df)
    truncated = False
    if max_events is not None and total_raw > max_events:
        parsed = _parse_utc_timestamps(df["transaction_timestamp"])
        df = (
            df.assign(_ts_sort=parsed)
            .sort_values(by=["_ts_sort", "transaction_id"], ascending=True, na_position="first")
            .drop(columns=["_ts_sort"])
        )
        df = df.iloc[0:0].copy() if max_events == 0 else df.iloc[-max_events:].copy()
        truncated = True

    enrichment_target = partitions_with_rows if partitions_with_rows else examined_labels
    add_avail, add_note = _check_additional_enrichment(enrichment_target)

    meta = PartitionLoadMetadata(
        total_source_partitions=total_source,
        candidate_partitions_matched=len(candidate_files),
        partitions_examined=examined_labels,
        partitions_with_rows=partitions_with_rows,
        failed_partitions=sorted(set(failed_partitions)),
        fallback_unindexed_partitions=fallback_cnt,
        files_scanned=len(candidate_files),
        total_raw_rows=total_raw,
        history_truncated=truncated,
        additional_enrichment_available=add_avail,
        additional_enrichment_note=add_note,
    )
    return df, meta


def load_account_transactions_out_of_core(
    account_id: str,
    txn_files: Optional[List[str]] = None,
    max_events: Optional[int] = None,
    use_footer_pruning: Optional[bool] = None,
) -> Tuple[pd.DataFrame, int, int, bool]:
    """
    Backwards-compatible wrapper around load_account_transactions_with_coverage.
    Returns: (df, files_scanned, total_raw_rows, history_truncated).
    """
    df, meta = load_account_transactions_with_coverage(
        account_id=account_id,
        txn_files=txn_files,
        max_events=max_events,
        use_footer_pruning=use_footer_pruning,
    )
    return df, meta.files_scanned, meta.total_raw_rows, meta.history_truncated


def normalize_and_classify_transactions(
    raw_df: pd.DataFrame,
    account_id: str,
    observation_cutoff: str = DEFAULT_CUTOFF_UTC,
    dataset_history_start: str = DEFAULT_HISTORY_START_UTC,
    account_opening_date: Optional[str] = None,
    system_counterparties: Optional[Iterable[str]] = None,
    raw_events_scanned: Optional[int] = None,
    history_truncated: bool = False,
    truncation_limit: Optional[int] = None,
    load_metadata: Optional[PartitionLoadMetadata] = None,
) -> Tuple[pd.DataFrame, HistoryCoverageReport, bool]:
    """
    Deterministically clean, deduplicate, cutoff-filter, sort, and semantically classify
    account transactions based on verified RBIH NFPC Phase 2 ledger behavior:
      - Positive 'C' (amount > 0) -> POSITIVE_INFLOW
      - Positive 'D' (amount > 0) -> POSITIVE_OUTFLOW
      - Negative amount (< 0) on 'C' or 'D' -> NEGATIVE_REVERSAL_OR_ADJUSTMENT
      - Unrecognized txn_type -> AMBIGUOUS_DIRECTION (marks direction-dependent rules UNSUPPORTED)
    """
    sys_cps: Set[str] = set(system_counterparties or {"BANK_INTEREST"})
    cutoff_ts = pd.Timestamp(observation_cutoff)
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    else:
        cutoff_ts = cutoff_ts.tz_convert("UTC")

    hist_start_ts = pd.Timestamp(dataset_history_start)
    if hist_start_ts.tzinfo is None:
        hist_start_ts = hist_start_ts.tz_localize("UTC")
    else:
        hist_start_ts = hist_start_ts.tz_convert("UTC")

    raw_count = int(raw_events_scanned if raw_events_scanned is not None else len(raw_df))

    lmeta = load_metadata or PartitionLoadMetadata()
    failed_parts = list(lmeta.failed_partitions)
    cov_status = (
        CoverageStatus.PARTIAL
        if (history_truncated or len(failed_parts) > 0)
        else CoverageStatus.COMPLETE
    )

    left_censored = False
    left_censor_note: Optional[str] = None
    if account_opening_date:
        open_ts = pd.to_datetime(account_opening_date, errors="coerce", utc=True)
        if pd.notna(open_ts) and open_ts < hist_start_ts:
            left_censored = True
            left_censor_note = (
                f"Account opened on {account_opening_date} prior to extract start "
                f"{hist_start_ts.strftime('%Y-%m-%d')}; pre-extract activity is unobservable."
            )

    if raw_df is None or raw_df.empty:
        notes = ["No observable transaction rows for this account."]
        if failed_parts:
            notes.append(f"Failed reading {len(failed_parts)} partition(s): {', '.join(failed_parts)}.")
        if lmeta.fallback_unindexed_partitions > 0:
            notes.append(
                f"Conservatively scanned {lmeta.fallback_unindexed_partitions} partition(s) lacking Parquet account_id min/max statistics."
            )
        if lmeta.additional_enrichment_note:
            notes.append(lmeta.additional_enrichment_note)
        cov = HistoryCoverageReport(
            account_opening_date=account_opening_date,
            dataset_history_start=hist_start_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            observation_cutoff=cutoff_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            coverage_status=cov_status,
            total_source_partitions=lmeta.total_source_partitions,
            candidate_partitions_matched=lmeta.candidate_partitions_matched,
            partitions_examined=list(lmeta.partitions_examined),
            partitions_with_rows=list(lmeta.partitions_with_rows),
            failed_partitions=failed_parts,
            left_censored=left_censored,
            left_censoring_note=left_censor_note,
            raw_events_scanned=raw_count,
            excluded_events_total=raw_count if history_truncated else 0,
            history_truncated=history_truncated,
            truncation_limit=truncation_limit if history_truncated else None,
            additional_enrichment_available=lmeta.additional_enrichment_available,
            additional_enrichment_note=lmeta.additional_enrichment_note,
            coverage_notes=notes,
        )
        empty_cols = list(REQUIRED_TXN_COLUMNS) + [
            "ts_utc",
            "amount_num",
            "txn_type_clean",
            "flow_class",
            "cp_clean",
            "is_system_counterparty",
        ]
        return pd.DataFrame(columns=empty_cols), cov, True

    df = raw_df.copy()
    if "account_id" in df.columns:
        df = df[df["account_id"].astype(str) == str(account_id)].copy()

    truncated_excluded = max(0, raw_count - len(df)) if history_truncated else 0

    # Parse mixed ISO / space timestamps deterministically in UTC (Pandas 1.5 & 2.x compatible)
    ts_series = _parse_utc_timestamps(df["transaction_timestamp"])
    df["ts_utc"] = ts_series
    missing_ts_mask = df["ts_utc"].isna()
    missing_ts_count = int(missing_ts_mask.sum())
    df = df[~missing_ts_mask].copy()

    # Strict temporal cutoff enforcement
    post_cutoff_mask = df["ts_utc"] > cutoff_ts
    post_cutoff_count = int(post_cutoff_mask.sum())
    df = df[~post_cutoff_mask].copy()

    # Ensure deterministic sort order prior to deduplication (input-order independence)
    df["transaction_id"] = df["transaction_id"].fillna("").astype(str)
    df = df.sort_values(by=["ts_utc", "transaction_id"], ascending=True, kind="mergesort")

    # Deduplicate non-empty transaction_ids explicitly
    non_empty_tid = df["transaction_id"] != ""
    dup_count = 0
    if non_empty_tid.any():
        dup_mask = non_empty_tid & df.duplicated(subset=["transaction_id"], keep="first")
        dup_count = int(dup_mask.sum())
        df = df[~dup_mask].copy()

    df = df.reset_index(drop=True)

    # Direction & negative-posting classification
    amt_num = pd.to_numeric(df["amount"], errors="coerce")
    df["amount_num"] = amt_num
    t_type = df["txn_type"].fillna("").astype(str).str.strip().str.upper()
    df["txn_type_clean"] = t_type

    classes: List[str] = []
    ambiguous_count = 0
    for a, tt in zip(df["amount_num"].tolist(), df["txn_type_clean"].tolist()):
        if pd.isna(a) or not np.isfinite(a) or a == 0.0:
            classes.append(NegativePostingClass.ZERO_OR_INVALID.value)
        elif a < 0.0:
            classes.append(NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value)
        elif tt == "C":
            classes.append(NegativePostingClass.POSITIVE_INFLOW.value)
        elif tt == "D":
            classes.append(NegativePostingClass.POSITIVE_OUTFLOW.value)
        else:
            classes.append(NegativePostingClass.AMBIGUOUS_DIRECTION.value)
            ambiguous_count += 1

    df["flow_class"] = classes
    direction_verified = ambiguous_count == 0

    # Counterparty hygiene: separate missing/null & system postings (e.g., BANK_INTEREST)
    cp_raw = df["counterparty_id"] if "counterparty_id" in df.columns else pd.Series([None] * len(df))
    cp_clean: List[Optional[str]] = []
    is_sys_cp: List[bool] = []
    missing_cp_count = 0
    system_cp_count = 0

    for val in cp_raw.tolist():
        if pd.isna(val) or str(val).strip() == "":
            cp_clean.append(None)
            is_sys_cp.append(False)
            missing_cp_count += 1
        else:
            s = str(val).strip()
            if s in sys_cps:
                cp_clean.append(s)
                is_sys_cp.append(True)
                system_cp_count += 1
            else:
                cp_clean.append(s)
                is_sys_cp.append(False)

    df["cp_clean"] = cp_clean
    df["is_system_counterparty"] = is_sys_cp

    neg_mask = df["flow_class"] == NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value
    neg_count = int(neg_mask.sum())
    neg_delta = round(float(df.loc[neg_mask, "amount_num"].sum()), 2) if neg_count > 0 else 0.0

    pos_in_cnt = int((df["flow_class"] == NegativePostingClass.POSITIVE_INFLOW.value).sum())
    pos_out_cnt = int((df["flow_class"] == NegativePostingClass.POSITIVE_OUTFLOW.value).sum())

    if not df.empty:
        earliest = df["ts_utc"].min()
        latest = df["ts_utc"].max()
        span_days = int(max(0, (latest - earliest).days))
        earliest_iso = earliest.strftime("%Y-%m-%dT%H:%M:%SZ")
        latest_iso = latest.strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        earliest_iso = None
        latest_iso = None
        span_days = 0

    excluded_total = post_cutoff_count + missing_ts_count + dup_count + truncated_excluded

    notes: List[str] = []
    if post_cutoff_count > 0:
        notes.append(f"Excluded {post_cutoff_count} post-cutoff events after {cutoff_ts.strftime('%Y-%m-%dT%H:%M:%SZ')}.")
    if neg_count > 0:
        notes.append(
            f"Isolated {neg_count} negative postings (total delta {neg_delta:.2f} INR) from gross inflow/outflow totals."
        )
    if dup_count > 0:
        notes.append(f"Deduplicated {dup_count} duplicate transaction_id rows.")
    if missing_ts_count > 0:
        notes.append(f"Excluded {missing_ts_count} rows with missing or unparseable timestamps.")
    if history_truncated:
        notes.append(f"Explicit history cap {truncation_limit} applied across {raw_count} raw events.")
    if failed_parts:
        notes.append(f"Failed reading {len(failed_parts)} partition(s): {', '.join(failed_parts)}.")
    if lmeta.fallback_unindexed_partitions > 0:
        notes.append(
            f"Conservatively scanned {lmeta.fallback_unindexed_partitions} partition(s) lacking Parquet account_id min/max statistics."
        )
    if lmeta.additional_enrichment_note:
        notes.append(lmeta.additional_enrichment_note)
    if not direction_verified:
        notes.append(
            f"Encountered {ambiguous_count} rows with unverified txn_type; direction-dependent motifs marked UNSUPPORTED."
        )

    coverage = HistoryCoverageReport(
        account_opening_date=account_opening_date,
        dataset_history_start=hist_start_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        observation_cutoff=cutoff_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        coverage_status=cov_status,
        total_source_partitions=lmeta.total_source_partitions,
        candidate_partitions_matched=lmeta.candidate_partitions_matched,
        partitions_examined=list(lmeta.partitions_examined),
        partitions_with_rows=list(lmeta.partitions_with_rows),
        failed_partitions=failed_parts,
        left_censored=left_censored,
        left_censoring_note=left_censor_note,
        earliest_observed_ts=earliest_iso,
        latest_observed_ts=latest_iso,
        observed_span_days=span_days,
        raw_events_scanned=raw_count,
        valid_events_retained=len(df),
        excluded_events_total=excluded_total,
        positive_inflow_count=pos_in_cnt,
        positive_outflow_count=pos_out_cnt,
        post_cutoff_excluded=post_cutoff_count,
        missing_timestamp_excluded=missing_ts_count,
        duplicate_ids_removed=dup_count,
        negative_postings_isolated=neg_count,
        negative_postings_total_delta=neg_delta,
        ambiguous_direction_count=ambiguous_count,
        missing_counterparty_count=missing_cp_count,
        system_counterparty_count=system_cp_count,
        history_truncated=history_truncated,
        truncation_limit=truncation_limit if history_truncated else None,
        additional_enrichment_available=lmeta.additional_enrichment_available,
        additional_enrichment_note=lmeta.additional_enrichment_note,
        coverage_notes=notes,
    )
    return df, coverage, direction_verified
