"""
src/ml/temporal/sequence_builder.py
Out-of-core transaction-to-event sequence builder reusing Phase 1 verified
partition pruning, UTC cutoff enforcement, deduplication, and direction semantics.

Optional transactions_additional enrichment is strictly isolated: missing enrichment
files (such as the 86 batch-4 partitions) never prevent primary sequence construction.
"""
from bisect import bisect_left
from glob import glob
import os
from pathlib import Path
import threading
from typing import Dict, List, Optional, Sequence, Set, Tuple
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.config import settings
from src.ml.motifs.contracts import HistoryCoverageReport, NegativePostingClass
from src.ml.motifs.transaction_semantics import (
    DEFAULT_CUTOFF_UTC,
    DEFAULT_HISTORY_START_UTC,
    REQUIRED_TXN_COLUMNS,
    PartitionLoadMetadata,
    _check_additional_enrichment,
    _normalize_partition_label,
    find_candidate_partitions_by_footer,
    load_account_transactions_with_coverage,
    normalize_and_classify_transactions,
)
from src.ml.temporal.event_schema import (
    MISSING_TOKEN,
    SequenceCoverageMetadata,
    classify_counterparty_type,
)
from src.ml.temporal.time_encoding import compute_temporal_arrays

ENRICHMENT_COLUMNS = [
    "transaction_id",
    "mnemonic_code",
    "latitude",
    "longitude",
    "ip_address",
    "balance_after_transaction",
    "part_transaction_type",
    "atm_deposit_channel_code",
    "transaction_sub_type",
]


def _normalize_cat_token(val: object) -> str:
    if val is None or pd.isna(val):
        return MISSING_TOKEN
    s = str(val).strip().upper()
    return MISSING_TOKEN if s == "" else s


def _normalize_mcc_token(val: object) -> str:
    if val is None or pd.isna(val):
        return MISSING_TOKEN
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if not np.isfinite(val):
            return MISSING_TOKEN
        return str(int(round(val))) if float(val).is_integer() else str(val)
    s = str(val).strip()
    if s == "":
        return MISSING_TOKEN
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s.upper()


_ENRICHMENT_FOOTER_CACHE: Dict[Tuple[str, int, int], Tuple[bool, List[Tuple[str, str]]]] = {}
_ENRICHMENT_FOOTER_LOCK = threading.RLock()


def clear_enrichment_footer_cache() -> None:
    with _ENRICHMENT_FOOTER_LOCK:
        _ENRICHMENT_FOOTER_CACHE.clear()


def _read_transaction_id_bounds(file_path: str) -> Tuple[bool, List[Tuple[str, str]]]:
    abs_path = os.path.normcase(os.path.abspath(file_path))
    try:
        st_info = os.stat(abs_path)
        cache_key = (abs_path, int(st_info.st_mtime_ns), int(st_info.st_size))
    except OSError:
        return False, []

    with _ENRICHMENT_FOOTER_LOCK:
        cached = _ENRICHMENT_FOOTER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        md = pq.read_metadata(abs_path)
        arrow_schema = md.schema.to_arrow_schema()
        col_idx = arrow_schema.get_field_index("transaction_id")
        if col_idx < 0 or md.num_row_groups <= 0:
            res: Tuple[bool, List[Tuple[str, str]]] = (False, [])
            with _ENRICHMENT_FOOTER_LOCK:
                _ENRICHMENT_FOOTER_CACHE[cache_key] = res
            return res

        field_type = arrow_schema.field(col_idx).type
        is_str = (
            pa.types.is_string(field_type)
            or pa.types.is_large_string(field_type)
            or pa.types.is_binary(field_type)
            or pa.types.is_large_binary(field_type)
        )
        if not is_str:
            res = (False, [])
            with _ENRICHMENT_FOOTER_LOCK:
                _ENRICHMENT_FOOTER_CACHE[cache_key] = res
            return res

        bounds: List[Tuple[str, str]] = []
        for rg_idx in range(md.num_row_groups):
            stats = md.row_group(rg_idx).column(col_idx).statistics
            if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
                res = (False, [])
                with _ENRICHMENT_FOOTER_LOCK:
                    _ENRICHMENT_FOOTER_CACHE[cache_key] = res
                return res
            lo = stats.min.decode("utf-8", errors="replace") if isinstance(stats.min, bytes) else str(stats.min)
            hi = stats.max.decode("utf-8", errors="replace") if isinstance(stats.max, bytes) else str(stats.max)
            if lo > hi:
                res = (False, [])
                with _ENRICHMENT_FOOTER_LOCK:
                    _ENRICHMENT_FOOTER_CACHE[cache_key] = res
                return res
            bounds.append((lo, hi))

        res = (True, bounds)
        with _ENRICHMENT_FOOTER_LOCK:
            _ENRICHMENT_FOOTER_CACHE[cache_key] = res
        return res
    except Exception:
        return False, []


def _resolve_additional_files_for_tids(
    transaction_ids: List[str],
    partition_labels: List[str],
    additional_dir: Optional[Path] = None,
) -> List[str]:
    """
    Locate matching transactions_additional Parquet partitions using transaction_id
    footer min/max bounds (because transactions_additional chunks ~1.28M rows per file
    across 311 files rather than aligning 1:1 with the 396 primary partition numbers).
    Falls back conservatively to filename-matching/unindexed inclusion when stats are absent.
    """
    add_root = additional_dir if additional_dir is not None else (settings.data_dir / "transactions_additional")
    if not add_root.exists() or not transaction_ids:
        return []

    all_add_files = sorted(glob(str(add_root / "batch-*" / "*.parquet")))
    if not all_add_files:
        all_add_files = sorted(str(p) for p in add_root.glob("*.parquet"))
    if not all_add_files:
        return []

    tids = [t for t in transaction_ids if t]
    if not tids:
        return []
    sorted_tids = sorted(set(tids))

    matched: List[str] = []
    for fpath in all_add_files:
        has_stats, bounds = _read_transaction_id_bounds(fpath)
        if not has_stats:
            matched.append(fpath)
            continue
        for lo, hi in bounds:
            idx = bisect_left(sorted_tids, lo)
            if idx < len(sorted_tids) and sorted_tids[idx] <= hi:
                matched.append(fpath)
                break

    # Also honor explicit partition_labels fallback if custom layout omits batch-* globs
    if not matched and partition_labels:
        for label in partition_labels:
            cand = add_root / Path(label)
            if cand.exists():
                matched.append(str(cand))
    return matched


def _load_enrichment_for_transactions(
    transaction_ids: List[str],
    partition_labels: List[str],
    additional_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Safely query transactions_additional for a bounded account transaction_id list.
    Returns privacy-filtered columns (availability booleans + categoricals + numeric balance),
    never propagating raw IP addresses or latitude/longitude coordinates.
    """
    cols_out = [
        "transaction_id",
        "enrichment_row_available",
        "balance_available",
        "signed_log1p_balance_after",
        "geo_available",
        "ip_available",
        "atm_deposit_available",
        "part_transaction_type",
        "transaction_sub_type",
        "atm_deposit_channel_code",
    ]
    if not transaction_ids:
        return pd.DataFrame(columns=cols_out)

    add_files = _resolve_additional_files_for_tids(
        transaction_ids=transaction_ids,
        partition_labels=partition_labels,
        additional_dir=additional_dir,
    )
    if not add_files:
        return pd.DataFrame(columns=cols_out)

    posix_files = [Path(p).as_posix() for p in add_files]
    con = duckdb.connect()
    try:
        con.register("_target_tids", pd.DataFrame({"transaction_id": list(dict.fromkeys(transaction_ids))}))
        sql = (
            "SELECT "
            "  a.transaction_id, "
            "  a.balance_after_transaction, "
            "  a.latitude, "
            "  a.longitude, "
            "  a.ip_address, "
            "  a.part_transaction_type, "
            "  a.atm_deposit_channel_code, "
            "  a.transaction_sub_type "
            "FROM read_parquet(?) a "
            "INNER JOIN _target_tids t ON a.transaction_id = t.transaction_id"
        )
        raw_add = con.execute(sql, [posix_files]).df()
    except Exception:
        return pd.DataFrame(columns=cols_out)
    finally:
        con.close()

    if raw_add.empty:
        return pd.DataFrame(columns=cols_out)

    raw_add = raw_add.drop_duplicates(subset=["transaction_id"], keep="first").reset_index(drop=True)
    bal_num = pd.to_numeric(raw_add["balance_after_transaction"], errors="coerce").to_numpy(dtype=np.float64)
    bal_avail = np.isfinite(bal_num)
    signed_bal = np.zeros(len(raw_add), dtype=np.float32)
    signed_bal[bal_avail] = (
        np.sign(bal_num[bal_avail]) * np.log1p(np.abs(bal_num[bal_avail]))
    ).astype(np.float32)

    lat_ok = pd.to_numeric(raw_add["latitude"], errors="coerce").notna().to_numpy()
    lon_ok = pd.to_numeric(raw_add["longitude"], errors="coerce").notna().to_numpy()
    geo_avail = (lat_ok & lon_ok).astype(np.float32)

    ip_series = raw_add["ip_address"].fillna("").astype(str).str.strip()
    ip_avail = (ip_series != "").to_numpy(dtype=np.float32)

    atm_tokens = [_normalize_cat_token(v) for v in raw_add["atm_deposit_channel_code"].tolist()]
    atm_avail = np.asarray([0.0 if t == MISSING_TOKEN else 1.0 for t in atm_tokens], dtype=np.float32)

    return pd.DataFrame(
        {
            "transaction_id": raw_add["transaction_id"].astype(str).tolist(),
            "enrichment_row_available": np.ones(len(raw_add), dtype=np.float32),
            "balance_available": bal_avail.astype(np.float32),
            "signed_log1p_balance_after": signed_bal,
            "geo_available": geo_avail,
            "ip_available": ip_avail,
            "atm_deposit_available": atm_avail,
            "part_transaction_type": [_normalize_cat_token(v) for v in raw_add["part_transaction_type"].tolist()],
            "transaction_sub_type": [_normalize_cat_token(v) for v in raw_add["transaction_sub_type"].tolist()],
            "atm_deposit_channel_code": atm_tokens,
        }
    )


def build_event_frame_from_dataframe(
    raw_df: pd.DataFrame,
    account_id: str,
    observation_cutoff: str = DEFAULT_CUTOFF_UTC,
    dataset_history_start: str = DEFAULT_HISTORY_START_UTC,
    account_opening_date: Optional[str] = None,
    raw_events_scanned: Optional[int] = None,
    history_truncated: bool = False,
    truncation_limit: Optional[int] = None,
    load_metadata: Optional[PartitionLoadMetadata] = None,
    include_enrichment: bool = False,
    enrichment_df: Optional[pd.DataFrame] = None,
    additional_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, SequenceCoverageMetadata]:
    """
    Clean, cutoff-filter, deduplicate, sort chronologically, and compute canonical
    primary + optional enrichment event columns for a single account without any target labels or PII.
    """
    clean_df, cov_report, _ = normalize_and_classify_transactions(
        raw_df=raw_df,
        account_id=account_id,
        observation_cutoff=observation_cutoff,
        dataset_history_start=dataset_history_start,
        account_opening_date=account_opening_date,
        raw_events_scanned=raw_events_scanned,
        history_truncated=history_truncated,
        truncation_limit=truncation_limit,
        load_metadata=load_metadata,
    )

    n = len(clean_df)
    if n == 0:
        empty = pd.DataFrame(
            {
                "transaction_id": pd.Series([], dtype=str),
                "ts_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
                "ts_ns": pd.Series([], dtype=np.int64),
                "dt_prev_sec": pd.Series([], dtype=np.float64),
                "log1p_abs_amount": pd.Series([], dtype=np.float32),
                "signed_log1p_amount": pd.Series([], dtype=np.float32),
                "delta_t_log1p_sec": pd.Series([], dtype=np.float32),
                "delta_t_hours_clipped": pd.Series([], dtype=np.float32),
                "delta_since_last_inflow_log1p": pd.Series([], dtype=np.float32),
                "delta_since_last_outflow_log1p": pd.Series([], dtype=np.float32),
                "elapsed_since_window_start_log1p": pd.Series([], dtype=np.float32),
                "is_first_event": pd.Series([], dtype=np.float32),
                "hour_sin": pd.Series([], dtype=np.float32),
                "hour_cos": pd.Series([], dtype=np.float32),
                "dow_sin": pd.Series([], dtype=np.float32),
                "dow_cos": pd.Series([], dtype=np.float32),
                "is_weekend": pd.Series([], dtype=np.float32),
                "has_prior_inflow": pd.Series([], dtype=np.float32),
                "has_prior_outflow": pd.Series([], dtype=np.float32),
                "is_negative_posting": pd.Series([], dtype=np.float32),
                "is_zero_or_invalid_amount": pd.Series([], dtype=np.float32),
                "counterparty_available": pd.Series([], dtype=np.float32),
                "is_system_counterparty": pd.Series([], dtype=np.float32),
                "flow_class": pd.Series([], dtype=str),
                "txn_type": pd.Series([], dtype=str),
                "channel": pd.Series([], dtype=str),
                "mcc_code": pd.Series([], dtype=str),
                "counterparty_type": pd.Series([], dtype=str),
            }
        )
        if include_enrichment:
            empty["enrichment_row_available"] = pd.Series([], dtype=np.float32)
            empty["balance_available"] = pd.Series([], dtype=np.float32)
            empty["signed_log1p_balance_after"] = pd.Series([], dtype=np.float32)
            empty["geo_available"] = pd.Series([], dtype=np.float32)
            empty["ip_available"] = pd.Series([], dtype=np.float32)
            empty["atm_deposit_available"] = pd.Series([], dtype=np.float32)
            empty["part_transaction_type"] = pd.Series([], dtype=str)
            empty["transaction_sub_type"] = pd.Series([], dtype=str)
            empty["atm_deposit_channel_code"] = pd.Series([], dtype=str)
        cov = _to_sequence_coverage(account_id, cov_report, enrichment_rows_matched=0)
        return empty, cov

    flow_list = clean_df["flow_class"].astype(str).tolist()
    t_arrays = compute_temporal_arrays(clean_df["ts_utc"], flow_list)

    amt_raw = pd.to_numeric(clean_df["amount_num"], errors="coerce").to_numpy(dtype=np.float64)
    amt_finite = np.where(np.isfinite(amt_raw), amt_raw, 0.0)
    log1p_abs = np.log1p(np.abs(amt_finite)).astype(np.float32)
    signed_log1p = (np.sign(amt_finite) * np.log1p(np.abs(amt_finite))).astype(np.float32)

    is_neg = np.asarray(
        [1.0 if fc == NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value else 0.0 for fc in flow_list],
        dtype=np.float32,
    )
    is_zero_inv = np.asarray(
        [1.0 if fc == NegativePostingClass.ZERO_OR_INVALID.value else 0.0 for fc in flow_list],
        dtype=np.float32,
    )

    txn_types = [
        MISSING_TOKEN if tt == "" else tt
        for tt in clean_df["txn_type_clean"].astype(str).tolist()
    ]
    channels = [_normalize_cat_token(v) for v in clean_df["channel"].tolist()]
    mccs = [_normalize_mcc_token(v) for v in clean_df["mcc_code"].tolist()]

    cp_clean_list = clean_df["cp_clean"].tolist()
    sys_cp_flags = clean_df["is_system_counterparty"].astype(bool).tolist()
    cp_avail = np.asarray([0.0 if c is None else 1.0 for c in cp_clean_list], dtype=np.float32)
    is_sys_cp = np.asarray([1.0 if f else 0.0 for f in sys_cp_flags], dtype=np.float32)
    cp_types = [
        classify_counterparty_type(cp_c, sys_f)
        for cp_c, sys_f in zip(cp_clean_list, sys_cp_flags)
    ]

    out_data: Dict[str, object] = {
        "transaction_id": clean_df["transaction_id"].astype(str).tolist(),
        "ts_utc": clean_df["ts_utc"],
        "ts_ns": t_arrays["ts_ns"],
        "dt_prev_sec": t_arrays["dt_prev_sec"],
        "log1p_abs_amount": log1p_abs,
        "signed_log1p_amount": signed_log1p,
        "delta_t_log1p_sec": t_arrays["delta_t_log1p_sec"],
        "delta_t_hours_clipped": t_arrays["delta_t_hours_clipped"],
        "delta_since_last_inflow_log1p": t_arrays["delta_since_last_inflow_log1p"],
        "delta_since_last_outflow_log1p": t_arrays["delta_since_last_outflow_log1p"],
        "elapsed_since_window_start_log1p": t_arrays["elapsed_since_window_start_log1p"],
        "is_first_event": t_arrays["is_first_event"],
        "hour_sin": t_arrays["hour_sin"],
        "hour_cos": t_arrays["hour_cos"],
        "dow_sin": t_arrays["dow_sin"],
        "dow_cos": t_arrays["dow_cos"],
        "is_weekend": t_arrays["is_weekend"],
        "has_prior_inflow": t_arrays["has_prior_inflow"],
        "has_prior_outflow": t_arrays["has_prior_outflow"],
        "is_negative_posting": is_neg,
        "is_zero_or_invalid_amount": is_zero_inv,
        "counterparty_available": cp_avail,
        "is_system_counterparty": is_sys_cp,
        "flow_class": flow_list,
        "txn_type": txn_types,
        "channel": channels,
        "mcc_code": mccs,
        "counterparty_type": cp_types,
    }
    event_df = pd.DataFrame(out_data)

    enrichment_rows_matched = 0
    if include_enrichment:
        if enrichment_df is not None:
            add_df = enrichment_df.copy()
            if "balance_after_transaction" in add_df.columns and "signed_log1p_balance_after" not in add_df.columns:
                add_df = _sanitize_external_enrichment_df(add_df)
        else:
            add_df = _load_enrichment_for_transactions(
                transaction_ids=event_df["transaction_id"].tolist(),
                partition_labels=cov_report.partitions_with_rows or cov_report.partitions_examined,
                additional_dir=additional_dir,
            )

        if not add_df.empty:
            event_df = event_df.merge(add_df, on="transaction_id", how="left")
            enrichment_rows_matched = int(event_df["enrichment_row_available"].fillna(0.0).sum())
        else:
            event_df["enrichment_row_available"] = np.float32(0.0)
            event_df["balance_available"] = np.float32(0.0)
            event_df["signed_log1p_balance_after"] = np.float32(0.0)
            event_df["geo_available"] = np.float32(0.0)
            event_df["ip_available"] = np.float32(0.0)
            event_df["atm_deposit_available"] = np.float32(0.0)
            event_df["part_transaction_type"] = MISSING_TOKEN
            event_df["transaction_sub_type"] = MISSING_TOKEN
            event_df["atm_deposit_channel_code"] = MISSING_TOKEN

        for ncol in (
            "enrichment_row_available",
            "balance_available",
            "signed_log1p_balance_after",
            "geo_available",
            "ip_available",
            "atm_deposit_available",
        ):
            event_df[ncol] = pd.to_numeric(event_df[ncol], errors="coerce").fillna(0.0).astype(np.float32)
        for ccol in ("part_transaction_type", "transaction_sub_type", "atm_deposit_channel_code"):
            event_df[ccol] = event_df[ccol].fillna(MISSING_TOKEN).astype(str)

    cov = _to_sequence_coverage(
        account_id=account_id,
        cov_report=cov_report,
        enrichment_rows_matched=enrichment_rows_matched,
    )
    return event_df, cov


def _sanitize_external_enrichment_df(raw_add: pd.DataFrame) -> pd.DataFrame:
    """Sanitize in-memory test enrichment DataFrame into privacy-safe availability & balance features."""
    df = raw_add.drop_duplicates(subset=["transaction_id"], keep="first").reset_index(drop=True)
    bal_num = pd.to_numeric(df.get("balance_after_transaction", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    bal_avail = np.isfinite(bal_num)
    signed_bal = np.zeros(len(df), dtype=np.float32)
    signed_bal[bal_avail] = (np.sign(bal_num[bal_avail]) * np.log1p(np.abs(bal_num[bal_avail]))).astype(np.float32)

    lat_ok = pd.to_numeric(df.get("latitude", np.nan), errors="coerce").notna().to_numpy()
    lon_ok = pd.to_numeric(df.get("longitude", np.nan), errors="coerce").notna().to_numpy()
    ip_series = df.get("ip_address", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    atm_tokens = [
        _normalize_cat_token(v)
        for v in df.get("atm_deposit_channel_code", pd.Series([None] * len(df))).tolist()
    ]
    return pd.DataFrame(
        {
            "transaction_id": df["transaction_id"].astype(str).tolist(),
            "enrichment_row_available": np.ones(len(df), dtype=np.float32),
            "balance_available": bal_avail.astype(np.float32),
            "signed_log1p_balance_after": signed_bal,
            "geo_available": (lat_ok & lon_ok).astype(np.float32),
            "ip_available": (ip_series != "").to_numpy(dtype=np.float32),
            "atm_deposit_available": np.asarray([0.0 if t == MISSING_TOKEN else 1.0 for t in atm_tokens], dtype=np.float32),
            "part_transaction_type": [_normalize_cat_token(v) for v in df.get("part_transaction_type", pd.Series([None] * len(df))).tolist()],
            "transaction_sub_type": [_normalize_cat_token(v) for v in df.get("transaction_sub_type", pd.Series([None] * len(df))).tolist()],
            "atm_deposit_channel_code": atm_tokens,
        }
    )


def _to_sequence_coverage(
    account_id: str,
    cov_report: HistoryCoverageReport,
    enrichment_rows_matched: int,
) -> SequenceCoverageMetadata:
    return SequenceCoverageMetadata(
        account_id=account_id,
        observation_cutoff=cov_report.observation_cutoff,
        dataset_history_start=cov_report.dataset_history_start,
        coverage_status=cov_report.coverage_status,
        left_censored=cov_report.left_censored,
        account_opening_date=cov_report.account_opening_date,
        original_event_count=cov_report.raw_events_scanned,
        events_retained=cov_report.valid_events_retained,
        events_excluded=cov_report.excluded_events_total,
        post_cutoff_excluded=cov_report.post_cutoff_excluded,
        duplicate_ids_removed=cov_report.duplicate_ids_removed,
        negative_postings_count=cov_report.negative_postings_isolated,
        ambiguous_direction_count=cov_report.ambiguous_direction_count,
        missing_counterparty_count=cov_report.missing_counterparty_count,
        system_counterparty_count=cov_report.system_counterparty_count,
        partitions_examined=list(cov_report.partitions_examined),
        partitions_with_rows=list(cov_report.partitions_with_rows),
        failed_partitions=list(cov_report.failed_partitions),
        additional_enrichment_available=cov_report.additional_enrichment_available,
        enrichment_rows_matched=enrichment_rows_matched,
        earliest_observed_ts=cov_report.earliest_observed_ts,
        latest_observed_ts=cov_report.latest_observed_ts,
        observed_span_days=cov_report.observed_span_days,
    )


def load_account_event_frame(
    account_id: str,
    txn_files: Optional[List[str]] = None,
    use_footer_pruning: Optional[bool] = None,
    observation_cutoff: str = DEFAULT_CUTOFF_UTC,
    dataset_history_start: str = DEFAULT_HISTORY_START_UTC,
    account_opening_date: Optional[str] = None,
    include_enrichment: bool = False,
    additional_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, SequenceCoverageMetadata]:
    """
    Stream all transactions for `account_id` across applicable Parquet partitions
    without silent row-cap truncation and build canonical temporal events.
    """
    raw_df, meta = load_account_transactions_with_coverage(
        account_id=account_id,
        txn_files=txn_files,
        max_events=None,
        use_footer_pruning=use_footer_pruning,
    )
    return build_event_frame_from_dataframe(
        raw_df=raw_df,
        account_id=account_id,
        observation_cutoff=observation_cutoff,
        dataset_history_start=dataset_history_start,
        account_opening_date=account_opening_date,
        raw_events_scanned=meta.total_raw_rows,
        history_truncated=meta.history_truncated,
        load_metadata=meta,
        include_enrichment=include_enrichment,
        additional_dir=additional_dir,
    )


def load_batch_account_event_frames(
    account_ids: Sequence[str],
    opening_dates: Optional[Dict[str, Optional[str]]] = None,
    txn_files: Optional[List[str]] = None,
    use_footer_pruning: Optional[bool] = None,
    observation_cutoff: str = DEFAULT_CUTOFF_UTC,
    dataset_history_start: str = DEFAULT_HISTORY_START_UTC,
    include_enrichment: bool = False,
    additional_dir: Optional[Path] = None,
) -> Dict[str, Tuple[pd.DataFrame, SequenceCoverageMetadata]]:
    """
    Out-of-core batched DuckDB loader across multiple accounts using Parquet footer
    account_id pruning and batched transaction_id enrichment lookup.
    """
    unique_accts = sorted(dict.fromkeys(str(a) for a in account_ids))
    if not unique_accts:
        return {}
    if len(unique_accts) == 1:
        aid = unique_accts[0]
        return {
            aid: load_account_event_frame(
                account_id=aid,
                txn_files=txn_files,
                use_footer_pruning=use_footer_pruning,
                observation_cutoff=observation_cutoff,
                dataset_history_start=dataset_history_start,
                account_opening_date=(opening_dates or {}).get(aid),
                include_enrichment=include_enrichment,
                additional_dir=additional_dir,
            )
        }

    files = (
        sorted(txn_files)
        if txn_files is not None
        else sorted(glob(str(settings.data_dir / "transactions" / "batch-*" / "*.parquet")))
    )
    should_prune = (txn_files is None) if use_footer_pruning is None else bool(use_footer_pruning)
    per_acct_candidates: Dict[str, List[str]] = {}
    per_acct_fallback: Dict[str, int] = {}
    union_candidates: Set[str] = set()

    for aid in unique_accts:
        if should_prune:
            cands, _, fb = find_candidate_partitions_by_footer(aid, files)
        else:
            cands, fb = files, 0
        per_acct_candidates[aid] = cands
        per_acct_fallback[aid] = fb
        union_candidates.update(cands)

    sorted_union = sorted(union_candidates)
    t_cols_sql = ", ".join(f"t.{c}" for c in REQUIRED_TXN_COLUMNS)
    failed_union: List[str] = []

    if sorted_union:
        posix_union = [Path(p).as_posix() for p in sorted_union]
        con = duckdb.connect()
        try:
            con.execute("SET TimeZone = 'UTC'")
            con.register("_target_accts", pd.DataFrame({"account_id": unique_accts}))
            try:
                raw_all = con.execute(
                    f"SELECT {t_cols_sql}, t.filename AS _source_file "
                    "FROM read_parquet(?, filename=true) t "
                    "INNER JOIN _target_accts a ON t.account_id = a.account_id",
                    [posix_union],
                ).df()
            except Exception:
                frames: List[pd.DataFrame] = []
                for raw_p, pos_p in zip(sorted_union, posix_union):
                    try:
                        part_df = con.execute(
                            f"SELECT {t_cols_sql}, t.filename AS _source_file "
                            "FROM read_parquet(?, filename=true) t "
                            "INNER JOIN _target_accts a ON t.account_id = a.account_id",
                            [[pos_p]],
                        ).df()
                        if not part_df.empty:
                            frames.append(part_df)
                    except Exception:
                        failed_union.append(_normalize_partition_label(raw_p))
                raw_all = (
                    pd.concat(frames, ignore_index=True)
                    if frames
                    else pd.DataFrame(columns=REQUIRED_TXN_COLUMNS + ["_source_file"])
                )
        finally:
            con.close()
    else:
        raw_all = pd.DataFrame(columns=REQUIRED_TXN_COLUMNS + ["_source_file"])

    grouped_raw: Dict[str, pd.DataFrame] = {}
    if not raw_all.empty:
        for aid_key, grp in raw_all.groupby("account_id", sort=False):
            grouped_raw[str(aid_key)] = grp

    enrichment_by_tid_df: Optional[pd.DataFrame] = None
    if include_enrichment and not raw_all.empty:
        all_tids = raw_all["transaction_id"].dropna().astype(str).tolist()
        enrichment_by_tid_df = _load_enrichment_for_transactions(
            transaction_ids=all_tids,
            partition_labels=[_normalize_partition_label(p) for p in sorted_union],
            additional_dir=additional_dir,
        )

    enr_lookup_set: Dict[str, pd.DataFrame] = {}
    if enrichment_by_tid_df is not None and not enrichment_by_tid_df.empty:
        # Map transaction_id -> account_id quickly to slice pre-sanitized enrichment rows
        tid_to_acct = dict(
            zip(
                raw_all["transaction_id"].astype(str).tolist(),
                raw_all["account_id"].astype(str).tolist(),
            )
        )
        enr_accts = enrichment_by_tid_df["transaction_id"].map(tid_to_acct)
        for aid_key, grp in enrichment_by_tid_df.groupby(enr_accts, sort=False):
            if pd.notna(aid_key):
                enr_lookup_set[str(aid_key)] = grp.reset_index(drop=True)

    results: Dict[str, Tuple[pd.DataFrame, SequenceCoverageMetadata]] = {}
    open_map = opening_dates or {}
    empty_enr = (
        enrichment_by_tid_df.iloc[0:0].copy()
        if enrichment_by_tid_df is not None
        else None
    )

    for aid in unique_accts:
        acct_df = grouped_raw.get(aid)
        examined_labels = [_normalize_partition_label(p) for p in per_acct_candidates[aid]]
        examined_set = set(examined_labels)
        acct_failed = [p for p in failed_union if p in examined_set]

        if acct_df is not None and not acct_df.empty:
            with_rows = sorted(
                {_normalize_partition_label(str(p)) for p in acct_df["_source_file"].dropna().unique().tolist()}
            )
            clean_acct_df = acct_df.drop(columns=["_source_file"]).reset_index(drop=True)
        else:
            with_rows = []
            clean_acct_df = pd.DataFrame(columns=REQUIRED_TXN_COLUMNS)

        enr_target = with_rows if with_rows else examined_labels
        add_avail, add_note = _check_additional_enrichment(enr_target)
        meta = PartitionLoadMetadata(
            total_source_partitions=len(files),
            candidate_partitions_matched=len(per_acct_candidates[aid]),
            partitions_examined=examined_labels,
            partitions_with_rows=with_rows,
            failed_partitions=sorted(set(acct_failed)),
            fallback_unindexed_partitions=per_acct_fallback[aid],
            files_scanned=len(per_acct_candidates[aid]),
            total_raw_rows=len(clean_acct_df),
            history_truncated=False,
            additional_enrichment_available=add_avail,
            additional_enrichment_note=add_note,
        )
        acct_enr = enr_lookup_set.get(aid, empty_enr) if include_enrichment else None
        results[aid] = build_event_frame_from_dataframe(
            raw_df=clean_acct_df,
            account_id=aid,
            observation_cutoff=observation_cutoff,
            dataset_history_start=dataset_history_start,
            account_opening_date=open_map.get(aid),
            raw_events_scanned=len(clean_acct_df),
            history_truncated=False,
            load_metadata=meta,
            include_enrichment=include_enrichment,
            enrichment_df=acct_enr,
            additional_dir=additional_dir,
        )

    return results
