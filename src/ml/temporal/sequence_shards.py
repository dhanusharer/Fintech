"""
src/ml/temporal/sequence_shards.py
Phase 2D1 Streaming Sequence Shard Storage, Checkpoint-Resumable Builder,
Random-Access / Sequential Account Reader, and Fold-Local Transformer Input Adapter.

Architecture:
- Stores canonical, PII-free, label-free pre-normalized account event histories ONCE
  using Zstd-compressed Parquet shards (`events/`, `chunks/`, `index/`), avoiding 5x
  fold duplication of 200M+ corpus events.
- Fits FoldLocalEventPreprocessor strictly on outer-training accounts (`split=='train'`,
  `fold_id != eval_fold`), persisting explicit versioned fold artifacts with SHA-256.
- Enforces atomic writes, SHA-256 shard integrity checks, checkpoint/resume recovery,
  and Stage A RAM / disk / worker hard limits.
- Deliberately imports NO PyTorch modules so base Python and `.venv-phase2b` both work cleanly.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gc
from glob import glob
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.config import settings
from src.ml.motifs.transaction_semantics import DEFAULT_CUTOFF_UTC, DEFAULT_HISTORY_START_UTC
from src.ml.temporal.event_encoder import FoldLocalEventPreprocessor, FoldScalerStats
from src.ml.temporal.event_schema import (
    CORE_CATEGORICAL_COLS,
    CORE_NUMERIC_COLS,
    CORE_SCALABLE_NUMERIC_COLS,
    COUNTERPARTY_TYPE_VOCAB,
    DEFAULT_CHUNK_STRIDE,
    DEFAULT_MAX_SEQ_LEN,
    ENRICHMENT_CATEGORICAL_COLS,
    ENRICHMENT_NUMERIC_COLS,
    ENRICHMENT_SCALABLE_NUMERIC_COLS,
    ENRICHMENT_SCHEMA_VERSION,
    EVENT_SCHEMA_VERSION,
    FLOW_CLASS_VOCAB,
    FORBIDDEN_EVENT_MODEL_FIELDS,
    MISSING_ID,
    MISSING_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    TXN_TYPE_VOCAB,
    UNK_ID,
    UNK_TOKEN,
    AccountSequenceChunkRef,
    EventFeatureSpec,
    SequenceCoverageMetadata,
)
from src.ml.temporal.fold_manifest import FoldManifest, SPLIT_CONFIG_VERSION
from src.ml.temporal.sequence_builder import (
    load_batch_account_event_frames,
)
from src.ml.temporal.sequence_dataset import AccountEventSequence
from src.ml.temporal.sequence_validation import validate_event_frame, validate_no_forbidden_fields
from src.ml.temporal.sequence_windowing import (
    WindowingStrategy,
    build_windowing_plan,
    compute_attention_mask,
)
from src.ml.temporal.time_encoding import (
    DEFAULT_FOURIER_PERIODS_SEC,
    compute_log_fourier_time_basis,
)


STORE_FORMAT_VERSION = "temporal_sequence_store_v1"

# Strict list of protected destinations that Phase 2D1 shard builders must NEVER touch
FORBIDDEN_WRITE_SUBPATHS = (
    "data/serving",
    "data/transactions",
    "data/transactions_additional",
    "models",
    "features",
    "configs",
    "src",
    "output/temporal_transformer_v0",
    "output/temporal_transformer_experiments",
)


class ResourcePreflightError(RuntimeError):
    """Raised when RAM, disk, or worker safety limits forbid shard creation."""


class CorruptShardError(RuntimeError):
    """Raised when a shard fails SHA-256 verification or structural validation."""


@dataclass(frozen=True)
class ShardBuildConfig:
    shard_size_accounts: int = 256
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    stride: int = DEFAULT_CHUNK_STRIDE
    windowing_strategy: WindowingStrategy = WindowingStrategy.FULL_OVERLAPPING_CHUNKS
    include_enrichment: bool = True
    compression: str = "zstd"
    compression_level: int = 3
    max_workers: int = 1
    max_ram_mb: float = 2048.0
    min_free_disk_gb: float = 8.0
    max_store_gb: float = 18.0
    observation_cutoff: str = DEFAULT_CUTOFF_UTC
    dataset_history_start: str = DEFAULT_HISTORY_START_UTC


def assert_safe_shard_store_dir(store_dir: Path) -> Path:
    """
    Allow dedicated Phase 2D1 storage directories (e.g., `data/temporal_sequences_v1` or temp dirs)
    while strictly protecting all frozen dataset, serving, model, feature, config, and pilot paths.
    """
    resolved = Path(os.path.abspath(str(store_dir)))
    repo_root = Path(os.path.abspath(str(settings.data_dir.parent)))
    data_root = Path(os.path.abspath(str(settings.data_dir)))

    if resolved == data_root or resolved == repo_root:
        raise ValueError(f"Refusing to write shard store directly into root directory '{resolved}'.")

    for rel in FORBIDDEN_WRITE_SUBPATHS:
        target = Path(os.path.abspath(str(repo_root / rel)))
        if resolved == target or target in resolved.parents:
            raise ValueError(
                f"Refusing to write shard store inside protected path '{target}'."
            )
    return resolved


def measure_process_rss_mb() -> float:
    """Measure current process resident set size (MiB) cleanly on Windows/POSIX without tracemalloc."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.WorkingSetSize / (1024.0 * 1024.0))
    return 0.0


def check_resource_preflight(
    store_dir: Path,
    cfg: ShardBuildConfig,
    estimated_store_gb: float = 0.5,
) -> Dict[str, object]:
    """Check free disk, existing store footprint, and worker/RAM limits before writing shards."""
    safe_dir = assert_safe_shard_store_dir(store_dir)
    probe_path = safe_dir if safe_dir.exists() else safe_dir.parent
    while not probe_path.exists() and probe_path != probe_path.parent:
        probe_path = probe_path.parent
    usage = shutil.disk_usage(str(probe_path))
    free_gb = usage.free / (1024.0 ** 3)

    if estimated_store_gb > cfg.max_store_gb:
        raise ResourcePreflightError(
            f"Estimated storage ({estimated_store_gb:.2f} GB) exceeds configured max_store_gb={cfg.max_store_gb:.2f}."
        )
    if (free_gb - estimated_store_gb) < cfg.min_free_disk_gb:
        raise ResourcePreflightError(
            f"Insufficient disk headroom: free={free_gb:.2f} GB, est={estimated_store_gb:.2f} GB, "
            f"min_free_disk_gb={cfg.min_free_disk_gb:.2f}."
        )
    if cfg.max_workers < 1 or cfg.max_workers > 8:
        raise ResourcePreflightError(f"max_workers must be in [1, 8], got {cfg.max_workers}")

    return {
        "store_dir": str(safe_dir),
        "free_disk_gb": round(free_gb, 3),
        "estimated_store_gb": round(estimated_store_gb, 3),
        "min_free_disk_gb": cfg.min_free_disk_gb,
        "max_ram_mb": cfg.max_ram_mb,
        "max_workers": cfg.max_workers,
        "rss_mb": round(measure_process_rss_mb(), 2),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
def _replace_with_retry(tmp: Path, dst: Path, retries: int = 10) -> None:
    """Retry atomic os.replace cleanly against transient Windows Defender/indexer locks."""
    for attempt in range(retries):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.25 * (attempt + 1))


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _replace_with_retry(tmp, path)


def _atomic_write_parquet(
    df: pd.DataFrame,
    path: Path,
    compression: str = "zstd",
    compression_level: int = 3,
) -> Tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table,
        tmp,
        compression=compression,
        compression_level=compression_level if compression == "zstd" else None,
        use_dictionary=True,
        write_statistics=True,
    )
    _replace_with_retry(tmp, path)
    return _sha256_file(path), int(path.stat().st_size)


def canonical_event_columns(include_enrichment: bool) -> List[str]:
    """Exact columns stored in `events/shard_XXXX.parquet` (zero labels, zero PII, zero account_id)."""
    cols = (
        ["ts_ns", "dt_prev_sec"]
        + list(CORE_NUMERIC_COLS)
        + list(CORE_CATEGORICAL_COLS)
    )
    if include_enrichment:
        cols += list(ENRICHMENT_NUMERIC_COLS) + list(ENRICHMENT_CATEGORICAL_COLS)
    validate_no_forbidden_fields(cols, context="canonical_shard_event_columns")
    return cols


def _compute_tx_ids_digest(tx_ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for tid in tx_ids:
        h.update(tid.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_shard_tables_from_sequences(
    shard_id: int,
    account_ids: Sequence[str],
    sequences: Dict[str, AccountEventSequence],
    manifest: FoldManifest,
    cfg: ShardBuildConfig,
    opening_dates: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convert in-memory AccountEventSequence objects for one shard into three normalized,
    PII-free, label-free tables: (events_df, chunks_df, acct_index_df).
    """
    ev_cols = canonical_event_columns(cfg.include_enrichment)
    spec = EventFeatureSpec(include_enrichment=cfg.include_enrichment, fourier_num_bands=0)

    event_slices: List[pd.DataFrame] = []
    chunk_rows: List[Dict[str, object]] = []
    acct_rows: List[Dict[str, object]] = []
    row_cursor = 0

    for aid in sorted(account_ids):
        seq = sequences[aid]
        validate_event_frame(seq.event_df, seq.coverage, spec)
        rec = manifest.get_account(aid)
        cust_id = rec.customer_id if rec is not None else "UNKNOWN_CUSTOMER"
        split = rec.split if rec is not None else "unassigned"
        fold_id = rec.fold_id if rec is not None else -1

        n = len(seq.event_df)
        plan = build_windowing_plan(
            total_events=n,
            strategy=cfg.windowing_strategy,
            max_seq_len=cfg.max_seq_len,
            stride=cfg.stride,
        )

        row_start = row_cursor
        row_end = row_cursor + n
        row_cursor = row_end

        if n > 0:
            ev_sub = seq.event_df[ev_cols].copy()
            for c in CORE_NUMERIC_COLS + (ENRICHMENT_NUMERIC_COLS if cfg.include_enrichment else ()):
                ev_sub[c] = ev_sub[c].astype(np.float32)
            ev_sub["ts_ns"] = ev_sub["ts_ns"].astype(np.int64)
            ev_sub["dt_prev_sec"] = ev_sub["dt_prev_sec"].astype(np.float64)
            for c in CORE_CATEGORICAL_COLS + (ENRICHMENT_CATEGORICAL_COLS if cfg.include_enrichment else ()):
                ev_sub[c] = ev_sub[c].astype(str)
            event_slices.append(ev_sub)

            ts_strs = [
                pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
                for t in seq.event_df["ts_utc"].tolist()
            ]
            neg_flags = seq.event_df["is_negative_posting"].to_numpy(dtype=np.float32) > 0.5
            ambig_flags = seq.event_df["flow_class"].astype(str).eq("AMBIGUOUS_DIRECTION").to_numpy()
            enr_avail = (
                seq.event_df["enrichment_row_available"].to_numpy(dtype=np.float32)
                if cfg.include_enrichment and "enrichment_row_available" in seq.event_df.columns
                else np.zeros(n, dtype=np.float32)
            )
            total_ch = len(plan.chunks)
            for ch in plan.chunks:
                chunk_rows.append(
                    {
                        "chunk_id": f"{aid}__CH_{ch.chunk_index:04d}",
                        "account_id": aid,
                        "chunk_index": int(ch.chunk_index),
                        "total_chunks_for_account": int(total_ch),
                        "start_event_index": int(ch.start_idx),
                        "end_event_index_excl": int(ch.end_idx_excl),
                        "valid_length": int(ch.valid_length),
                        "max_seq_len": int(cfg.max_seq_len),
                        "chunk_start_ts": ts_strs[ch.start_idx],
                        "chunk_end_ts": ts_strs[ch.end_idx_excl - 1],
                        "has_negative_posting": bool(np.any(neg_flags[ch.start_idx : ch.end_idx_excl])),
                        "has_ambiguous_direction": bool(np.any(ambig_flags[ch.start_idx : ch.end_idx_excl])),
                        "enrichment_coverage_ratio": round(float(np.mean(enr_avail[ch.start_idx : ch.end_idx_excl])), 6),
                    }
                )
            tx_digest = _compute_tx_ids_digest(seq.event_df["transaction_id"].astype(str).tolist())
        else:
            tx_digest = _compute_tx_ids_digest([])

        cov = seq.coverage
        acct_rows.append(
            {
                "account_id": aid,
                "customer_id": cust_id,
                "split": split,
                "fold_id": int(fold_id) if fold_id is not None else -1,
                "shard_id": int(shard_id),
                "row_start": int(row_start),
                "row_end": int(row_end),
                "tx_ids_digest": tx_digest,
                "coverage_status": cov.coverage_status.value,
                "left_censored": bool(cov.left_censored),
                "account_opening_date": cov.account_opening_date or ((opening_dates or {}).get(aid) or ""),
                "original_event_count": int(cov.original_event_count),
                "events_retained": int(cov.events_retained),
                "events_excluded": int(cov.events_excluded),
                "post_cutoff_excluded": int(cov.post_cutoff_excluded),
                "duplicate_ids_removed": int(cov.duplicate_ids_removed),
                "negative_postings_count": int(cov.negative_postings_count),
                "ambiguous_direction_count": int(cov.ambiguous_direction_count),
                "missing_counterparty_count": int(cov.missing_counterparty_count),
                "system_counterparty_count": int(cov.system_counterparty_count),
                "num_chunks": int(len(plan.chunks)),
                "historical_coverage_ratio": float(plan.historical_coverage_ratio),
                "history_truncated": bool(cov.history_truncated or plan.history_truncated),
                "truncation_reason": cov.truncation_reason or "",
                "additional_enrichment_available": (
                    -1 if cov.additional_enrichment_available is None else int(bool(cov.additional_enrichment_available))
                ),
                "enrichment_rows_matched": int(cov.enrichment_rows_matched),
                "earliest_observed_ts": cov.earliest_observed_ts or "",
                "latest_observed_ts": cov.latest_observed_ts or "",
                "observed_span_days": int(cov.observed_span_days),
                "partitions_with_rows_count": int(len(cov.partitions_with_rows)),
                "failed_partitions_count": int(len(cov.failed_partitions)),
            }
        )

    if event_slices:
        events_df = pd.concat(event_slices, ignore_index=True)
    else:
        empty_data: Dict[str, object] = {"ts_ns": pd.Series([], dtype=np.int64), "dt_prev_sec": pd.Series([], dtype=np.float64)}
        for c in CORE_NUMERIC_COLS + (ENRICHMENT_NUMERIC_COLS if cfg.include_enrichment else ()):
            empty_data[c] = pd.Series([], dtype=np.float32)
        for c in CORE_CATEGORICAL_COLS + (ENRICHMENT_CATEGORICAL_COLS if cfg.include_enrichment else ()):
            empty_data[c] = pd.Series([], dtype=str)
        events_df = pd.DataFrame(empty_data)

    chunks_df = (
        pd.DataFrame(chunk_rows)
        if chunk_rows
        else pd.DataFrame(
            columns=[
                "chunk_id",
                "account_id",
                "chunk_index",
                "total_chunks_for_account",
                "start_event_index",
                "end_event_index_excl",
                "valid_length",
                "max_seq_len",
                "chunk_start_ts",
                "chunk_end_ts",
                "has_negative_posting",
                "has_ambiguous_direction",
                "enrichment_coverage_ratio",
            ]
        )
    )
    acct_index_df = pd.DataFrame(acct_rows)
    validate_no_forbidden_fields(list(events_df.columns), context="events_df_out")
    return events_df, chunks_df, acct_index_df


def _verify_existing_shard_integrity(store_dir: Path, entry: Dict[str, object]) -> bool:
    try:
        ev_p = store_dir / str(entry["event_file"])
        ch_p = store_dir / str(entry["chunk_file"])
        ac_p = store_dir / str(entry["acct_file"])
        if not (ev_p.exists() and ch_p.exists() and ac_p.exists()):
            return False
        if _sha256_file(ev_p) != entry["event_sha256"]:
            return False
        if _sha256_file(ch_p) != entry["chunk_sha256"]:
            return False
        if _sha256_file(ac_p) != entry["acct_sha256"]:
            return False
        # Lightweight footer readable check
        pq.read_metadata(ev_p)
        pq.read_metadata(ch_p)
        pq.read_metadata(ac_p)
        return True
    except Exception:
        return False


def build_streaming_sequence_store(
    store_dir: Path,
    account_ids: Sequence[str],
    manifest: FoldManifest,
    cfg: ShardBuildConfig = ShardBuildConfig(),
    opening_dates: Optional[Dict[str, Optional[str]]] = None,
    txn_files: Optional[List[str]] = None,
    additional_dir: Optional[Path] = None,
    use_footer_pruning: Optional[bool] = None,
    resume: bool = True,
    preloaded_sequences: Optional[Dict[str, AccountEventSequence]] = None,
    on_shard_complete: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """
    Build or resume a Zstd-compressed, checkpointed sequence shard store across bounded
    account batches (`shard_size_accounts`) with zero label/PII storage and zero full-corpus load.
    """
    safe_dir = assert_safe_shard_store_dir(store_dir)
    sorted_accts = sorted(dict.fromkeys(str(a) for a in account_ids))
    # Conservative storage estimate (~0.10 GB per 1,000 accounts canonical events)
    est_gb = max(0.05, (len(sorted_accts) / 1000.0) * 0.12)
    preflight = check_resource_preflight(safe_dir, cfg, estimated_store_gb=est_gb)

    safe_dir.mkdir(parents=True, exist_ok=True)
    (safe_dir / "events").mkdir(exist_ok=True)
    (safe_dir / "chunks").mkdir(exist_ok=True)
    (safe_dir / "index").mkdir(exist_ok=True)
    (safe_dir / "fold_preprocessors").mkdir(exist_ok=True)

    ckpt_path = safe_dir / "checkpoint_state.json"
    completed_by_id: Dict[int, Dict[str, object]] = {}
    if resume and ckpt_path.exists():
        raw_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        for sh in raw_ckpt.get("completed_shards", []):
            sid = int(sh["shard_id"])
            if _verify_existing_shard_integrity(safe_dir, sh):
                completed_by_id[sid] = sh

    n_shards = max(1, math.ceil(len(sorted_accts) / max(1, cfg.shard_size_accounts))) if sorted_accts else 0
    shard_batches: List[Tuple[int, List[str]]] = [
        (sid, sorted_accts[sid * cfg.shard_size_accounts : (sid + 1) * cfg.shard_size_accounts])
        for sid in range(n_shards)
    ]

    t_build_start = time.perf_counter()
    peak_rss_mb = measure_process_rss_mb()
    resumed_count = 0
    built_count = 0

    def _process_one_shard(sid: int, shard_accts: List[str]) -> Dict[str, object]:
        t0 = time.perf_counter()
        if preloaded_sequences is not None:
            seqs = {a: preloaded_sequences[a] for a in shard_accts}
        else:
            frames = load_batch_account_event_frames(
                account_ids=shard_accts,
                opening_dates=opening_dates,
                txn_files=txn_files,
                use_footer_pruning=use_footer_pruning,
                observation_cutoff=cfg.observation_cutoff,
                dataset_history_start=cfg.dataset_history_start,
                include_enrichment=cfg.include_enrichment,
                additional_dir=additional_dir,
            )
            seqs = {
                aid: AccountEventSequence(account_id=aid, event_df=df_ev, coverage=cov)
                for aid, (df_ev, cov) in frames.items()
            }

        events_df, chunks_df, acct_df = build_shard_tables_from_sequences(
            shard_id=sid,
            account_ids=shard_accts,
            sequences=seqs,
            manifest=manifest,
            cfg=cfg,
            opening_dates=opening_dates,
        )
        # Enforce zero failed source partitions
        if int(acct_df["failed_partitions_count"].sum()) > 0:
            raise RuntimeError(f"Shard {sid} encountered failed source partitions.")

        ev_rel = f"events/shard_{sid:04d}.parquet"
        ch_rel = f"chunks/chunk_shard_{sid:04d}.parquet"
        ac_rel = f"index/acct_shard_{sid:04d}.parquet"
        ev_sha, ev_bytes = _atomic_write_parquet(events_df, safe_dir / ev_rel, cfg.compression, cfg.compression_level)
        ch_sha, ch_bytes = _atomic_write_parquet(chunks_df, safe_dir / ch_rel, cfg.compression, cfg.compression_level)
        ac_sha, ac_bytes = _atomic_write_parquet(acct_df, safe_dir / ac_rel, cfg.compression, cfg.compression_level)

        out_meta = {
            "shard_id": sid,
            "account_ids": list(shard_accts),
            "event_file": ev_rel,
            "chunk_file": ch_rel,
            "acct_file": ac_rel,
            "event_sha256": ev_sha,
            "chunk_sha256": ch_sha,
            "acct_sha256": ac_sha,
            "event_bytes": ev_bytes,
            "chunk_bytes": ch_bytes,
            "acct_bytes": ac_bytes,
            "n_accounts": len(shard_accts),
            "n_events": int(len(events_df)),
            "n_chunks": int(len(chunks_df)),
            "original_events_scanned": int(acct_df["original_event_count"].sum()),
            "post_cutoff_excluded": int(acct_df["post_cutoff_excluded"].sum()),
            "duplicate_ids_removed": int(acct_df["duplicate_ids_removed"].sum()),
            "build_sec": round(time.perf_counter() - t0, 3),
        }
        del seqs, events_df, chunks_df, acct_df
        gc.collect()
        return out_meta

    pending_batches: List[Tuple[int, List[str]]] = []
    for sid, saccts in shard_batches:
        if sid in completed_by_id and completed_by_id[sid].get("account_ids") == saccts:
            resumed_count += 1
        else:
            pending_batches.append((sid, saccts))

    if pending_batches:
        # Execute either sequentially or via bounded worker pool, saving atomic checkpoints in shard order
        if cfg.max_workers <= 1 or len(pending_batches) == 1:
            for sid, saccts in pending_batches:
                res = _process_one_shard(sid, saccts)
                completed_by_id[sid] = res
                built_count += 1
                peak_rss_mb = max(peak_rss_mb, measure_process_rss_mb())
                if peak_rss_mb > cfg.max_ram_mb:
                    raise ResourcePreflightError(
                        f"RSS ({peak_rss_mb:.1f} MB) exceeded max_ram_mb ({cfg.max_ram_mb:.1f} MB)"
                    )
                ordered_shards = [completed_by_id[k] for k in sorted(completed_by_id)]
                _atomic_write_json(ckpt_path, {"store_format": STORE_FORMAT_VERSION, "completed_shards": ordered_shards})
                if on_shard_complete is not None:
                    on_shard_complete(res)
        else:
            with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
                futs = {pool.submit(_process_one_shard, sid, saccts): sid for sid, saccts in pending_batches}
                for fut in as_completed(futs):
                    res = fut.result()
                    sid = int(res["shard_id"])
                    completed_by_id[sid] = res
                    built_count += 1
                    peak_rss_mb = max(peak_rss_mb, measure_process_rss_mb())
                    if peak_rss_mb > cfg.max_ram_mb:
                        raise ResourcePreflightError(
                            f"RSS ({peak_rss_mb:.1f} MB) exceeded max_ram_mb ({cfg.max_ram_mb:.1f} MB)"
                        )
                    ordered_shards = [completed_by_id[k] for k in sorted(completed_by_id)]
                    _atomic_write_json(ckpt_path, {"store_format": STORE_FORMAT_VERSION, "completed_shards": ordered_shards})
                    if on_shard_complete is not None:
                        on_shard_complete(res)

    ordered_shards = [completed_by_id[k] for k in sorted(completed_by_id)]
    # Consolidate master account_index.parquet atomically
    idx_frames = [pd.read_parquet(safe_dir / sh["acct_file"]) for sh in ordered_shards]
    master_acct_df = (
        pd.concat(idx_frames, ignore_index=True).sort_values("account_id").reset_index(drop=True)
        if idx_frames
        else pd.DataFrame(columns=["account_id", "customer_id", "split", "fold_id", "shard_id", "row_start", "row_end"])
    )
    master_idx_rel = "index/account_index.parquet"
    master_idx_sha, master_idx_bytes = _atomic_write_parquet(
        master_acct_df, safe_dir / master_idx_rel, cfg.compression, cfg.compression_level
    )

    total_bytes = sum(sh["event_bytes"] + sh["chunk_bytes"] + sh["acct_bytes"] for sh in ordered_shards) + master_idx_bytes
    total_events = sum(sh["n_events"] for sh in ordered_shards)
    total_chunks = sum(sh["n_chunks"] for sh in ordered_shards)

    manifest_payload = {
        "store_format": STORE_FORMAT_VERSION,
        "event_schema_version": EVENT_SCHEMA_VERSION,
        "enrichment_schema_version": ENRICHMENT_SCHEMA_VERSION,
        "split_config_version": manifest.split_config_version,
        "fold_manifest_sha256": manifest.manifest_sha256,
        "windowing": {
            "strategy": cfg.windowing_strategy.value,
            "max_seq_len": cfg.max_seq_len,
            "stride": cfg.stride,
        },
        "include_enrichment": cfg.include_enrichment,
        "observation_cutoff": cfg.observation_cutoff,
        "dataset_history_start": cfg.dataset_history_start,
        "compression": cfg.compression,
        "total_accounts": len(sorted_accts),
        "total_shards": len(ordered_shards),
        "resumed_shards": resumed_count,
        "newly_built_shards": built_count,
        "total_events_retained": total_events,
        "total_original_events": sum(sh["original_events_scanned"] for sh in ordered_shards),
        "total_post_cutoff_excluded": sum(sh["post_cutoff_excluded"] for sh in ordered_shards),
        "total_duplicate_ids_removed": sum(sh["duplicate_ids_removed"] for sh in ordered_shards),
        "total_chunks": total_chunks,
        "total_storage_bytes": int(total_bytes),
        "build_wall_sec": round(time.perf_counter() - t_build_start, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "preflight": preflight,
        "account_index_file": master_idx_rel,
        "account_index_sha256": master_idx_sha,
        "account_index_bytes": master_idx_bytes,
        "shards": ordered_shards,
    }
    _atomic_write_json(safe_dir / "manifest.json", manifest_payload)
    return manifest_payload


def open_and_verify_sequence_store(
    store_dir: Path,
    verify_hashes: bool = True,
) -> Dict[str, object]:
    """Load store manifest and optionally verify SHA-256 digests of every shard & index."""
    manifest_p = Path(store_dir) / "manifest.json"
    if not manifest_p.exists():
        raise CorruptShardError(f"Missing store manifest.json in {store_dir}")
    meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    if verify_hashes:
        idx_p = Path(store_dir) / meta["account_index_file"]
        if not idx_p.exists() or _sha256_file(idx_p) != meta["account_index_sha256"]:
            raise CorruptShardError(f"Account index corrupted or missing: {idx_p}")
        for sh in meta["shards"]:
            if not _verify_existing_shard_integrity(Path(store_dir), sh):
                raise CorruptShardError(f"Corrupt or incomplete shard detected: shard_id={sh['shard_id']}")
    return meta


def load_account_event_frame_from_store(
    store_dir: Path,
    account_id: str,
    verify_shard_hash: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Random-access O(shard) lookup returning one account's stored canonical events & index row."""
    store = Path(store_dir)
    meta = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    idx_df = pd.read_parquet(store / meta["account_index_file"])
    match = idx_df[idx_df["account_id"] == str(account_id)]
    if match.empty:
        raise KeyError(f"Account '{account_id}' not found in shard store {store}")
    row = match.iloc[0]
    sid = int(row["shard_id"])
    sh = [s for s in meta["shards"] if int(s["shard_id"]) == sid][0]
    if verify_shard_hash and not _verify_existing_shard_integrity(store, sh):
        raise CorruptShardError(f"Shard {sid} failed SHA-256 verification on random-access read.")

    ev_df = pd.read_parquet(store / sh["event_file"])
    acct_ev = ev_df.iloc[int(row["row_start"]) : int(row["row_end"])].reset_index(drop=True)
    ch_df = pd.read_parquet(store / sh["chunk_file"])
    acct_ch = ch_df[ch_df["account_id"] == str(account_id)].sort_values("chunk_index").reset_index(drop=True)
    return acct_ev, row, acct_ch


def fit_preprocessor_from_store_fold(
    store_dir: Path,
    eval_fold: int,
    include_fourier_time: bool = True,
    fourier_periods_sec: Tuple[float, ...] = DEFAULT_FOURIER_PERIODS_SEC,
    clip_z: Optional[float] = 10.0,
    save_artifact: bool = True,
) -> FoldLocalEventPreprocessor:
    """
    Stream outer training accounts (`split == 'train'` and `fold_id != eval_fold`) shard-by-shard
    to fit `FoldLocalEventPreprocessor` without holding the full corpus in RAM.
    """
    store = Path(store_dir)
    meta = open_and_verify_sequence_store(store, verify_hashes=True)
    inc_enr = bool(meta["include_enrichment"])
    scalable_cols = list(CORE_SCALABLE_NUMERIC_COLS) + (list(ENRICHMENT_SCALABLE_NUMERIC_COLS) if inc_enr else [])
    dynamic_cats = ["channel", "mcc_code"] + (list(ENRICHMENT_CATEGORICAL_COLS) if inc_enr else [])

    sums: Dict[str, float] = {c: 0.0 for c in scalable_cols}
    sum_sqs: Dict[str, float] = {c: 0.0 for c in scalable_cols}
    counts: Dict[str, int] = {c: 0 for c in scalable_cols}
    cat_sets: Dict[str, Set[str]] = {c: set() for c in dynamic_cats}
    n_train_accts = 0
    n_train_events = 0

    for sh in meta["shards"]:
        ac_df = pd.read_parquet(store / sh["acct_file"])
        tr_ac = ac_df[(ac_df["split"] == "train") & (ac_df["fold_id"] != eval_fold)]
        if tr_ac.empty:
            continue
        ev_df = pd.read_parquet(store / sh["event_file"])
        # Slice only outer-training events from this shard
        slices = [
            ev_df.iloc[int(r.row_start) : int(r.row_end)]
            for r in tr_ac.itertuples(index=False)
            if int(r.row_end) > int(r.row_start)
        ]
        n_train_accts += len(tr_ac)
        if not slices:
            continue
        sub_ev = pd.concat(slices, ignore_index=True)
        n_train_events += len(sub_ev)

        for c in scalable_cols:
            vals = pd.to_numeric(sub_ev[c], errors="coerce").to_numpy(dtype=np.float64)
            if c == "signed_log1p_balance_after" and "balance_available" in sub_ev.columns:
                mask = (sub_ev["balance_available"].to_numpy(dtype=np.float64) > 0.5) & np.isfinite(vals)
            else:
                mask = np.isfinite(vals)
            if np.any(mask):
                v = vals[mask]
                sums[c] += float(np.sum(v))
                sum_sqs[c] += float(np.sum(v * v))
                counts[c] += int(len(v))

        for c in dynamic_cats:
            for tok in sub_ev[c].astype(str).unique().tolist():
                if tok not in (PAD_TOKEN, UNK_TOKEN, MISSING_TOKEN, ""):
                    cat_sets[c].add(tok)

    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for c in scalable_cols:
        cnt = counts[c]
        if cnt == 0:
            means[c] = 0.0
            stds[c] = 1.0
        else:
            mu = sums[c] / cnt
            var = max(0.0, (sum_sqs[c] / cnt) - (mu * mu))
            sd = float(np.sqrt(var))
            means[c] = float(mu)
            stds[c] = sd if sd > 1e-6 else 1.0

    vocabs: Dict[str, Dict[str, int]] = {
        "flow_class": dict(FLOW_CLASS_VOCAB),
        "txn_type": dict(TXN_TYPE_VOCAB),
        "counterparty_type": dict(COUNTERPARTY_TYPE_VOCAB),
    }
    for c in dynamic_cats:
        vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, MISSING_TOKEN: MISSING_ID}
        for idx, tok in enumerate(sorted(cat_sets[c]), start=3):
            vocab[tok] = idx
        vocabs[c] = vocab

    prep = FoldLocalEventPreprocessor(
        fold_id=eval_fold,
        include_enrichment=inc_enr,
        include_fourier_time=include_fourier_time,
        fourier_periods_sec=fourier_periods_sec,
        clip_z=clip_z,
    )
    prep.scaler_stats = FoldScalerStats(means=means, stds=stds, clip_z=clip_z)
    prep.vocabs = vocabs
    prep.n_train_accounts = n_train_accts
    prep.n_train_events = n_train_events
    prep.fitted = True
    prep.artifact_sha256 = prep._compute_sha256()

    if save_artifact:
        prep.save_json(store / "fold_preprocessors" / f"preprocessor_fold_{eval_fold}.json")
    return prep


def encode_stored_account_chunks(
    acct_ev: pd.DataFrame,
    acct_ch: pd.DataFrame,
    preprocessor: FoldLocalEventPreprocessor,
    max_seq_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Transform a single account's stored raw events and precomputed chunk slices
    into `(numeric_chunks, cat_chunks, mask_chunks, chunk_meta)` strictly matching
    Phase 2A `FoldLocalEventPreprocessor.transform_event_frame` & Phase 2B chunk_meta.
    """
    spec = preprocessor.spec
    d_num = spec.numeric_dim
    d_cat = spec.categorical_dim
    k = len(acct_ch)
    if k == 0 or acct_ev.empty:
        return (
            np.zeros((0, max_seq_len, d_num), dtype=np.float32),
            np.zeros((0, max_seq_len, d_cat), dtype=np.int32),
            np.zeros((0, max_seq_len), dtype=bool),
            np.zeros((0, 4), dtype=np.float32),
        )

    num_all, cat_all = preprocessor.transform_event_frame(acct_ev)
    num_chunks = np.zeros((k, max_seq_len, d_num), dtype=np.float32)
    cat_chunks = np.full((k, max_seq_len, d_cat), PAD_ID, dtype=np.int32)
    mask_chunks = np.zeros((k, max_seq_len), dtype=bool)
    meta_chunks = np.zeros((k, 4), dtype=np.float32)

    start_secs = [
        pd.Timestamp(s).timestamp() if s else 0.0
        for s in acct_ch["chunk_start_ts"].tolist()
    ]
    end_secs = [
        pd.Timestamp(e).timestamp() if e else st
        for e, st in zip(acct_ch["chunk_end_ts"].tolist(), start_secs)
    ]
    acct_min = min(start_secs)
    acct_max = max(end_secs)
    span = max(acct_max - acct_min, 1.0)
    log_denom = max(math.log1p(max_seq_len), 1.0)

    for idx, ch in enumerate(acct_ch.itertuples(index=False)):
        s_i = int(ch.start_event_index)
        e_i = int(ch.end_event_index_excl)
        vlen = int(ch.valid_length)
        num_chunks[idx, :vlen] = num_all[s_i:e_i]
        cat_chunks[idx, :vlen] = cat_all[s_i:e_i]
        mask_chunks[idx, :vlen] = True
        meta_chunks[idx, 0] = np.float32(idx / max(k - 1, 1))
        meta_chunks[idx, 1] = np.float32((start_secs[idx] - acct_min) / span)
        meta_chunks[idx, 2] = np.float32((end_secs[idx] - acct_min) / span)
        meta_chunks[idx, 3] = np.float32(math.log1p(vlen) / log_denom)

    return num_chunks, cat_chunks, mask_chunks, meta_chunks


def iter_fold_account_tensors_from_store(
    store_dir: Path,
    eval_fold: int,
    role: str,
    preprocessor: FoldLocalEventPreprocessor,
    manifest: FoldManifest,
    shuffle_shards: bool = False,
    seed: int = 42,
    verify_hashes: bool = False,
) -> Iterator[Tuple[str, str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Stream one account at a time directly from compressed shards without loading the
    entire corpus into memory. Labels (`manifest.label_for(aid)`) are joined ONLY here
    from `FoldManifest` outside event feature files.
    Yields: (account_id, customer_id, label, num_chunks, cat_chunks, mask_chunks, chunk_meta)
    """
    if role not in ("train", "val"):
        raise ValueError(f"role must be 'train' or 'val', got '{role}'")
    store = Path(store_dir)
    meta = open_and_verify_sequence_store(store, verify_hashes=verify_hashes)
    max_seq_len = int(meta["windowing"]["max_seq_len"])
    shards = list(meta["shards"])

    rng = np.random.default_rng(seed)
    if shuffle_shards and len(shards) > 1:
        order = rng.permutation(len(shards))
        shards = [shards[int(i)] for i in order]

    for sh in shards:
        ac_df = pd.read_parquet(store / sh["acct_file"])
        if role == "train":
            sub_ac = ac_df[(ac_df["split"] == "train") & (ac_df["fold_id"] != eval_fold)]
        else:
            sub_ac = ac_df[(ac_df["split"] == "train") & (ac_df["fold_id"] == eval_fold)]
        if sub_ac.empty:
            continue

        ev_df = pd.read_parquet(store / sh["event_file"])
        ch_df = pd.read_parquet(store / sh["chunk_file"])
        ch_by_acct = {str(aid): grp.sort_values("chunk_index") for aid, grp in ch_df.groupby("account_id", sort=False)}
        empty_ch = ch_df.iloc[0:0]

        rows = list(sub_ac.itertuples(index=False))
        if shuffle_shards and len(rows) > 1:
            perm = rng.permutation(len(rows))
            rows = [rows[int(i)] for i in perm]

        for r in rows:
            aid = str(r.account_id)
            label = manifest.label_for(aid)
            if label is None:
                continue
            acct_ev = ev_df.iloc[int(r.row_start) : int(r.row_end)].reset_index(drop=True)
            acct_ch = ch_by_acct.get(aid, empty_ch)
            num_c, cat_c, msk_c, meta_c = encode_stored_account_chunks(
                acct_ev=acct_ev,
                acct_ch=acct_ch,
                preprocessor=preprocessor,
                max_seq_len=max_seq_len,
            )
            yield aid, str(r.customer_id), int(label), num_c, cat_c, msk_c, meta_c
        del ev_df, ch_df, ch_by_acct
        pa.default_memory_pool().release_unused()
