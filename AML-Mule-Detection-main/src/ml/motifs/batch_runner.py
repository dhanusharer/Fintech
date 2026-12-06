"""
src/ml/motifs/batch_runner.py
Production-grade out-of-core temporal motif batch scoring engine (Phase 1C / R4).

Covers all 10 required scalability & reliability dimensions:
  1. Reusable Parquet footer metadata catalog with (abs_path, mtime_ns, size_bytes) invalidation
  2. Activity-Selection classification & Stage 1 spillover pre-sharding (e.g. part_0396.parquet)
  3. Partition-oriented single-pass sorted streaming across sequential partitions
  4. Account-grouped processing with half-open inter-chunk right-ownership & intra-chunk carryover
  5. Bounded worker concurrency (sequential / thread / Windows-safe spawn process pool)
  6. Deterministic account_id ordering, pinned generated_at, explicit nullable Arrow schema
  7. Coordinator-atomic plan & shard-verified checkpoint/restart recovery
  8. Idempotent atomic writes (*.tmp.<pid>.<tid> -> os.replace) & protected-path guardrail
  9. Per-partition and per-account failure isolation (PARTIAL / FAILED without aborting)
 10. Explicit DuckDB memory_limit, temp_directory, threads=1, preserve_insertion_order=false & cleanup
"""
from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from glob import glob
import hashlib
import json
import logging
import multiprocessing
import os
from pathlib import Path
import shutil
import threading
import time
import tracemalloc
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import uuid

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.config import ROOT_DIR, settings
from src.ml.motifs.contracts import CoverageStatus
from src.ml.motifs.motif_catalog import DEFAULT_CATALOG_PATH, load_motif_catalog
from src.ml.motifs.motif_detector import TemporalMotifDetector
from src.ml.motifs.motif_features import MOTIF_FEATURE_VERSION, extract_motif_summary_features
from src.ml.motifs.transaction_semantics import (
    DEFAULT_CUTOFF_UTC,
    PartitionLoadMetadata,
    REQUIRED_TXN_COLUMNS,
)

logger = logging.getLogger(__name__)

CATALOG_VERSION = "1.0"
PLAN_VERSION = "1.0"
CHECKPOINT_VERSION = "1.0"

MOTIF_FEATURES_ARROW_SCHEMA = pa.schema(
    [
        pa.field("account_id", pa.string(), nullable=False),
        pa.field("motif_feature_version", pa.string(), nullable=False),
        pa.field("observation_cutoff", pa.string(), nullable=False),
        pa.field("m_direction_verified", pa.int64(), nullable=True),
        pa.field("m_observed_span_days", pa.int64(), nullable=True),
        pa.field("m_valid_events", pa.int64(), nullable=True),
        pa.field("m_negative_postings_isolated", pa.int64(), nullable=True),
        pa.field("m_left_censored", pa.int64(), nullable=True),
        pa.field("m_fan_in_count", pa.int64(), nullable=True),
        pa.field("m_fan_out_count", pa.int64(), nullable=True),
        pa.field("m_rapid_inflow_outflow_count", pa.int64(), nullable=True),
        pa.field("m_burst_activity_count", pa.int64(), nullable=True),
        pa.field("m_dormant_to_active_count", pa.int64(), nullable=True),
        pa.field("m_repeated_amount_count", pa.int64(), nullable=True),
        pa.field("m_total_detected_motifs", pa.int64(), nullable=True),
        pa.field("m_total_episodes", pa.int64(), nullable=True),
        pa.field("coverage_status", pa.string(), nullable=False),
        pa.field("processing_status", pa.string(), nullable=False),
        pa.field("partitions_examined_count", pa.int64(), nullable=False),
        pa.field("partitions_with_rows_count", pa.int64(), nullable=False),
        pa.field("failed_partitions_count", pa.int64(), nullable=False),
    ]
)

_SPILLOVER_ARROW_SCHEMA = pa.schema(
    [
        pa.field("transaction_id", pa.string(), nullable=True),
        pa.field("account_id", pa.string(), nullable=True),
        pa.field("transaction_timestamp", pa.string(), nullable=True),
        pa.field("mcc_code", pa.int64(), nullable=True),
        pa.field("channel", pa.string(), nullable=True),
        pa.field("amount", pa.float64(), nullable=True),
        pa.field("txn_type", pa.string(), nullable=True),
        pa.field("counterparty_id", pa.string(), nullable=True),
        pa.field("_source_label", pa.string(), nullable=False),
    ]
)


# ---------------------------------------------------------------------------
# Guardrails & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def validate_output_dir(output_dir: Path) -> Path:
    """
    Ensure batch outputs, catalogs, and checkpoints NEVER write inside protected
    serving, feature, model, config, source, or data directories.
    """
    resolved = Path(output_dir).resolve()
    protected_roots = [
        Path(settings.serving_dir).resolve(),
        Path(settings.data_dir).resolve(),
        Path(settings.models_dir).resolve(),
        Path(settings.config_dir).resolve(),
        Path(settings.output_dir).resolve(),
        (ROOT_DIR / "data").resolve(),
        (ROOT_DIR / "data" / "serving").resolve(),
        (ROOT_DIR / "features").resolve(),
        (ROOT_DIR / "models").resolve(),
        (ROOT_DIR / "configs").resolve(),
        (ROOT_DIR / "output").resolve(),
        (ROOT_DIR / "src").resolve(),
    ]
    for root in protected_roots:
        if resolved == root or root in resolved.parents:
            raise ValueError(
                f"Refusing to write batch artifacts inside protected directory '{root}': got '{resolved}'."
            )
    return resolved


def validate_catalog_path(catalog_path: Path) -> Path:
    """Validate that both catalog_path and its parent directory are outside protected roots."""
    resolved = validate_output_dir(catalog_path)
    validate_output_dir(resolved.parent)
    return resolved


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_rows_sha256(rows: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        line = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _atomic_tmp_path(target: Path) -> Path:
    tid = threading.get_ident()
    return target.parent / f"{target.name}.tmp.{os.getpid()}.{tid}"


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _atomic_tmp_path(target)
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_write_json(target: Path, payload: Any) -> None:
    _atomic_write_text(target, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def _atomic_write_parquet(target: Path, table: pa.Table) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _atomic_tmp_path(target)
    try:
        pq.write_table(table, tmp_path, compression="snappy")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _decode_stat_value(val: object) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _normalize_label(file_path: Path, transactions_dir: Path) -> str:
    abs_file = Path(os.path.abspath(str(file_path)))
    abs_root = Path(os.path.abspath(str(transactions_dir)))
    try:
        return abs_file.relative_to(abs_root).as_posix()
    except ValueError:
        return f"{abs_file.parent.name}/{abs_file.name}" if abs_file.parent.name else abs_file.name


# ---------------------------------------------------------------------------
# Dimension 1: Reusable Footer Metadata Catalog
# ---------------------------------------------------------------------------


@dataclass
class PartitionCatalogEntry:
    label: str
    abs_path: str
    size_bytes: int
    mtime_ns: int
    num_rows: int
    num_row_groups: int
    has_stats: bool
    is_readable: bool
    error: Optional[str]
    row_group_bounds: List[Tuple[str, str]]
    account_id_min: Optional[str]
    account_id_max: Optional[str]
    is_rg_monotonic: bool
    has_overlaps: bool
    partition_role: str  # "sequential" | "overlapping" | "unindexed" | "corrupt"
    enrichment_available: Optional[bool]
    enrichment_files: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PartitionCatalogEntry":
        raw_bounds = data.get("row_group_bounds") or []
        bounds = [(str(lo), str(hi)) for lo, hi in raw_bounds]
        return cls(
            label=str(data["label"]),
            abs_path=str(data["abs_path"]),
            size_bytes=int(data["size_bytes"]),
            mtime_ns=int(data["mtime_ns"]),
            num_rows=int(data["num_rows"]),
            num_row_groups=int(data["num_row_groups"]),
            has_stats=bool(data["has_stats"]),
            is_readable=bool(data["is_readable"]),
            error=data.get("error"),
            row_group_bounds=bounds,
            account_id_min=data.get("account_id_min"),
            account_id_max=data.get("account_id_max"),
            is_rg_monotonic=bool(data["is_rg_monotonic"]),
            has_overlaps=bool(data["has_overlaps"]),
            partition_role=str(data["partition_role"]),
            enrichment_available=data.get("enrichment_available"),
            enrichment_files=list(data.get("enrichment_files") or []),
        )


@dataclass
class FooterCatalog:
    catalog_version: str
    created_at_utc: str
    transactions_dir: str
    additional_dir: str
    total_files: int
    total_rows: int
    entries: List[PartitionCatalogEntry]
    cache_hits: int = 0
    cache_recomputed: int = 0
    cache_dropped: int = 0

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "catalog_version": self.catalog_version,
            "created_at_utc": self.created_at_utc,
            "transactions_dir": self.transactions_dir,
            "additional_dir": self.additional_dir,
            "total_files": self.total_files,
            "total_rows": self.total_rows,
            "entries": [asdict(e) for e in self.entries],
        }


def _find_enrichment_files(label: str, additional_dir: Path) -> Tuple[bool, List[str]]:
    try:
        if not additional_dir.exists():
            return False, []
        exact = additional_dir / label
        if exact.exists():
            return True, [label]
        rel = Path(label)
        parent_dir = additional_dir / rel.parent
        stem = rel.stem
        if parent_dir.exists():
            matches = sorted(
                p
                for p in parent_dir.glob(f"{stem}*.parquet")
                if p.stem == stem or (p.stem.startswith(stem) and not p.stem[len(stem) :][:1].isdigit())
            )
            if matches:
                rels = [m.relative_to(additional_dir).as_posix() for m in matches]
                return True, rels
    except OSError:
        return False, []
    return False, []


def _check_enrichment_from_catalog(
    partition_labels: Sequence[str],
    entries_by_label: Dict[str, PartitionCatalogEntry],
    additional_dir: Path,
) -> Tuple[Optional[bool], Optional[str]]:
    if not partition_labels:
        return (
            None,
            "No source partitions examined; transactions_additional enrichment applicability not evaluated.",
        )

    missing: List[str] = []
    for label in partition_labels:
        entry = entries_by_label.get(label)
        if entry is not None and entry.enrichment_available is not None:
            if not entry.enrichment_available:
                missing.append(label)
            continue
        avail, _ = _find_enrichment_files(label, additional_dir)
        if not avail:
            missing.append(label)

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


def _discover_transaction_files(transactions_dir: Path, explicit_files: Optional[Sequence[str]] = None) -> List[Path]:
    if explicit_files is not None:
        return sorted((Path(os.path.abspath(str(p))) for p in explicit_files), key=lambda p: p.as_posix())
    batch_glob = sorted(glob(str(transactions_dir / "batch-*" / "*.parquet")))
    if batch_glob:
        return [Path(os.path.abspath(p)) for p in batch_glob]
    return sorted((Path(os.path.abspath(str(p))) for p in transactions_dir.rglob("*.parquet")), key=lambda p: p.as_posix())


def _inspect_parquet_footer(abs_path: str, label: str, size_bytes: int, mtime_ns: int, additional_dir: Path) -> PartitionCatalogEntry:
    enr_avail, enr_files = _find_enrichment_files(label, additional_dir)
    try:
        md = pq.read_metadata(abs_path)
        arrow_schema = md.schema.to_arrow_schema()
        col_idx = arrow_schema.get_field_index("account_id")
        num_rows = int(md.num_rows)
        num_rgs = int(md.num_row_groups)
        bounds: List[Tuple[str, str]] = []
        has_stats = col_idx >= 0 and num_rgs > 0 and md.num_columns == len(arrow_schema)

        if has_stats:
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
                has_stats = False

        if has_stats:
            for rg_idx in range(num_rgs):
                col_meta = md.row_group(rg_idx).column(col_idx)
                stats = col_meta.statistics
                if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
                    has_stats = False
                    bounds = []
                    break
                lo = _decode_stat_value(stats.min)
                hi = _decode_stat_value(stats.max)
                if lo > hi:
                    has_stats = False
                    bounds = []
                    break
                bounds.append((lo, hi))

        if has_stats and bounds:
            acct_min = min(lo for lo, _ in bounds)
            acct_max = max(hi for _, hi in bounds)
            is_rg_mono = all(
                bounds[i][0] <= bounds[i][1] and (i == 0 or bounds[i][0] >= bounds[i - 1][1])
                for i in range(len(bounds))
            )
            role = "sequential"  # refined by Activity-Selection classifier below
        else:
            acct_min = None
            acct_max = None
            is_rg_mono = False
            role = "unindexed"

        return PartitionCatalogEntry(
            label=label,
            abs_path=abs_path,
            size_bytes=size_bytes,
            mtime_ns=mtime_ns,
            num_rows=num_rows,
            num_row_groups=num_rgs,
            has_stats=has_stats,
            is_readable=True,
            error=None,
            row_group_bounds=bounds,
            account_id_min=acct_min,
            account_id_max=acct_max,
            is_rg_monotonic=is_rg_mono,
            has_overlaps=False,
            partition_role=role,
            enrichment_available=enr_avail,
            enrichment_files=enr_files,
        )
    except Exception as exc:
        return PartitionCatalogEntry(
            label=label,
            abs_path=abs_path,
            size_bytes=size_bytes,
            mtime_ns=mtime_ns,
            num_rows=0,
            num_row_groups=0,
            has_stats=False,
            is_readable=False,
            error=f"{type(exc).__name__}: {exc}",
            row_group_bounds=[],
            account_id_min=None,
            account_id_max=None,
            is_rg_monotonic=False,
            has_overlaps=False,
            partition_role="corrupt",
            enrichment_available=enr_avail,
            enrichment_files=enr_files,
        )


def _classify_catalog_entries(entries: List[PartitionCatalogEntry]) -> None:
    """
    Classify readable indexed entries into 'sequential' monotonic backbone vs
    'overlapping' outliers using greedy Activity Selection sorted by
    (account_id_max, account_id_min, label, abs_path).
    """
    indexed: List[PartitionCatalogEntry] = []
    for entry in entries:
        entry.has_overlaps = False
        if not entry.is_readable:
            entry.partition_role = "corrupt"
        elif not entry.has_stats or entry.account_id_min is None or entry.account_id_max is None:
            entry.partition_role = "unindexed"
        else:
            indexed.append(entry)

    indexed.sort(key=lambda e: (e.account_id_max or "", e.account_id_min or "", e.label, e.abs_path))
    seq_chain: List[PartitionCatalogEntry] = []
    prev_max: Optional[str] = None
    for entry in indexed:
        lo = entry.account_id_min or ""
        hi = entry.account_id_max or ""
        if prev_max is None or lo >= prev_max:
            entry.partition_role = "sequential"
            seq_chain.append(entry)
            prev_max = hi
        else:
            entry.partition_role = "overlapping"
            entry.has_overlaps = True

    # Mark boundary or cross-file overlaps among sequential partitions too
    for idx in range(len(seq_chain) - 1):
        curr = seq_chain[idx]
        nxt = seq_chain[idx + 1]
        if curr.account_id_max is not None and curr.account_id_max == nxt.account_id_min:
            curr.has_overlaps = True
            nxt.has_overlaps = True


def build_or_load_footer_catalog(
    catalog_path: Path,
    transactions_dir: Optional[Path] = None,
    additional_dir: Optional[Path] = None,
    explicit_files: Optional[Sequence[str]] = None,
) -> FooterCatalog:
    """
    Build or incrementally refresh a persistent Parquet footer metadata catalog.
    Reuses entries whose (abs_path, mtime_ns, size_bytes) are unchanged (zero pq.read_metadata calls),
    recomputes changed/new files, drops deleted files, and writes atomically.
    """
    catalog_path = validate_catalog_path(Path(catalog_path))
    tx_dir = Path(transactions_dir or (settings.data_dir / "transactions"))
    add_dir = Path(additional_dir or (settings.data_dir / "transactions_additional"))

    existing_by_path: Dict[str, PartitionCatalogEntry] = {}
    existing_created_at: Optional[str] = None
    existing_additional_dir: Optional[str] = None
    if catalog_path.exists():
        try:
            raw_cat = json.loads(catalog_path.read_text(encoding="utf-8"))
            existing_created_at = raw_cat.get("created_at_utc")
            existing_additional_dir = raw_cat.get("additional_dir")
            for item in raw_cat.get("entries", []):
                ent = PartitionCatalogEntry.from_dict(item)
                existing_by_path[os.path.normcase(os.path.abspath(ent.abs_path))] = ent
        except Exception:
            existing_by_path = {}

    discovered_paths = _discover_transaction_files(tx_dir, explicit_files=explicit_files)
    discovered_abs_set = {os.path.normcase(os.path.abspath(str(p))) for p in discovered_paths}
    dropped_count = sum(1 for p in existing_by_path if p not in discovered_abs_set)

    entries: List[PartitionCatalogEntry] = []
    cache_hits = 0
    cache_recomputed = 0
    enrichment_changed = False
    if existing_additional_dir is not None and os.path.normcase(os.path.abspath(str(add_dir))) != os.path.normcase(
        os.path.abspath(str(existing_additional_dir))
    ):
        enrichment_changed = True

    for p in discovered_paths:
        abs_path = os.path.abspath(str(p))
        norm_path = os.path.normcase(abs_path)
        label = _normalize_label(p, tx_dir)
        try:
            st = os.stat(abs_path)
            size_bytes = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
        except OSError as exc:
            entries.append(
                PartitionCatalogEntry(
                    label=label,
                    abs_path=abs_path,
                    size_bytes=0,
                    mtime_ns=0,
                    num_rows=0,
                    num_row_groups=0,
                    has_stats=False,
                    is_readable=False,
                    error=f"{type(exc).__name__}: {exc}",
                    row_group_bounds=[],
                    account_id_min=None,
                    account_id_max=None,
                    is_rg_monotonic=False,
                    has_overlaps=False,
                    partition_role="corrupt",
                    enrichment_available=False,
                    enrichment_files=[],
                )
            )
            cache_recomputed += 1
            continue

        cached = existing_by_path.get(norm_path)
        if cached is not None and cached.size_bytes == size_bytes and cached.mtime_ns == mtime_ns:
            enr_avail, enr_files = _find_enrichment_files(label, add_dir)
            if cached.enrichment_available != enr_avail or list(cached.enrichment_files) != enr_files:
                enrichment_changed = True
            reused = PartitionCatalogEntry(
                label=label,
                abs_path=abs_path,
                size_bytes=cached.size_bytes,
                mtime_ns=cached.mtime_ns,
                num_rows=cached.num_rows,
                num_row_groups=cached.num_row_groups,
                has_stats=cached.has_stats,
                is_readable=cached.is_readable,
                error=cached.error,
                row_group_bounds=list(cached.row_group_bounds),
                account_id_min=cached.account_id_min,
                account_id_max=cached.account_id_max,
                is_rg_monotonic=cached.is_rg_monotonic,
                has_overlaps=cached.has_overlaps,
                partition_role=cached.partition_role,
                enrichment_available=enr_avail,
                enrichment_files=enr_files,
            )
            entries.append(reused)
            cache_hits += 1
        else:
            ent = _inspect_parquet_footer(abs_path, label, size_bytes, mtime_ns, add_dir)
            entries.append(ent)
            cache_recomputed += 1

    _classify_catalog_entries(entries)
    entries.sort(key=lambda e: e.label)

    catalog = FooterCatalog(
        catalog_version=CATALOG_VERSION,
        created_at_utc=existing_created_at or _utc_now_iso(),
        transactions_dir=os.path.abspath(str(tx_dir)),
        additional_dir=os.path.abspath(str(add_dir)),
        total_files=len(entries),
        total_rows=sum(e.num_rows for e in entries if e.is_readable),
        entries=entries,
        cache_hits=cache_hits,
        cache_recomputed=cache_recomputed,
        cache_dropped=dropped_count,
    )

    if cache_recomputed > 0 or dropped_count > 0 or enrichment_changed or not catalog_path.exists():
        _atomic_write_json(catalog_path, catalog.to_json_dict())

    return catalog


# ---------------------------------------------------------------------------
# PII-Free Account Universe & Narrow Opening-Date Projection
# ---------------------------------------------------------------------------


def enumerate_account_universe(predictions_path: Optional[Path] = None) -> List[str]:
    """Enumerate sorted account_ids from PII-free account_predictions.parquet."""
    path = Path(predictions_path or (settings.serving_dir / "account_predictions.parquet"))
    tbl = pq.read_table(path, columns=["account_id"])
    raw_ids = tbl.column("account_id").to_pylist()
    return sorted({str(aid) for aid in raw_ids if aid is not None})


# Ordered so any limit <= 25 still covers all 8 M1 structural strata
STRATIFIED_DRY_RUN_ANCHORS: Tuple[str, ...] = (
    # Phase 1B anchors
    "ACCT_000002",
    "ACCT_000015",
    "ACCT_119961",
    "ACCT_156301",
    "ACCT_097111",
    # Sequential boundaries
    "ACCT_000494",
    "ACCT_051185",
    "ACCT_102006",
    # 2-RG internal splits
    "ACCT_002609",
    "ACCT_085489",
    "ACCT_200079",
    # Multi-partition + part_0396
    "ACCT_050683",
    "ACCT_085987",
    "ACCT_169347",
    # Post-cutoff
    "ACCT_002328",
    "ACCT_108407",
    "ACCT_187811",
    # Low-activity (5 txns across splits / regular / 0396-only)
    "ACCT_000410",
    "ACCT_058480",
    "ACCT_004635",
    "ACCT_000760",
    # High-activity (>15K txns)
    "ACCT_184488",
    "ACCT_076151",
    # part_0396-only tail
    "ACCT_120232",
    "ACCT_200190",
    # Remaining M1 strata anchors when limit > 25
    "ACCT_152354",
    "ACCT_199536",
    "ACCT_113043",
    "ACCT_027732",
    "ACCT_125281",
    "ACCT_106553",
    "ACCT_131573",
)


def select_stratified_dry_run_accounts(
    limit: int = 25,
    predictions_path: Optional[Path] = None,
    max_limit: int = 250,
) -> List[str]:
    """
    Deterministically select a small stratified subset of real accounts from the M1
    structural strata intersected with enumerate_account_universe(...) without
    scanning any transaction rows.
    """
    if limit < 1 or limit > max_limit:
        raise ValueError(f"Dry-run account limit must be in [1, {max_limit}]; got {limit}.")

    universe = enumerate_account_universe(predictions_path=predictions_path)
    if not universe:
        return []
    universe_set = set(universe)

    selected: List[str] = []
    seen: Set[str] = set()
    for aid in STRATIFIED_DRY_RUN_ANCHORS:
        if aid in universe_set and aid not in seen:
            selected.append(aid)
            seen.add(aid)
            if len(selected) >= limit:
                return sorted(selected)

    if len(selected) < limit:
        remaining = [aid for aid in universe if aid not in seen]
        needed = min(limit - len(selected), len(remaining))
        if needed > 0:
            step = len(remaining) / float(needed)
            for idx in range(needed):
                pick = remaining[min(len(remaining) - 1, int(idx * step))]
                if pick not in seen:
                    selected.append(pick)
                    seen.add(pick)

    return sorted(selected)


def load_account_opening_dates(
    dimension_path: Optional[Path] = None,
    target_accounts: Optional[Set[str]] = None,
) -> Dict[str, Optional[str]]:
    """
    Project strictly ['account_id', 'account_opening_date'] from account_dimension.parquet.
    Never reads PII columns (masked_name, masked_phone, masked_address, customer_age, etc.).
    """
    path = Path(dimension_path or (settings.serving_dir / "account_dimension.parquet"))
    if not path.exists():
        return {}
    tbl = pq.read_table(path, columns=["account_id", "account_opening_date"])
    acct_col = tbl.column("account_id").to_pylist()
    open_col = tbl.column("account_opening_date").to_pylist()
    out: Dict[str, Optional[str]] = {}
    for aid, odate in zip(acct_col, open_col):
        if aid is None:
            continue
        s_aid = str(aid)
        if target_accounts is not None and s_aid not in target_accounts:
            continue
        out[s_aid] = None if odate is None else str(odate)
    return out


# ---------------------------------------------------------------------------
# DuckDB Resource Budgeting & Query Helpers
# ---------------------------------------------------------------------------


def _configure_duckdb_connection(
    con: duckdb.DuckDBPyConnection,
    memory_limit_mb: int,
    threads: int,
    temp_dir: Path,
) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_posix = temp_dir.resolve().as_posix().replace("'", "''")
    con.execute("SET TimeZone = 'UTC'")
    con.execute(f"SET threads={int(max(1, threads))}")
    con.execute(f"SET memory_limit='{int(max(64, memory_limit_mb))}MB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{temp_posix}'")


def _build_duckdb_filter_sql(
    target_accounts: Optional[List[str]],
    lower_incl: Optional[str],
    upper_excl: Optional[str],
    con: duckdb.DuckDBPyConnection,
    registered_targets_name: Optional[str],
) -> Tuple[str, List[Any]]:
    clauses: List[str] = ["account_id IS NOT NULL"]
    params: List[Any] = []
    if lower_incl is not None:
        clauses.append("account_id >= ?")
        params.append(lower_incl)
    if upper_excl is not None:
        clauses.append("account_id < ?")
        params.append(upper_excl)
    if target_accounts is not None:
        if len(target_accounts) == 0:
            clauses.append("1 = 0")
        elif len(target_accounts) <= 500:
            placeholders = ", ".join(["?"] * len(target_accounts))
            clauses.append(f"account_id IN ({placeholders})")
            params.extend(target_accounts)
        else:
            if registered_targets_name is None:
                tbl = pa.table({"account_id": pa.array(sorted(target_accounts), type=pa.string())})
                con.register("_batch_target_accounts", tbl)
                registered_targets_name = "_batch_target_accounts"
            clauses.append(f"account_id IN (SELECT account_id FROM {registered_targets_name})")
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _query_partition_duckdb(
    con: duckdb.DuckDBPyConnection,
    abs_path: str,
    label: str,
    target_accounts: Optional[List[str]] = None,
    lower_incl: Optional[str] = None,
    upper_excl: Optional[str] = None,
    registered_targets_name: Optional[str] = None,
) -> pd.DataFrame:
    cols_sql = ", ".join(
        [
            "CAST(transaction_id AS VARCHAR) AS transaction_id",
            "CAST(account_id AS VARCHAR) AS account_id",
            "CAST(transaction_timestamp AS VARCHAR) AS transaction_timestamp",
            "TRY_CAST(mcc_code AS BIGINT) AS mcc_code",
            "CAST(channel AS VARCHAR) AS channel",
            "TRY_CAST(amount AS DOUBLE) AS amount",
            "CAST(txn_type AS VARCHAR) AS txn_type",
            "CAST(counterparty_id AS VARCHAR) AS counterparty_id",
        ]
    )
    posix_path = Path(abs_path).as_posix()
    where_sql, filter_params = _build_duckdb_filter_sql(
        target_accounts=target_accounts,
        lower_incl=lower_incl,
        upper_excl=upper_excl,
        con=con,
        registered_targets_name=registered_targets_name,
    )
    sql = (
        f"SELECT {cols_sql}, ? AS _source_label "
        f"FROM read_parquet(?){where_sql} "
        f"ORDER BY account_id, transaction_timestamp, transaction_id"
    )
    return con.execute(sql, [label, posix_path, *filter_params]).df()


def _normalize_spillover_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column dtypes cleanly before converting to _SPILLOVER_ARROW_SCHEMA."""
    out = pd.DataFrame(index=df.index)
    str_cols = ("transaction_id", "account_id", "channel", "txn_type", "counterparty_id")
    for col in str_cols:
        if col in df.columns:
            s = df[col]
            out[col] = pd.Series(
                [None if pd.isna(v) else str(v) for v in s.tolist()],
                index=df.index,
                dtype=object,
            )
        else:
            out[col] = pd.Series([None] * len(df), index=df.index, dtype=object)

    if "transaction_timestamp" in df.columns:
        ts_col = df["transaction_timestamp"]
        if pd.api.types.is_datetime64_any_dtype(ts_col):
            if getattr(ts_col.dt, "tz", None) is not None:
                ts_utc = ts_col.dt.tz_convert("UTC")
            else:
                ts_utc = ts_col.dt.tz_localize("UTC")
            formatted = ts_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            out["transaction_timestamp"] = formatted.where(ts_utc.notna(), None).astype(object)
        else:
            vals: List[Optional[str]] = []
            for v in ts_col.tolist():
                if v is None or pd.isna(v):
                    vals.append(None)
                elif isinstance(v, (pd.Timestamp, datetime)):
                    dt_v = pd.Timestamp(v)
                    if dt_v.tzinfo is None:
                        dt_v = dt_v.tz_localize("UTC")
                    else:
                        dt_v = dt_v.tz_convert("UTC")
                    vals.append(dt_v.strftime("%Y-%m-%dT%H:%M:%SZ"))
                else:
                    vals.append(str(v))
            out["transaction_timestamp"] = pd.Series(vals, index=df.index, dtype=object)
    else:
        out["transaction_timestamp"] = pd.Series([None] * len(df), index=df.index, dtype=object)

    if "mcc_code" in df.columns:
        out["mcc_code"] = pd.to_numeric(df["mcc_code"], errors="coerce").astype("Int64")
    else:
        out["mcc_code"] = pd.Series([pd.NA] * len(df), index=df.index, dtype="Int64")

    if "amount" in df.columns:
        out["amount"] = pd.to_numeric(df["amount"], errors="coerce").astype("float64")
    else:
        out["amount"] = pd.Series([float("nan")] * len(df), index=df.index, dtype="float64")

    if "_source_label" in df.columns:
        out["_source_label"] = pd.Series(
            ["" if pd.isna(v) else str(v) for v in df["_source_label"].tolist()],
            index=df.index,
            dtype=object,
        )
    else:
        out["_source_label"] = pd.Series([""] * len(df), index=df.index, dtype=object)

    return out[
        [
            "transaction_id",
            "account_id",
            "transaction_timestamp",
            "mcc_code",
            "channel",
            "amount",
            "txn_type",
            "counterparty_id",
            "_source_label",
        ]
    ]


# ---------------------------------------------------------------------------
# Configuration, Chunk Planning & Worker Task Contracts
# ---------------------------------------------------------------------------


@dataclass
class BatchConfig:
    output_dir: Path
    transactions_dir: Optional[Path] = None
    additional_dir: Optional[Path] = None
    account_predictions_path: Optional[Path] = None
    account_dimension_path: Optional[Path] = None
    motif_catalog_path: Optional[Path] = None
    target_accounts: Optional[List[str]] = None
    account_opening_dates: Optional[Dict[str, Optional[str]]] = None
    explicit_txn_files: Optional[List[str]] = None
    chunk_size_partitions: int = 25
    max_workers: int = 4
    execution_mode: str = "auto"  # "auto" | "process" | "thread" | "sequential"
    duckdb_memory_limit_mb: int = 512
    duckdb_threads: int = 1
    generated_at_utc: Optional[str] = None
    observation_cutoff: str = DEFAULT_CUTOFF_UTC
    run_id: Optional[str] = None
    resume: bool = False
    force_restart: bool = False
    catalog_path: Optional[Path] = None
    enable_tracemalloc: bool = True
    on_chunk_complete: Optional[Callable[[int, Dict[str, Any]], None]] = None


@dataclass
class ChunkTask:
    chunk_id: int
    run_dir: str
    output_dir: str
    transactions_dir: str
    additional_dir: str
    motif_catalog_path: str
    generated_at_utc: str
    observation_cutoff: str
    lower_incl: Optional[str]
    upper_excl: Optional[str]
    sequential_entries: List[Dict[str, Any]]
    prefix_entries: List[Dict[str, Any]]
    spillover_parquet_path: Optional[str]
    chunk_target_accounts: Optional[List[str]]
    chunk_opening_dates: Dict[str, Optional[str]]
    all_catalog_entries: List[Dict[str, Any]]
    global_failed_entries: List[Dict[str, Any]]
    duckdb_memory_limit_mb: int
    duckdb_threads: int
    spillover_sha256: Optional[str] = None
    enable_tracemalloc: bool = True


@dataclass
class ChunkResult:
    chunk_id: int
    shard_path: str
    shard_sha256: str
    failures_path: str
    failures_sha256: str
    row_count: int
    failure_count: int
    elapsed_sec: float
    peak_python_heap_mb: Optional[float] = None
    worker_rss_mb: Optional[float] = None


def _account_matches_entry(aid: str, entry: PartitionCatalogEntry) -> bool:
    if not entry.has_stats or not entry.row_group_bounds:
        return True
    return any(lo <= aid <= hi for lo, hi in entry.row_group_bounds)


def _entry_intersects_range(
    entry: PartitionCatalogEntry,
    lower_incl: Optional[str],
    upper_excl: Optional[str],
) -> bool:
    if lower_incl is not None and upper_excl is not None and lower_incl >= upper_excl:
        return False
    if not entry.has_stats or entry.account_id_min is None or entry.account_id_max is None:
        return True
    if lower_incl is not None and entry.account_id_max < lower_incl:
        return False
    if upper_excl is not None and entry.account_id_min >= upper_excl:
        return False
    return True


def _score_single_account(
    aid: str,
    frames: List[pd.DataFrame],
    sources_with_rows: Set[str],
    detector: TemporalMotifDetector,
    opening_date: Optional[str],
    generated_at_utc: str,
    observation_cutoff: str,
    all_entries: List[PartitionCatalogEntry],
    entries_by_label: Dict[str, PartitionCatalogEntry],
    failed_entries: List[PartitionCatalogEntry],
    additional_dir: Path,
    chunk_id: int,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    partitions_examined = [e.label for e in all_entries if _account_matches_entry(aid, e)]
    partitions_with_rows = sorted(sources_with_rows)
    fallback_unindexed = sum(1 for e in all_entries if not e.has_stats)

    acct_failed: List[str] = []
    for fe in failed_entries:
        if not fe.has_stats or _account_matches_entry(aid, fe):
            acct_failed.append(fe.label)
    acct_failed = sorted(set(acct_failed))

    if frames:
        raw_df = pd.concat(frames, ignore_index=True)
        if "_source_label" in raw_df.columns:
            raw_df = raw_df.drop(columns=["_source_label"])
    else:
        raw_df = pd.DataFrame(columns=REQUIRED_TXN_COLUMNS)

    enr_target = partitions_with_rows if partitions_with_rows else partitions_examined
    add_avail, add_note = _check_enrichment_from_catalog(enr_target, entries_by_label, additional_dir)

    lmeta = PartitionLoadMetadata(
        total_source_partitions=len(all_entries),
        candidate_partitions_matched=len(partitions_examined),
        partitions_examined=partitions_examined,
        partitions_with_rows=partitions_with_rows,
        failed_partitions=acct_failed,
        fallback_unindexed_partitions=fallback_unindexed,
        files_scanned=len(partitions_examined),
        total_raw_rows=len(raw_df),
        history_truncated=False,
        additional_enrichment_available=add_avail,
        additional_enrichment_note=add_note,
    )

    try:
        res = detector.detect_from_dataframe(
            account_id=aid,
            raw_df=raw_df,
            account_opening_date=opening_date,
            generated_at=generated_at_utc,
            raw_events_scanned=len(raw_df),
            history_truncated=False,
            truncation_limit=None,
            load_metadata=lmeta,
        )
        feats = extract_motif_summary_features(res)
        is_partial = res.coverage_status == CoverageStatus.PARTIAL or len(acct_failed) > 0
        row = {
            **feats,
            "coverage_status": CoverageStatus.PARTIAL.value if is_partial else CoverageStatus.COMPLETE.value,
            "processing_status": "PARTIAL" if is_partial else "OK",
            "partitions_examined_count": len(partitions_examined),
            "partitions_with_rows_count": len(partitions_with_rows),
            "failed_partitions_count": len(acct_failed),
        }
        return row, None
    except Exception as exc:
        failure_record = {
            "record_type": "ACCOUNT_FAILURE",
            "chunk_id": chunk_id,
            "account_id": aid,
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
            "partitions_with_rows": partitions_with_rows,
            "failed_partitions": acct_failed,
            "timestamp_utc": _utc_now_iso(),
        }
        failed_row = {
            "account_id": aid,
            "motif_feature_version": MOTIF_FEATURE_VERSION,
            "observation_cutoff": observation_cutoff,
            "m_direction_verified": None,
            "m_observed_span_days": None,
            "m_valid_events": None,
            "m_negative_postings_isolated": None,
            "m_left_censored": None,
            "m_fan_in_count": None,
            "m_fan_out_count": None,
            "m_rapid_inflow_outflow_count": None,
            "m_burst_activity_count": None,
            "m_dormant_to_active_count": None,
            "m_repeated_amount_count": None,
            "m_total_detected_motifs": None,
            "m_total_episodes": None,
            "coverage_status": CoverageStatus.PARTIAL.value,
            "processing_status": "FAILED",
            "partitions_examined_count": len(partitions_examined),
            "partitions_with_rows_count": len(partitions_with_rows),
            "failed_partitions_count": len(acct_failed),
        }
        return failed_row, failure_record


def _execute_chunk_worker(task: ChunkTask) -> ChunkResult:
    """
    Top-level picklable worker function (Windows spawn-safe).
    Streams assigned sequential partitions once, resolves intra-chunk & inter-chunk
    boundaries, merges Stage 1 spillover, scores each account deterministically,
    and writes shard outputs atomically.
    """
    t0 = time.perf_counter()
    started_trace = False
    if task.enable_tracemalloc and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_trace = True

    try:
        run_dir = Path(task.run_dir)
        shards_dir = run_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        worker_tmp = run_dir / "duckdb_tmp" / f"worker_{task.chunk_id}_{os.getpid()}"

        seq_entries = [PartitionCatalogEntry.from_dict(d) for d in task.sequential_entries]
        prefix_entries = [PartitionCatalogEntry.from_dict(d) for d in task.prefix_entries]
        all_entries = [PartitionCatalogEntry.from_dict(d) for d in task.all_catalog_entries]
        entries_by_label = {e.label: e for e in all_entries}
        failed_entries: List[PartitionCatalogEntry] = [
            PartitionCatalogEntry.from_dict(d) for d in task.global_failed_entries
        ]
        additional_dir = Path(task.additional_dir)
        detector = TemporalMotifDetector(catalog_path=Path(task.motif_catalog_path))

        spillover_frames: Dict[str, List[pd.DataFrame]] = {}
        spillover_sources: Dict[str, Set[str]] = {}
        if task.spillover_parquet_path is not None:
            sp_path = Path(task.spillover_parquet_path)
            if not sp_path.exists():
                raise FileNotFoundError(
                    f"Missing Stage 1 spillover shard for chunk {task.chunk_id}: '{sp_path}'."
                )
            if task.spillover_sha256 is not None and _file_sha256(sp_path) != task.spillover_sha256:
                raise ValueError(
                    f"Spillover shard SHA-256 mismatch for chunk {task.chunk_id}: '{sp_path}'."
                )
            sp_tbl = pq.read_table(sp_path)
            if sp_tbl.num_rows > 0:
                sp_df = sp_tbl.to_pandas()
                if task.chunk_target_accounts is not None:
                    allowed_targets = set(task.chunk_target_accounts)
                    sp_df = sp_df[sp_df["account_id"].astype(str).isin(allowed_targets)]
                if not sp_df.empty:
                    for aid, grp in sp_df.groupby("account_id", sort=False):
                        s_aid = str(aid)
                        spillover_frames[s_aid] = [grp.reset_index(drop=True)]
                        if "_source_label" in grp.columns:
                            spillover_sources[s_aid] = {
                                str(x) for x in grp["_source_label"].dropna().unique().tolist()
                            }
                        else:
                            spillover_sources[s_aid] = set()

        carryover_frames: Dict[str, List[pd.DataFrame]] = {}
        carryover_sources: Dict[str, Set[str]] = {}
        scored_rows: List[Dict[str, Any]] = []
        scored_account_ids: Set[str] = set()
        failure_records: List[Dict[str, Any]] = []

        def _emit_account(aid: str, seq_f: List[pd.DataFrame], seq_src: Set[str]) -> None:
            if aid in scored_account_ids:
                raise RuntimeError(f"Duplicate account_id '{aid}' emitted inside chunk {task.chunk_id}.")
            sp_f = spillover_frames.pop(aid, [])
            sp_src = spillover_sources.pop(aid, set())
            all_f = [*seq_f, *sp_f]
            all_src = seq_src | sp_src
            row, fail_rec = _score_single_account(
                aid=aid,
                frames=all_f,
                sources_with_rows=all_src,
                detector=detector,
                opening_date=task.chunk_opening_dates.get(aid),
                generated_at_utc=task.generated_at_utc,
                observation_cutoff=task.observation_cutoff,
                all_entries=all_entries,
                entries_by_label=entries_by_label,
                failed_entries=failed_entries,
                additional_dir=additional_dir,
                chunk_id=task.chunk_id,
            )
            scored_rows.append(row)
            scored_account_ids.add(aid)
            if fail_rec is not None:
                failure_records.append(fail_rec)

        def _drain_pending_below(bound_aid: Optional[str]) -> None:
            # Flush buffered carryover and spillover accounts strictly below bound_aid (or all if None)
            pending_keys = sorted(
                {
                    *(k for k in carryover_frames if bound_aid is None or k < bound_aid),
                    *(k for k in spillover_frames if bound_aid is None or k < bound_aid),
                }
            )
            for k in pending_keys:
                c_f = carryover_frames.pop(k, [])
                c_src = carryover_sources.pop(k, set())
                _emit_account(k, c_f, c_src)

        con = duckdb.connect()
        try:
            _configure_duckdb_connection(
                con,
                memory_limit_mb=task.duckdb_memory_limit_mb,
                threads=task.duckdb_threads,
                temp_dir=worker_tmp,
            )
            reg_name: Optional[str] = None
            if task.chunk_target_accounts is not None and len(task.chunk_target_accounts) > 500:
                tbl = pa.table({"account_id": pa.array(sorted(task.chunk_target_accounts), type=pa.string())})
                con.register("_batch_target_accounts", tbl)
                reg_name = "_batch_target_accounts"

            # 1. Pre-fetch inter-chunk left-boundary accounts from predecessor sequential partitions
            for p_ent in prefix_entries:
                try:
                    p_df = _query_partition_duckdb(
                        con=con,
                        abs_path=p_ent.abs_path,
                        label=p_ent.label,
                        target_accounts=task.chunk_target_accounts,
                        lower_incl=task.lower_incl,
                        upper_excl=task.upper_excl,
                        registered_targets_name=reg_name,
                    )
                    if not p_df.empty:
                        for aid, grp in p_df.groupby("account_id", sort=False):
                            s_aid = str(aid)
                            carryover_frames.setdefault(s_aid, []).append(grp.reset_index(drop=True))
                            carryover_sources.setdefault(s_aid, set()).add(p_ent.label)
                except Exception as exc:
                    failed_entries.append(p_ent)
                    failure_records.append(
                        {
                            "record_type": "PARTITION_FAILURE",
                            "chunk_id": task.chunk_id,
                            "partition_label": p_ent.label,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:500],
                            "timestamp_utc": _utc_now_iso(),
                        }
                    )

            # 2. Stream assigned sequential partitions once each in sorted order
            for idx, entry in enumerate(seq_entries):
                try:
                    part_df = _query_partition_duckdb(
                        con=con,
                        abs_path=entry.abs_path,
                        label=entry.label,
                        target_accounts=task.chunk_target_accounts,
                        lower_incl=task.lower_incl,
                        upper_excl=task.upper_excl,
                        registered_targets_name=reg_name,
                    )
                except Exception as exc:
                    failed_entries.append(entry)
                    failure_records.append(
                        {
                            "record_type": "PARTITION_FAILURE",
                            "chunk_id": task.chunk_id,
                            "partition_label": entry.label,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:500],
                            "timestamp_utc": _utc_now_iso(),
                        }
                    )
                    continue

                if part_df.empty:
                    continue

                last_acct = str(part_df["account_id"].iloc[-1])
                might_continue = any(
                    (nxt.account_id_min is None or nxt.account_id_min <= last_acct)
                    for nxt in seq_entries[idx + 1 :]
                )

                for aid, grp in part_df.groupby("account_id", sort=False):
                    s_aid = str(aid)
                    grp_clean = grp.reset_index(drop=True)
                    if s_aid == last_acct and might_continue:
                        carryover_frames.setdefault(s_aid, []).append(grp_clean)
                        carryover_sources.setdefault(s_aid, set()).add(entry.label)
                        continue

                    _drain_pending_below(s_aid)
                    c_f = carryover_frames.pop(s_aid, [])
                    c_src = carryover_sources.pop(s_aid, set())
                    _emit_account(s_aid, [*c_f, grp_clean], c_src | {entry.label})

            # 3. Drain remaining carryover + spillover accounts (including tail-only accounts)
            _drain_pending_below(None)

            # 4. Emit zero-transaction / failed-partition-only target accounts owned by this chunk
            if task.chunk_target_accounts is not None:
                for aid in sorted(task.chunk_target_accounts):
                    if aid not in scored_account_ids:
                        _emit_account(aid, [], set())
        finally:
            con.close()
            shutil.rmtree(worker_tmp, ignore_errors=True)

        scored_rows.sort(key=lambda r: r["account_id"])
        shard_table = pa.Table.from_pylist(scored_rows, schema=MOTIF_FEATURES_ARROW_SCHEMA)
        shard_path = shards_dir / f"chunk_{task.chunk_id:04d}.parquet"
        _atomic_write_parquet(shard_path, shard_table)

        failures_path = shards_dir / f"chunk_{task.chunk_id:04d}_failures.jsonl"
        failures_text = "".join(
            json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n" for rec in failure_records
        )
        _atomic_write_text(failures_path, failures_text)

        worker_peak_heap_mb: Optional[float] = None
        if task.enable_tracemalloc and tracemalloc.is_tracing():
            _, w_peak = tracemalloc.get_traced_memory()
            worker_peak_heap_mb = round(w_peak / (1024 * 1024), 2)

        worker_rss_mb: Optional[float] = None
        try:
            import psutil

            worker_rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
        except Exception:
            worker_rss_mb = None

        elapsed = time.perf_counter() - t0
        return ChunkResult(
            chunk_id=task.chunk_id,
            shard_path=str(shard_path),
            shard_sha256=_file_sha256(shard_path),
            failures_path=str(failures_path),
            failures_sha256=_file_sha256(failures_path),
            row_count=len(scored_rows),
            failure_count=len(failure_records),
            elapsed_sec=round(elapsed, 6),
            peak_python_heap_mb=worker_peak_heap_mb,
            worker_rss_mb=worker_rss_mb,
        )
    finally:
        if started_trace:
            tracemalloc.stop()


# ---------------------------------------------------------------------------
# Stage 1: Spillover Pre-Sharding & Plan Construction
# ---------------------------------------------------------------------------


def _compute_config_hash(
    catalog: FooterCatalog,
    additional_dir: Path,
    motif_catalog_path: Path,
    observation_cutoff: str,
    target_accounts: Sequence[str],
    opening_dates: Dict[str, Optional[str]],
    chunk_size_partitions: int,
) -> str:
    sorted_targets = sorted({str(a) for a in target_accounts})
    targets_hasher = hashlib.sha256()
    for aid in sorted_targets:
        targets_hasher.update(aid.encode("utf-8"))
        targets_hasher.update(b"\n")

    open_hasher = hashlib.sha256()
    for aid in sorted_targets:
        odate = opening_dates.get(aid)
        open_hasher.update(f"{aid}={'' if odate is None else odate}\n".encode("utf-8"))

    h = hashlib.sha256()
    payload = {
        "files": [
            (e.abs_path, e.size_bytes, e.mtime_ns, e.enrichment_available)
            for e in sorted(catalog.entries, key=lambda x: x.abs_path)
        ],
        "additional_dir": os.path.normcase(os.path.abspath(str(additional_dir))),
        "motif_rules_sha256": _file_sha256(motif_catalog_path),
        "observation_cutoff": observation_cutoff,
        "target_accounts_sha256": targets_hasher.hexdigest(),
        "opening_dates_sha256": open_hasher.hexdigest(),
        "chunk_size_partitions": int(chunk_size_partitions),
    }
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    return h.hexdigest()


def _resolve_target_accounts(config: BatchConfig) -> List[str]:
    if config.target_accounts is not None:
        return sorted({str(a) for a in config.target_accounts})
    return enumerate_account_universe(config.account_predictions_path)


def _plan_chunks(
    catalog: FooterCatalog,
    target_accounts: List[str],
    is_subset_run: bool,
    chunk_size_partitions: int,
) -> Tuple[List[List[PartitionCatalogEntry]], List[Optional[str]], List[PartitionCatalogEntry], List[PartitionCatalogEntry]]:
    seq_all = sorted(
        (e for e in catalog.entries if e.partition_role == "sequential"),
        key=lambda e: (e.account_id_min or "", e.account_id_max or "", e.label),
    )

    if is_subset_run:
        target_set = set(target_accounts)
        seq_filtered = [
            e
            for e in seq_all
            if any(_account_matches_entry(aid, e) for aid in target_set)
        ]
    else:
        seq_filtered = seq_all

    csize = max(1, int(chunk_size_partitions))
    if seq_filtered:
        chunk_groups: List[List[PartitionCatalogEntry]] = [
            seq_filtered[i : i + csize] for i in range(0, len(seq_filtered), csize)
        ]
    else:
        chunk_groups = [[]]

    split_keys: List[Optional[str]] = [None]
    for c_idx in range(1, len(chunk_groups)):
        split_keys.append(chunk_groups[c_idx][0].account_id_min)

    spill_entries = [e for e in catalog.entries if e.partition_role in {"overlapping", "unindexed"}]
    corrupt_entries = [e for e in catalog.entries if e.partition_role == "corrupt"]
    return chunk_groups, split_keys, spill_entries, corrupt_entries


def _stage1_presherd_spillover(
    run_dir: Path,
    spill_entries: List[PartitionCatalogEntry],
    corrupt_entries: List[PartitionCatalogEntry],
    split_keys: List[Optional[str]],
    num_chunks: int,
    target_accounts: Optional[List[str]],
    memory_limit_mb: int,
    threads: int,
) -> Tuple[Dict[int, Optional[str]], Dict[int, Optional[str]], List[PartitionCatalogEntry], List[Dict[str, Any]]]:
    spill_dir = run_dir / "spillover"
    spill_dir.mkdir(parents=True, exist_ok=True)
    stage1_tmp = run_dir / "duckdb_tmp" / "stage1_spillover"

    failed_entries: List[PartitionCatalogEntry] = list(corrupt_entries)
    stage1_failures: List[Dict[str, Any]] = [
        {
            "record_type": "PARTITION_FAILURE",
            "chunk_id": -1,
            "partition_label": ce.label,
            "error_type": "CorruptParquetMetadata",
            "error_message": ce.error or "Unreadable Parquet footer",
            "timestamp_utc": _utc_now_iso(),
        }
        for ce in corrupt_entries
    ]

    non_none_splits = [k for k in split_keys[1:] if k is not None]
    temp_chunk_files: Dict[int, List[Path]] = {i: [] for i in range(num_chunks)}
    spill_paths: Dict[int, Optional[str]] = {}
    spill_hashes: Dict[int, Optional[str]] = {}

    try:
        if spill_entries:
            con = duckdb.connect()
            try:
                _configure_duckdb_connection(
                    con, memory_limit_mb=memory_limit_mb, threads=threads, temp_dir=stage1_tmp
                )
                reg_name: Optional[str] = None
                if target_accounts is not None and len(target_accounts) > 500:
                    tbl = pa.table({"account_id": pa.array(sorted(target_accounts), type=pa.string())})
                    con.register("_batch_target_accounts", tbl)
                    reg_name = "_batch_target_accounts"

                for part_idx, sp_ent in enumerate(spill_entries):
                    try:
                        df = _query_partition_duckdb(
                            con=con,
                            abs_path=sp_ent.abs_path,
                            label=sp_ent.label,
                            target_accounts=target_accounts,
                            registered_targets_name=reg_name,
                        )
                    except Exception as exc:
                        failed_entries.append(sp_ent)
                        stage1_failures.append(
                            {
                                "record_type": "PARTITION_FAILURE",
                                "chunk_id": -1,
                                "partition_label": sp_ent.label,
                                "error_type": type(exc).__name__,
                                "error_message": str(exc)[:500],
                                "timestamp_utc": _utc_now_iso(),
                            }
                        )
                        continue

                    if df.empty:
                        continue

                    if num_chunks == 1 or not non_none_splits:
                        norm_df = _normalize_spillover_dataframe(df)
                        part_tbl = pa.Table.from_pandas(
                            norm_df, schema=_SPILLOVER_ARROW_SCHEMA, preserve_index=False
                        )
                        tmp_p = spill_dir / f"_part_{part_idx:04d}_chunk_0000.parquet"
                        _atomic_write_parquet(tmp_p, part_tbl)
                        temp_chunk_files[0].append(tmp_p)
                    else:
                        # Route each account slice by half-open split keys [split_keys[c], split_keys[c+1])
                        acct_vals = df["account_id"].astype(str).tolist()
                        chunk_ids = [bisect_right(non_none_splits, a) for a in acct_vals]
                        df_with_cid = df.assign(_cid=chunk_ids)
                        for cid, grp in df_with_cid.groupby("_cid", sort=False):
                            cid_int = int(cid)
                            norm_df = _normalize_spillover_dataframe(grp.drop(columns=["_cid"]))
                            part_tbl = pa.Table.from_pandas(
                                norm_df, schema=_SPILLOVER_ARROW_SCHEMA, preserve_index=False
                            )
                            tmp_p = spill_dir / f"_part_{part_idx:04d}_chunk_{cid_int:04d}.parquet"
                            _atomic_write_parquet(tmp_p, part_tbl)
                            temp_chunk_files[cid_int].append(tmp_p)
                    del df
            finally:
                con.close()
                shutil.rmtree(stage1_tmp, ignore_errors=True)

        for cid in range(num_chunks):
            t_files = temp_chunk_files[cid]
            if not t_files:
                spill_paths[cid] = None
                spill_hashes[cid] = None
                continue
            out_p = spill_dir / f"chunk_{cid:04d}.parquet"
            if len(t_files) == 1:
                os.replace(t_files[0], out_p)
            else:
                tables = [pq.read_table(tp) for tp in t_files]
                merged_tbl = pa.concat_tables(tables, promote_options="default").sort_by(
                    [
                        ("account_id", "ascending"),
                        ("transaction_timestamp", "ascending"),
                        ("transaction_id", "ascending"),
                    ]
                )
                _atomic_write_parquet(out_p, merged_tbl)
                for tp in t_files:
                    try:
                        tp.unlink()
                    except OSError:
                        pass
            spill_paths[cid] = str(out_p)
            spill_hashes[cid] = _file_sha256(out_p)
    finally:
        for t_list in temp_chunk_files.values():
            for tp in t_list:
                if tp.exists():
                    try:
                        tp.unlink()
                    except OSError:
                        pass

    return spill_paths, spill_hashes, failed_entries, stage1_failures


# ---------------------------------------------------------------------------
# Main Batch Orchestrator
# ---------------------------------------------------------------------------


def _resolve_execution_mode(mode: str, max_workers: int) -> Tuple[str, int]:
    bounded_workers = max(1, min(int(max_workers), min(8, os.cpu_count() or 8)))
    m = mode.strip().lower()
    if m not in {"auto", "process", "thread", "sequential"}:
        raise ValueError(f"Unsupported execution_mode '{mode}'. Expected 'auto', 'process', 'thread', or 'sequential'.")
    if m == "auto":
        m = "sequential" if bounded_workers <= 1 else "process"
    if m == "sequential":
        bounded_workers = 1
    return m, bounded_workers


def run_batch(config: BatchConfig) -> Dict[str, Any]:
    """
    Execute deterministic out-of-core motif batch scoring and return batch_manifest dict.
    """
    t_total_start = time.perf_counter()
    started_trace = False
    if config.enable_tracemalloc and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_trace = True

    try:
        out_dir = validate_output_dir(config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        tx_dir = Path(config.transactions_dir or (settings.data_dir / "transactions"))
        add_dir = Path(config.additional_dir or (settings.data_dir / "transactions_additional"))
        motif_cat_path = Path(config.motif_catalog_path or DEFAULT_CATALOG_PATH)
        detector_meta, _ = load_motif_catalog(motif_cat_path)
        yaml_cutoff = str(detector_meta["observation_cutoff_utc"])
        if config.observation_cutoff != yaml_cutoff:
            raise ValueError(
                f"BatchConfig.observation_cutoff '{config.observation_cutoff}' does not match "
                f"motif catalog observation_cutoff_utc '{yaml_cutoff}' in '{motif_cat_path}'."
            )

        catalog_path = validate_catalog_path(Path(config.catalog_path or (out_dir / "footer_catalog.json")))

        exec_mode, bounded_workers = _resolve_execution_mode(config.execution_mode, config.max_workers)

        t_cat0 = time.perf_counter()
        catalog = build_or_load_footer_catalog(
            catalog_path=catalog_path,
            transactions_dir=tx_dir,
            additional_dir=add_dir,
            explicit_files=config.explicit_txn_files,
        )
        catalog_elapsed = time.perf_counter() - t_cat0

        is_subset_run = config.target_accounts is not None
        target_accounts = _resolve_target_accounts(config)
        if config.account_opening_dates is not None:
            opening_dates = dict(config.account_opening_dates)
        else:
            opening_dates = load_account_opening_dates(
                dimension_path=config.account_dimension_path,
                target_accounts=set(target_accounts) if is_subset_run else None,
            )

        run_id = config.run_id
        if not run_id:
            latest_file = out_dir / "latest_run_id.txt"
            candidate_run_id = ""
            if config.resume and latest_file.exists():
                candidate_run_id = latest_file.read_text(encoding="utf-8").strip()
            if candidate_run_id:
                run_id = candidate_run_id
            else:
                run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

        run_dir = out_dir / "runs" / run_id
        plan_path = run_dir / "plan.json"
        checkpoint_path = run_dir / "checkpoint.json"

        config_hash = _compute_config_hash(
            catalog=catalog,
            additional_dir=add_dir,
            motif_catalog_path=motif_cat_path,
            observation_cutoff=config.observation_cutoff,
            target_accounts=target_accounts,
            opening_dates=opening_dates,
            chunk_size_partitions=config.chunk_size_partitions,
        )

        if config.force_restart and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)

        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "shards").mkdir(parents=True, exist_ok=True)
        (run_dir / "spillover").mkdir(parents=True, exist_ok=True)

        reused_plan = False
        if config.resume and plan_path.exists():
            existing_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if existing_plan.get("config_hash") != config_hash:
                raise ValueError(
                    "Checkpoint config_hash mismatch on resume "
                    f"(expected {existing_plan.get('config_hash')}, got {config_hash}). "
                    "Pass force_restart=True to start a fresh run."
                )
            reused_plan = True
            pinned_ts = config.generated_at_utc or existing_plan["generated_at_utc"]
            plan_data = existing_plan
        else:
            pinned_ts = config.generated_at_utc or _utc_now_iso()
            chunk_groups, split_keys, spill_entries, corrupt_entries = _plan_chunks(
                catalog=catalog,
                target_accounts=target_accounts,
                is_subset_run=is_subset_run,
                chunk_size_partitions=config.chunk_size_partitions,
            )
            num_chunks = len(chunk_groups)
            spill_paths, spill_hashes, failed_entries, stage1_failures = _stage1_presherd_spillover(
                run_dir=run_dir,
                spill_entries=spill_entries,
                corrupt_entries=corrupt_entries,
                split_keys=split_keys,
                num_chunks=num_chunks,
                target_accounts=target_accounts,
                memory_limit_mb=config.duckdb_memory_limit_mb,
                threads=config.duckdb_threads,
            )

            non_none_splits = [k for k in split_keys[1:] if k is not None]
            chunk_targets_map: Dict[int, List[str]] = {i: [] for i in range(num_chunks)}
            for aid in target_accounts:
                cid = 0 if (num_chunks == 1 or not non_none_splits) else bisect_right(non_none_splits, aid)
                chunk_targets_map[cid].append(aid)

            seq_all = sorted(
                (e for e in catalog.entries if e.partition_role == "sequential"),
                key=lambda e: (e.account_id_min or "", e.account_id_max or "", e.label),
            )
            seq_pos = {e.label: idx for idx, e in enumerate(seq_all)}
            chunk_specs: List[Dict[str, Any]] = []
            for cid in range(num_chunks):
                lower_incl = split_keys[cid]
                upper_excl = split_keys[cid + 1] if cid + 1 < num_chunks else None
                c_seq = chunk_groups[cid]
                c_seq_labels = {e.label for e in c_seq}
                first_pos = seq_pos[c_seq[0].label] if c_seq else None
                prefix_ents = [
                    e
                    for e in seq_all
                    if e.label not in c_seq_labels
                    and first_pos is not None
                    and seq_pos[e.label] < first_pos
                    and lower_incl is not None
                    and _entry_intersects_range(e, lower_incl, upper_excl)
                ]
                chunk_specs.append(
                    {
                        "chunk_id": cid,
                        "lower_incl": lower_incl,
                        "upper_excl": upper_excl,
                        "sequential_entries": [asdict(e) for e in c_seq],
                        "prefix_entries": [asdict(e) for e in prefix_ents],
                        "spillover_parquet_path": spill_paths[cid],
                        "spillover_sha256": spill_hashes[cid],
                        "chunk_target_accounts": chunk_targets_map[cid],
                    }
                )

            plan_data = {
                "plan_version": PLAN_VERSION,
                "run_id": run_id,
                "config_hash": config_hash,
                "generated_at_utc": pinned_ts,
                "observation_cutoff": config.observation_cutoff,
                "total_chunks": num_chunks,
                "chunks": chunk_specs,
                "global_failed_entries": [asdict(e) for e in failed_entries],
                "stage1_failures": stage1_failures,
            }
            _atomic_write_json(plan_path, plan_data)

        # Persist latest_run_id only after config_hash validation / plan creation succeeds
        _atomic_write_text(out_dir / "latest_run_id.txt", run_id + "\n")

        # Load checkpoint & verify completed chunks
        completed_chunks: Dict[str, Dict[str, Any]] = {}
        if config.resume and checkpoint_path.exists():
            try:
                ckpt_raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                if ckpt_raw.get("config_hash") == config_hash:
                    for cid_str, info in (ckpt_raw.get("completed_chunks") or {}).items():
                        sp = Path(info["shard_path"])
                        fp = Path(info["failures_path"])
                        if (
                            sp.exists()
                            and fp.exists()
                            and _file_sha256(sp) == info["shard_sha256"]
                            and _file_sha256(fp) == info["failures_sha256"]
                        ):
                            completed_chunks[cid_str] = info
            except Exception:
                completed_chunks = {}

        all_cat_dicts = [asdict(e) for e in catalog.entries]
        pending_tasks: List[ChunkTask] = []
        skipped_chunk_ids: List[int] = []
        executed_chunk_ids: List[int] = []

        for spec in plan_data["chunks"]:
            cid = int(spec["chunk_id"])
            if str(cid) in completed_chunks:
                skipped_chunk_ids.append(cid)
                continue
            c_targets = spec["chunk_target_accounts"]
            c_open = {aid: opening_dates.get(aid) for aid in c_targets}
            pending_tasks.append(
                ChunkTask(
                    chunk_id=cid,
                    run_dir=str(run_dir),
                    output_dir=str(out_dir),
                    transactions_dir=str(tx_dir),
                    additional_dir=str(add_dir),
                    motif_catalog_path=str(motif_cat_path),
                    generated_at_utc=pinned_ts,
                    observation_cutoff=config.observation_cutoff,
                    lower_incl=spec["lower_incl"],
                    upper_excl=spec["upper_excl"],
                    sequential_entries=spec["sequential_entries"],
                    prefix_entries=spec["prefix_entries"],
                    spillover_parquet_path=spec["spillover_parquet_path"],
                    spillover_sha256=spec.get("spillover_sha256"),
                    chunk_target_accounts=c_targets,
                    chunk_opening_dates=c_open,
                    all_catalog_entries=all_cat_dicts,
                    global_failed_entries=plan_data["global_failed_entries"],
                    duckdb_memory_limit_mb=config.duckdb_memory_limit_mb,
                    duckdb_threads=config.duckdb_threads,
                    enable_tracemalloc=config.enable_tracemalloc,
                )
            )

        def _commit_chunk_result(res: ChunkResult) -> None:
            executed_chunk_ids.append(res.chunk_id)
            completed_chunks[str(res.chunk_id)] = {
                "chunk_id": res.chunk_id,
                "shard_path": res.shard_path,
                "shard_sha256": res.shard_sha256,
                "failures_path": res.failures_path,
                "failures_sha256": res.failures_sha256,
                "row_count": res.row_count,
                "failure_count": res.failure_count,
                "elapsed_sec": res.elapsed_sec,
                "peak_python_heap_mb": res.peak_python_heap_mb,
                "worker_rss_mb": res.worker_rss_mb,
                "completed_at_utc": _utc_now_iso(),
            }
            _atomic_write_json(
                checkpoint_path,
                {
                    "checkpoint_version": CHECKPOINT_VERSION,
                    "run_id": run_id,
                    "config_hash": config_hash,
                    "updated_at_utc": _utc_now_iso(),
                    "completed_chunks": completed_chunks,
                },
            )
            if config.on_chunk_complete is not None:
                config.on_chunk_complete(res.chunk_id, completed_chunks[str(res.chunk_id)])

        if pending_tasks:
            if exec_mode == "sequential":
                for task in pending_tasks:
                    _commit_chunk_result(_execute_chunk_worker(task))
            elif exec_mode == "thread":
                with ThreadPoolExecutor(max_workers=bounded_workers) as pool:
                    futures = {pool.submit(_execute_chunk_worker, t): t.chunk_id for t in pending_tasks}
                    for fut in as_completed(futures):
                        _commit_chunk_result(fut.result())
            else:
                mp_ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=bounded_workers, mp_context=mp_ctx) as pool:
                    futures = {pool.submit(_execute_chunk_worker, t): t.chunk_id for t in pending_tasks}
                    for fut in as_completed(futures):
                        _commit_chunk_result(fut.result())

        # Deterministic final merge in ascending chunk_id order (Arrow-native)
        shard_tables: List[pa.Table] = []
        all_failure_lines: List[str] = [
            json.dumps(rec, sort_keys=True, ensure_ascii=True)
            for rec in plan_data.get("stage1_failures", [])
        ]
        for cid in range(int(plan_data["total_chunks"])):
            info = completed_chunks[str(cid)]
            tbl = pq.read_table(info["shard_path"])
            if tbl.num_rows > 0:
                shard_tables.append(tbl)
            f_text = Path(info["failures_path"]).read_text(encoding="utf-8")
            for line in f_text.splitlines():
                if line.strip():
                    all_failure_lines.append(line.strip())

        if shard_tables:
            final_table = pa.concat_tables(shard_tables, promote_options="default").sort_by(
                [("account_id", "ascending")]
            )
            if final_table.schema != MOTIF_FEATURES_ARROW_SCHEMA:
                final_table = final_table.cast(MOTIF_FEATURES_ARROW_SCHEMA)
        else:
            final_table = pa.Table.from_pylist([], schema=MOTIF_FEATURES_ARROW_SCHEMA)

        # Streaming uniqueness, ascending sort, status counts, and canonical_rows_sha256
        prev_id: Optional[str] = None
        total_rows_out = 0
        status_counts: Dict[str, int] = {"OK": 0, "PARTIAL": 0, "FAILED": 0}
        canon_hasher = hashlib.sha256()
        for batch in final_table.to_batches(max_chunksize=10000):
            for r in batch.to_pylist():
                aid = r["account_id"]
                if prev_id is not None:
                    if aid == prev_id:
                        raise RuntimeError(f"Duplicate account_id '{aid}' detected during batch merge.")
                    if aid < prev_id:
                        raise RuntimeError(f"Unsorted account_id order: '{aid}' after '{prev_id}'.")
                prev_id = aid
                total_rows_out += 1
                st = str(r["processing_status"])
                status_counts[st] = status_counts.get(st, 0) + 1
                line = json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                canon_hasher.update(line.encode("utf-8"))
                canon_hasher.update(b"\n")
        canonical_rows_sha256 = canon_hasher.hexdigest()

        output_parquet = out_dir / "motif_features.parquet"
        _atomic_write_parquet(output_parquet, final_table)

        failures_out = out_dir / "batch_failures.jsonl"
        _atomic_write_text(
            failures_out,
            ("\n".join(all_failure_lines) + "\n") if all_failure_lines else "",
        )

        # Clean temporary DuckDB scratch folder before measuring run_dir disk usage
        shutil.rmtree(run_dir / "duckdb_tmp", ignore_errors=True)

        if config.enable_tracemalloc and tracemalloc.is_tracing():
            current_mem, peak_mem = tracemalloc.get_traced_memory()
            peak_heap_mb: Optional[float] = round(peak_mem / (1024 * 1024), 2)
            current_heap_mb: Optional[float] = round(current_mem / (1024 * 1024), 2)
        else:
            peak_heap_mb = None
            current_heap_mb = None

        total_elapsed = time.perf_counter() - t_total_start

        rss_mb: Optional[float] = None
        try:
            import psutil

            rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
        except Exception:
            rss_mb = None

        worker_heaps = [
            float(v["peak_python_heap_mb"])
            for v in completed_chunks.values()
            if v.get("peak_python_heap_mb") is not None
        ]
        worker_rsss = [
            float(v["worker_rss_mb"])
            for v in completed_chunks.values()
            if v.get("worker_rss_mb") is not None
        ]
        max_worker_peak_heap_mb = round(max(worker_heaps), 2) if worker_heaps else None
        max_worker_rss_mb = round(max(worker_rsss), 2) if worker_rsss else None

        output_parquet_bytes = int(output_parquet.stat().st_size) if output_parquet.exists() else 0
        run_dir_disk_bytes = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file())

        manifest = {
            "manifest_version": "1.0",
            "run_id": run_id,
            "config_hash": config_hash,
            "reused_plan": reused_plan,
            "generated_at_utc": pinned_ts,
            "observation_cutoff": config.observation_cutoff,
            "motif_feature_version": MOTIF_FEATURE_VERSION,
            "execution_mode": exec_mode,
            "max_workers": bounded_workers,
            "chunk_size_partitions": config.chunk_size_partitions,
            "total_chunks": int(plan_data["total_chunks"]),
            "chunks_skipped_from_checkpoint": sorted(skipped_chunk_ids),
            "chunks_executed": sorted(executed_chunk_ids),
            "total_accounts_requested": len(target_accounts),
            "total_accounts_output": total_rows_out,
            "processing_status_counts": status_counts,
            "total_failure_records": len(all_failure_lines),
            "catalog_total_files": catalog.total_files,
            "catalog_total_rows": catalog.total_rows,
            "catalog_cache_hits": catalog.cache_hits,
            "catalog_cache_recomputed": catalog.cache_recomputed,
            "catalog_cache_dropped": catalog.cache_dropped,
            "catalog_elapsed_sec": round(catalog_elapsed, 4),
            "total_elapsed_sec": round(total_elapsed, 4),
            "throughput_accounts_per_sec": round(total_rows_out / total_elapsed, 3) if total_elapsed > 0 else 0.0,
            "peak_python_heap_mb": peak_heap_mb,
            "current_python_heap_mb": current_heap_mb,
            "coordinator_rss_mb": rss_mb,
            "max_worker_peak_heap_mb": max_worker_peak_heap_mb,
            "max_worker_rss_mb": max_worker_rss_mb,
            "output_parquet_bytes": output_parquet_bytes,
            "run_dir_disk_bytes": run_dir_disk_bytes,
            "output_parquet_path": str(output_parquet),
            "output_sha256": _file_sha256(output_parquet),
            "canonical_rows_sha256": canonical_rows_sha256,
            "failures_path": str(failures_out),
            "catalog_path": str(catalog_path),
            "checkpoint_path": str(checkpoint_path),
        }
        manifest_path = out_dir / "batch_manifest.json"
        _atomic_write_json(manifest_path, manifest)
        logger.info(
            "Batch run complete: run_id=%s accounts=%d mode=%s workers=%d elapsed=%.3fs canonical_sha=%s",
            run_id,
            total_rows_out,
            exec_mode,
            bounded_workers,
            total_elapsed,
            manifest["canonical_rows_sha256"][:12],
        )
        return manifest
    finally:
        if started_trace:
            tracemalloc.stop()
