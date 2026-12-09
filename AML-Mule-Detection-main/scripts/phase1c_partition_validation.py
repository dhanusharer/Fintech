"""
scripts/phase1c_partition_validation.py
Read-only Phase 1C R1 corpus footer metadata audit and 33-account stratified
footer-pruned vs independent full-partition DuckDB equivalence validator.

Never writes to protected directories, never modifies Parquet files, and exposes zero PII.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from glob import glob
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.config import settings
from src.ml.motifs.contracts import CoverageStatus
from src.ml.motifs.transaction_semantics import (
    DEFAULT_CUTOFF_UTC,
    clear_footer_stats_cache,
    load_account_transactions_with_coverage,
    normalize_and_classify_transactions,
)

# 33-account stratified manifest covering Phase 1B anchors + all structural boundaries/extremes.
STRATIFIED_MANIFEST: List[Tuple[str, str]] = [
    ("ACCT_000002", "Phase 1B Anchor (Single Regular, >4K)"),
    ("ACCT_000015", "Phase 1B Anchor (False-Pos part_0396)"),
    ("ACCT_119961", "Phase 1B Anchor (part_0396 + Max Post)"),
    ("ACCT_156301", "Phase 1B Anchor (Batch-4 + part_0396)"),
    ("ACCT_097111", "Phase 1B Anchor (Low-Motif part_0396)"),
    ("ACCT_000494", "Seq Boundary (batch-1 internal, >4K)"),
    ("ACCT_051185", "Seq Cross-Batch (b1->b2 + part_0396)"),
    ("ACCT_102006", "Seq Cross-Batch (b2->b3)"),
    ("ACCT_152354", "Seq Cross-Batch (b3->b4, >4K)"),
    ("ACCT_199536", "Seq Boundary (batch-4 late)"),
    ("ACCT_002609", "2-RG Internal Boundary (batch-1)"),
    ("ACCT_085489", "2-RG Internal Boundary (batch-2)"),
    ("ACCT_113043", "2-RG Internal Boundary (batch-3)"),
    ("ACCT_200079", "2-RG Internal Boundary (batch-4)"),
    ("ACCT_027732", "2-RG + part_0396 (batch-1, >4K)"),
    ("ACCT_125281", "2-RG + part_0396 (batch-3)"),
    ("ACCT_050683", "3-Part (2 seq + 0396, batch-1)"),
    ("ACCT_085987", "3-Part (2 seq + 0396, batch-2, >4K)"),
    ("ACCT_106553", "3-Part (2 seq + 0396, batch-3, >4K)"),
    ("ACCT_169347", "3-Part (2 seq + 0396, batch-4, >4K)"),
    ("ACCT_002328", "Post-Cutoff (part_0396, batch-1)"),
    ("ACCT_108407", "Post-Cutoff (part_0396, max ts 07-12)"),
    ("ACCT_187811", "Post-Cutoff (part_0396, batch-4)"),
    ("ACCT_000410", "Low Activity (5 txns split b1 + 0396)"),
    ("ACCT_058480", "Low Activity (5 txns split b2 + 0396)"),
    ("ACCT_004635", "Low Activity (5 txns regular-only)"),
    ("ACCT_000760", "Low Activity (5 txns 0396-only)"),
    ("ACCT_999999", "Synthetic 0-Txn (Non-Existent Check)"),
    ("ACCT_184488", "High Activity (Corpus Max >15K)"),
    ("ACCT_131573", "High Activity (batch-3 >15K)"),
    ("ACCT_076151", "High Activity (batch-2 >15K, single)"),
    ("ACCT_120232", "Sequential-Gap Tail-Only (0396-only)"),
    ("ACCT_200190", "Max Account ID (0396-only > part_0395)"),
]

UNPRUNED_CROSSCHECK_ACCOUNTS = ("ACCT_000494", "ACCT_051185")


def _decode_stat(val: object) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _partition_label(path_str: str, tx_root: Path) -> str:
    p = Path(path_str).resolve()
    try:
        return p.relative_to(tx_root.resolve()).as_posix()
    except Exception:
        return f"{p.parent.name}/{p.name}" if p.parent.name else p.name


def audit_corpus_footers(data_dir: Path) -> Tuple[List[str], Dict[str, Any]]:
    """Stage 1: Read-only Parquet footer metadata audit across all primary and additional partitions."""
    t0 = time.perf_counter()
    tx_root = data_dir / "transactions"
    add_root = data_dir / "transactions_additional"
    all_files = sorted(glob(str(tx_root / "batch-*" / "*.parquet")))

    batch_counts: Dict[str, int] = {}
    total_rows = 0
    total_row_groups = 0
    one_rg_files = 0
    two_rg_files = 0
    other_rg_files = 0
    files_with_complete_stats = 0
    internal_rg_overlaps: List[Dict[str, str]] = []
    internal_rg_inversions = 0

    file_records: List[Dict[str, Any]] = []

    for fpath in all_files:
        p = Path(fpath)
        batch_name = p.parent.name
        batch_counts[batch_name] = batch_counts.get(batch_name, 0) + 1

        md = pq.read_metadata(fpath)
        arrow_schema = md.schema.to_arrow_schema()
        col_idx = arrow_schema.get_field_index("account_id")

        total_rows += int(md.num_rows)
        n_rg = int(md.num_row_groups)
        total_row_groups += n_rg
        if n_rg == 1:
            one_rg_files += 1
        elif n_rg == 2:
            two_rg_files += 1
        else:
            other_rg_files += 1

        rg_bounds: List[Tuple[str, str]] = []
        complete = col_idx >= 0 and n_rg > 0
        if complete:
            for rg_idx in range(n_rg):
                stats = md.row_group(rg_idx).column(col_idx).statistics
                if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
                    complete = False
                    break
                rg_bounds.append((_decode_stat(stats.min), _decode_stat(stats.max)))

        if complete:
            files_with_complete_stats += 1
            file_min = min(b[0] for b in rg_bounds)
            file_max = max(b[1] for b in rg_bounds)
            for i in range(len(rg_bounds) - 1):
                prev_lo, prev_hi = rg_bounds[i]
                next_lo, next_hi = rg_bounds[i + 1]
                if next_lo < prev_hi:
                    internal_rg_inversions += 1
                elif next_lo == prev_hi:
                    internal_rg_overlaps.append(
                        {
                            "partition": _partition_label(fpath, tx_root),
                            "boundary_account_id": next_lo,
                        }
                    )
        else:
            file_min = ""
            file_max = ""

        file_records.append(
            {
                "label": _partition_label(fpath, tx_root),
                "name": p.name,
                "batch": batch_name,
                "num_rows": int(md.num_rows),
                "num_row_groups": n_rg,
                "complete_stats": complete,
                "min_account_id": file_min,
                "max_account_id": file_max,
            }
        )

    seq_records = [r for r in file_records if r["name"] != "part_0396.parquet"]
    tail_records = [r for r in file_records if r["name"] == "part_0396.parquet"]

    seq_adjacent_overlaps = 0
    seq_disjoint_transitions = 0
    seq_file_inversions = 0
    for i in range(len(seq_records) - 1):
        prev_r = seq_records[i]
        next_r = seq_records[i + 1]
        if prev_r["complete_stats"] and next_r["complete_stats"]:
            if next_r["min_account_id"] < prev_r["max_account_id"]:
                seq_file_inversions += 1
            elif next_r["min_account_id"] == prev_r["max_account_id"]:
                seq_adjacent_overlaps += 1
            else:
                seq_disjoint_transitions += 1

    tail_overlap_count = 0
    tail_bounds: Optional[Tuple[str, str]] = None
    tail_rows = 0
    if tail_records:
        tail = tail_records[0]
        tail_rows = tail["num_rows"]
        if tail["complete_stats"]:
            t_min, t_max = tail["min_account_id"], tail["max_account_id"]
            tail_bounds = (t_min, t_max)
            for r in seq_records:
                if r["complete_stats"] and not (r["max_account_id"] < t_min or r["min_account_id"] > t_max):
                    tail_overlap_count += 1

    add_files = sorted(glob(str(add_root / "batch-*" / "*.parquet"))) if add_root.exists() else []
    add_batch_counts: Dict[str, int] = {}
    for af in add_files:
        b = Path(af).parent.name
        add_batch_counts[b] = add_batch_counts.get(b, 0) + 1

    missing_additional_count = 0
    for fpath in all_files:
        rel = Path(_partition_label(fpath, tx_root))
        exact_add = add_root / rel
        if exact_add.exists():
            continue
        parent_dir = add_root / rel.parent
        stem = rel.stem
        if parent_dir.exists() and any(
            (p.stem == stem or (p.stem.startswith(stem) and not p.stem[len(stem):][:1].isdigit()))
            for p in parent_dir.glob(f"{stem}*.parquet")
        ):
            continue
        missing_additional_count += 1

    elapsed_s = round(time.perf_counter() - t0, 4)
    summary = {
        "primary_files": len(all_files),
        "primary_by_batch": dict(sorted(batch_counts.items())),
        "total_rows": total_rows,
        "total_row_groups": total_row_groups,
        "one_rg_files": one_rg_files,
        "two_rg_files": two_rg_files,
        "other_rg_files": other_rg_files,
        "files_with_complete_stats": files_with_complete_stats,
        "internal_rg_overlaps_count": len(internal_rg_overlaps),
        "internal_rg_inversions": internal_rg_inversions,
        "sequential_files_count": len(seq_records),
        "sequential_adjacent_overlaps": seq_adjacent_overlaps,
        "sequential_disjoint_transitions": seq_disjoint_transitions,
        "sequential_file_inversions": seq_file_inversions,
        "tail_partition": tail_records[0]["label"] if tail_records else None,
        "tail_partition_rows": tail_rows,
        "tail_partition_bounds": list(tail_bounds) if tail_bounds else None,
        "tail_overlapped_sequential_files": tail_overlap_count,
        "additional_files": len(add_files),
        "additional_by_batch": dict(sorted(add_batch_counts.items())),
        "primary_partitions_missing_additional": missing_additional_count,
        "stage1_elapsed_s": elapsed_s,
    }
    return all_files, summary


def _multiset_from_normalized(df: pd.DataFrame) -> Counter:
    if df is None or df.empty:
        return Counter()
    pairs = zip(
        df["transaction_id"].astype(str).tolist(),
        df["ts_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist(),
    )
    return Counter(pairs)


def _normalize_duckdb_slice(sub_df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> Tuple[int, int, Counter]:
    raw_cnt = len(sub_df)
    if raw_cnt == 0:
        return 0, 0, Counter()

    work = sub_df.copy()
    ts_series = pd.to_datetime(work["transaction_timestamp"], errors="coerce", utc=True)
    work["ts_utc"] = ts_series
    work = work[~work["ts_utc"].isna()].copy()

    post_mask = work["ts_utc"] > cutoff_ts
    post_cnt = int(post_mask.sum())
    if "is_post_cutoff_sql" in work.columns:
        sql_post_series = work["is_post_cutoff_sql"].fillna(False).astype(bool)
        sql_post_cnt = int(sql_post_series.sum())
        if sql_post_cnt != post_cnt:
            raise ValueError(
                f"SQL vs Pandas post-cutoff disagreement: sql={sql_post_cnt} vs py={post_cnt}"
            )

    work = work[~post_mask].copy()
    work["transaction_id"] = work["transaction_id"].fillna("").astype(str)
    work = work.sort_values(by=["ts_utc", "transaction_id"], ascending=True, kind="mergesort")

    non_empty = work["transaction_id"] != ""
    if non_empty.any():
        dup_mask = non_empty & work.duplicated(subset=["transaction_id"], keep="first")
        work = work[~dup_mask].copy()

    return raw_cnt, post_cnt, _multiset_from_normalized(work)


def _query_batched_duckdb(all_files: Sequence[str], account_ids: Sequence[str]) -> pd.DataFrame:
    if not all_files or not account_ids:
        return pd.DataFrame(
            columns=["account_id", "transaction_id", "transaction_timestamp", "ts_utc_sql", "is_post_cutoff_sql"]
        )
    posix_files = [Path(p).as_posix() for p in all_files]
    placeholders = ", ".join(["?"] * len(account_ids))
    sql = (
        "SELECT "
        "account_id, "
        "transaction_id, "
        "transaction_timestamp, "
        "TRY_CAST(transaction_timestamp AS TIMESTAMPTZ) AS ts_utc_sql, "
        "(TRY_CAST(transaction_timestamp AS TIMESTAMPTZ) > TIMESTAMPTZ '2025-06-30 23:59:59+00') AS is_post_cutoff_sql "
        f"FROM read_parquet(?, filename=false) WHERE account_id IN ({placeholders})"
    )
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        return con.execute(sql, [posix_files, *list(account_ids)]).df()
    finally:
        con.close()


def _parse_accounts_arg(raw_accounts: Optional[List[str]]) -> List[Tuple[str, str]]:
    if not raw_accounts:
        return list(STRATIFIED_MANIFEST)
    stratum_map = dict(STRATIFIED_MANIFEST)
    parsed_ids: List[str] = []
    for item in raw_accounts:
        for part in item.split(","):
            aid = part.strip()
            if aid and aid not in parsed_ids:
                parsed_ids.append(aid)
    return [(aid, stratum_map.get(aid, "Custom Account")) for aid in parsed_ids]


def run_validation(
    accounts: Optional[List[str]] = None,
    run_unpruned_crosscheck: bool = True,
) -> Dict[str, Any]:
    manifest = _parse_accounts_arg(accounts)
    all_files, stage1 = audit_corpus_footers(settings.data_dir)
    if not all_files:
        raise RuntimeError(f"No primary transaction Parquet files found under {settings.data_dir / 'transactions'}")

    cutoff_ts = pd.Timestamp(DEFAULT_CUTOFF_UTC)
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    else:
        cutoff_ts = cutoff_ts.tz_convert("UTC")

    # Stage 2: Footer-pruned retrieval + semantic normalization (start with cold cache)
    clear_footer_stats_cache()
    t_stage2_start = time.perf_counter()
    pruned_records: List[Dict[str, Any]] = []
    pruned_counters: Dict[str, Counter] = {}
    unexpected_failures: List[str] = []

    for idx, (aid, stratum) in enumerate(manifest):
        t_acc = time.perf_counter()
        raw_df, lmeta = load_account_transactions_with_coverage(
            account_id=aid,
            txn_files=all_files,
            use_footer_pruning=True,
        )
        clean_df, cov, direction_verified = normalize_and_classify_transactions(
            raw_df=raw_df,
            account_id=aid,
            load_metadata=lmeta,
        )
        acc_elapsed_s = round(time.perf_counter() - t_acc, 4)

        if cov.coverage_status != CoverageStatus.COMPLETE or lmeta.failed_partitions:
            unexpected_failures.append(
                f"{aid}: status={cov.coverage_status.value}, failed_partitions={lmeta.failed_partitions}"
            )
        if lmeta.candidate_partitions_matched < len(lmeta.partitions_with_rows):
            unexpected_failures.append(
                f"{aid}: candidate_partitions_matched ({lmeta.candidate_partitions_matched}) < "
                f"len(partitions_with_rows) ({len(lmeta.partitions_with_rows)})"
            )

        pruned_counters[aid] = _multiset_from_normalized(clean_df)
        pruned_records.append(
            {
                "account_id": aid,
                "stratum": stratum,
                "cache_state": "cold" if idx == 0 else "warm",
                "elapsed_s": acc_elapsed_s,
                "candidate_partitions_matched": lmeta.candidate_partitions_matched,
                "partitions_examined": list(lmeta.partitions_examined),
                "partitions_with_rows": list(lmeta.partitions_with_rows),
                "failed_partitions": list(lmeta.failed_partitions),
                "fallback_unindexed_partitions": lmeta.fallback_unindexed_partitions,
                "coverage_status": cov.coverage_status.value,
                "raw_rows": int(lmeta.total_raw_rows),
                "valid_events_retained": int(cov.valid_events_retained),
                "post_cutoff_excluded": int(cov.post_cutoff_excluded),
                "duplicate_ids_removed": int(cov.duplicate_ids_removed),
                "negative_postings_isolated": int(cov.negative_postings_isolated),
                "additional_enrichment_available": lmeta.additional_enrichment_available,
                "direction_verified": bool(direction_verified),
            }
        )
    stage2_elapsed_s = round(time.perf_counter() - t_stage2_start, 4)

    # Optional use_footer_pruning=False cross-check on 2 boundary accounts
    unpruned_crosschecks: List[Dict[str, Any]] = []
    if run_unpruned_crosscheck:
        selected_ids = {aid for aid, _ in manifest}
        for target_aid in UNPRUNED_CROSSCHECK_ACCOUNTS:
            if target_aid not in selected_ids:
                continue
            t_u = time.perf_counter()
            u_raw, u_meta = load_account_transactions_with_coverage(
                account_id=target_aid,
                txn_files=all_files,
                use_footer_pruning=False,
            )
            u_clean, u_cov, _ = normalize_and_classify_transactions(
                raw_df=u_raw,
                account_id=target_aid,
                load_metadata=u_meta,
            )
            u_elapsed = round(time.perf_counter() - t_u, 4)
            u_counter = _multiset_from_normalized(u_clean)
            matched = (
                u_counter == pruned_counters[target_aid]
                and u_cov.coverage_status == CoverageStatus.COMPLETE
                and not u_meta.failed_partitions
            )
            if not matched:
                unexpected_failures.append(f"{target_aid}: use_footer_pruning=False cross-check mismatch")
            unpruned_crosschecks.append(
                {
                    "account_id": target_aid,
                    "files_scanned": u_meta.files_scanned,
                    "raw_rows": u_meta.total_raw_rows,
                    "valid_events_retained": u_cov.valid_events_retained,
                    "elapsed_s": u_elapsed,
                    "matches_pruned": matched,
                }
            )

    # Stage 3: Independent batched DuckDB query across all primary partitions
    t_stage3_start = time.perf_counter()
    account_ids = [aid for aid, _ in manifest]
    duckdb_df = _query_batched_duckdb(all_files, account_ids)
    stage3_query_elapsed_s = round(time.perf_counter() - t_stage3_start, 4)

    mismatches = 0
    total_raw_rows = 0
    total_valid_rows = 0
    total_post_cutoff = 0

    for rec in pruned_records:
        aid = rec["account_id"]
        sub_df = duckdb_df[duckdb_df["account_id"] == aid] if not duckdb_df.empty else duckdb_df
        try:
            ddb_raw, ddb_post, ddb_counter = _normalize_duckdb_slice(sub_df, cutoff_ts)
        except Exception as exc:
            ddb_raw, ddb_post, ddb_counter = -1, -1, Counter()
            unexpected_failures.append(f"{aid}: DuckDB slice normalization error: {exc}")

        multiset_eq = pruned_counters[aid] == ddb_counter
        raw_eq = rec["raw_rows"] == ddb_raw
        post_eq = rec["post_cutoff_excluded"] == ddb_post
        eq = bool(
            multiset_eq
            and raw_eq
            and post_eq
            and rec["coverage_status"] == CoverageStatus.COMPLETE.value
            and not rec["failed_partitions"]
        )
        if aid == "ACCT_999999":
            eq = eq and rec["raw_rows"] == 0 and rec["candidate_partitions_matched"] == 0

        if not eq:
            mismatches += 1

        rec["duckdb_raw_rows"] = int(ddb_raw)
        rec["duckdb_post_cutoff_excluded"] = int(ddb_post)
        rec["multiset_equal"] = bool(multiset_eq)
        rec["raw_count_equal"] = bool(raw_eq)
        rec["post_cutoff_equal"] = bool(post_eq)
        rec["eq"] = eq

        total_raw_rows += rec["raw_rows"]
        total_valid_rows += rec["valid_events_retained"]
        total_post_cutoff += rec["post_cutoff_excluded"]

    stage3_total_elapsed_s = round(time.perf_counter() - t_stage3_start, 4)

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observation_cutoff_utc": DEFAULT_CUTOFF_UTC,
        "corpus_footer_audit": stage1,
        "sample_summary": {
            "accounts_tested": len(pruned_records),
            "total_raw_rows": total_raw_rows,
            "total_valid_rows": total_valid_rows,
            "total_post_cutoff_excluded": total_post_cutoff,
            "mismatches": mismatches,
            "unexpected_failures": unexpected_failures,
            "stage2_pruned_elapsed_s": stage2_elapsed_s,
            "stage3_duckdb_query_elapsed_s": stage3_query_elapsed_s,
            "stage3_total_elapsed_s": stage3_total_elapsed_s,
            "unpruned_crosschecks": unpruned_crosschecks,
        },
        "accounts": pruned_records,
    }


def _print_summary(report: Dict[str, Any]) -> None:
    s1 = report["corpus_footer_audit"]
    ss = report["sample_summary"]
    print("=" * 88)
    print("MULE-X Phase 1C (R1) — Stratified Partition Coverage & DuckDB Equivalence Report")
    print("=" * 88)
    print(
        f"Stage 1 Footers: {s1['primary_files']} primary files | {s1['total_rows']:,} rows | "
        f"{s1['total_row_groups']} RGs ({s1['one_rg_files']}x1-RG, {s1['two_rg_files']}x2-RG) | "
        f"Stats complete: {s1['files_with_complete_stats']}/{s1['primary_files']} | "
        f"Adj overlaps: {s1['sequential_adjacent_overlaps']}/394 | "
        f"2-RG overlaps: {s1['internal_rg_overlaps_count']} | "
        f"Additional files: {s1['additional_files']} (missing={s1['primary_partitions_missing_additional']}) | "
        f"Time: {s1['stage1_elapsed_s']:.3f}s"
    )
    print(
        f"Stage 2 Pruned : {ss['accounts_tested']} accounts | {ss['total_raw_rows']:,} raw rows | "
        f"{ss['total_valid_rows']:,} valid | {ss['total_post_cutoff_excluded']} post-cutoff | "
        f"Time: {ss['stage2_pruned_elapsed_s']:.3f}s"
    )
    print(
        f"Stage 3 DuckDB : Batched read_parquet ({s1['primary_files']} files, SET TimeZone='UTC') | "
        f"Query: {ss['stage3_duckdb_query_elapsed_s']:.3f}s | Total: {ss['stage3_total_elapsed_s']:.3f}s"
    )
    if ss["unpruned_crosschecks"]:
        uc_desc = ", ".join(
            f"{u['account_id']}(match={u['matches_pruned']}, {u['elapsed_s']:.3f}s)"
            for u in ss["unpruned_crosschecks"]
        )
        print(f"Unpruned Check : {uc_desc}")
    print("-" * 88)
    print(
        f"{'Account':<12} {'Cand':>4} {'Rows':>7} {'Valid':>7} {'Post':>4} {'Neg':>4} "
        f"{'AddEnr':<6} {'Status':<8} {'Eq':<5} {'Partitions With Rows'}"
    )
    for r in report["accounts"]:
        add_s = str(r["additional_enrichment_available"])
        pwr = ", ".join(p.replace(".parquet", "") for p in r["partitions_with_rows"]) or "(none)"
        print(
            f"{r['account_id']:<12} {r['candidate_partitions_matched']:>4} {r['raw_rows']:>7,} "
            f"{r['valid_events_retained']:>7,} {r['post_cutoff_excluded']:>4} "
            f"{r['negative_postings_isolated']:>4} {add_s:<6} {r['coverage_status']:<8} "
            f"{str(r['eq']):<5} {pwr}"
        )
    print("-" * 88)
    print(
        f"RESULT: mismatches={ss['mismatches']} | unexpected_failures={len(ss['unexpected_failures'])}"
    )
    if ss["unexpected_failures"]:
        for err in ss["unexpected_failures"]:
            print(f"  FAILURE: {err}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Phase 1C R1 Parquet footer audit and stratified DuckDB equivalence validator."
    )
    parser.add_argument(
        "--accounts",
        nargs="*",
        default=None,
        help="Optional account IDs (space or comma-separated). Defaults to the 33-account stratified manifest.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON output (default: stdout summary only).",
    )
    parser.add_argument(
        "--skip-unpruned-check",
        action="store_true",
        help="Skip optional use_footer_pruning=False cross-check on ACCT_000494 and ACCT_051185.",
    )
    args = parser.parse_args(argv)

    report = run_validation(
        accounts=args.accounts,
        run_unpruned_crosscheck=not args.skip_unpruned_check,
    )
    _print_summary(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON report written to: {args.json_out}")

    ss = report["sample_summary"]
    return 0 if (ss["mismatches"] == 0 and len(ss["unexpected_failures"]) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
