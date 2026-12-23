"""
scripts/run_motif_batch_dry_run.py
Controlled out-of-core temporal motif batch scoring dry-run & benchmark CLI (Phase 1C / R4).

Safeguards:
  - Hard-caps subset size to [1, 250] accounts (never launches full 160,153-account scoring).
  - Refuses to write inside the repository root or any protected directory (data/, serving/, features/, models/, configs/, output/, src/).
  - Verifies cold vs warm catalog timing, sequential vs bounded-parallel determinism,
    mid-batch checkpoint interruption & resume parity, and zero PII/label exposure.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml.motifs.batch_runner import (
    BatchConfig,
    build_or_load_footer_catalog,
    enumerate_account_universe,
    run_batch,
    select_stratified_dry_run_accounts,
    validate_output_dir,
)

DEFAULT_DRY_RUN_DIR = Path(
    r"C:\Users\DHANUSH A G\.gemini\antigravity\brain\7bfd3bcc-c241-47ab-9993-952068611c44\scratch\phase1c_dry_run"
)
MAX_SUBSET_ACCOUNTS = 250
PII_FORBIDDEN_PATTERN = re.compile(
    r"\b(masked_name|masked_phone|masked_address|customer_id|customer_age|gender|is_mule|aadhaar|pan_number)\b",
    re.IGNORECASE,
)


def _validate_isolated_output_dir(path: Path) -> Path:
    resolved = validate_output_dir(path)
    repo_resolved = REPO_ROOT.resolve()
    if resolved == repo_resolved or repo_resolved in resolved.parents:
        raise ValueError(
            f"Refusing to write dry-run artifacts inside repository root '{repo_resolved}': got '{resolved}'."
        )
    return resolved


def _parse_accounts_arg(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    parts = [tok.strip() for tok in re.split(r"[\s,]+", raw.strip()) if tok.strip()]
    if not parts:
        return None
    deduped = sorted(set(parts))
    if len(deduped) > MAX_SUBSET_ACCOUNTS:
        raise ValueError(
            f"--accounts specifies {len(deduped)} accounts, exceeding hard dry-run cap of {MAX_SUBSET_ACCOUNTS}."
        )
    return deduped


def _scan_artifacts_for_pii(paths: List[Path], parquet_path: Path) -> Dict[str, Any]:
    tbl = pq.read_table(parquet_path)
    parquet_cols = list(tbl.schema.names)
    col_hits = [c for c in parquet_cols if PII_FORBIDDEN_PATTERN.search(c)]

    text_hits: List[Dict[str, str]] = []
    for p in paths:
        if not p.exists():
            continue
        content = p.read_text(encoding="utf-8", errors="replace")
        m = PII_FORBIDDEN_PATTERN.search(content)
        if m:
            text_hits.append({"file": str(p), "token": m.group(0)})

    passed = len(col_hits) == 0 and len(text_hits) == 0
    return {
        "passed": passed,
        "parquet_column_hits": col_hits,
        "artifact_text_hits": text_hits,
    }


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(target)


def run_controlled_dry_run(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = _validate_isolated_output_dir(Path(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark_path = Path(args.benchmark_json) if args.benchmark_json else (out_dir / "dry_run_benchmark.json")
    _validate_isolated_output_dir(benchmark_path.parent)

    max_workers = max(1, min(int(args.max_workers), 4))
    chunk_size = max(1, int(args.chunk_size_partitions))
    duckdb_mem_mb = max(64, int(args.duckdb_memory_limit_mb))

    explicit_accounts = _parse_accounts_arg(args.accounts)
    if explicit_accounts is not None:
        universe_set = set(enumerate_account_universe())
        unknown = [a for a in explicit_accounts if a not in universe_set]
        if unknown:
            raise ValueError(f"Unknown account_id(s) not in account_predictions.parquet: {unknown[:5]}")
        selected_accounts = explicit_accounts
        selection_mode = "explicit"
    else:
        limit = int(args.account_limit)
        if limit < 1 or limit > MAX_SUBSET_ACCOUNTS:
            raise ValueError(
                f"--account-limit must be in [1, {MAX_SUBSET_ACCOUNTS}]; got {limit}."
            )
        selected_accounts = select_stratified_dry_run_accounts(limit=limit, max_limit=MAX_SUBSET_ACCOUNTS)
        selection_mode = "stratified_m1_anchors"

    # Phase 1: Cold vs Warm Footer Catalog benchmark
    shared_catalog_path = out_dir / "footer_catalog.json"
    if shared_catalog_path.exists():
        shared_catalog_path.unlink()

    t_cold0 = time.perf_counter()
    cold_cat = build_or_load_footer_catalog(catalog_path=shared_catalog_path)
    cold_elapsed = round(time.perf_counter() - t_cold0, 4)

    t_warm0 = time.perf_counter()
    warm_cat = build_or_load_footer_catalog(catalog_path=shared_catalog_path)
    warm_elapsed = round(time.perf_counter() - t_warm0, 4)

    role_counts: Dict[str, int] = {}
    for entry in warm_cat.entries:
        role_counts[entry.partition_role] = role_counts.get(entry.partition_role, 0) + 1

    # Phase 2: Sequential baseline run
    seq_dir = out_dir / "run_seq"
    seq_manifest = run_batch(
        BatchConfig(
            output_dir=seq_dir,
            catalog_path=shared_catalog_path,
            target_accounts=selected_accounts,
            chunk_size_partitions=chunk_size,
            max_workers=1,
            execution_mode="sequential",
            duckdb_memory_limit_mb=duckdb_mem_mb,
            duckdb_threads=1,
            generated_at_utc=args.generated_at_utc,
            run_id="dry_run_seq",
            force_restart=True,
        )
    )
    seq_rows = pq.read_table(seq_manifest["output_parquet_path"]).to_pylist()
    if len(seq_rows) != len(selected_accounts):
        raise RuntimeError(
            f"Sequential output count mismatch: expected {len(selected_accounts)}, got {len(seq_rows)}"
        )

    # Phase 3: Bounded parallel determinism check
    par_manifest: Optional[Dict[str, Any]] = None
    determinism_verified: Optional[bool] = None
    if not args.skip_determinism_check:
        par_dir = out_dir / "run_par"
        par_manifest = run_batch(
            BatchConfig(
                output_dir=par_dir,
                catalog_path=shared_catalog_path,
                target_accounts=selected_accounts,
                chunk_size_partitions=chunk_size,
                max_workers=max_workers,
                execution_mode="process",
                duckdb_memory_limit_mb=duckdb_mem_mb,
                duckdb_threads=1,
                generated_at_utc=args.generated_at_utc,
                run_id="dry_run_par",
                force_restart=True,
            )
        )
        par_rows = pq.read_table(par_manifest["output_parquet_path"]).to_pylist()
        hash_eq = par_manifest["canonical_rows_sha256"] == seq_manifest["canonical_rows_sha256"]
        row_eq = par_rows == seq_rows
        if not (hash_eq and row_eq):
            raise RuntimeError(
                f"Determinism check failed: hash_eq={hash_eq}, row_eq={row_eq} "
                f"(seq={seq_manifest['canonical_rows_sha256']}, par={par_manifest['canonical_rows_sha256']})"
            )
        determinism_verified = True

    # Phase 4: Simulated mid-batch interruption + checkpoint resume verification
    resume_manifest: Optional[Dict[str, Any]] = None
    resume_verified: Optional[bool] = None
    interrupt_after_chunks = 0
    if not args.skip_resume_check:
        resume_dir = out_dir / "run_resume"
        total_chunks = int(seq_manifest["total_chunks"])
        interrupt_after_chunks = 2 if total_chunks > 2 else 1
        completed_before_abort: List[int] = []

        def _abort_callback(cid: int, _info: Dict[str, Any]) -> None:
            completed_before_abort.append(cid)
            if len(completed_before_abort) >= interrupt_after_chunks:
                raise RuntimeError("Simulated mid-batch interruption for checkpoint recovery check.")

        interrupted = False
        try:
            run_batch(
                BatchConfig(
                    output_dir=resume_dir,
                    catalog_path=shared_catalog_path,
                    target_accounts=selected_accounts,
                    chunk_size_partitions=chunk_size,
                    max_workers=1,
                    execution_mode="sequential",
                    duckdb_memory_limit_mb=duckdb_mem_mb,
                    duckdb_threads=1,
                    generated_at_utc=args.generated_at_utc,
                    run_id="dry_run_resume",
                    force_restart=True,
                    on_chunk_complete=_abort_callback,
                )
            )
        except RuntimeError as exc:
            if "Simulated mid-batch interruption" not in str(exc):
                raise
            interrupted = True

        if not interrupted:
            raise RuntimeError("Expected simulated mid-batch interruption did not trigger.")

        resume_manifest = run_batch(
            BatchConfig(
                output_dir=resume_dir,
                catalog_path=shared_catalog_path,
                target_accounts=selected_accounts,
                chunk_size_partitions=chunk_size,
                max_workers=max_workers,
                execution_mode="process",
                duckdb_memory_limit_mb=duckdb_mem_mb,
                duckdb_threads=1,
                generated_at_utc=args.generated_at_utc,
                run_id="dry_run_resume",
                resume=True,
            )
        )
        skipped = set(resume_manifest["chunks_skipped_from_checkpoint"])
        executed = set(resume_manifest["chunks_executed"])
        expected_skipped = set(completed_before_abort)
        if skipped != expected_skipped:
            raise RuntimeError(
                f"Resume skipped chunks mismatch: expected {sorted(expected_skipped)}, got {sorted(skipped)}"
            )
        if skipped & executed:
            raise RuntimeError(f"Resume overlap between skipped and executed chunks: {sorted(skipped & executed)}")
        if len(skipped) + len(executed) != total_chunks:
            raise RuntimeError(
                f"Resume chunk coverage mismatch: {len(skipped)} skipped + {len(executed)} executed != {total_chunks}"
            )
        if resume_manifest["canonical_rows_sha256"] != seq_manifest["canonical_rows_sha256"]:
            raise RuntimeError("Resume canonical_rows_sha256 mismatch vs sequential baseline.")
        resume_rows = pq.read_table(resume_manifest["output_parquet_path"]).to_pylist()
        if resume_rows != seq_rows:
            raise RuntimeError("Resume row-by-row output mismatch vs sequential baseline.")
        resume_verified = True

    # Phase 5: PII / Label leakage audit across generated artifacts
    audit_files = [
        shared_catalog_path,
        Path(seq_manifest["failures_path"]),
        seq_dir / "batch_manifest.json",
        seq_dir / "runs" / "dry_run_seq" / "plan.json",
        seq_dir / "runs" / "dry_run_seq" / "checkpoint.json",
    ]
    if par_manifest is not None:
        audit_files.extend([Path(par_manifest["failures_path"]), out_dir / "run_par" / "batch_manifest.json"])
    if resume_manifest is not None:
        audit_files.extend([Path(resume_manifest["failures_path"]), out_dir / "run_resume" / "batch_manifest.json"])

    pii_audit = _scan_artifacts_for_pii(audit_files, Path(seq_manifest["output_parquet_path"]))
    if not pii_audit["passed"]:
        raise RuntimeError(f"PII/label leakage check failed: {pii_audit}")

    benchmark_report = {
        "dry_run_version": "1.0",
        "scope_disclaimer": (
            "Controlled subset dry-run benchmark only. Full 160,153-account scoring was NOT executed."
        ),
        "output_dir": str(out_dir),
        "selection_mode": selection_mode,
        "account_count": len(selected_accounts),
        "selected_accounts": selected_accounts,
        "chunk_size_partitions": chunk_size,
        "max_workers_parallel": max_workers,
        "duckdb_memory_limit_mb": duckdb_mem_mb,
        "generated_at_utc": args.generated_at_utc,
        "catalog_benchmark": {
            "total_files": cold_cat.total_files,
            "total_rows": cold_cat.total_rows,
            "partition_role_counts": role_counts,
            "cold_elapsed_sec": cold_elapsed,
            "cold_cache_hits": cold_cat.cache_hits,
            "cold_cache_recomputed": cold_cat.cache_recomputed,
            "warm_elapsed_sec": warm_elapsed,
            "warm_cache_hits": warm_cat.cache_hits,
            "warm_cache_recomputed": warm_cat.cache_recomputed,
        },
        "sequential_run": seq_manifest,
        "parallel_run": par_manifest,
        "determinism_verified": determinism_verified,
        "resume_run": resume_manifest,
        "resume_interrupt_after_chunks": interrupt_after_chunks if not args.skip_resume_check else None,
        "resume_verified": resume_verified,
        "pii_audit": pii_audit,
    }
    _atomic_write_json(benchmark_path, benchmark_report)

    # Re-scan benchmark JSON itself for PII tokens
    bench_pii = _scan_artifacts_for_pii([benchmark_path], Path(seq_manifest["output_parquet_path"]))
    if not bench_pii["passed"]:
        raise RuntimeError(f"Benchmark JSON PII check failed: {bench_pii}")

    return benchmark_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Controlled out-of-core temporal motif batch scoring dry-run (capped <= 250 accounts)."
    )
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_DRY_RUN_DIR))
    parser.add_argument("--account-limit", type=int, default=25)
    parser.add_argument("--accounts", type=str, default=None)
    parser.add_argument("--chunk-size-partitions", type=int, default=5)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--duckdb-memory-limit-mb", type=int, default=512)
    parser.add_argument("--generated-at-utc", type=str, default="2026-11-27T00:00:00Z")
    parser.add_argument("--skip-determinism-check", action="store_true")
    parser.add_argument("--skip-resume-check", action="store_true")
    parser.add_argument("--benchmark-json", type=str, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = run_controlled_dry_run(args)
    except Exception as exc:
        print(f"[DRY-RUN ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    cat = report["catalog_benchmark"]
    seq = report["sequential_run"]
    par = report["parallel_run"]
    res = report["resume_run"]

    print("=== Phase 1C Controlled Batch Dry-Run Summary ===")
    print(f"Accounts: {report['account_count']} ({report['selection_mode']}), Chunks: {seq['total_chunks']}")
    print(
        f"Catalog ({cat['total_files']} files, {cat['total_rows']:,} rows): "
        f"cold={cat['cold_elapsed_sec']}s (recomputed={cat['cold_cache_recomputed']}), "
        f"warm={cat['warm_elapsed_sec']}s (hits={cat['warm_cache_hits']})"
    )
    print(
        f"Sequential (w=1): {seq['total_elapsed_sec']}s | {seq['throughput_accounts_per_sec']} acct/s | "
        f"heap={seq['peak_python_heap_mb']}MB | rss={seq['coordinator_rss_mb']}MB | "
        f"status={seq['processing_status_counts']} | sha={seq['canonical_rows_sha256'][:12]}"
    )
    if par:
        print(
            f"Parallel (process, w={par['max_workers']}): {par['total_elapsed_sec']}s | "
            f"{par['throughput_accounts_per_sec']} acct/s | worker_heap={par['max_worker_peak_heap_mb']}MB | "
            f"worker_rss={par['max_worker_rss_mb']}MB | parity={report['determinism_verified']} | "
            f"sha={par['canonical_rows_sha256'][:12]}"
        )
    if res:
        print(
            f"Resume (process, w={res['max_workers']}): skipped={res['chunks_skipped_from_checkpoint']} | "
            f"executed={res['chunks_executed']} | {res['total_elapsed_sec']}s | "
            f"parity={report['resume_verified']} | sha={res['canonical_rows_sha256'][:12]}"
        )
    print(f"PII Audit Passed: {report['pii_audit']['passed']}")
    print(f"Output Dir: {report['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
