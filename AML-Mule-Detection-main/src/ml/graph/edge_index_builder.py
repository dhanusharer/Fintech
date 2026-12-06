"""
src/ml/graph/edge_index_builder.py
Out-of-core DuckDB builder for the Phase 3 pre-aggregated temporal transaction graph index (`data/graph_v1/`).

Guarantees:
- Excludes post-cutoff transactions (> 2025-06-30T23:59:59Z).
- Separates BANK_INTEREST system postings from counterparty graph topology.
- Isolates negative postings (`amount < 0`) cleanly from gross inflow/outflow volumes (never uses .abs()).
- Preserves source transaction references (`first_txn_id`, `last_txn_id`, `first_ts`, `last_ts`) and resolution taxonomy.
- Contains ZERO `is_mule` or training target labels.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, Optional, Set
import duckdb

from src.core.config import settings

OBSERVATION_CUTOFF_ISO = "2025-06-30T23:59:59Z"
CLASSIFICATION_SYSTEM = "SYSTEM_INTEREST"
_ACCT_RE = re.compile(r"^ACCT_\d+$")


def classify_counterparty_id(cp_id: Optional[str], verified_internal_ids: Set[str]) -> str:
    """Classify counterparty endpoint preserving uncertainty for unresolved internal-looking IDs."""
    if cp_id is None:
        return "UNKNOWN_ENDPOINT"
    s = str(cp_id).strip()
    if not s:
        return "UNKNOWN_ENDPOINT"
    if s == "BANK_INTEREST":
        return CLASSIFICATION_SYSTEM
    if s in verified_internal_ids:
        return "VERIFIED_INTERNAL_ACCOUNT"
    if _ACCT_RE.match(s):
        return "UNRESOLVED_INTERNAL_LOOKING"
    if s.startswith("CP_FOREIGN_"):
        return "FOREIGN_COUNTERPARTY"
    if s.startswith("CP_"):
        return "DOMESTIC_EXTERNAL_COUNTERPARTY"
    return "UNKNOWN_ENDPOINT"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_graph_index(
    *,
    transactions_glob: Optional[str] = None,
    account_dimension_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    cutoff_iso: str = OBSERVATION_CUTOFF_ISO,
    duckdb_memory_limit: str = "3GB",
    duckdb_threads: int = 4,
) -> Dict[str, Any]:
    """
    Build pre-aggregated directed edge index (`edges.parquet`), counterparty centrality lookup
    (`counterparties.parquet`), and `manifest.json` using bounded-memory DuckDB streaming.
    """
    t0 = time.perf_counter()
    out_dir = Path(output_dir or settings.graph_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_duckdb_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    txn_glob = transactions_glob or str((settings.data_dir / "transactions" / "batch-*" / "*.parquet").as_posix())
    acct_dim_p = Path(account_dimension_path or (settings.serving_dir / "account_dimension.parquet"))

    edges_tmp = out_dir / "edges.parquet.tmp"
    edges_dst = out_dir / "edges.parquet"
    cps_tmp = out_dir / "counterparties.parquet.tmp"
    cps_dst = out_dir / "counterparties.parquet"
    manifest_p = out_dir / "manifest.json"

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{duckdb_memory_limit}';")
        con.execute(f"SET threads={int(duckdb_threads)};")
        con.execute(f"SET temp_directory='{tmp_dir.as_posix()}';")
        con.execute("SET preserve_insertion_order=false;")

        # Load verified account IDs only (strictly NO labels / NO is_mule)
        con.execute(
            f"""
            CREATE TEMP TABLE verified_accounts AS
            SELECT DISTINCT CAST(account_id AS VARCHAR) AS account_id
            FROM read_parquet('{acct_dim_p.as_posix()}')
            WHERE account_id IS NOT NULL;
            """
        )

        raw_counts = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_scanned,
                COUNT(*) FILTER (WHERE CAST(transaction_timestamp AS VARCHAR) > '{cutoff_iso}') AS post_cutoff_excluded,
                COUNT(*) FILTER (WHERE CAST(transaction_timestamp AS VARCHAR) <= '{cutoff_iso}' AND counterparty_id = 'BANK_INTEREST') AS bank_interest_excluded
            FROM read_parquet('{txn_glob}', union_by_name=true)
            """
        ).fetchone()
        total_scanned = int(raw_counts[0] or 0)
        post_cutoff_excluded = int(raw_counts[1] or 0)
        bank_interest_excluded = int(raw_counts[2] or 0)

        # Aggregate valid chronological transactions by directed flow edge
        con.execute(
            f"""
            COPY (
                WITH clean_txns AS (
                    SELECT
                        CAST(t.account_id AS VARCHAR) AS account_id,
                        COALESCE(NULLIF(TRIM(CAST(t.counterparty_id AS VARCHAR)), ''), 'UNKNOWN') AS counterparty_id,
                        UPPER(TRIM(CAST(t.txn_type AS VARCHAR))) AS txn_type,
                        CAST(t.amount AS DOUBLE) AS amount,
                        CAST(t.transaction_timestamp AS VARCHAR) AS ts,
                        CAST(t.transaction_id AS VARCHAR) AS transaction_id,
                        CAST(t.channel AS VARCHAR) AS channel,
                        CAST(t.mcc_code AS VARCHAR) AS mcc_code
                    FROM read_parquet('{txn_glob}', union_by_name=true) t
                    WHERE CAST(t.transaction_timestamp AS VARCHAR) <= '{cutoff_iso}'
                      AND COALESCE(CAST(t.counterparty_id AS VARCHAR), '') <> 'BANK_INTEREST'
                )
                SELECT
                    CASE WHEN c.txn_type = 'C' THEN c.counterparty_id ELSE c.account_id END AS src_id,
                    CASE WHEN c.txn_type = 'C' THEN c.account_id ELSE c.counterparty_id END AS dst_id,
                    c.account_id,
                    c.counterparty_id,
                    c.txn_type,
                    CASE
                        WHEN c.counterparty_id = 'UNKNOWN' THEN 'UNKNOWN_ENDPOINT'
                        WHEN va.account_id IS NOT NULL THEN 'VERIFIED_INTERNAL_ACCOUNT'
                        WHEN regexp_matches(c.counterparty_id, '^ACCT_[0-9]+$') THEN 'UNRESOLVED_INTERNAL_LOOKING'
                        WHEN starts_with(c.counterparty_id, 'CP_FOREIGN_') THEN 'FOREIGN_COUNTERPARTY'
                        WHEN starts_with(c.counterparty_id, 'CP_') THEN 'DOMESTIC_EXTERNAL_COUNTERPARTY'
                        ELSE 'UNKNOWN_ENDPOINT'
                    END AS resolution_status,
                    COUNT(*) FILTER (WHERE c.amount >= 0) AS gross_txn_count,
                    COALESCE(SUM(c.amount) FILTER (WHERE c.amount >= 0), 0.0) AS gross_amount,
                    COUNT(*) FILTER (WHERE c.amount < 0) AS negative_txn_count,
                    COALESCE(SUM(c.amount) FILTER (WHERE c.amount < 0), 0.0) AS negative_amount_sum,
                    MIN(c.ts) AS first_ts,
                    MAX(c.ts) AS last_ts,
                    MIN(c.transaction_id) AS first_txn_id,
                    MAX(c.transaction_id) AS last_txn_id,
                    COUNT(DISTINCT c.channel) AS distinct_channels,
                    COUNT(DISTINCT c.mcc_code) AS distinct_mccs,
                    ANY_VALUE(c.channel) AS primary_channel
                FROM clean_txns c
                LEFT JOIN verified_accounts va
                  ON c.counterparty_id = va.account_id
                GROUP BY 1, 2, 3, 4, 5, 6
            ) TO '{edges_tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        os.replace(edges_tmp, edges_dst)

        # Build counterparty cross-account stats lookup (powers fast shared-cluster resolution)
        con.execute(
            f"""
            COPY (
                SELECT
                    counterparty_id,
                    MAX(resolution_status) AS resolution_status,
                    COUNT(DISTINCT account_id) AS linked_account_count,
                    SUM(gross_txn_count) AS total_gross_txn_count,
                    SUM(gross_amount) AS total_gross_amount,
                    SUM(negative_txn_count) AS total_negative_txn_count,
                    MIN(first_ts) AS first_ts,
                    MAX(last_ts) AS last_ts
                FROM read_parquet('{edges_dst.as_posix()}')
                GROUP BY counterparty_id
            ) TO '{cps_tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        os.replace(cps_tmp, cps_dst)

        edge_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS edge_rows,
                COUNT(DISTINCT account_id) AS distinct_accounts,
                COUNT(DISTINCT counterparty_id) AS distinct_counterparties,
                SUM(gross_txn_count) AS retained_gross_txns,
                SUM(negative_txn_count) AS retained_negative_txns
            FROM read_parquet('{edges_dst.as_posix()}')
            """
        ).fetchone()

        res_mix_rows = con.execute(
            f"""
            SELECT resolution_status, COUNT(DISTINCT counterparty_id) AS n_cps, COUNT(*) AS n_edges
            FROM read_parquet('{edges_dst.as_posix()}')
            GROUP BY resolution_status
            ORDER BY n_edges DESC
            """
        ).fetchall()
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest = {
        "graph_index_version": "graph_v1.0",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_cutoff_utc": cutoff_iso,
        "build_duration_sec": round(time.perf_counter() - t0, 3),
        "total_transactions_scanned": total_scanned,
        "post_cutoff_excluded": post_cutoff_excluded,
        "bank_interest_excluded": bank_interest_excluded,
        "edge_rows": int(edge_stats[0] or 0),
        "distinct_accounts": int(edge_stats[1] or 0),
        "distinct_counterparties": int(edge_stats[2] or 0),
        "retained_gross_txns": int(edge_stats[3] or 0),
        "retained_negative_txns": int(edge_stats[4] or 0),
        "resolution_breakdown": {
            str(r[0]): {"distinct_counterparties": int(r[1]), "edge_rows": int(r[2])}
            for r in res_mix_rows
        },
        "contains_target_labels": False,
        "artifacts": {
            "edges.parquet": {"size_bytes": edges_dst.stat().st_size, "sha256": _sha256_file(edges_dst)},
            "counterparties.parquet": {"size_bytes": cps_dst.stat().st_size, "sha256": _sha256_file(cps_dst)},
        },
    }
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
