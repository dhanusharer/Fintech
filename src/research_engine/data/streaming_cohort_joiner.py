"""
src/research_engine/data/streaming_cohort_joiner.py
Memory-bounded DuckDB out-of-core transaction_id joiner across:
  - data/transactions (396 parts, 397,875,323 rows)
  - data/transactions_additional (311 parts, 397,875,323 rows)
Guarantees:
  - Strict transaction_id join (zero file-index pairing)
  - 1:1 row conservation assertion per cohort
  - Deterministic CAST(SUBSTRING(account_id, 6) AS INTEGER) % 8 partitioning
  - Strict effective_cutoff enforcement (Protocol A or Protocol B)
  - Disk circuit breaker (< 8 GiB free -> abort) & temp spill cleanup
"""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import List, Optional, Tuple
import duckdb
import pandas as pd

from src.research_engine.config import (
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    DUCKDB_TMP_DIR,
    NUM_COHORTS,
    OBSERVATION_CUTOFF_ISO,
    TXN_ADD_GLOB,
    TXN_GLOB,
    V5_FEATURES_DIR,
    check_resource_guardrails,
    clean_duckdb_tmp,
)


def create_bounded_duckdb() -> duckdb.DuckDBPyConnection:
    clean_duckdb_tmp()
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
    con.execute(f"SET threads={DUCKDB_THREADS};")
    con.execute(f"SET temp_directory='{DUCKDB_TMP_DIR.as_posix()}';")
    con.execute("SET preserve_insertion_order=false;")
    return con


def register_cohort_joined_view(
    con: duckdb.DuckDBPyConnection,
    *,
    cohort_id: Optional[int],
    cutoff_parquet: Path,
    protocol: str = "A",
    pilot_accounts_parquet: Optional[Path] = None,
) -> int:
    """
    Create TEMP TABLE `cohort_txns` containing pre-cutoff joined transactions + sidecar
    for either the 5,000-account pilot cohort (`pilot_accounts_parquet`) or deterministic
    account cohort `cohort_id in 0..7`. Asserts exact 1:1 join cardinality.
    """
    check_resource_guardrails(f"join_cohort_{cohort_id}_P{protocol}")
    cutoff_col = "protocol_a_cutoff" if protocol.upper() == "A" else "protocol_b_cutoff"

    if pilot_accounts_parquet is not None:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE target_accts AS
            SELECT DISTINCT p.account_id, c.{cutoff_col} AS eff_cutoff
            FROM read_parquet('{pilot_accounts_parquet.as_posix()}') p
            JOIN read_parquet('{cutoff_parquet.as_posix()}') c ON p.account_id = c.account_id;
            """
        )
    else:
        assert cohort_id is not None and 0 <= cohort_id < NUM_COHORTS
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE target_accts AS
            SELECT account_id, {cutoff_col} AS eff_cutoff
            FROM read_parquet('{cutoff_parquet.as_posix()}')
            WHERE (CAST(SUBSTRING(account_id, 6) AS INTEGER) % {NUM_COHORTS}) = {int(cohort_id)};
            """
        )

    # Step 1: Extract bounded core transactions obeying strict cutoff
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE core_slice AS
        SELECT
            t.transaction_id,
            t.account_id,
            CAST(t.transaction_timestamp AS VARCHAR) AS ts_str,
            CAST(t.transaction_timestamp AS TIMESTAMP) AS ts,
            t.mcc_code,
            t.channel,
            CAST(t.amount AS DOUBLE) AS amount,
            t.txn_type,
            t.counterparty_id,
            ta.eff_cutoff
        FROM read_parquet('{TXN_GLOB}') t
        INNER JOIN target_accts ta ON t.account_id = ta.account_id
        WHERE CAST(t.transaction_timestamp AS VARCHAR) <= ta.eff_cutoff;
        """
    )

    n_core = int(con.execute("SELECT COUNT(*) FROM core_slice").fetchone()[0])
    if n_core == 0:
        con.execute("CREATE OR REPLACE TEMP TABLE cohort_txns AS SELECT * FROM core_slice WHERE 1=0;")
        return 0

    # Step 2: Transaction-ID join against sidecar in 4 bounded sub-ranges with footer min/max pruning
    tid_ranges = (
        [("TXN_0000000000", "TXN_0999999999")]
        if pilot_accounts_parquet is not None
        else [
            ("TXN_0000000000", "TXN_0099999999"),
            ("TXN_0100000000", "TXN_0199999999"),
            ("TXN_0200000000", "TXN_0299999999"),
            ("TXN_0300000000", "TXN_9999999999"),
        ]
    )
    con.execute("DROP TABLE IF EXISTS cohort_txns;")
    for idx_r, (lo_tid, hi_tid) in enumerate(tid_ranges):
        sub_sql = f"""
        SELECT
            c.transaction_id,
            c.account_id,
            c.ts_str,
            c.ts,
            EPOCH(c.ts) AS ts_epoch,
            c.mcc_code,
            c.channel,
            c.amount,
            c.txn_type,
            c.counterparty_id,
            c.eff_cutoff,
            a.mnemonic_code,
            a.latitude,
            a.longitude,
            a.ip_address,
            CAST(a.balance_after_transaction AS DOUBLE) AS balance_after_transaction,
            a.part_transaction_type,
            a.atm_deposit_channel_code,
            a.transaction_sub_type
        FROM core_slice c
        INNER JOIN read_parquet('{TXN_ADD_GLOB}') a
          ON c.transaction_id = a.transaction_id
        WHERE c.transaction_id >= '{lo_tid}' AND c.transaction_id <= '{hi_tid}'
          AND a.transaction_id >= '{lo_tid}' AND a.transaction_id <= '{hi_tid}'
        """
        if idx_r == 0:
            con.execute(f"CREATE TEMP TABLE cohort_txns AS {sub_sql};")
        else:
            con.execute(f"INSERT INTO cohort_txns {sub_sql};")

    n_joined = int(con.execute("SELECT COUNT(*) FROM cohort_txns").fetchone()[0])
    assert n_joined == n_core, (
        f"1:1 transaction_id join conservation violated for cohort={cohort_id}: "
        f"core={n_core} vs joined={n_joined}"
    )
    con.execute("DROP TABLE IF EXISTS core_slice;")
    return n_joined


def materialize_cohort_joined_shards(
    *,
    cohort_id: int,
    cutoff_parquet: Path,
    protocol: str = "A",
) -> Tuple[int, Path]:
    """
    Join one 1/8th cohort (~20k accounts, ~50M txns) to disk-spilled ZSTD Parquet shards
    under strict <=3.5 GB DuckDB memory and exact 1:1 transaction_id conservation checks.
    """
    assert 0 <= cohort_id < NUM_COHORTS
    check_resource_guardrails(f"materialize_cohort_{cohort_id}_P{protocol}")
    cutoff_col = "protocol_a_cutoff" if protocol.upper() == "A" else "protocol_b_cutoff"

    cohort_tmp_dir = V5_FEATURES_DIR / "_tmp_shards" / f"cohort_c{cohort_id}"
    if cohort_tmp_dir.exists():
        shutil.rmtree(cohort_tmp_dir, ignore_errors=True)
    cohort_tmp_dir.mkdir(parents=True, exist_ok=True)
    core_pq = cohort_tmp_dir / "core.parquet"

    con = create_bounded_duckdb()
    try:
        con.execute(
            f"""
            COPY (
                SELECT
                    t.transaction_id,
                    t.account_id,
                    CAST(t.transaction_timestamp AS VARCHAR) AS ts_str,
                    CAST(t.transaction_timestamp AS TIMESTAMP) AS ts,
                    t.mcc_code,
                    t.channel,
                    CAST(t.amount AS DOUBLE) AS amount,
                    t.txn_type,
                    t.counterparty_id,
                    ta.eff_cutoff
                FROM read_parquet('{TXN_GLOB}') t
                INNER JOIN (
                    SELECT account_id, {cutoff_col} AS eff_cutoff
                    FROM read_parquet('{cutoff_parquet.as_posix()}')
                    WHERE (CAST(SUBSTRING(account_id, 6) AS INTEGER) % {NUM_COHORTS}) = {int(cohort_id)}
                ) ta ON t.account_id = ta.account_id
                WHERE CAST(t.transaction_timestamp AS VARCHAR) <= ta.eff_cutoff
            ) TO '{core_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        n_core_total = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{core_pq.as_posix()}')").fetchone()[0])
    finally:
        con.close()

    tid_ranges = [
        (f"TXN_{s:010d}", f"TXN_{s + 49_999_999:010d}" if s + 49_999_999 < 400_000_000 else "TXN_9999999999")
        for s in range(0, 400_000_000, 50_000_000)
    ]
    n_joined_total = 0
    for idx_r, (lo_tid, hi_tid) in enumerate(tid_ranges):
        check_resource_guardrails(f"join_cohort_{cohort_id}_slice_{idx_r}")
        out_slice = cohort_tmp_dir / f"joined_{idx_r}.parquet"
        con = create_bounded_duckdb()
        try:
            n_core_r = int(
                con.execute(
                    f"SELECT COUNT(*) FROM read_parquet('{core_pq.as_posix()}') "
                    f"WHERE transaction_id >= '{lo_tid}' AND transaction_id <= '{hi_tid}'"
                ).fetchone()[0]
            )
            if n_core_r == 0:
                continue
            con.execute(
                f"""
                COPY (
                    SELECT
                        c.transaction_id,
                        c.account_id,
                        c.ts_str,
                        c.ts,
                        EPOCH(c.ts) AS ts_epoch,
                        c.mcc_code,
                        c.channel,
                        c.amount,
                        c.txn_type,
                        c.counterparty_id,
                        c.eff_cutoff,
                        a.mnemonic_code,
                        a.latitude,
                        a.longitude,
                        a.ip_address,
                        CAST(a.balance_after_transaction AS DOUBLE) AS balance_after_transaction,
                        a.part_transaction_type,
                        a.atm_deposit_channel_code,
                        a.transaction_sub_type
                    FROM read_parquet('{core_pq.as_posix()}') c
                    INNER JOIN read_parquet('{TXN_ADD_GLOB}') a
                      ON c.transaction_id = a.transaction_id
                    WHERE c.transaction_id >= '{lo_tid}' AND c.transaction_id <= '{hi_tid}'
                      AND a.transaction_id >= '{lo_tid}' AND a.transaction_id <= '{hi_tid}'
                ) TO '{out_slice.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )
            n_joined_r = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_slice.as_posix()}')").fetchone()[0])
            assert n_joined_r == n_core_r, (
                f"1:1 slice join violation cohort={cohort_id} slice={idx_r}: core={n_core_r} vs joined={n_joined_r}"
            )
            n_joined_total += n_joined_r
        finally:
            con.close()

    assert n_joined_total == n_core_total, (
        f"1:1 cohort join total violation cohort={cohort_id}: core={n_core_total} vs joined={n_joined_total}"
    )
    if core_pq.exists():
        core_pq.unlink()
    return n_joined_total, cohort_tmp_dir


def load_cohort_subslice(
    con: duckdb.DuckDBPyConnection,
    shard_dir: Path,
    *,
    cohort_id: int,
    cutoff_parquet: Path,
    protocol: str = "A",
    sub_idx: int,
    num_subs: int = 4,
) -> int:
    """Load ~5,000 accounts (~12.5M txns) from pre-joined cohort shards into target_accts & cohort_txns."""
    cutoff_col = "protocol_a_cutoff" if protocol.upper() == "A" else "protocol_b_cutoff"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE target_accts AS
        SELECT account_id, {cutoff_col} AS eff_cutoff
        FROM read_parquet('{cutoff_parquet.as_posix()}')
        WHERE (CAST(SUBSTRING(account_id, 6) AS INTEGER) % {NUM_COHORTS}) = {int(cohort_id)}
          AND ((CAST(SUBSTRING(account_id, 6) AS INTEGER) // {NUM_COHORTS}) % {int(num_subs)}) = {int(sub_idx)};
        """
    )
    glob_p = (shard_dir / "joined_*.parquet").as_posix()
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cohort_txns AS
        SELECT *
        FROM read_parquet('{glob_p}')
        WHERE ((CAST(SUBSTRING(account_id, 6) AS INTEGER) // {NUM_COHORTS}) % {int(num_subs)}) = {int(sub_idx)};
        """
    )
    return int(con.execute("SELECT COUNT(*) FROM cohort_txns").fetchone()[0])
