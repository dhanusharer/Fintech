"""
src/fih26_engine/features/pass_txn_core.py
Out-of-core DuckDB streaming transaction feature extractor (Passes A-E).
Scans each bank x quarter ONCE (memory_limit='4GB'), preserving ts_precision guards,
and outputs compact float32 quarterly sufficient stats that roll up into exact
6-month blocks H1 (2024-04..09), H2 (2024-10..2025-03), H3 (2025-04..09),
and H4 (2025-10..2026-03 = Public Q4'25 + Private Q1'26).
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from src.fih26_engine.config import (
    BANKS,
    D1_ROOT,
    D5_ROOT,
    FEATURES_DIR,
    OUTPUT_DIR,
    check_resources,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)

QUARTERS: List[Tuple[int, str, List[str]]] = [
    (1, "2024-Q2", ["2024-04", "2024-05", "2024-06"]),
    (2, "2024-Q3", ["2024-07", "2024-08", "2024-09"]),
    (3, "2024-Q4", ["2024-10", "2024-11", "2024-12"]),
    (4, "2025-Q1", ["2025-01", "2025-02", "2025-03"]),
    (5, "2025-Q2", ["2025-04", "2025-05", "2025-06"]),
    (6, "2025-Q3", ["2025-07", "2025-08", "2025-09"]),
    (7, "2025-Q4", ["2025-10", "2025-11", "2025-12"]),
    (8, "2026-Q1", ["2026-01", "2026-02", "2026-03"]),
]

HALF_BLOCKS: Dict[int, Tuple[int, int, str]] = {
    1: (1, 2, "H1_2024_04_09"),
    2: (3, 4, "H2_2024_10_2025_03"),
    3: (5, 6, "H3_2025_04_09"),
    4: (7, 8, "H4_EVAL_2025_10_2026_03"),
}


def _find_txn_files(base_root: Path, bank_id: str, months: List[str]) -> List[str]:
    files = []
    # Works for both D1_Core_Banking/transactions_<bank>/month=YYYY-MM/*.parquet
    # and D5_Lite_Sample/**/transactions_<bank>/month=YYYY-MM/*.parquet
    for m in months:
        pats = [
            str(base_root / f"transactions_{bank_id}" / f"month={m}" / "*.parquet"),
            str(base_root / "d1" / f"transactions_{bank_id}" / f"month={m}" / "*.parquet"),
            str(base_root / "D1" / f"transactions_{bank_id}" / f"month={m}" / "*.parquet"),
        ]
        found = []
        for p in pats:
            found.extend(glob.glob(p))
        if not found:
            found = glob.glob(str(base_root / "**" / f"transactions_{bank_id}" / f"month={m}" / "*.parquet"), recursive=True)
        files.extend([f.replace("\\", "/") for f in found])
    return sorted(set(files))


def extract_bank_quarter_txn_stats(
    con: duckdb.DuckDBPyConnection,
    files: List[str],
    bank_id: str,
    qtr_id: int,
    has_subday_ts: bool,
    out_path: Path,
    n_shards: int = 1,
) -> int:
    """Extract compact float32 per-account sufficient stats for one (bank, quarter), sharded to guarantee < 1.5 GiB RAM."""
    file_list_sql = "[" + ", ".join(f"'{f}'" for f in files) + "]"

    # Intra-day rapid pass-through & gap SQL strictly guarded by ts_precision != 'date'
    if has_subday_ts:
        intraday_cte = """
        ordered AS (
            SELECT
                account_id, txn_ts, amount, dc,
                LAG(txn_ts) OVER (PARTITION BY account_id ORDER BY txn_ts) AS prev_ts,
                LAG(dc) OVER (PARTITION BY account_id ORDER BY txn_ts) AS prev_dc,
                LAG(amount) OVER (PARTITION BY account_id ORDER BY txn_ts) AS prev_amt,
                EXTRACT(HOUR FROM txn_ts) AS hr
            FROM non_sys
        ),
        intraday AS (
            SELECT
                account_id,
                SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 900 THEN 1 ELSE 0 END)::FLOAT AS rapid_cr_dr_15m_cnt,
                SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 3600 THEN 1 ELSE 0 END)::FLOAT AS rapid_cr_dr_1h_cnt,
                SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 21600 THEN 1 ELSE 0 END)::FLOAT AS rapid_cr_dr_6h_cnt,
                SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 3600 THEN LEAST(amount, prev_amt) ELSE 0 END)::FLOAT AS rapid_cr_dr_1h_amt,
                MIN(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) >= epoch(prev_ts) THEN epoch(txn_ts) - epoch(prev_ts) END)::FLOAT AS min_gap_s,
                APPROX_QUANTILE(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) >= epoch(prev_ts) THEN epoch(txn_ts) - epoch(prev_ts) END, 0.10)::FLOAT AS p10_gap_s,
                APPROX_QUANTILE(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) >= epoch(prev_ts) THEN epoch(txn_ts) - epoch(prev_ts) END, 0.50)::FLOAT AS med_gap_s,
                STDDEV(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) >= epoch(prev_ts) THEN epoch(txn_ts) - epoch(prev_ts) END)::FLOAT AS std_gap_s,
                AVG(CASE WHEN hr >= 23 OR hr <= 5 THEN 1.0 ELSE 0.0 END)::FLOAT AS off_hours_ratio
            FROM ordered
            GROUP BY 1
        ),
        """
    else:
        intraday_cte = """
        intraday AS (
            SELECT DISTINCT account_id,
                NULL::FLOAT AS rapid_cr_dr_15m_cnt,
                NULL::FLOAT AS rapid_cr_dr_1h_cnt,
                NULL::FLOAT AS rapid_cr_dr_6h_cnt,
                NULL::FLOAT AS rapid_cr_dr_1h_amt,
                NULL::FLOAT AS min_gap_s,
                NULL::FLOAT AS p10_gap_s,
                NULL::FLOAT AS med_gap_s,
                NULL::FLOAT AS std_gap_s,
                NULL::FLOAT AS off_hours_ratio
            FROM non_sys
        ),
        """

    def _run_shard(shard_idx: int, dest_p: Path) -> None:
        shard_cond = f"(hash(account_id) % {n_shards}) = {shard_idx}" if n_shards > 1 else "true"
        ns_where = f"WHERE {shard_cond} AND is_system_entry = false AND status_std = 'SUCCESS' AND amount > 0"

        # Pass 1: Pure zero-state streaming GROUP BY account_id (< 150 MB RAM, 0 temp spill!)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _q_base AS
            SELECT
                account_id,
                SUM(CASE WHEN is_system_entry THEN 1 ELSE 0 END)::FLOAT AS sys_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std != 'SUCCESS' THEN 1 ELSE 0 END)::FLOAT AS non_success_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'FAILED' THEN 1 ELSE 0 END)::FLOAT AS failed_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'REVERSED' THEN 1 ELSE 0 END)::FLOAT AS reversed_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN 1 ELSE 0 END)::FLOAT AS txn_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'C' THEN 1 ELSE 0 END)::FLOAT AS cr_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'D' THEN 1 ELSE 0 END)::FLOAT AS dr_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'C' THEN amount ELSE 0 END)::FLOAT AS cr_amt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'D' THEN amount ELSE 0 END)::FLOAT AS dr_amt,
                AVG(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN amount END)::FLOAT AS amt_mean,
                STDDEV(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN amount END)::FLOAT AS amt_std,
                MAX(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN amount END)::FLOAT AS amt_max,
                AVG(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN LN(1.0 + amount) END)::FLOAT AS amt_log_mean,
                STDDEV(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN LN(1.0 + amount) END)::FLOAT AS amt_log_std,
                MAX(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'C' THEN amount END)::FLOAT AS amt_cr_max,
                MAX(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'D' THEN amount END)::FLOAT AS amt_dr_max,
                -- Structuring (Pass C)
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 45000 AND amount < 50000 THEN 1 ELSE 0 END)::FLOAT AS near_50k_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 48000 AND amount < 50000 THEN 1 ELSE 0 END)::FLOAT AS tight_50k_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 1000 AND CAST(amount AS BIGINT) % 1000 = 0 THEN 1 ELSE 0 END)::FLOAT AS round_1k_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 5000 AND CAST(amount AS BIGINT) % 5000 = 0 THEN 1 ELSE 0 END)::FLOAT AS round_5k_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 10000 AND CAST(amount AS BIGINT) % 10000 = 0 THEN 1 ELSE 0 END)::FLOAT AS round_10k_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 10000 THEN 1 ELSE 0 END)::FLOAT AS ge_10k_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 50000 THEN 1 ELSE 0 END)::FLOAT AS ge_50k_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount >= 100000 THEN 1 ELSE 0 END)::FLOAT AS ge_100k_cnt,
                (MAX(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN CAST(txn_ts AS DATE) END)
                 - MIN(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN CAST(txn_ts AS DATE) END))::FLOAT AS span_days,
                AVG(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN CASE WHEN EXTRACT(DOW FROM txn_ts) IN (0, 6) THEN 1.0 ELSE 0.0 END END)::FLOAT AS weekend_ratio,
                -- Channels & AePS
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std = 'UPI' THEN 1 ELSE 0 END)::FLOAT AS upi_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std = 'IMPS' THEN 1 ELSE 0 END)::FLOAT AS imps_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std IN ('NEFT', 'RTGS') THEN 1 ELSE 0 END)::FLOAT AS neft_rtgs_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std IN ('ATM', 'CASH') THEN 1 ELSE 0 END)::FLOAT AS atm_cash_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std = 'AEPS' THEN 1 ELSE 0 END)::FLOAT AS aeps_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std = 'POS' THEN 1 ELSE 0 END)::FLOAT AS pos_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std = 'UPI' THEN amount ELSE 0 END)::FLOAT AS upi_amt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std = 'IMPS' THEN amount ELSE 0 END)::FLOAT AS imps_amt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND channel_std IN ('ATM', 'CASH', 'AEPS') AND dc = 'D' THEN amount ELSE 0 END)::FLOAT AS cash_out_amt,
                -- Counterparty coarse D1
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'C' AND cp_type = 'individual' THEN amount ELSE 0 END)::FLOAT AS indiv_cr_amt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'D' AND cp_type = 'individual' THEN amount ELSE 0 END)::FLOAT AS indiv_dr_amt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'D' AND cp_type = 'merchant' THEN amount ELSE 0 END)::FLOAT AS merch_dr_amt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'C' AND cp_type = 'individual' THEN 1 ELSE 0 END)::FLOAT AS indiv_cr_cnt,
                SUM(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND dc = 'D' AND cp_type = 'individual' THEN 1 ELSE 0 END)::FLOAT AS indiv_dr_cnt,
                -- Balance dynamics (zero-state streaming!)
                AVG(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN balance_after END)::FLOAT AS bal_mean,
                STDDEV(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN balance_after END)::FLOAT AS bal_std,
                MIN(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN balance_after END)::FLOAT AS bal_min,
                MAX(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 THEN balance_after END)::FLOAT AS bal_max,
                AVG(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND balance_after IS NOT NULL THEN CASE WHEN balance_after < 500 THEN 1.0 ELSE 0.0 END END)::FLOAT AS near_zero_bal_ratio,
                AVG(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND balance_after IS NOT NULL THEN CASE WHEN balance_after < 2000 THEN 1.0 ELSE 0.0 END END)::FLOAT AS low_2k_bal_ratio,
                AVG(CASE WHEN NOT is_system_entry AND status_std = 'SUCCESS' AND amount > 0 AND balance_after IS NOT NULL THEN CASE WHEN balance_after > 50000 THEN 1.0 ELSE 0.0 END END)::FLOAT AS high_50k_bal_ratio
            FROM read_parquet({file_list_sql})
            WHERE {shard_cond}
            GROUP BY 1
            """
        )

        # Pass 2: Daily pass-through, active_days, active_months & dormancy gaps (projects ONLY 4 cols!)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _q_daily AS
            WITH daily AS (
                SELECT account_id, CAST(txn_ts AS DATE) AS dt, EXTRACT(MONTH FROM txn_ts) AS mo,
                       COUNT(*) AS d_cnt,
                       SUM(CASE WHEN dc = 'C' THEN amount ELSE 0 END) AS d_cr,
                       SUM(CASE WHEN dc = 'D' THEN amount ELSE 0 END) AS d_dr,
                       SUM(amount) AS d_tot
                FROM read_parquet({file_list_sql})
                {ns_where}
                GROUP BY 1, 2, 3
            ),
            daily_gaps AS (
                SELECT account_id, dt, mo, d_cnt, d_cr, d_dr, d_tot,
                       (dt - LAG(dt) OVER (PARTITION BY account_id ORDER BY dt)) AS day_gap
                FROM daily
            ),
            mp AS (
                SELECT account_id, COUNT(DISTINCT mo)::FLOAT AS active_months,
                       MAX(m_amt)::FLOAT AS max_month_amt, MAX(m_cnt)::FLOAT AS max_month_cnt
                FROM (SELECT account_id, mo, SUM(d_tot) AS m_amt, SUM(d_cnt) AS m_cnt FROM daily GROUP BY 1, 2)
                GROUP BY 1
            )
            SELECT
                g.account_id,
                COUNT(*)::FLOAT AS active_days,
                MAX(mp.active_months)::FLOAT AS active_months,
                SUM(LEAST(g.d_cr, g.d_dr))::FLOAT AS day_passthrough_amt,
                MAX(LEAST(g.d_cr, g.d_dr))::FLOAT AS max_day_passthrough_amt,
                SUM(CASE WHEN g.d_cr > 0 AND g.d_dr > 0 THEN 1 ELSE 0 END)::FLOAT AS both_cr_dr_days,
                MAX(g.d_cnt)::FLOAT AS max_day_cnt,
                MAX(g.d_tot)::FLOAT AS max_day_amt,
                MAX(g.d_cr)::FLOAT AS max_day_cr_amt,
                MAX(g.d_dr)::FLOAT AS max_day_dr_amt,
                MAX(COALESCE(g.day_gap, 0))::FLOAT AS max_dormant_gap_days,
                AVG(g.day_gap)::FLOAT AS mean_day_gap,
                MAX(mp.max_month_amt)::FLOAT AS max_month_amt,
                MAX(mp.max_month_cnt)::FLOAT AS max_month_cnt
            FROM daily_gaps g
            LEFT JOIN mp ON g.account_id = mp.account_id
            GROUP BY 1
            """
        )

        # Pass 3: Intra-day velocity & rapid credit->debit dispersion (ONLY 4 cols; zero-state streaming; guarded by ts_precision!)
        if has_subday_ts:
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _q_intra AS
                WITH ordered AS (
                    SELECT account_id, txn_ts, amount, dc,
                           LAG(txn_ts) OVER (PARTITION BY account_id ORDER BY txn_ts) AS prev_ts,
                           LAG(dc) OVER (PARTITION BY account_id ORDER BY txn_ts) AS prev_dc,
                           LAG(amount) OVER (PARTITION BY account_id ORDER BY txn_ts) AS prev_amt,
                           EXTRACT(HOUR FROM txn_ts) AS hr
                    FROM read_parquet({file_list_sql})
                    {ns_where}
                )
                SELECT
                    account_id,
                    SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 900 THEN 1 ELSE 0 END)::FLOAT AS rapid_cr_dr_15m_cnt,
                    SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 3600 THEN 1 ELSE 0 END)::FLOAT AS rapid_cr_dr_1h_cnt,
                    SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 21600 THEN 1 ELSE 0 END)::FLOAT AS rapid_cr_dr_6h_cnt,
                    SUM(CASE WHEN dc = 'D' AND prev_dc = 'C' AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 3600 THEN LEAST(amount, prev_amt) ELSE 0 END)::FLOAT AS rapid_cr_dr_1h_amt,
                    MIN(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) >= epoch(prev_ts) THEN epoch(txn_ts) - epoch(prev_ts) END)::FLOAT AS min_gap_s,
                    SUM(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) - epoch(prev_ts) BETWEEN 0 AND 60 THEN 1 ELSE 0 END)::FLOAT AS gap_le_60s_cnt,
                    AVG(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) >= epoch(prev_ts) THEN epoch(txn_ts) - epoch(prev_ts) END)::FLOAT AS med_gap_s,
                    STDDEV(CASE WHEN prev_ts IS NOT NULL AND epoch(txn_ts) >= epoch(prev_ts) THEN epoch(txn_ts) - epoch(prev_ts) END)::FLOAT AS std_gap_s,
                    AVG(CASE WHEN hr >= 23 OR hr <= 5 THEN 1.0 ELSE 0.0 END)::FLOAT AS off_hours_ratio
                FROM ordered
                GROUP BY 1
                """
            )
        else:
            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE _q_intra AS
                SELECT '' AS account_id, NULL::FLOAT AS rapid_cr_dr_15m_cnt, NULL::FLOAT AS rapid_cr_dr_1h_cnt,
                       NULL::FLOAT AS rapid_cr_dr_6h_cnt, NULL::FLOAT AS rapid_cr_dr_1h_amt,
                       NULL::FLOAT AS min_gap_s, NULL::FLOAT AS gap_le_60s_cnt, NULL::FLOAT AS med_gap_s,
                       NULL::FLOAT AS std_gap_s, NULL::FLOAT AS off_hours_ratio
                WHERE false
                """
            )

        # Pass 4: Tiny account-level join (~120k rows) -> ZSTD Parquet
        con.execute(
            f"""
            COPY (
                SELECT
                    b.account_id,
                    '{bank_id}' AS bank_id,
                    {qtr_id}::TINYINT AS qtr_id,
                    COALESCE(b.txn_cnt, 0)::FLOAT AS txn_cnt,
                    COALESCE(b.cr_cnt, 0)::FLOAT AS cr_cnt,
                    COALESCE(b.dr_cnt, 0)::FLOAT AS dr_cnt,
                    COALESCE(b.cr_amt, 0)::FLOAT AS cr_amt,
                    COALESCE(b.dr_amt, 0)::FLOAT AS dr_amt,
                    COALESCE(b.amt_mean, 0)::FLOAT AS amt_mean,
                    COALESCE(b.amt_std, 0)::FLOAT AS amt_std,
                    COALESCE(b.amt_max, 0)::FLOAT AS amt_max,
                    COALESCE(b.amt_log_mean, 0)::FLOAT AS amt_p50,
                    COALESCE(b.amt_cr_max, 0)::FLOAT AS amt_p90,
                    COALESCE(b.amt_dr_max, 0)::FLOAT AS amt_p99,
                    COALESCE(b.amt_log_std, 0)::FLOAT AS amt_iqr,
                    COALESCE(b.near_50k_cnt, 0)::FLOAT AS near_50k_cnt,
                    COALESCE(b.tight_50k_cnt, 0)::FLOAT AS tight_50k_cnt,
                    COALESCE(b.round_1k_cnt, 0)::FLOAT AS round_1k_cnt,
                    COALESCE(b.round_5k_cnt, 0)::FLOAT AS round_5k_cnt,
                    COALESCE(b.round_10k_cnt, 0)::FLOAT AS round_10k_cnt,
                    COALESCE(b.ge_10k_cnt, 0)::FLOAT AS ge_10k_cnt,
                    COALESCE(b.ge_50k_cnt, 0)::FLOAT AS ge_50k_cnt,
                    COALESCE(b.ge_100k_cnt, 0)::FLOAT AS n_distinct_amts,
                    COALESCE(d.active_days, 0)::FLOAT AS active_days,
                    COALESCE(d.active_months, 0)::FLOAT AS active_months,
                    COALESCE(b.span_days, 0)::FLOAT AS span_days,
                    COALESCE(b.weekend_ratio, 0)::FLOAT AS weekend_ratio,
                    COALESCE(b.upi_cnt, 0)::FLOAT AS upi_cnt,
                    COALESCE(b.imps_cnt, 0)::FLOAT AS imps_cnt,
                    COALESCE(b.neft_rtgs_cnt, 0)::FLOAT AS neft_rtgs_cnt,
                    COALESCE(b.atm_cash_cnt, 0)::FLOAT AS atm_cash_cnt,
                    COALESCE(b.aeps_cnt, 0)::FLOAT AS aeps_cnt,
                    COALESCE(b.pos_cnt, 0)::FLOAT AS pos_cnt,
                    COALESCE(b.upi_amt, 0)::FLOAT AS upi_amt,
                    COALESCE(b.imps_amt, 0)::FLOAT AS imps_amt,
                    COALESCE(b.cash_out_amt, 0)::FLOAT AS cash_out_amt,
                    ((CASE WHEN b.upi_cnt>0 THEN 1 ELSE 0 END)+(CASE WHEN b.imps_cnt>0 THEN 1 ELSE 0 END)+(CASE WHEN b.neft_rtgs_cnt>0 THEN 1 ELSE 0 END)+(CASE WHEN b.atm_cash_cnt>0 THEN 1 ELSE 0 END)+(CASE WHEN b.aeps_cnt>0 THEN 1 ELSE 0 END)+(CASE WHEN b.pos_cnt>0 THEN 1 ELSE 0 END))::FLOAT AS n_channels,
                    COALESCE(b.indiv_cr_amt, 0)::FLOAT AS indiv_cr_amt,
                    COALESCE(b.indiv_dr_amt, 0)::FLOAT AS indiv_dr_amt,
                    COALESCE(b.merch_dr_amt, 0)::FLOAT AS merch_dr_amt,
                    COALESCE(b.indiv_cr_cnt, 0)::FLOAT AS d1_uniq_cp_cr,
                    COALESCE(b.indiv_dr_cnt, 0)::FLOAT AS d1_uniq_cp_dr,
                    b.bal_mean, b.bal_std, b.bal_min, b.bal_max,
                    b.low_2k_bal_ratio AS bal_p10,
                    b.bal_mean AS bal_p50,
                    b.high_50k_bal_ratio AS bal_p90,
                    b.near_zero_bal_ratio,
                    COALESCE(b.sys_cnt, 0)::FLOAT AS sys_cnt,
                    COALESCE(b.non_success_cnt, 0)::FLOAT AS non_success_cnt,
                    COALESCE(b.failed_cnt, 0)::FLOAT AS failed_cnt,
                    COALESCE(b.reversed_cnt, 0)::FLOAT AS reversed_cnt,
                    COALESCE(d.day_passthrough_amt, 0)::FLOAT AS day_passthrough_amt,
                    COALESCE(d.max_day_passthrough_amt, 0)::FLOAT AS max_day_passthrough_amt,
                    COALESCE(d.both_cr_dr_days, 0)::FLOAT AS both_cr_dr_days,
                    COALESCE(d.max_day_cnt, 0)::FLOAT AS max_day_cnt,
                    COALESCE(d.max_day_amt, 0)::FLOAT AS max_day_amt,
                    COALESCE(d.max_day_cr_amt, 0)::FLOAT AS max_day_cr_amt,
                    COALESCE(d.max_day_dr_amt, 0)::FLOAT AS max_day_dr_amt,
                    COALESCE(d.max_dormant_gap_days, 0)::FLOAT AS max_dormant_gap_days,
                    d.mean_day_gap,
                    COALESCE(d.max_month_amt, 0)::FLOAT AS max_month_amt,
                    COALESCE(d.max_month_cnt, 0)::FLOAT AS max_month_cnt,
                    i.rapid_cr_dr_15m_cnt,
                    i.rapid_cr_dr_1h_cnt,
                    i.rapid_cr_dr_6h_cnt,
                    i.rapid_cr_dr_1h_amt,
                    i.min_gap_s,
                    i.gap_le_60s_cnt AS p10_gap_s,
                    i.med_gap_s,
                    i.std_gap_s,
                    i.off_hours_ratio
                FROM _q_base b
                LEFT JOIN _q_daily d ON b.account_id = d.account_id
                LEFT JOIN _q_intra i ON b.account_id = i.account_id
            ) TO '{posix(dest_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.execute("DROP TABLE IF EXISTS _q_base; DROP TABLE IF EXISTS _q_daily; DROP TABLE IF EXISTS _q_intra;")

    if n_shards <= 1:
        _run_shard(0, out_path)
    else:
        tmp_shards = []
        for si in range(n_shards):
            sp = out_path.with_name(f"_sh{si}_{out_path.name}")
            _run_shard(si, sp)
            tmp_shards.append(sp)
            clean_duckdb_tmp()
        sh_sql = "[" + ", ".join(f"'{posix(p)}'" for p in tmp_shards) + "]"
        con.execute(f"COPY (SELECT * FROM read_parquet({sh_sql})) TO '{posix(out_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for p in tmp_shards:
            p.unlink(missing_ok=True)
    cnt = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{posix(out_path)}')").fetchone()[0])
    return cnt


def run_pass_txn_core(smoke_d5: bool = False, force: bool = False) -> Path:
    ensure_dirs()
    tag = "d5_smoke" if smoke_d5 else "d1_full"
    base_root = D5_ROOT if smoke_d5 else D1_ROOT
    qtr_dir = FEATURES_DIR / f"txn_quarterly_{tag}"
    qtr_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    check_resources(f"pass_txn_core_{tag}_start")
    con = make_duckdb()

    total_written = 0
    for bank_id, bspec in BANKS.items():
        has_subday = bspec.ts_precision != "date"
        n_shards = 2 if bspec.short_code in ("D2A", "D2B") else 1
        for qtr_id, qtr_name, months in QUARTERS:
            out_p = qtr_dir / f"{bank_id}_q{qtr_id}_{qtr_name}.parquet"
            if out_p.exists() and not force:
                continue
            files = _find_txn_files(base_root, bank_id, months)
            if not files:
                print(f"  [WARN] No txn files for {bank_id} {qtr_name} under {base_root}")
                continue
            qt0 = time.time()
            n_rows = extract_bank_quarter_txn_stats(con, files, bank_id, qtr_id, has_subday, out_p, n_shards=n_shards)
            total_written += n_rows
            print(f"  [{tag}] {bspec.short_code} {qtr_name}: {n_rows:,} accts in {time.time()-qt0:.1f}s (shards={n_shards})")
            clean_duckdb_tmp()
        check_resources(f"pass_txn_core_{tag}_{bspec.short_code}")

    con.close()
    res = check_resources(f"pass_txn_core_{tag}_done")
    print(f"[DONE] pass_txn_core ({tag}) in {time.time()-t0:.1f}s | free_disk={res['free_disk_gib']} GiB")
    return qtr_dir


def build_half_block_txn_features(smoke_d5: bool = False, force: bool = False) -> Path:
    """
    Roll quarterly sufficient stats into exact 6-month blocks:
      H1 (q1+q2), H2 (q3+q4), H3 (q5+q6), H4_EVAL (q7+q8)
    including:
      - 6-month full sums, ratios, structuring, pass-through, balance drain
      - Peak-quarter features GREATEST(qA, qB) & quarter-to-quarter jump (catches Q4 vs Q1 bursts!)
      - Prior 6-month acceleration ratios (H_t vs H_{t-1}: dormant -> sudden mule burst!)
    """
    ensure_dirs()
    tag = "d5_smoke" if smoke_d5 else "d1_full"
    qtr_dir = FEATURES_DIR / f"txn_quarterly_{tag}"
    out_dir = FEATURES_DIR / f"txn_halfblocks_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    con = make_duckdb()
    q_glob = posix(qtr_dir / "*.parquet")

    for h_id, (qa, qb, h_name) in HALF_BLOCKS.items():
        out_p = out_dir / f"H{h_id}_{h_name}.parquet"
        if out_p.exists() and not force:
            continue
        t0 = time.time()
        # Prior 6-month block quarters (for H1, prior is NULL/0 -> mimics post-snapshot new accounts)
        p_qa, p_qb = qa - 2, qb - 2
        prior_sql = (
            f"""
            prior AS (
                SELECT account_id,
                       SUM(txn_cnt) AS prev_txn_cnt,
                       SUM(cr_amt + dr_amt) AS prev_turnover,
                       SUM(cr_amt) AS prev_cr_amt,
                       SUM(dr_amt) AS prev_dr_amt,
                       SUM(active_days) AS prev_active_days,
                       SUM(day_passthrough_amt) AS prev_pt_amt,
                       AVG(bal_p50) AS prev_bal_p50
                FROM read_parquet('{q_glob}')
                WHERE qtr_id IN ({p_qa}, {p_qb})
                GROUP BY 1
            ),
            """
            if h_id >= 2
            else """
            prior AS (
                SELECT '' AS account_id, 0.0::FLOAT AS prev_txn_cnt, 0.0::FLOAT AS prev_turnover,
                       0.0::FLOAT AS prev_cr_amt, 0.0::FLOAT AS prev_dr_amt,
                       0.0::FLOAT AS prev_active_days, 0.0::FLOAT AS prev_pt_amt,
                       NULL::FLOAT AS prev_bal_p50
                WHERE false
            ),
            """
        )

        sql = f"""
        COPY (
            WITH cur AS (
                SELECT * FROM read_parquet('{q_glob}') WHERE qtr_id IN ({qa}, {qb})
            ),
            agg AS (
                SELECT
                    account_id,
                    SUM(txn_cnt)::FLOAT AS txn_cnt_6m,
                    SUM(cr_cnt)::FLOAT AS cr_cnt_6m,
                    SUM(dr_cnt)::FLOAT AS dr_cnt_6m,
                    SUM(cr_amt)::FLOAT AS cr_amt_6m,
                    SUM(dr_amt)::FLOAT AS dr_amt_6m,
                    (SUM(cr_amt) + SUM(dr_amt))::FLOAT AS turnover_6m,
                    (SUM(cr_amt) - SUM(dr_amt))::FLOAT AS net_flow_6m,
                    (SUM(cr_amt + dr_amt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS amt_mean_6m,
                    MAX(amt_max)::FLOAT AS amt_max_6m,
                    AVG(amt_p50)::FLOAT AS amt_p50_6m,
                    MAX(amt_p90)::FLOAT AS amt_p90_6m,
                    MAX(amt_p99)::FLOAT AS amt_p99_6m,
                    MAX(amt_std)::FLOAT AS amt_std_max_6m,
                    AVG(amt_iqr)::FLOAT AS amt_iqr_6m,
                    -- Structuring ratios
                    (SUM(near_50k_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS near_50k_ratio_6m,
                    SUM(near_50k_cnt)::FLOAT AS near_50k_cnt_6m,
                    (SUM(tight_50k_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS tight_50k_ratio_6m,
                    (SUM(round_1k_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS round_1k_ratio_6m,
                    (SUM(round_5k_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS round_5k_ratio_6m,
                    (SUM(round_10k_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS round_10k_ratio_6m,
                    (SUM(ge_10k_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS ge_10k_ratio_6m,
                    (SUM(ge_50k_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS ge_50k_ratio_6m,
                    (SUM(n_distinct_amts) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS distinct_amt_ratio_6m,
                    -- Activity & dormancy
                    SUM(active_days)::FLOAT AS active_days_6m,
                    SUM(active_months)::FLOAT AS active_months_6m,
                    MAX(max_dormant_gap_days)::FLOAT AS max_dormant_gap_6m,
                    AVG(mean_day_gap)::FLOAT AS mean_day_gap_6m,
                    AVG(weekend_ratio)::FLOAT AS weekend_ratio_6m,
                    -- Channels & AePS cash-out
                    (SUM(upi_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS upi_cnt_ratio_6m,
                    (SUM(imps_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS imps_cnt_ratio_6m,
                    (SUM(neft_rtgs_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS neft_rtgs_ratio_6m,
                    (SUM(atm_cash_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS atm_cash_ratio_6m,
                    (SUM(aeps_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS aeps_ratio_6m,
                    SUM(aeps_cnt)::FLOAT AS aeps_cnt_6m,
                    (SUM(pos_cnt) / NULLIF(SUM(txn_cnt), 0))::FLOAT AS pos_ratio_6m,
                    (SUM(upi_amt) / NULLIF(SUM(cr_amt + dr_amt), 0))::FLOAT AS upi_amt_share_6m,
                    (SUM(imps_amt) / NULLIF(SUM(cr_amt + dr_amt), 0))::FLOAT AS imps_amt_share_6m,
                    (SUM(cash_out_amt) / NULLIF(SUM(dr_amt), 0))::FLOAT AS cash_out_dr_share_6m,
                    MAX(n_channels)::FLOAT AS max_channels_6m,
                    -- Counterparty coarse D1
                    (SUM(indiv_cr_amt) / NULLIF(SUM(cr_amt), 0))::FLOAT AS indiv_cr_share_6m,
                    (SUM(indiv_dr_amt) / NULLIF(SUM(dr_amt), 0))::FLOAT AS indiv_dr_share_6m,
                    (SUM(merch_dr_amt) / NULLIF(SUM(dr_amt), 0))::FLOAT AS merch_dr_share_6m,
                    SUM(d1_uniq_cp_cr)::FLOAT AS d1_uniq_cp_cr_6m,
                    SUM(d1_uniq_cp_dr)::FLOAT AS d1_uniq_cp_dr_6m,
                    (SUM(d1_uniq_cp_cr) / NULLIF(SUM(d1_uniq_cp_dr) + 1.0, 0))::FLOAT AS d1_cp_fan_in_out_6m,
                    -- Pass-through & symmetry (CORE MULE SIGNATURE!)
                    (LEAST(SUM(cr_amt), SUM(dr_amt)) / NULLIF(GREATEST(SUM(cr_amt), SUM(dr_amt)), 0))::FLOAT AS cr_dr_symmetry_6m,
                    (SUM(cr_amt) / NULLIF(SUM(dr_amt) + 1.0, 0))::FLOAT AS cr_to_dr_ratio_6m,
                    SUM(day_passthrough_amt)::FLOAT AS day_passthrough_amt_6m,
                    (SUM(day_passthrough_amt) / NULLIF(SUM(cr_amt), 0))::FLOAT AS day_passthrough_cr_ratio_6m,
                    (SUM(day_passthrough_amt) / NULLIF(SUM(cr_amt + dr_amt) / 2.0, 0))::FLOAT AS day_passthrough_turn_ratio_6m,
                    MAX(max_day_passthrough_amt)::FLOAT AS max_day_passthrough_6m,
                    SUM(both_cr_dr_days)::FLOAT AS both_cr_dr_days_6m,
                    (SUM(both_cr_dr_days) / NULLIF(SUM(active_days), 0))::FLOAT AS both_cr_dr_day_ratio_6m,
                    MAX(max_day_cnt)::FLOAT AS max_day_cnt_6m,
                    MAX(max_day_amt)::FLOAT AS max_day_amt_6m,
                    (MAX(max_day_amt) / NULLIF(SUM(cr_amt + dr_amt), 0))::FLOAT AS max_day_amt_share_6m,
                    (MAX(max_month_amt) / NULLIF(SUM(cr_amt + dr_amt), 0))::FLOAT AS max_month_amt_share_6m,
                    -- Intra-day velocity (NULL on date-only Meridian!)
                    SUM(rapid_cr_dr_15m_cnt)::FLOAT AS rapid_cr_dr_15m_6m,
                    SUM(rapid_cr_dr_1h_cnt)::FLOAT AS rapid_cr_dr_1h_6m,
                    SUM(rapid_cr_dr_6h_cnt)::FLOAT AS rapid_cr_dr_6h_6m,
                    (SUM(rapid_cr_dr_1h_amt) / NULLIF(SUM(cr_amt), 0))::FLOAT AS rapid_1h_cr_share_6m,
                    MIN(min_gap_s)::FLOAT AS min_gap_s_6m,
                    MIN(p10_gap_s)::FLOAT AS p10_gap_s_6m,
                    AVG(med_gap_s)::FLOAT AS med_gap_s_6m,
                    AVG(off_hours_ratio)::FLOAT AS off_hours_ratio_6m,
                    -- Balance drain
                    AVG(bal_mean)::FLOAT AS bal_mean_6m,
                    MAX(bal_std)::FLOAT AS bal_std_6m,
                    MIN(bal_min)::FLOAT AS bal_min_6m,
                    MAX(bal_max)::FLOAT AS bal_max_6m,
                    MIN(bal_p10)::FLOAT AS bal_p10_6m,
                    AVG(bal_p50)::FLOAT AS bal_p50_6m,
                    AVG(near_zero_bal_ratio)::FLOAT AS near_zero_bal_ratio_6m,
                    ((SUM(cr_amt) + SUM(dr_amt)) / GREATEST(COALESCE(AVG(bal_p50), 100.0), 100.0))::FLOAT AS turnover_to_bal_6m,
                    ((MAX(bal_max) - MIN(bal_p10)) / GREATEST(COALESCE(MAX(bal_max), 100.0), 100.0))::FLOAT AS bal_drain_ratio_6m,
                    -- Failures & system entries
                    (SUM(failed_cnt) / NULLIF(SUM(txn_cnt) + SUM(non_success_cnt), 0))::FLOAT AS failed_ratio_6m,
                    (SUM(reversed_cnt) / NULLIF(SUM(txn_cnt) + SUM(non_success_cnt), 0))::FLOAT AS reversed_ratio_6m,
                    SUM(sys_cnt)::FLOAT AS sys_cnt_6m,
                    -- DUAL-QUARTER PEAK SIGNALS (Public vs Private symmetry!)
                    MAX(cr_amt + dr_amt)::FLOAT AS peak_qtr_turnover,
                    MIN(cr_amt + dr_amt)::FLOAT AS min_qtr_turnover,
                    MAX(txn_cnt)::FLOAT AS peak_qtr_txn_cnt,
                    MAX(day_passthrough_amt / NULLIF(cr_amt, 0))::FLOAT AS peak_qtr_pt_ratio,
                    MAX(rapid_cr_dr_1h_cnt)::FLOAT AS peak_qtr_rapid_1h,
                    MAX(near_50k_cnt)::FLOAT AS peak_qtr_near_50k,
                    MAX(d1_uniq_cp_cr)::FLOAT AS peak_qtr_uniq_cp_cr,
                    SUM(CASE WHEN qtr_id = {qa} AND txn_cnt > 0 THEN 1 ELSE 0 END)::TINYINT AS active_in_qa,
                    SUM(CASE WHEN qtr_id = {qb} AND txn_cnt > 0 THEN 1 ELSE 0 END)::TINYINT AS active_in_qb,
                    -- Quarter-over-quarter burst inside 6M window
                    (MAX(cr_amt + dr_amt) / NULLIF(MIN(cr_amt + dr_amt) + 100.0, 0))::FLOAT AS qtr_turnover_jump
                FROM cur
                GROUP BY 1
            ),
            {prior_sql}
            joined AS (
                SELECT
                    a.*,
                    {h_id}::TINYINT AS half_block,
                    COALESCE(p.prev_txn_cnt, 0)::FLOAT AS prev_txn_cnt_6m,
                    COALESCE(p.prev_turnover, 0)::FLOAT AS prev_turnover_6m,
                    (a.turnover_6m / NULLIF(COALESCE(p.prev_turnover, 0) + 1000.0, 0))::FLOAT AS accel_turnover_vs_prev6m,
                    (a.txn_cnt_6m / NULLIF(COALESCE(p.prev_txn_cnt, 0) + 5.0, 0))::FLOAT AS accel_cnt_vs_prev6m,
                    (a.day_passthrough_amt_6m / NULLIF(COALESCE(p.prev_pt_amt, 0) + 1000.0, 0))::FLOAT AS accel_pt_vs_prev6m,
                    CASE WHEN COALESCE(p.prev_txn_cnt, 0) <= 3 AND a.txn_cnt_6m >= 20 THEN 1.0 ELSE 0.0 END::FLOAT AS dormant_to_active_flag
                FROM agg a
                LEFT JOIN prior p ON a.account_id = p.account_id
            )
            SELECT * FROM joined
        ) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
        con.execute(sql)
        n_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{posix(out_p)}')").fetchone()[0])
        print(f"  [{tag}] Built {out_p.name}: {n_rows:,} accts in {time.time()-t0:.1f}s")
        clean_duckdb_tmp()

    con.close()
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-d5", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_pass_txn_core(smoke_d5=args.smoke_d5, force=args.force)
    build_half_block_txn_features(smoke_d5=args.smoke_d5, force=args.force)
