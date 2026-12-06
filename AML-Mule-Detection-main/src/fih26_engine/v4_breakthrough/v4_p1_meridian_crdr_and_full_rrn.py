"""
v4 Phase 1:
  1A. Meridian Bank (BNK_39NSYXAQ6V, 33% of all mules!) 100.00% Exact Second-Level CR->DR Pass-Through Rescue:
      - Joins D2B/upi_txn (exact second timestamps) with D2B/transactions (cr_dr_indicator = CR/DR, 100% match!)
        on (account_number, rrn) per quarter Q1..Q8 -> recovers TRUE rapid CR->DR turnaround (5m, 15m, 1h, 6h),
        exact CR->DR amount-matching pass-through, VPA fan-in/fan-out, and D2B IMPS/NEFT/ATM cash-out channels!
  1B. Complete 5-Bank ALL-CHANNEL (UPI + IMPS + NEFT + RTGS) 100% Exact CR/DR Directed RRN Graph (Q1..Q8):
      - Upgrades D2B from 72.9M undirected upi_txn -> 150.5M exact CR/DR D2B/transactions (UPI+IMPS+NEFT)!
      - Upgrades D2A with D2A/ledger NET+MOB 14.6M exact CR/DR IMPS/NEFT RRNs!
      - Upgrades D2D with non-UPI IMPS/NEFT 12-digit RRNs too!
      - Saves compact individual directed transfers `v4_rrn_txns_q{1..8}.parquet` (~35 MB/qtr: src_idx, dst_idx,
        day_off, amt, is_imps_neft) AND aggregated edges `v4_rrn_edges_q{1..8}.parquet` + 36 new all-channel
        directed RRN / HITS Hub-Authority / IMPS-NEFT / causal temporal chain features (`v4_p1_feats_q{1..8}.parquet`)!
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.fih26_engine.config import (
    D2A_ROOT, D2B_ROOT, D2C_ROOT, D2D_ROOT, D2E_ROOT,
    FEATURES_DIR, check_resources, clean_duckdb_tmp, make_duckdb, posix,
)

V3_OUT = FEATURES_DIR / "rank1_sprint"
OUT = FEATURES_DIR / "v4_breakthrough"
TMP = OUT / "_tmp_legs"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

Q_META = {
    1: ("2024-04-01", "2024-06-30"),
    2: ("2024-07-01", "2024-09-30"),
    3: ("2024-10-01", "2024-12-31"),
    4: ("2025-01-01", "2025-03-31"),
    5: ("2025-04-01", "2025-06-30"),
    6: ("2025-07-01", "2025-09-30"),
    7: ("2025-10-01", "2025-12-31"),
    8: ("2026-01-01", "2026-03-31"),
}

QTR_SQL = lambda dt: f"""
CASE
    WHEN {dt} BETWEEN DATE '2024-04-01' AND DATE '2024-06-30' THEN 1
    WHEN {dt} BETWEEN DATE '2024-07-01' AND DATE '2024-09-30' THEN 2
    WHEN {dt} BETWEEN DATE '2024-10-01' AND DATE '2024-12-31' THEN 3
    WHEN {dt} BETWEEN DATE '2025-01-01' AND DATE '2025-03-31' THEN 4
    WHEN {dt} BETWEEN DATE '2025-04-01' AND DATE '2025-06-30' THEN 5
    WHEN {dt} BETWEEN DATE '2025-07-01' AND DATE '2025-09-30' THEN 6
    WHEN {dt} BETWEEN DATE '2025-10-01' AND DATE '2025-12-31' THEN 7
    WHEN {dt} BETWEEN DATE '2026-01-01' AND DATE '2026-03-31' THEN 8
    ELSE 0
END::TINYINT
"""


def build_1a_meridian_exact_crdr(con, acct_map_p: str) -> Path:
    """1A: 100.00% exact CR->DR second-level pass-through & non-UPI channels for Meridian Bank (BNK_39NSYXAQ6V)."""
    out_p = OUT / "d2b_exact_crdr_qtr.parquet"
    if out_p.exists():
        print("[v4-1A] d2b_exact_crdr_qtr.parquet already cached.", flush=True)
        return out_p

    t0 = time.time()
    d2b = posix(D2B_ROOT / "raw_export")
    parts = []
    for q in range(1, 9):
        d_s, d_e = Q_META[q]
        qp = TMP / f"d2b_crdr_q{q}.parquet"
        parts.append(qp)
        if qp.exists():
            print(f"  [v4-1A Q{q}] cached", flush=True)
            continue
        qt = time.time()
        con.execute(
            f"""
            COPY (
                WITH ac AS (
                    SELECT acct_idx, native_acct_no
                    FROM read_parquet('{acct_map_p}')
                    WHERE bank_id = 'BNK_39NSYXAQ6V'
                ),
                tx AS (
                    SELECT a.acct_idx,
                           CAST(t.account_number AS VARCHAR) AS acno,
                           t.tran_date,
                           t.amount::FLOAT AS amt,
                           t.cr_dr_indicator AS dc,
                           COALESCE(t.type_of_tran, '') AS typ,
                           regexp_extract(COALESCE(t.tran_particular, ''), '([0-9]{{12}})', 1) AS rrn
                    FROM read_parquet('{d2b}/transactions/*.parquet') t
                    JOIN ac a ON a.native_acct_no = CAST(t.account_number AS VARCHAR)
                    WHERE t.tran_date BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                ),
                tx_rrn_dc AS (
                    SELECT acct_idx, rrn, ANY_VALUE(dc) AS dc
                    FROM tx
                    WHERE LENGTH(rrn) = 12 AND dc IN ('CR', 'DR')
                    GROUP BY 1, 2
                ),
                -- Non-UPI channel summary directly from D2B/transactions (IMPS, NEFT, CWDL, CDEP!)
                non_upi AS (
                    SELECT acct_idx,
                           SUM(CASE WHEN typ IN ('IMPS','NEFT') AND dc='CR' THEN amt ELSE 0.0 END)::FLOAT AS _in_cr_amt,
                           SUM(CASE WHEN typ IN ('IMPS','NEFT') AND dc='DR' THEN amt ELSE 0.0 END)::FLOAT AS _in_dr_amt,
                           SUM(CASE WHEN typ IN ('IMPS','NEFT') THEN 1 ELSE 0 END)::FLOAT AS d2b_imps_neft_cnt,
                           SUM(CASE WHEN typ IN ('CWDL','CWDL_MICRO') AND dc='DR' THEN amt ELSE 0.0 END)::FLOAT AS _cwdl_amt,
                           SUM(CASE WHEN typ IN ('CWDL','CWDL_MICRO') AND dc='DR' THEN 1 ELSE 0 END)::FLOAT AS d2b_cwdl_cnt,
                           SUM(CASE WHEN typ = 'CDEP' AND dc='CR' THEN amt ELSE 0.0 END)::FLOAT AS _cdep_amt,
                           SUM(CASE WHEN dc='CR' THEN amt ELSE 0.0 END)::FLOAT AS _all_cr,
                           SUM(CASE WHEN dc='DR' THEN amt ELSE 0.0 END)::FLOAT AS _all_dr
                    FROM tx GROUP BY 1
                ),
                -- Join D2B/upi_txn (exact second timestamps!) with tx_rrn_dc (100% exact CR/DR!)
                u_joined AS (
                    SELECT a.acct_idx,
                           u.txn_time,
                           u.amount::FLOAT AS amt,
                           d.dc,
                           hash(NULLIF(u.vpa, '')) AS vpa_h,
                           EXTRACT(HOUR FROM u.txn_time) AS hr
                    FROM read_parquet('{d2b}/upi_txn/*.parquet') u
                    JOIN ac a ON a.native_acct_no = CAST(u.account_number AS VARCHAR)
                    JOIN tx_rrn_dc d ON a.acct_idx = d.acct_idx AND u.rrn = d.rrn
                    WHERE CAST(u.txn_time AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                ),
                -- Exact CR -> DR turnaround using LAST_VALUE(... IGNORE NULLS) over exact second timeline!
                u_seq AS (
                    SELECT acct_idx, txn_time, amt, dc, vpa_h, hr,
                           LAST_VALUE(CASE WHEN dc='CR' THEN txn_time END IGNORE NULLS)
                             OVER (PARTITION BY acct_idx ORDER BY txn_time ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_cr_ts,
                           LAST_VALUE(CASE WHEN dc='CR' THEN amt END IGNORE NULLS)
                             OVER (PARTITION BY acct_idx ORDER BY txn_time ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_cr_amt
                    FROM u_joined
                ),
                u_dr AS (
                    SELECT acct_idx, txn_time, amt, dc, vpa_h, hr, prev_cr_amt,
                           CASE WHEN dc='DR' AND prev_cr_ts IS NOT NULL
                                THEN epoch(txn_time) - epoch(prev_cr_ts)
                                ELSE NULL END AS crdr_gap_s
                    FROM u_seq
                ),
                u_agg AS (
                    SELECT acct_idx,
                           SUM(CASE WHEN dc='CR' THEN 1 ELSE 0 END)::FLOAT AS d2b_cr_upi_cnt,
                           SUM(CASE WHEN dc='DR' THEN 1 ELSE 0 END)::FLOAT AS d2b_dr_upi_cnt,
                           SUM(CASE WHEN dc='CR' THEN amt ELSE 0.0 END)::FLOAT AS _upi_cr_amt,
                           SUM(CASE WHEN dc='DR' THEN amt ELSE 0.0 END)::FLOAT AS _upi_dr_amt,
                           COUNT(DISTINCT CASE WHEN dc='CR' THEN vpa_h END)::FLOAT AS d2b_cr_uniq_vpa,
                           COUNT(DISTINCT CASE WHEN dc='DR' THEN vpa_h END)::FLOAT AS d2b_dr_uniq_vpa,
                           AVG(CASE WHEN dc='CR' AND (hr < 6 OR hr >= 22) THEN 1.0 WHEN dc='CR' THEN 0.0 END)::FLOAT AS d2b_cr_offhours_ratio,
                           AVG(CASE WHEN dc='DR' AND (hr < 6 OR hr >= 22) THEN 1.0 WHEN dc='DR' THEN 0.0 END)::FLOAT AS d2b_dr_offhours_ratio,
                           MIN(CASE WHEN crdr_gap_s >= 0 THEN crdr_gap_s END)::FLOAT AS d2b_true_min_crdr_gap_s,
                           QUANTILE_CONT(CASE WHEN crdr_gap_s >= 0 THEN crdr_gap_s END, 0.10)::FLOAT AS d2b_true_p10_crdr_gap_s,
                           MEDIAN(CASE WHEN crdr_gap_s >= 0 THEN crdr_gap_s END)::FLOAT AS d2b_true_med_crdr_gap_s,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 300 THEN 1 ELSE 0 END)::FLOAT AS d2b_true_r5m_cnt,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 900 THEN 1 ELSE 0 END)::FLOAT AS d2b_true_r15m_cnt,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 3600 THEN 1 ELSE 0 END)::FLOAT AS d2b_true_r1h_cnt,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 21600 THEN 1 ELSE 0 END)::FLOAT AS d2b_true_r6h_cnt,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 3600 THEN amt ELSE 0.0 END)::FLOAT AS _r1h_dr_amt,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 900 THEN amt ELSE 0.0 END)::FLOAT AS _r15m_dr_amt,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 3600
                                     AND prev_cr_amt > 0 AND amt BETWEEN 0.70 * prev_cr_amt AND 1.05 * prev_cr_amt
                                    THEN 1 ELSE 0 END)::FLOAT AS d2b_true_crdr_amt_match_1h_cnt,
                           SUM(CASE WHEN crdr_gap_s >= 0 AND crdr_gap_s <= 3600
                                     AND prev_cr_amt > 0 AND amt BETWEEN 0.70 * prev_cr_amt AND 1.05 * prev_cr_amt
                                    THEN amt ELSE 0.0 END)::FLOAT AS _match_1h_amt
                    FROM u_dr GROUP BY 1
                )
                SELECT COALESCE(n.acct_idx, u.acct_idx) AS acct_idx,
                       {q}::TINYINT AS qtr_id,
                       COALESCE(u.d2b_cr_upi_cnt, 0)::FLOAT AS d2b_cr_upi_cnt,
                       COALESCE(u.d2b_dr_upi_cnt, 0)::FLOAT AS d2b_dr_upi_cnt,
                       COALESCE(u.d2b_cr_uniq_vpa, 0)::FLOAT AS d2b_cr_uniq_vpa,
                       COALESCE(u.d2b_dr_uniq_vpa, 0)::FLOAT AS d2b_dr_uniq_vpa,
                       (COALESCE(u.d2b_cr_uniq_vpa, 0) / (COALESCE(u.d2b_dr_uniq_vpa, 0) + 1.0))::FLOAT AS d2b_vpa_fan_in_out,
                       COALESCE(u.d2b_cr_offhours_ratio, 0)::FLOAT AS d2b_cr_offhours_ratio,
                       COALESCE(u.d2b_dr_offhours_ratio, 0)::FLOAT AS d2b_dr_offhours_ratio,
                       u.d2b_true_min_crdr_gap_s,
                       u.d2b_true_p10_crdr_gap_s,
                       u.d2b_true_med_crdr_gap_s,
                       COALESCE(u.d2b_true_r5m_cnt, 0)::FLOAT AS d2b_true_r5m_cnt,
                       COALESCE(u.d2b_true_r15m_cnt, 0)::FLOAT AS d2b_true_r15m_cnt,
                       COALESCE(u.d2b_true_r1h_cnt, 0)::FLOAT AS d2b_true_r1h_cnt,
                       COALESCE(u.d2b_true_r6h_cnt, 0)::FLOAT AS d2b_true_r6h_cnt,
                       LN(1.0 + GREATEST(COALESCE(u._r1h_dr_amt, 0), 0))::FLOAT AS d2b_true_r1h_amt_log,
                       (COALESCE(u._r1h_dr_amt, 0) / (COALESCE(u._upi_cr_amt, 0) + 1.0))::FLOAT AS d2b_true_r1h_amt_share,
                       (COALESCE(u._r15m_dr_amt, 0) / (COALESCE(u._upi_cr_amt, 0) + 1.0))::FLOAT AS d2b_true_r15m_amt_share,
                       COALESCE(u.d2b_true_crdr_amt_match_1h_cnt, 0)::FLOAT AS d2b_true_crdr_amt_match_1h_cnt,
                       (COALESCE(u._match_1h_amt, 0) / (COALESCE(u._upi_cr_amt, 0) + 1.0))::FLOAT AS d2b_true_crdr_match_1h_share,
                       LN(1.0 + GREATEST(COALESCE(n._in_cr_amt, 0), 0))::FLOAT AS d2b_imps_neft_cr_log,
                       LN(1.0 + GREATEST(COALESCE(n._in_dr_amt, 0), 0))::FLOAT AS d2b_imps_neft_dr_log,
                       COALESCE(n.d2b_imps_neft_cnt, 0)::FLOAT AS d2b_imps_neft_cnt,
                       (COALESCE(n._cwdl_amt, 0) / (COALESCE(n._all_dr, 0) + 1.0))::FLOAT AS d2b_cwdl_dr_share,
                       COALESCE(n.d2b_cwdl_cnt, 0)::FLOAT AS d2b_cwdl_cnt,
                       (COALESCE(n._cdep_amt, 0) / (COALESCE(n._all_cr, 0) + 1.0))::FLOAT AS d2b_cdep_cr_share
                FROM non_upi n
                FULL OUTER JOIN u_agg u ON n.acct_idx = u.acct_idx
            ) TO '{posix(qp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        print(f"  [v4-1A Q{q}] Meridian 100% CR->DR exact turnaround built ({time.time()-qt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    con.execute(
        f"COPY (SELECT * FROM read_parquet('{posix(TMP)}/d2b_crdr_q*.parquet')) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    for qp in parts:
        qp.unlink(missing_ok=True)
    print(f"[v4-1A DONE] Meridian 100% CR->DR rescue built in {(time.time()-t0)/60:.1f} min", flush=True)
    clean_duckdb_tmp()
    return out_p


def build_1b_all_channel_5bank_rrn(con, acct_map_p: str) -> None:
    """1B: Complete 5-bank ALL-CHANNEL (UPI+IMPS+NEFT) exact CR/DR directed RRN transfers & per-quarter features."""
    if all((OUT / f"v4_rrn_edges_q{q}.parquet").exists() and (OUT / f"v4_rrn_txns_q{q}.parquet").exists() for q in range(1, 9)):
        print("[v4-1B] All 8 v4 all-channel directed RRN edge & txn tables already cached.", flush=True)
        return

    t0 = time.time()
    d2a_u = posix(D2A_ROOT / "raw_export" / "upi_switch_log")
    d2a_l = posix(D2A_ROOT / "raw_export" / "ledger")
    d2b_t = posix(D2B_ROOT / "raw_export" / "transactions")
    d2c_l = posix(D2C_ROOT / "raw_export" / "ledger")
    d2d_l = posix(D2D_ROOT / "raw_export" / "ledger")
    d2e_h = posix(D2E_ROOT / "raw_export" / "hub_log")

    # Standard schema for legs: (qtr_id TINYINT, day_off SMALLINT, rrn VARCHAR, acct_idx INT32, dc TINYINT [0=DR, 1=CR], amt FLOAT, is_in TINYINT)
    # day_off = date_diff('day', DATE '2024-04-01', dt) -> exact day offset across 24 months (fits in SMALLINT!)
    bank_sqls = {
        "d2a_upi": f"""
            SELECT {QTR_SQL("CAST(u.txn_ts AS DATE)")} AS qtr_id,
                   date_diff('day', DATE '2024-04-01', CAST(u.txn_ts AS DATE))::SMALLINT AS day_off,
                   u.rrn::VARCHAR AS rrn, a.acct_idx::INT32 AS acct_idx,
                   CASE WHEN u.rec_type = 'DEBIT' THEN 0 ELSE 1 END::TINYINT AS dc,
                   (u.amount_paise / 100.0)::FLOAT AS amt,
                   0::TINYINT AS is_in
            FROM read_parquet('{d2a_u}/*.parquet') u
            JOIN read_parquet('{acct_map_p}') a
              ON a.bank_id = 'BNK_1HVW7FN4W8' AND a.native_acct_no = CAST(u.acct_no AS VARCHAR)
            WHERE u.rrn IS NOT NULL AND LENGTH(u.rrn) = 12 AND u.resp_code = '00'
        """,
        "d2a_in": f"""
            SELECT {QTR_SQL("CAST(l.txn_dt AS DATE)")} AS qtr_id,
                   date_diff('day', DATE '2024-04-01', CAST(l.txn_dt AS DATE))::SMALLINT AS day_off,
                   l.ref_no::VARCHAR AS rrn, a.acct_idx::INT32 AS acct_idx,
                   CASE WHEN l.leg_dir = 'D' THEN 0 ELSE 1 END::TINYINT AS dc,
                   l.txn_amt::FLOAT AS amt,
                   1::TINYINT AS is_in
            FROM read_parquet('{d2a_l}/*.parquet') l
            JOIN read_parquet('{acct_map_p}') a
              ON a.bank_id = 'BNK_1HVW7FN4W8' AND a.native_acct_no = CAST(l.cust_acct_no AS VARCHAR)
            WHERE l.delivery_ch IN ('NET', 'MOB') AND l.leg_dir IN ('C', 'D')
              AND l.ref_no IS NOT NULL AND LENGTH(l.ref_no) = 12 AND regexp_matches(l.ref_no, '^[0-9]{{12}}$')
        """,
        "d2b_all": f"""
            WITH raw_b AS (
                SELECT CAST(account_number AS VARCHAR) AS acno,
                       tran_date AS dt,
                       amount::FLOAT AS amt,
                       cr_dr_indicator AS dc_s,
                       COALESCE(type_of_tran, '') AS typ,
                       regexp_extract(COALESCE(tran_particular, ''), '([0-9]{{12}})', 1) AS rrn
                FROM read_parquet('{d2b_t}/*.parquet')
                WHERE cr_dr_indicator IN ('CR', 'DR')
            )
            SELECT {QTR_SQL("r.dt")} AS qtr_id,
                   date_diff('day', DATE '2024-04-01', r.dt)::SMALLINT AS day_off,
                   r.rrn, a.acct_idx::INT32 AS acct_idx,
                   CASE WHEN r.dc_s = 'DR' THEN 0 ELSE 1 END::TINYINT AS dc,
                   r.amt,
                   CASE WHEN r.typ IN ('IMPS', 'NEFT') THEN 1 ELSE 0 END::TINYINT AS is_in
            FROM raw_b r
            JOIN read_parquet('{acct_map_p}') a
              ON a.bank_id = 'BNK_39NSYXAQ6V' AND a.native_acct_no = r.acno
            WHERE LENGTH(r.rrn) = 12 AND r.dt IS NOT NULL
        """,
        "d2c_all": f"""
            SELECT {QTR_SQL("CAST(l.txn_date AS DATE)")} AS qtr_id,
                   date_diff('day', DATE '2024-04-01', CAST(l.txn_date AS DATE))::SMALLINT AS day_off,
                   l.txn_ref::VARCHAR AS rrn, a.acct_idx::INT32 AS acct_idx,
                   CASE WHEN l.dr_cr = 'D' THEN 0 ELSE 1 END::TINYINT AS dc,
                   l.amt_txn::FLOAT AS amt,
                   CASE WHEN l.txn_literal IN ('IMP','NFT','NEFT','IMPS','FTC','FTD') THEN 1 ELSE 0 END::TINYINT AS is_in
            FROM read_parquet('{d2c_l}/*.parquet') l
            JOIN read_parquet('{acct_map_p}') a
              ON a.bank_id = 'BNK_3KC40AK69X' AND a.native_acct_no = CAST(l.acct_no AS VARCHAR)
            WHERE l.txn_ref IS NOT NULL AND LENGTH(l.txn_ref) = 12 AND regexp_matches(l.txn_ref, '^[0-9]{{12}}$')
              AND l.dr_cr IN ('C', 'D')
        """,
        "d2d_all": f"""
            WITH raw_d AS (
                SELECT COALESCE(TRY_STRPTIME(trn_dt, '%d-%m-%Y'), TRY_STRPTIME(trn_dt, '%d/%m/%y'), TRY_CAST(trn_dt AS DATE)) AS dt,
                       regexp_extract(COALESCE(mov_desc, ''), '([0-9]{{12}})', 1) AS rrn,
                       CAST(acno AS VARCHAR) AS acno,
                       CASE WHEN debit_amt > 0 THEN 0 ELSE 1 END::TINYINT AS dc,
                       GREATEST(COALESCE(debit_amt, 0), COALESCE(credit_amt, 0))::FLOAT AS amt,
                       CASE WHEN mov_desc LIKE 'UPI/%' THEN 0 ELSE 1 END::TINYINT AS is_in
                FROM read_parquet('{d2d_l}/*.parquet')
            )
            SELECT {QTR_SQL("r.dt")} AS qtr_id,
                   date_diff('day', DATE '2024-04-01', r.dt)::SMALLINT AS day_off,
                   r.rrn, a.acct_idx::INT32 AS acct_idx, r.dc, r.amt, r.is_in
            FROM raw_d r
            JOIN read_parquet('{acct_map_p}') a
              ON a.bank_id = 'BNK_0D317PCJEW' AND a.native_acct_no = r.acno
            WHERE LENGTH(r.rrn) = 12 AND r.dt IS NOT NULL
        """,
        "d2e_dr": f"""
            WITH raw_e AS (
                SELECT COALESCE(TRY_CAST(txn_dt_str AS DATE), CAST(TRY_STRPTIME(SUBSTR(txn_dt_str, 1, 9), '%d-%b-%y') AS DATE)) AS dt,
                       rrn::VARCHAR AS rrn,
                       CAST(dr_account AS VARCHAR) AS dr_a,
                       TRY_CAST(txn_amount_str AS FLOAT) AS amt,
                       CASE WHEN COALESCE(channel, 'UPI') != 'UPI' THEN 1 ELSE 0 END::TINYINT AS is_in
                FROM read_parquet('{d2e_h}/*.parquet')
                WHERE status = 'SUCCESS' AND rrn IS NOT NULL AND LENGTH(rrn) = 12 AND dr_account NOT LIKE 'XX%'
            )
            SELECT {QTR_SQL("r.dt")} AS qtr_id,
                   date_diff('day', DATE '2024-04-01', r.dt)::SMALLINT AS day_off,
                   r.rrn, a.acct_idx::INT32 AS acct_idx, 0::TINYINT AS dc, r.amt, r.is_in
            FROM raw_e r JOIN read_parquet('{acct_map_p}') a ON a.bank_id='BNK_1DKTCR5W5B' AND a.native_acct_no = r.dr_a
            WHERE r.dt IS NOT NULL
        """,
        "d2e_cr": f"""
            WITH raw_e AS (
                SELECT COALESCE(TRY_CAST(txn_dt_str AS DATE), CAST(TRY_STRPTIME(SUBSTR(txn_dt_str, 1, 9), '%d-%b-%y') AS DATE)) AS dt,
                       rrn::VARCHAR AS rrn,
                       CAST(cr_account AS VARCHAR) AS cr_a,
                       TRY_CAST(txn_amount_str AS FLOAT) AS amt,
                       CASE WHEN COALESCE(channel, 'UPI') != 'UPI' THEN 1 ELSE 0 END::TINYINT AS is_in
                FROM read_parquet('{d2e_h}/*.parquet')
                WHERE status = 'SUCCESS' AND rrn IS NOT NULL AND LENGTH(rrn) = 12 AND cr_account NOT LIKE 'XX%'
            )
            SELECT {QTR_SQL("r.dt")} AS qtr_id,
                   date_diff('day', DATE '2024-04-01', r.dt)::SMALLINT AS day_off,
                   r.rrn, a.acct_idx::INT32 AS acct_idx, 1::TINYINT AS dc, r.amt, r.is_in
            FROM raw_e r JOIN read_parquet('{acct_map_p}') a ON a.bank_id='BNK_1DKTCR5W5B' AND a.native_acct_no = r.cr_a
            WHERE r.dt IS NOT NULL
        """,
    }

    leg_files = []
    for tag, sq in bank_sqls.items():
        lp = TMP / f"v4legs_{tag}.parquet"
        leg_files.append(lp)
        if lp.exists():
            print(f"  [v4-1B {tag}] cached", flush=True)
            continue
        bt = time.time()
        con.execute(f"COPY (SELECT * FROM ({sq}) WHERE qtr_id BETWEEN 1 AND 8) TO '{posix(lp)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{posix(lp)}')").fetchone()[0]
        print(f"  [v4-1B {tag}] extracted {n:,} exact CR/DR RRN legs ({time.time()-bt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    # Resolve per-quarter 100% EXACT directed transfers (dc=0 -> dc=1 on exact 12-digit rrn!)
    all_legs = posix(TMP / "v4legs_*.parquet")
    for q in range(1, 9):
        tx_p = OUT / f"v4_rrn_txns_q{q}.parquet"
        ed_p = OUT / f"v4_rrn_edges_q{q}.parquet"
        if tx_p.exists() and ed_p.exists():
            print(f"  [v4-1B Q{q}] cached", flush=True)
            continue
        qt = time.time()
        con.execute(
            f"""
            COPY (
                WITH ql AS (
                    SELECT day_off, rrn, acct_idx, dc, amt, is_in
                    FROM read_parquet('{all_legs}') WHERE qtr_id = {q}
                ),
                d_leg AS (
                    SELECT rrn, acct_idx AS src_idx, MIN(day_off)::SMALLINT AS day_off,
                           MAX(amt)::FLOAT AS amt, MAX(is_in)::TINYINT AS is_in
                    FROM ql WHERE dc = 0 GROUP BY 1, 2
                ),
                c_leg AS (
                    SELECT rrn, acct_idx AS dst_idx, MAX(is_in)::TINYINT AS is_in
                    FROM ql WHERE dc = 1 GROUP BY 1, 2
                )
                SELECT d.src_idx, c.dst_idx, d.day_off, d.amt, GREATEST(d.is_in, c.is_in)::TINYINT AS is_in
                FROM d_leg d JOIN c_leg c ON d.rrn = c.rrn AND d.src_idx != c.dst_idx
            ) TO '{posix(tx_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.execute(
            f"""
            COPY (
                SELECT src_idx, dst_idx,
                       COUNT(*)::INT32 AS n_txns,
                       SUM(amt)::FLOAT AS amt,
                       SUM(CASE WHEN is_in = 1 THEN amt ELSE 0.0 END)::FLOAT AS in_amt,
                       SUM(CASE WHEN is_in = 1 THEN 1 ELSE 0 END)::INT32 AS in_cnt
                FROM read_parquet('{posix(tx_p)}')
                GROUP BY 1, 2
            ) TO '{posix(ed_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        ntx = con.execute(f"SELECT COUNT(*) FROM read_parquet('{posix(tx_p)}')").fetchone()[0]
        ned = con.execute(f"SELECT COUNT(*) FROM read_parquet('{posix(ed_p)}')").fetchone()[0]
        print(f"  [v4-1B Q{q}] resolved {ntx:,} exact directed txns -> {ned:,} unique edges ({tx_p.stat().st_size/1e6:.1f} MB, {time.time()-qt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    # Clean up large temporary leg files immediately to keep disk > 8 GiB!
    for lp in leg_files:
        lp.unlink(missing_ok=True)
    print(f"[v4-1B DONE] Complete 5-bank all-channel directed RRN graph built in {(time.time()-t0)/60:.1f} min", flush=True)


def build_1c_v4_rrn_graph_features(con, acct_map_df: pd.DataFrame, d2b_crdr_p: Path) -> None:
    """1C: Compute HITS Hub/Authority, All-Channel Directed RRN Topology, IMPS/NEFT flows, and Temporal Same/Next-Day Chains."""
    if all((OUT / f"v4_p1_feats_q{q}.parquet").exists() for q in range(1, 9)):
        print("[v4-1C] All 8 v4_p1_feats_q*.parquet already cached.", flush=True)
        return

    t0 = time.time()
    n_accts = len(acct_map_df)
    acct_ids = acct_map_df["account_id"].values
    acct_idx_s = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_ids)
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")

    for q in range(1, 9):
        out_q = OUT / f"v4_p1_feats_q{q}.parquet"
        if out_q.exists():
            print(f"  [v4-1C Q{q}] cached", flush=True)
            continue
        qt = time.time()

        # Load per-account behavioral PT + NEW Meridian exact CR->DR rapid-1h for neighbor propagation!
        beh = con.execute(
            f"""
            SELECT c.account_id,
                   (c.day_passthrough_amt / (c.cr_amt + 1.0))::FLOAT AS pt,
                   CASE WHEN c.bank_id = 'BNK_39NSYXAQ6V'
                        THEN COALESCE(d.d2b_true_r1h_cnt, 0) / (c.txn_cnt + 1.0)
                        ELSE c.rapid_cr_dr_1h_cnt / (c.txn_cnt + 1.0) END::FLOAT AS r1h_r
            FROM read_parquet('{qp_p}/*.parquet') c
            LEFT JOIN read_parquet('{posix(V3_OUT / "acct_idx_map.parquet")}') a ON c.account_id = a.account_id
            LEFT JOIN (SELECT acct_idx, d2b_true_r1h_cnt FROM read_parquet('{posix(d2b_crdr_p)}') WHERE qtr_id = {q}) d
              ON a.acct_idx = d.acct_idx
            WHERE c.qtr_id = {q}
            """
        ).df()
        pt_v = np.zeros(n_accts, dtype=np.float32)
        fpk_v = np.zeros(n_accts, dtype=np.float32)
        bi = beh["account_id"].map(acct_idx_s).dropna()
        bri = bi.values.astype(np.int32)
        pt_v[bri] = np.nan_to_num(beh.loc[bi.index, "pt"].values, nan=0.0)
        fpk_v[bri] = pt_v[bri] * np.nan_to_num(beh.loc[bi.index, "r1h_r"].values, nan=0.0)
        hipt_v = (pt_v >= 0.35).astype(np.float32)
        del beh, bi

        # Directed all-channel edges
        ed = pd.read_parquet(OUT / f"v4_rrn_edges_q{q}.parquet")
        src = ed["src_idx"].values.astype(np.int32)
        dst = ed["dst_idx"].values.astype(np.int32)
        amt = np.clip(ed["amt"].values.astype(np.float32), 0.0, 1e11)
        in_amt = np.clip(ed["in_amt"].values.astype(np.float32), 0.0, 1e11)
        in_cnt = ed["in_cnt"].values.astype(np.float32)
        ntx = ed["n_txns"].values.astype(np.float32)
        del ed

        G_in_bin = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(n_accts, n_accts))
        G_out_bin = G_in_bin.T.tocsr()
        G_in_amt = sparse.csr_matrix((amt, (dst, src)), shape=(n_accts, n_accts))
        G_out_amt = G_in_amt.T.tocsr()

        v4_in_deg = np.asarray(G_in_bin.sum(axis=1)).ravel().astype(np.float32)
        v4_out_deg = np.asarray(G_out_bin.sum(axis=1)).ravel().astype(np.float32)
        v4_in_amt_tot = np.asarray(G_in_amt.sum(axis=1)).ravel().astype(np.float32)
        v4_out_amt_tot = np.asarray(G_out_amt.sum(axis=1)).ravel().astype(np.float32)

        # IMPS/NEFT specific directed degree & amount (high-value layering channel!)
        v4_in_imps_amt = np.bincount(dst, weights=in_amt, minlength=n_accts).astype(np.float32)
        v4_out_imps_amt = np.bincount(src, weights=in_amt, minlength=n_accts).astype(np.float32)
        v4_in_imps_deg = np.bincount(dst, weights=(in_cnt > 0).astype(np.float32), minlength=n_accts).astype(np.float32)
        v4_out_imps_deg = np.bincount(src, weights=(in_cnt > 0).astype(np.float32), minlength=n_accts).astype(np.float32)

        # Directed HITS (Hub & Authority scores, 6 power iterations — pure structural collector vs distributor!)
        hub = np.ones(n_accts, dtype=np.float32)
        auth = np.ones(n_accts, dtype=np.float32)
        G_w = sparse.csr_matrix((np.log1p(amt), (src, dst)), shape=(n_accts, n_accts))
        G_wT = G_w.T.tocsr()
        for _ in range(6):
            auth = G_wT.dot(hub)
            auth /= (np.linalg.norm(auth) + 1e-8)
            hub = G_w.dot(auth)
            hub /= (np.linalg.norm(hub) + 1e-8)
        hits_auth = np.log1p(auth * 1e4).astype(np.float32)
        hits_hub = np.log1p(hub * 1e4).astype(np.float32)
        del G_w, G_wT

        # Directed PageRank on log-amount graph
        rs_out = np.asarray(G_out_bin.sum(axis=1)).ravel()
        inv_o = np.where(rs_out > 0, 1.0 / rs_out, 0.0).astype(np.float32)
        P_t = (sparse.diags(inv_o) @ G_out_bin).T.tocsr()
        pr = np.full(n_accts, 1.0 / n_accts, dtype=np.float32)
        for _ in range(8):
            pr = 0.15 / n_accts + 0.85 * P_t.dot(pr)
        v4_dir_pr = (pr * n_accts).astype(np.float32)
        del P_t

        def smax(idx_a, val_a):
            o = np.zeros(n_accts, dtype=np.float32)
            np.maximum.at(o, idx_a, val_a)
            return o

        # Upgraded all-channel high-PT / FPK neighbor stats (now WITH Meridian CR->DR + IMPS/NEFT!)
        v4_in_hipt_cnt = G_in_bin.dot(hipt_v).astype(np.float32)
        v4_out_hipt_cnt = G_out_bin.dot(hipt_v).astype(np.float32)
        v4_in_hipt_amt_sh = (G_in_amt.dot(hipt_v) / (v4_in_amt_tot + 1.0)).astype(np.float32)
        v4_out_hipt_amt_sh = (G_out_amt.dot(hipt_v) / (v4_out_amt_tot + 1.0)).astype(np.float32)
        v4_in_max_pt = smax(dst, pt_v[src])
        v4_out_max_pt = smax(src, pt_v[dst])
        v4_in_max_fpk = smax(dst, fpk_v[src])
        v4_out_max_fpk = smax(src, fpk_v[dst])
        v4_in_wmean_pt = (G_in_amt.dot(pt_v) / (v4_in_amt_tot + 1.0)).astype(np.float32)
        v4_out_wmean_pt = (G_out_amt.dot(pt_v) / (v4_out_amt_tot + 1.0)).astype(np.float32)
        v4_recip_cnt = np.asarray(G_in_bin.multiply(G_out_bin).sum(axis=1)).ravel().astype(np.float32)

        # Temporal same-day / next-day cross-bank RRN relay volume (received on day d & forwarded via RRN on day d or d+1!)
        relay = con.execute(
            f"""
            WITH t AS (SELECT src_idx, dst_idx, day_off, amt FROM read_parquet('{posix(OUT / f"v4_rrn_txns_q{q}.parquet")}')),
                 in_d AS (SELECT dst_idx AS acct_idx, day_off, SUM(amt)::FLOAT AS in_a, COUNT(*)::FLOAT AS in_c FROM t GROUP BY 1, 2),
                 out_d AS (SELECT src_idx AS acct_idx, day_off, SUM(amt)::FLOAT AS out_a, COUNT(*)::FLOAT AS out_c FROM t GROUP BY 1, 2),
                 j AS (
                     SELECT i.acct_idx, i.day_off, i.in_a,
                            COALESCE(o0.out_a, 0.0) + COALESCE(o1.out_a, 0.0) AS out_2d_a
                     FROM in_d i
                     LEFT JOIN out_d o0 ON i.acct_idx = o0.acct_idx AND i.day_off = o0.day_off
                     LEFT JOIN out_d o1 ON i.acct_idx = o1.acct_idx AND i.day_off + 1 = o1.day_off
                 )
            SELECT acct_idx,
                   SUM(LEAST(in_a, out_2d_a))::FLOAT AS relay_amt,
                   SUM(CASE WHEN out_2d_a >= 0.7 * in_a AND in_a >= 1000 THEN 1 ELSE 0 END)::FLOAT AS relay_days,
                   MAX(LEAST(in_a, out_2d_a))::FLOAT AS max_relay_amt
            FROM j GROUP BY 1
            """
        ).df()
        v4_relay_amt = np.zeros(n_accts, dtype=np.float32)
        v4_relay_days = np.zeros(n_accts, dtype=np.float32)
        v4_max_relay = np.zeros(n_accts, dtype=np.float32)
        if len(relay):
            ri = relay["acct_idx"].values.astype(np.int32)
            v4_relay_amt[ri] = np.nan_to_num(relay["relay_amt"].values, nan=0.0)
            v4_relay_days[ri] = np.nan_to_num(relay["relay_days"].values, nan=0.0)
            v4_max_relay[ri] = np.nan_to_num(relay["max_relay_amt"].values, nan=0.0)
        del relay

        df_g = pd.DataFrame({
            "acct_idx": np.arange(n_accts, dtype=np.int32),
            "account_id": acct_ids,
            "v4_rrn_in_deg": v4_in_deg,
            "v4_rrn_out_deg": v4_out_deg,
            "v4_rrn_in_amt_log": np.log1p(v4_in_amt_tot).astype(np.float32),
            "v4_rrn_out_amt_log": np.log1p(v4_out_amt_tot).astype(np.float32),
            "v4_rrn_sym": (1.0 - np.abs(v4_in_amt_tot - v4_out_amt_tot) / (v4_in_amt_tot + v4_out_amt_tot + 1.0)).astype(np.float32),
            "v4_rrn_in_imps_amt_log": np.log1p(v4_in_imps_amt).astype(np.float32),
            "v4_rrn_out_imps_amt_log": np.log1p(v4_out_imps_amt).astype(np.float32),
            "v4_rrn_in_imps_deg": v4_in_imps_deg,
            "v4_rrn_out_imps_deg": v4_out_imps_deg,
            "v4_rrn_hits_auth": hits_auth,
            "v4_rrn_hits_hub": hits_hub,
            "v4_rrn_hits_prod": (hits_auth * hits_hub).astype(np.float32),
            "v4_rrn_dir_pr": v4_dir_pr,
            "v4_rrn_in_hipt_cnt": v4_in_hipt_cnt,
            "v4_rrn_out_hipt_cnt": v4_out_hipt_cnt,
            "v4_rrn_in_hipt_amt_sh": v4_in_hipt_amt_sh,
            "v4_rrn_out_hipt_amt_sh": v4_out_hipt_amt_sh,
            "v4_rrn_in_max_pt": v4_in_max_pt,
            "v4_rrn_out_max_pt": v4_out_max_pt,
            "v4_rrn_in_max_fpk": v4_in_max_fpk,
            "v4_rrn_out_max_fpk": v4_out_max_fpk,
            "v4_rrn_in_wmean_pt": v4_in_wmean_pt,
            "v4_rrn_out_wmean_pt": v4_out_wmean_pt,
            "v4_rrn_chain_pt": (v4_in_max_pt * v4_out_max_pt).astype(np.float32),
            "v4_rrn_recip_cnt": v4_recip_cnt,
            "v4_rrn_relay_2d_amt_log": np.log1p(v4_relay_amt).astype(np.float32),
            "v4_rrn_relay_2d_ratio": (v4_relay_amt / (v4_in_amt_tot + 1.0)).astype(np.float32),
            "v4_rrn_relay_2d_days": v4_relay_days,
            "v4_rrn_max_relay_amt_log": np.log1p(v4_max_relay).astype(np.float32),
        })

        # Merge Meridian exact CR->DR features directly onto df_g for quarter q!
        con.register("tmp_v4g", df_g)
        con.execute(
            f"""
            COPY (
                SELECT g.* EXCLUDE (acct_idx),
                       d.* EXCLUDE (acct_idx, qtr_id)
                FROM tmp_v4g g
                LEFT JOIN (SELECT * FROM read_parquet('{posix(d2b_crdr_p)}') WHERE qtr_id = {q}) d
                  ON g.acct_idx = d.acct_idx
                ORDER BY g.acct_idx
            ) TO '{posix(out_q)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.unregister("tmp_v4g")
        del df_g, G_in_bin, G_out_bin, G_in_amt, G_out_amt, src, dst, amt, in_amt, in_cnt, ntx
        gc.collect()
        ncols = len(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{posix(out_q)}')").fetchall()) - 1
        print(f"  [v4-1C Q{q}] saved {ncols} Meridian-CRDR + All-Channel RRN/HITS/Relay features ({time.time()-qt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    print(f"[v4-1C DONE] All 8 v4 Phase 1 feature tables saved in {(time.time()-t0)/60:.1f} min", flush=True)


def main():
    t0 = time.time()
    print("=== v4 PHASE 1: MERIDIAN 100% CR->DR RESCUE + ALL-CHANNEL 5-BANK DIRECTED RRN GRAPH ===", flush=True)
    check_resources("v4_p1_start", min_disk_gib=3.0)

    acct_map_p = V3_OUT / "acct_idx_map.parquet"
    acct_map_df = pd.read_parquet(acct_map_p)

    con = make_duckdb(memory_limit="6GB", threads=2)
    con.execute("SET preserve_insertion_order=false")
    try:
        d2b_p = build_1a_meridian_exact_crdr(con, posix(acct_map_p))
        build_1b_all_channel_5bank_rrn(con, posix(acct_map_p))
        build_1c_v4_rrn_graph_features(con, acct_map_df, d2b_p)
    finally:
        con.close()
        clean_duckdb_tmp()

    res = check_resources("v4_p1_done", min_disk_gib=2.0)
    print(f"=== v4 PHASE 1 COMPLETE in {(time.time()-t0)/60:.1f} min | free_disk={res['free_disk_gib']:.2f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
