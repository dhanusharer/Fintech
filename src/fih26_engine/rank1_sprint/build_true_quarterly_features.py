"""
Phase 2: True Per-Quarter (Q1..Q8) Feature Fabric — ZERO Half-Block (H4) Contamination!
  2A. Meridian Bank (BNK_39NSYXAQ6V) Full D2B Rescue: per-quarter upi_txn exact second-level
      turnaround/gaps/off-hours + daily_balance exact EOD drain/range/volatility.
  2B. Bank-Native Per-Quarter Signals for D2A, D2C (Unnati), D2D (Deccan), D2E (Swift).
  2C. Multi-Day (3-day / 7-day) Rolling Pass-Through & Same/Next-Day Cash-Out / ATM Drain (all 5 banks).
  2D. True Per-Quarter D3 Telemetry + Shared-IP Graph + Outbound D3/network (strictly causal negative_registry,
      S5 suspect_registry scam VPAs, payee_daily_payers, new VPAs) — replaces ALL contaminated H4 tables!
  2E. Full Causal D4 Lending, Fixed Deposit, Mandate & OD/CC FP-Killers (eliminates top-3k FD/mandate FPs!).

Outputs:
  - features/fih26/rank1_sprint/true_q_feats_q{1..8}.parquet  (compact float32, ~95 cols/qtr)
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.fih26_engine.config import (
    D1_ROOT, D2A_ROOT, D2B_ROOT, D2C_ROOT, D2D_ROOT, D2E_ROOT,
    D3_ROOT, D4_ROOT, S5_ROOT, FEATURES_DIR,
    check_resources, clean_duckdb_tmp, make_duckdb, posix,
)

OUT = FEATURES_DIR / "rank1_sprint"
SUB = OUT / "_sub_p2"
OUT.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)

Q_META = {
    1: (0, 2, "2024-04-01", "2024-06-30"),
    2: (3, 5, "2024-07-01", "2024-09-30"),
    3: (6, 8, "2024-10-01", "2024-12-31"),
    4: (9, 11, "2025-01-01", "2025-03-31"),
    5: (12, 14, "2025-04-01", "2025-06-30"),
    6: (15, 17, "2025-07-01", "2025-09-30"),
    7: (18, 20, "2025-10-01", "2025-12-31"),
    8: (21, 23, "2026-01-01", "2026-03-31"),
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


def build_2a_meridian_d2b_rescue(con, acct_map_p: str) -> tuple[Path, Path]:
    """2A: Full per-quarter D2B upi_txn exact timestamps + daily_balance EOD drain for Meridian Bank."""
    p_upi = SUB / "d2b_upi_qtr.parquet"
    p_bal = SUB / "d2b_bal_qtr.parquet"
    d2b = D2B_ROOT / "raw_export"

    if not p_upi.exists():
        t0 = time.time()
        parts_u = []
        for q in range(1, 9):
            _, _, d_s, d_e = Q_META[q]
            qp = SUB / f"d2b_upi_q{q}.parquet"
            parts_u.append(qp)
            if qp.exists():
                continue
            con.execute(
                f"""
                COPY (
                    WITH u AS (
                        SELECT a.acct_idx,
                               u.txn_time,
                               CAST(u.txn_time AS DATE) AS dt,
                               u.amount::FLOAT AS amt,
                               u.vpa, u.cp_ifsc,
                               epoch(u.txn_time) - epoch(LAG(u.txn_time) OVER (PARTITION BY a.acct_idx ORDER BY u.txn_time)) AS gap_s
                        FROM read_parquet('{posix(d2b / "upi_txn")}/*.parquet') u
                        JOIN read_parquet('{acct_map_p}') a
                          ON a.bank_id = 'BNK_39NSYXAQ6V' AND a.native_acct_no = CAST(u.account_number AS VARCHAR)
                        WHERE CAST(u.txn_time AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                    ),
                    day_agg AS (
                        SELECT acct_idx, dt, COUNT(*) AS d_cnt, SUM(amt) AS d_amt
                        FROM u GROUP BY 1, 2
                    ),
                    day_peak AS (
                        SELECT acct_idx,
                               MAX(d_cnt)::FLOAT AS d2b_upi_max_day_cnt,
                               MAX(d_amt)::FLOAT AS d2b_upi_max_day_amt,
                               SUM(CASE WHEN d_cnt >= 5 THEN 1 ELSE 0 END)::FLOAT AS d2b_upi_burst_days
                        FROM day_agg GROUP BY 1
                    ),
                    q_agg AS (
                        SELECT acct_idx,
                               COUNT(*)::FLOAT AS d2b_upi_cnt,
                               LN(1.0 + GREATEST(SUM(amt), 0.0))::FLOAT AS d2b_upi_amt_log,
                               SUM(amt)::FLOAT AS _sum_amt,
                               COUNT(DISTINCT vpa)::FLOAT AS d2b_upi_uniq_vpa,
                               COUNT(DISTINCT NULLIF(cp_ifsc, ''))::FLOAT AS d2b_upi_uniq_ifsc,
                               AVG(CASE WHEN EXTRACT(HOUR FROM txn_time) < 6 OR EXTRACT(HOUR FROM txn_time) >= 22 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2b_upi_offhours_ratio,
                               MIN(CASE WHEN gap_s >= 0 THEN gap_s END)::FLOAT AS d2b_upi_min_gap_s,
                               QUANTILE_CONT(CASE WHEN gap_s >= 0 THEN gap_s END, 0.10)::FLOAT AS d2b_upi_p10_gap_s,
                               MEDIAN(CASE WHEN gap_s >= 0 THEN gap_s END)::FLOAT AS d2b_upi_med_gap_s,
                               SUM(CASE WHEN gap_s >= 0 AND gap_s <= 900 THEN 1 ELSE 0 END)::FLOAT AS d2b_upi_rapid_15m_cnt,
                               SUM(CASE WHEN gap_s >= 0 AND gap_s <= 3600 THEN 1 ELSE 0 END)::FLOAT AS d2b_upi_rapid_1h_cnt,
                               SUM(CASE WHEN gap_s >= 0 AND gap_s <= 21600 THEN 1 ELSE 0 END)::FLOAT AS d2b_upi_rapid_6h_cnt,
                               SUM(CASE WHEN gap_s >= 0 AND gap_s <= 3600 THEN amt ELSE 0.0 END)::FLOAT AS _r1h_amt
                        FROM u GROUP BY 1
                    )
                    SELECT q.acct_idx, {q}::TINYINT AS qtr_id,
                           q.d2b_upi_cnt, q.d2b_upi_amt_log, q.d2b_upi_uniq_vpa, q.d2b_upi_uniq_ifsc,
                           q.d2b_upi_offhours_ratio, q.d2b_upi_min_gap_s, q.d2b_upi_p10_gap_s, q.d2b_upi_med_gap_s,
                           q.d2b_upi_rapid_15m_cnt, q.d2b_upi_rapid_1h_cnt, q.d2b_upi_rapid_6h_cnt,
                           (q._r1h_amt / (q._sum_amt + 1.0))::FLOAT AS d2b_upi_rapid_1h_amt_share,
                           COALESCE(p.d2b_upi_max_day_cnt, 0)::FLOAT AS d2b_upi_max_day_cnt,
                           (COALESCE(p.d2b_upi_max_day_amt, 0) / (q._sum_amt + 1.0))::FLOAT AS d2b_upi_max_day_amt_share,
                           COALESCE(p.d2b_upi_burst_days, 0)::FLOAT AS d2b_upi_burst_days
                    FROM q_agg q
                    LEFT JOIN day_peak p ON q.acct_idx = p.acct_idx
                ) TO '{posix(qp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            clean_duckdb_tmp()
        con.execute(f"COPY (SELECT * FROM read_parquet('{posix(SUB)}/d2b_upi_q*.parquet')) TO '{posix(p_upi)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for qp in parts_u:
            qp.unlink(missing_ok=True)
        print(f"[2A-upi] Meridian D2B per-quarter timestamps & gaps built ({time.time()-t0:.1f}s)", flush=True)
        clean_duckdb_tmp()

    if not p_bal.exists():
        t0 = time.time()
        parts_b = []
        for q in range(1, 9):
            _, _, d_s, d_e = Q_META[q]
            qp = SUB / f"d2b_bal_q{q}.parquet"
            parts_b.append(qp)
            if qp.exists():
                continue
            con.execute(
                f"""
                COPY (
                    WITH b AS (
                        SELECT a.acct_idx,
                               d.eod_balance::FLOAT AS bal,
                               (LAG(d.eod_balance) OVER (PARTITION BY a.acct_idx ORDER BY d.balance_date) - d.eod_balance)::FLOAT AS drop_1d
                        FROM read_parquet('{posix(d2b / "daily_balance")}/*.parquet') d
                        JOIN read_parquet('{acct_map_p}') a
                          ON a.bank_id = 'BNK_39NSYXAQ6V' AND a.native_acct_no = CAST(d.account_number AS VARCHAR)
                        WHERE CAST(d.balance_date AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                    )
                    SELECT acct_idx, {q}::TINYINT AS qtr_id,
                           AVG(bal)::FLOAT AS d2b_eod_mean,
                           COALESCE(STDDEV(bal), 0.0)::FLOAT AS d2b_eod_std,
                           MIN(bal)::FLOAT AS d2b_eod_min,
                           MAX(bal)::FLOAT AS d2b_eod_max,
                           QUANTILE_CONT(bal, 0.10)::FLOAT AS d2b_eod_p10,
                           MEDIAN(bal)::FLOAT AS d2b_eod_p50,
                           LN(1.0 + GREATEST(MAX(bal) - MIN(bal), 0.0))::FLOAT AS d2b_eod_range_log,
                           AVG(CASE WHEN bal < 500 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2b_eod_lt500_ratio,
                           AVG(CASE WHEN bal < 100 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2b_eod_lt100_ratio,
                           ((MAX(bal) - QUANTILE_CONT(bal, 0.10)) / (GREATEST(MAX(bal), 0.0) + 1.0))::FLOAT AS d2b_eod_drain_ratio,
                           LN(1.0 + GREATEST(MAX(COALESCE(drop_1d, 0.0)), 0.0))::FLOAT AS d2b_eod_max_1d_drop_log,
                           (COALESCE(STDDEV(bal), 0.0) / (ABS(AVG(bal)) + 1.0))::FLOAT AS d2b_eod_cv
                    FROM b GROUP BY 1
                ) TO '{posix(qp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            clean_duckdb_tmp()
        con.execute(f"COPY (SELECT * FROM read_parquet('{posix(SUB)}/d2b_bal_q*.parquet')) TO '{posix(p_bal)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for qp in parts_b:
            qp.unlink(missing_ok=True)
        print(f"[2A-bal] Meridian D2B per-quarter EOD balance features built ({time.time()-t0:.1f}s)", flush=True)
        clean_duckdb_tmp()

    return p_upi, p_bal


def build_2b_bank_native_d2_quarterly(con, acct_map_p: str) -> Path:
    """2B: Per-quarter native signals from D2A, D2C (Unnati), D2D (Deccan), D2E (Swift)."""
    out_p = SUB / "d2_native_qtr.parquet"
    if out_p.exists():
        print("[2B] d2_native_qtr.parquet already cached.", flush=True)
        return out_p

    t0 = time.time()
    d2a = posix(D2A_ROOT / "raw_export" / "upi_switch_log")
    d2c = posix(D2C_ROOT / "raw_export" / "ledger")
    d2d = posix(D2D_ROOT / "raw_export" / "ledger")
    d2e = posix(D2E_ROOT / "raw_export" / "hub_log")

    bank_sqls = {
        "a": f"""
            SELECT a.acct_idx, {QTR_SQL("CAST(u.txn_ts AS DATE)")} AS qtr_id,
                   AVG(CASE WHEN u.resp_code != '00' THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_fail_or_sms_ratio,
                   APPROX_COUNT_DISTINCT(NULLIF(u.cp_ifsc, ''))::FLOAT AS d2_q_uniq_ifsc_or_code,
                   APPROX_COUNT_DISTINCT(COALESCE(NULLIF(u.payee_vpa,''), NULLIF(u.payer_vpa,'')))::FLOAT AS d2_q_uniq_vpa_or_lit,
                   AVG(CASE WHEN u.mcc IS NULL OR u.mcc = '' OR u.mcc = '0000' THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_p2p_or_cash_share,
                   AVG(CASE WHEN EXTRACT(HOUR FROM u.txn_ts) < 6 OR EXTRACT(HOUR FROM u.txn_ts) >= 22 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_offhours_ratio
            FROM read_parquet('{d2a}/*.parquet') u
            JOIN read_parquet('{acct_map_p}') a
              ON a.bank_id = 'BNK_1HVW7FN4W8' AND a.native_acct_no = CAST(u.acct_no AS VARCHAR)
            GROUP BY 1, 2
        """,
        "c": f"""
            SELECT a.acct_idx, {QTR_SQL("CAST(l.txn_date AS DATE)")} AS qtr_id,
                   AVG(CASE WHEN l.txn_literal IN ('FTC','FTD') THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_fail_or_sms_ratio,
                   APPROX_COUNT_DISTINCT(l.txn_mnemonic)::FLOAT AS d2_q_uniq_ifsc_or_code,
                   APPROX_COUNT_DISTINCT(l.txn_literal)::FLOAT AS d2_q_uniq_vpa_or_lit,
                   AVG(CASE WHEN l.txn_literal = 'ATW' OR l.txn_desc LIKE '%CASH%' THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_p2p_or_cash_share,
                   AVG(CASE WHEN TRY_CAST(SUBSTR(l.txn_time, 1, 2) AS INT) < 6 OR TRY_CAST(SUBSTR(l.txn_time, 1, 2) AS INT) >= 22 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_offhours_ratio
            FROM read_parquet('{d2c}/*.parquet') l
            JOIN read_parquet('{acct_map_p}') a
              ON a.bank_id = 'BNK_3KC40AK69X' AND a.native_acct_no = CAST(l.acct_no AS VARCHAR)
            GROUP BY 1, 2
        """,
        "d": f"""
            WITH qd_raw AS (
                SELECT a.acct_idx,
                       COALESCE(TRY_STRPTIME(l.trn_dt, '%d-%m-%Y'), TRY_STRPTIME(l.trn_dt, '%d/%m/%y'), TRY_CAST(l.trn_dt AS DATE)) AS dt,
                       l.sms_flag, l.tran_code, l.tran_type, l.mov_desc, l.post_time
                FROM read_parquet('{d2d}/*.parquet') l
                JOIN read_parquet('{acct_map_p}') a
                  ON a.bank_id = 'BNK_0D317PCJEW' AND a.native_acct_no = CAST(l.acno AS VARCHAR)
            )
            SELECT acct_idx, {QTR_SQL("dt")} AS qtr_id,
                   AVG(COALESCE(sms_flag, 0))::FLOAT AS d2_q_fail_or_sms_ratio,
                   APPROX_COUNT_DISTINCT(tran_code)::FLOAT AS d2_q_uniq_ifsc_or_code,
                   APPROX_COUNT_DISTINCT(tran_type)::FLOAT AS d2_q_uniq_vpa_or_lit,
                   AVG(CASE WHEN mov_desc LIKE '%CASH%' OR tran_code = 206 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_p2p_or_cash_share,
                   AVG(CASE WHEN (post_time / 10000) < 6 OR (post_time / 10000) >= 22 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_offhours_ratio
            FROM qd_raw WHERE dt IS NOT NULL
            GROUP BY 1, 2
        """,
        "e": f"""
            WITH qe_raw AS (
                SELECT COALESCE(TRY_CAST(txn_dt_str AS DATE), CAST(TRY_STRPTIME(SUBSTR(txn_dt_str, 1, 9), '%d-%b-%y') AS DATE)) AS dt,
                       CAST(dr_account AS VARCHAR) AS dr_a, CAST(cr_account AS VARCHAR) AS cr_a,
                       dr_vpa, cr_vpa, use_case, status, COALESCE(refund_amt, 0.0) AS ref_amt
                FROM read_parquet('{d2e}/*.parquet')
            ),
            qe_legs AS (
                SELECT a.acct_idx, r.dt, r.status, r.use_case, r.cr_vpa AS cp_vpa, r.ref_amt
                FROM qe_raw r JOIN read_parquet('{acct_map_p}') a ON a.bank_id='BNK_1DKTCR5W5B' AND a.native_acct_no = r.dr_a
                WHERE r.dt IS NOT NULL AND r.dr_a NOT LIKE 'XX%'
                UNION ALL
                SELECT a.acct_idx, r.dt, r.status, r.use_case, r.dr_vpa AS cp_vpa, r.ref_amt
                FROM qe_raw r JOIN read_parquet('{acct_map_p}') a ON a.bank_id='BNK_1DKTCR5W5B' AND a.native_acct_no = r.cr_a
                WHERE r.dt IS NOT NULL AND r.cr_a NOT LIKE 'XX%'
            )
            SELECT acct_idx, {QTR_SQL("dt")} AS qtr_id,
                   AVG(CASE WHEN status != 'SUCCESS' OR ref_amt > 0 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_fail_or_sms_ratio,
                   APPROX_COUNT_DISTINCT(use_case)::FLOAT AS d2_q_uniq_ifsc_or_code,
                   APPROX_COUNT_DISTINCT(NULLIF(cp_vpa, ''))::FLOAT AS d2_q_uniq_vpa_or_lit,
                   AVG(CASE WHEN use_case = 'P2P' THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_p2p_or_cash_share,
                   0.0::FLOAT AS d2_q_offhours_ratio
            FROM qe_legs GROUP BY 1, 2
        """,
    }
    b_parts = []
    for k, sq in bank_sqls.items():
        if k == "e":
            continue
        bp = SUB / f"d2nat_{k}.parquet"
        b_parts.append(bp)
        if not bp.exists():
            bt = time.time()
            con.execute(f"COPY (SELECT * FROM ({sq}) WHERE qtr_id BETWEEN 1 AND 8) TO '{posix(bp)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
            print(f"  [2B {k}] built ({time.time()-bt:.1f}s)", flush=True)
            clean_duckdb_tmp()

    # Swift Bank (D2E) has 106M rows x 2 legs: aggregate per-quarter using hash() to keep RAM < 1 GiB!
    bp_e = SUB / "d2nat_e.parquet"
    b_parts.append(bp_e)
    if not bp_e.exists():
        bt = time.time()
        eq_parts = []
        for q in range(1, 9):
            _, _, d_s, d_e = Q_META[q]
            qp = SUB / f"d2nat_e_q{q}.parquet"
            eq_parts.append(qp)
            if qp.exists():
                continue
            con.execute(
                f"""
                COPY (
                    WITH qe_raw AS (
                        SELECT COALESCE(TRY_CAST(txn_dt_str AS DATE), CAST(TRY_STRPTIME(SUBSTR(txn_dt_str, 1, 9), '%d-%b-%y') AS DATE)) AS dt,
                               CAST(dr_account AS VARCHAR) AS dr_a, CAST(cr_account AS VARCHAR) AS cr_a,
                               dr_vpa, cr_vpa, use_case, status, COALESCE(refund_amt, 0.0) AS ref_amt
                        FROM read_parquet('{d2e}/*.parquet')
                    ),
                    qe_f AS (
                        SELECT * FROM qe_raw WHERE dt BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                    ),
                    qe_legs AS (
                        SELECT a.acct_idx, r.status, r.use_case, hash(NULLIF(r.cr_vpa, '')) AS cp_h, r.ref_amt
                        FROM qe_f r JOIN read_parquet('{acct_map_p}') a ON a.bank_id='BNK_1DKTCR5W5B' AND a.native_acct_no = r.dr_a
                        WHERE r.dr_a NOT LIKE 'XX%'
                        UNION ALL
                        SELECT a.acct_idx, r.status, r.use_case, hash(NULLIF(r.dr_vpa, '')) AS cp_h, r.ref_amt
                        FROM qe_f r JOIN read_parquet('{acct_map_p}') a ON a.bank_id='BNK_1DKTCR5W5B' AND a.native_acct_no = r.cr_a
                        WHERE r.cr_a NOT LIKE 'XX%'
                    )
                    SELECT acct_idx, {q}::TINYINT AS qtr_id,
                           AVG(CASE WHEN status != 'SUCCESS' OR ref_amt > 0 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_fail_or_sms_ratio,
                           COUNT(DISTINCT use_case)::FLOAT AS d2_q_uniq_ifsc_or_code,
                           COUNT(DISTINCT cp_h)::FLOAT AS d2_q_uniq_vpa_or_lit,
                           AVG(CASE WHEN use_case = 'P2P' THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_q_p2p_or_cash_share,
                           0.0::FLOAT AS d2_q_offhours_ratio
                    FROM qe_legs GROUP BY 1
                ) TO '{posix(qp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            clean_duckdb_tmp()
        con.execute(f"COPY (SELECT * FROM read_parquet('{posix(SUB)}/d2nat_e_q*.parquet')) TO '{posix(bp_e)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for qp in eq_parts:
            qp.unlink(missing_ok=True)
        print(f"  [2B e] Swift D2E per-quarter built ({time.time()-bt:.1f}s)", flush=True)
        clean_duckdb_tmp()
    con.execute(f"COPY (SELECT * FROM read_parquet('{posix(SUB)}/d2nat_*.parquet')) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    for bp in b_parts:
        bp.unlink(missing_ok=True)
    print(f"[2B] Bank-native D2A/D2C/D2D/D2E per-quarter features built ({time.time()-t0:.1f}s)", flush=True)
    clean_duckdb_tmp()
    return out_p


def build_2c_multiday_passthrough_cashout(con, acct_map_p: str) -> Path:
    """2C: Per-quarter 3-day & 7-day rolling pass-through + same/next-day ATM/CASH drain across ALL 5 banks!"""
    out_p = SUB / "d1_multiday_qtr.parquet"
    if out_p.exists():
        print("[2C] d1_multiday_qtr.parquet already cached.", flush=True)
        return out_p

    t0 = time.time()
    parts = []
    for bk in ["BNK_0D317PCJEW", "BNK_3KC40AK69X", "BNK_1DKTCR5W5B", "BNK_1HVW7FN4W8", "BNK_39NSYXAQ6V"]:
        bp = SUB / f"md_{bk}.parquet"
        parts.append(bp)
        if bp.exists():
            print(f"  [2C {bk}] cached", flush=True)
            continue
        bt = time.time()
        tx_dir = D1_ROOT / f"transactions_{bk}"
        q_parts = []
        for q in range(1, 9):
            _, _, d_s, d_e = Q_META[q]
            # Filter exact monthly partition files for this quarter (avoids scanning other 7 quarters!)
            q_months = pd.date_range(d_s, d_e, freq="MS").strftime("%Y-%m").tolist()
            q_files = [posix(f) for ym in q_months for f in sorted(tx_dir.rglob(f"*{ym}*.parquet"))]
            if not q_files:
                q_files = [posix(tx_dir) + "/**/*.parquet"]
            qp = SUB / f"md_{bk}_q{q}.parquet"
            q_parts.append(qp)
            if qp.exists():
                continue
            flist_sql = "[" + ", ".join(f"'{p}'" for p in q_files) + "]"
            con.execute(
                f"""
                COPY (
                    WITH d AS (
                        SELECT a.acct_idx,
                               CAST(t.txn_ts AS DATE) AS dt,
                               SUM(CASE WHEN t.dc = 'C' THEN t.amount ELSE 0.0 END)::FLOAT AS d_cr,
                               SUM(CASE WHEN t.dc = 'D' THEN t.amount ELSE 0.0 END)::FLOAT AS d_dr,
                               SUM(CASE WHEN t.dc = 'D' AND t.channel_std IN ('ATM', 'CASH', 'AEPS') THEN t.amount ELSE 0.0 END)::FLOAT AS d_cash_dr,
                               SUM(CASE WHEN t.dc = 'D' AND t.channel_std IN ('ATM', 'CASH', 'AEPS') THEN 1 ELSE 0 END)::FLOAT AS d_cash_cnt
                        FROM read_parquet({flist_sql}) t
                        JOIN read_parquet('{acct_map_p}') a ON a.account_id = t.account_id
                        WHERE t.status_std = 'SUCCESS' AND (t.is_system_entry IS NULL OR NOT t.is_system_entry)
                          AND CAST(t.txn_ts AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                        GROUP BY 1, 2
                    ),
                    w AS (
                        SELECT acct_idx, dt, d_cr, d_dr, d_cash_dr, d_cash_cnt,
                               DATE_TRUNC('week', dt) AS wk,
                               SUM(d_dr) OVER (PARTITION BY acct_idx ORDER BY dt RANGE BETWEEN CURRENT ROW AND INTERVAL 2 DAY FOLLOWING) AS dr_next_3d,
                               SUM(d_dr) OVER (PARTITION BY acct_idx ORDER BY dt RANGE BETWEEN CURRENT ROW AND INTERVAL 6 DAY FOLLOWING) AS dr_next_7d,
                               SUM(d_cash_dr) OVER (PARTITION BY acct_idx ORDER BY dt RANGE BETWEEN CURRENT ROW AND INTERVAL 1 DAY FOLLOWING) AS cash_next_2d,
                               SUM(d_cr + d_dr) OVER (PARTITION BY acct_idx ORDER BY dt RANGE BETWEEN CURRENT ROW AND INTERVAL 2 DAY FOLLOWING) AS turn_3d
                        FROM d
                    ),
                    wk_agg AS (
                        SELECT acct_idx,
                               COUNT(DISTINCT wk)::FLOAT AS md_active_weeks,
                               MAX(wk_turn)::FLOAT AS _max_wk_turn,
                               MAX(wk_cr)::FLOAT AS _max_wk_cr
                        FROM (
                            SELECT acct_idx, wk, SUM(d_cr + d_dr) AS wk_turn, SUM(d_cr) AS wk_cr
                            FROM w GROUP BY 1, 2
                        ) GROUP BY 1
                    ),
                    q_agg AS (
                        SELECT acct_idx,
                               SUM(d_cr)::FLOAT AS _tot_cr,
                               SUM(d_dr)::FLOAT AS _tot_dr,
                               SUM(LEAST(d_cr, dr_next_3d))::FLOAT AS _pt3,
                               SUM(LEAST(d_cr, dr_next_7d))::FLOAT AS _pt7,
                               MAX(LEAST(d_cr, dr_next_3d))::FLOAT AS _max_pt3,
                               MAX(LEAST(d_cr, dr_next_7d))::FLOAT AS _max_pt7,
                               SUM(LEAST(d_cr, cash_next_2d))::FLOAT AS _cr2cash2d,
                               MAX(d_cash_cnt)::FLOAT AS md_atm_max_day_cnt,
                               MAX(d_cr)::FLOAT AS _max_1d_cr,
                               MAX(d_dr)::FLOAT AS _max_1d_dr,
                               MAX(turn_3d)::FLOAT AS _max_3d_turn,
                               SUM(CASE WHEN d_cr > 0 AND dr_next_3d >= 0.7 * d_cr THEN 1 ELSE 0 END)::FLOAT AS md_3d_drain_days
                        FROM w GROUP BY 1
                    )
                    SELECT q.acct_idx, {q}::TINYINT AS qtr_id,
                           (q._pt3 / (q._tot_cr + 1.0))::FLOAT AS md_pt_3d_ratio,
                           (q._pt7 / (q._tot_cr + 1.0))::FLOAT AS md_pt_7d_ratio,
                           LN(1.0 + GREATEST(q._max_pt3, 0.0))::FLOAT AS md_max_3d_pt_amt_log,
                           LN(1.0 + GREATEST(q._max_pt7, 0.0))::FLOAT AS md_max_7d_pt_amt_log,
                           (q._cr2cash2d / (q._tot_cr + 1.0))::FLOAT AS md_cr_to_cash_2d_ratio,
                           LN(1.0 + GREATEST(q._cr2cash2d, 0.0))::FLOAT AS md_cr_to_cash_2d_amt_log,
                           q.md_atm_max_day_cnt,
                           q.md_3d_drain_days,
                           LN(1.0 + GREATEST(q._max_1d_cr, 0.0))::FLOAT AS md_max_1d_cr_amt_log,
                           LN(1.0 + GREATEST(q._max_1d_dr, 0.0))::FLOAT AS md_max_1d_dr_amt_log,
                           (q._max_3d_turn / (q._tot_cr + q._tot_dr + 1.0))::FLOAT AS md_peak_3d_turn_share,
                           ((q._tot_cr - q._tot_dr) / (q._tot_cr + q._tot_dr + 1.0))::FLOAT AS md_net_flow_ratio,
                           COALESCE(wk.md_active_weeks, 0)::FLOAT AS md_active_weeks,
                           (COALESCE(wk._max_wk_turn, 0) / (q._tot_cr + q._tot_dr + 1.0))::FLOAT AS md_max_week_turn_share,
                           (COALESCE(wk._max_wk_cr, 0) / (q._tot_cr + 1.0))::FLOAT AS md_max_week_cr_share
                    FROM q_agg q
                    LEFT JOIN wk_agg wk ON q.acct_idx = wk.acct_idx
                ) TO '{posix(qp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            clean_duckdb_tmp()
        con.execute(f"COPY (SELECT * FROM read_parquet('{posix(SUB)}/md_{bk}_q*.parquet')) TO '{posix(bp)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for qp in q_parts:
            qp.unlink(missing_ok=True)
        print(f"  [2C {bk}] multi-day 3d/7d pass-through & cash-out built ({time.time()-bt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    con.execute(
        f"COPY (SELECT * FROM read_parquet('{posix(SUB)}/md_*.parquet')) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    for bp in parts:
        bp.unlink(missing_ok=True)
    print(f"[2C DONE] All 5 banks multi-day pass-through & cash-out built in {time.time()-t0:.1f}s", flush=True)
    clean_duckdb_tmp()
    return out_p


def build_2d_d4_lending_mandates(con, acct_map_p: str) -> Path:
    """2E: Full causal D4 FP-Killers (FDs, Loans, Mandates, OD/CC, Bounces) per quarter Q1..Q8!"""
    out_p = SUB / "d4_qtr.parquet"
    if out_p.exists():
        print("[2E] d4_qtr.parquet already cached.", flush=True)
        return out_p

    t0 = time.time()
    d4 = posix(D4_ROOT)
    # Note: D4 records are known up to 2025-09-30 -> for Q7 & Q8 use exact same cutoff 2025-09-30 (100% symmetric!)
    dfs = []
    for q in range(1, 9):
        _, _, _, d_e = Q_META[q]
        cap = "2025-09-30" if q >= 7 else d_e
        cap_ym = cap[:7]
        df_q = con.execute(
            f"""
            WITH ac AS (SELECT acct_idx, account_id, customer_id FROM read_parquet('{acct_map_p}')),
            fd AS (
                SELECT account_id,
                       COUNT(*)::FLOAT AS d4_fd_cnt,
                       LN(1.0 + GREATEST(SUM(COALESCE(amount, 0)), 0.0))::FLOAT AS d4_fd_amt_log,
                       SUM(CASE WHEN closure_date IS NULL OR closure_date = '' OR TRY_CAST(closure_date AS DATE) > DATE '{cap}' THEN 1 ELSE 0 END)::FLOAT AS d4_fd_active_cnt,
                       SUM(CASE WHEN TRY_CAST(closure_date AS DATE) <= DATE '{cap}' AND LOWER(COALESCE(closure_type,'')) LIKE '%premat%' THEN 1 ELSE 0 END)::FLOAT AS d4_fd_premature_cnt
                FROM read_parquet('{d4}/fixed_deposits.parquet')
                WHERE CAST(open_date AS DATE) <= DATE '{cap}'
                GROUP BY 1
            ),
            ln AS (
                SELECT account_id,
                       COUNT(*)::FLOAT AS d4_loan_cnt,
                       LN(1.0 + GREATEST(SUM(COALESCE(principal, 0)), 0.0))::FLOAT AS d4_loan_principal_log,
                       LN(1.0 + GREATEST(SUM(COALESCE(emi, 0)), 0.0))::FLOAT AS d4_loan_emi_log
                FROM read_parquet('{d4}/loans.parquet')
                WHERE CAST(disbursal_date AS DATE) <= DATE '{cap}'
                GROUP BY 1
            ),
            app AS (
                SELECT customer_id,
                       COUNT(*)::FLOAT AS d4_loan_app_cnt,
                       SUM(CASE WHEN LOWER(COALESCE(decision,'')) LIKE '%rej%' THEN 1 ELSE 0 END)::FLOAT AS d4_loan_rej_cnt,
                       MAX(CASE WHEN bureau_score_at_app > 0 THEN bureau_score_at_app ELSE NULL END)::FLOAT AS d4_bureau_score
                FROM read_parquet('{d4}/loan_applications.parquet')
                WHERE CAST(app_ts AS DATE) <= DATE '{cap}'
                GROUP BY 1
            ),
            rep AS (
                SELECT l.account_id,
                       COUNT(*)::FLOAT AS d4_repay_cnt,
                       SUM(CASE WHEN r.bounce_flag THEN 1 ELSE 0 END)::FLOAT AS d4_repay_bounce_cnt,
                       MAX(COALESCE(r.dpd_at_payment, 0))::FLOAT AS d4_max_dpd
                FROM read_parquet('{d4}/loan_repayments.parquet') r
                JOIN read_parquet('{d4}/loans.parquet') l ON r.loan_id = l.loan_id
                WHERE TRY_CAST(r.paid_date AS DATE) <= DATE '{cap}'
                GROUP BY 1
            ),
            md AS (
                SELECT account_id,
                       COUNT(*)::FLOAT AS d4_mandate_cnt,
                       SUM(CASE WHEN revoked_date IS NULL OR revoked_date = '' OR TRY_CAST(revoked_date AS DATE) > DATE '{cap}' THEN 1 ELSE 0 END)::FLOAT AS d4_mandate_active_cnt,
                       SUM(COALESCE(presentations, 0))::FLOAT AS d4_mandate_presentations,
                       SUM(COALESCE(bounces, 0))::FLOAT AS d4_mandate_bounces
                FROM read_parquet('{d4}/mandates.parquet')
                WHERE CAST(start_date AS DATE) <= DATE '{cap}'
                GROUP BY 1
            ),
            od AS (
                SELECT account_id,
                       MAX(COALESCE(max_util, 0))::FLOAT AS d4_od_max_util,
                       SUM(COALESCE(days_overdrawn, 0))::FLOAT AS d4_od_days_overdrawn
                FROM read_parquet('{d4}/od_cc_monthly.parquet')
                WHERE month <= '{cap_ym}'
                GROUP BY 1
            )
            SELECT ac.acct_idx, {q}::TINYINT AS qtr_id,
                   CASE WHEN fd.d4_fd_cnt > 0 THEN 1.0 ELSE 0.0 END::FLOAT AS d4_has_fd,
                   COALESCE(fd.d4_fd_cnt, 0)::FLOAT AS d4_fd_cnt,
                   COALESCE(fd.d4_fd_amt_log, 0)::FLOAT AS d4_fd_amt_log,
                   COALESCE(fd.d4_fd_active_cnt, 0)::FLOAT AS d4_fd_active_cnt,
                   COALESCE(fd.d4_fd_premature_cnt, 0)::FLOAT AS d4_fd_premature_cnt,
                   CASE WHEN ln.d4_loan_cnt > 0 THEN 1.0 ELSE 0.0 END::FLOAT AS d4_has_loan,
                   COALESCE(ln.d4_loan_cnt, 0)::FLOAT AS d4_loan_cnt,
                   COALESCE(ln.d4_loan_principal_log, 0)::FLOAT AS d4_loan_principal_log,
                   COALESCE(ln.d4_loan_emi_log, 0)::FLOAT AS d4_loan_emi_log,
                   COALESCE(app.d4_loan_app_cnt, 0)::FLOAT AS d4_loan_app_cnt,
                   COALESCE(app.d4_loan_rej_cnt, 0)::FLOAT AS d4_loan_rej_cnt,
                   COALESCE(app.d4_bureau_score, -1.0)::FLOAT AS d4_bureau_score,
                   COALESCE(rep.d4_repay_cnt, 0)::FLOAT AS d4_repay_cnt,
                   COALESCE(rep.d4_repay_bounce_cnt, 0)::FLOAT AS d4_repay_bounce_cnt,
                   (COALESCE(rep.d4_repay_bounce_cnt, 0) / (COALESCE(rep.d4_repay_cnt, 0) + 1.0))::FLOAT AS d4_repay_bounce_rate,
                   COALESCE(rep.d4_max_dpd, 0)::FLOAT AS d4_max_dpd,
                   CASE WHEN md.d4_mandate_cnt > 0 THEN 1.0 ELSE 0.0 END::FLOAT AS d4_has_mandate,
                   COALESCE(md.d4_mandate_cnt, 0)::FLOAT AS d4_mandate_cnt,
                   COALESCE(md.d4_mandate_active_cnt, 0)::FLOAT AS d4_mandate_active_cnt,
                   COALESCE(md.d4_mandate_presentations, 0)::FLOAT AS d4_mandate_presentations,
                   COALESCE(md.d4_mandate_bounces, 0)::FLOAT AS d4_mandate_bounces,
                   CASE WHEN od.d4_od_max_util IS NOT NULL THEN 1.0 ELSE 0.0 END::FLOAT AS d4_has_od_cc,
                   COALESCE(od.d4_od_max_util, 0)::FLOAT AS d4_od_max_util,
                   COALESCE(od.d4_od_days_overdrawn, 0)::FLOAT AS d4_od_days_overdrawn
            FROM ac
            LEFT JOIN fd ON ac.account_id = fd.account_id
            LEFT JOIN ln ON ac.account_id = ln.account_id
            LEFT JOIN app ON ac.customer_id = app.customer_id
            LEFT JOIN rep ON ac.account_id = rep.account_id
            LEFT JOIN md ON ac.account_id = md.account_id
            LEFT JOIN od ON ac.account_id = od.account_id
            WHERE fd.d4_fd_cnt > 0 OR ln.d4_loan_cnt > 0 OR app.d4_loan_app_cnt > 0
               OR md.d4_mandate_cnt > 0 OR od.d4_od_max_util IS NOT NULL
            """
        ).df()
        dfs.append(df_q)
        if q == 7:
            # Q8 has exact same D4 snapshot (<= 2025-09-30) -> reuse Q7 with qtr_id=8 for 100% symmetry & instant speed!
            df_q8 = df_q.copy()
            df_q8["qtr_id"] = np.int8(8)
            dfs.append(df_q8)
            break

    pd.concat(dfs, ignore_index=True).to_parquet(out_p, index=False, compression="zstd")
    del dfs
    gc.collect()
    print(f"[2E DONE] Causal D4 lending/FD/mandate/OD features built ({time.time()-t0:.1f}s)", flush=True)
    clean_duckdb_tmp()
    return out_p


def build_2e_true_quarterly_d3_and_merge(
    con, acct_map_df: pd.DataFrame, acct_map_p: str,
    p_upi: Path, p_bal: Path, p_d2nat: Path, p_md: Path, p_d4: Path,
) -> None:
    """2D + Merge: Compute true per-quarter D3 telemetry, shared-IP, outbound payee negreg/S5/daily-payers, and merge."""
    d3p = posix(D3_ROOT)
    s5_sr = posix(S5_ROOT / "suspect_registry" / "suspect_registry.csv")
    n_accts = len(acct_map_df)
    acct_ids = acct_map_df["account_id"].values

    # Pre-cache per-session interaction summary once
    ev_p = SUB / "_d3_sess_ev_agg.parquet"
    if not ev_p.exists():
        t0 = time.time()
        con.execute(
            f"""
            COPY (
                SELECT session_id,
                       MAX(CASE WHEN a11y_service_on THEN 1 ELSE 0 END)::TINYINT AS ev_a11y,
                       SUM(CASE WHEN paste_flag THEN 1 ELSE 0 END)::SMALLINT AS ev_paste,
                       SUM(CASE WHEN error_code IS NOT NULL AND error_code != '' THEN 1 ELSE 0 END)::SMALLINT AS ev_err
                FROM read_parquet('{d3p}/interaction_logs/events/*.parquet')
                GROUP BY 1
            ) TO '{posix(ev_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        print(f"[2D] Cached interaction_logs session summary ({time.time()-t0:.1f}s)", flush=True)
        clean_duckdb_tmp()

    # Pre-cache compact string-free payee_ref lookup ONCE (drops huge VPA strings -> <300MB RAM & 5x faster!)
    pr_lut = SUB / "_d3_payee_static_lut.parquet"
    if not pr_lut.exists():
        t0 = time.time()
        con.execute(
            f"""
            COPY (
                WITH neg_vpa AS (
                    SELECT LOWER(TRIM(vpa)) AS vpa, MIN(CAST(listed_ts AS DATE)) AS neg_dt
                    FROM read_parquet('{d3p}/payees/negative_registry.parquet')
                    WHERE vpa IS NOT NULL AND vpa != ''
                    GROUP BY 1
                ),
                s5_vpa AS (
                    SELECT DISTINCT LOWER(TRIM(identifier_value)) AS vpa
                    FROM read_csv_auto('{s5_sr}')
                    WHERE identifier_type = 'vpa' AND value_format = 'plain' AND identifier_value IS NOT NULL
                )
                SELECT pr.payee_ref,
                       TRY_CAST(pr.vpa_created_date AS DATE) AS vpa_dt,
                       nv.neg_dt,
                       CASE WHEN sv.vpa IS NOT NULL THEN 1 ELSE 0 END::TINYINT AS is_s5
                FROM read_parquet('{d3p}/payees/payee_registry.parquet') pr
                LEFT JOIN neg_vpa nv ON LOWER(TRIM(pr.payee_identifier)) = nv.vpa
                LEFT JOIN s5_vpa sv ON LOWER(TRIM(pr.payee_identifier)) = sv.vpa
            ) TO '{posix(pr_lut)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        print(f"[2D] Cached compact string-free payee LUT ({time.time()-t0:.1f}s)", flush=True)
        clean_duckdb_tmp()

    for q in range(1, 9):
        out_q = OUT / f"true_q_feats_q{q}.parquet"
        if out_q.exists():
            print(f"  [2D-Merge Q{q}] cached", flush=True)
            continue

        qt = time.time()
        m_s, m_e, d_s, d_e = Q_META[q]
        # Strictly causal cutoff for negative_registry: < q_start for Q1..Q6, < 2025-10-01 for Q7 & Q8 (100% symmetric!)
        neg_cap = "2025-10-01" if q >= 7 else d_s

        # 1. True per-quarter Outbound Payee Risk (negative_registry + S5 scam VPAs + payee_daily_payers + new VPAs!)
        net_q = con.execute(
            f"""
            WITH pdp AS (
                SELECT payee_ref, MAX(distinct_payers)::FLOAT AS max_dp
                FROM read_parquet('{d3p}/payees/payee_daily_payers-*.parquet')
                WHERE CAST(date AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                GROUP BY 1
            ),
            pl AS (
                SELECT pr.payee_ref,
                       CASE WHEN pr.neg_dt IS NOT NULL AND pr.neg_dt < DATE '{neg_cap}' THEN 1 ELSE 0 END::TINYINT AS is_neg,
                       pr.is_s5,
                       CASE WHEN pr.vpa_dt IS NOT NULL AND date_diff('day', pr.vpa_dt, DATE '{d_e}') BETWEEN 0 AND 30 THEN 1 ELSE 0 END::TINYINT AS is_vpa30,
                       CASE WHEN pr.vpa_dt IS NOT NULL AND date_diff('day', pr.vpa_dt, DATE '{d_e}') BETWEEN 0 AND 90 THEN 1 ELSE 0 END::TINYINT AS is_vpa90,
                       COALESCE(pdp.max_dp, 0.0)::FLOAT AS max_dp
                FROM read_parquet('{posix(pr_lut)}') pr
                LEFT JOIN pdp ON pr.payee_ref = pdp.payee_ref
                WHERE (pr.neg_dt IS NOT NULL AND pr.neg_dt < DATE '{neg_cap}')
                   OR pr.is_s5 = 1
                   OR (pr.vpa_dt IS NOT NULL AND date_diff('day', pr.vpa_dt, DATE '{d_e}') BETWEEN 0 AND 90)
                   OR pdp.max_dp > 0
            ),
            e AS (
                SELECT a.acct_idx, n.payee_ref, SUM(n.amount)::FLOAT AS na
                FROM read_parquet('{d3p}/network/*/*.parquet') n
                JOIN read_parquet('{acct_map_p}') a ON a.account_id = n.account_id
                WHERE n.month >= {m_s} AND n.month <= {m_e}
                GROUP BY 1, 2
            ),
            enriched AS (
                SELECT e.acct_idx, e.na,
                       COALESCE(pl.is_neg, 0) AS is_neg,
                       COALESCE(pl.is_s5, 0) AS is_s5,
                       COALESCE(pl.is_vpa30, 0) AS is_vpa30,
                       COALESCE(pl.is_vpa90, 0) AS is_vpa90,
                       COALESCE(pl.max_dp, 0.0)::FLOAT AS max_dp
                FROM e
                LEFT JOIN pl ON e.payee_ref = pl.payee_ref
            )
            SELECT acct_idx,
                   SUM(is_neg)::FLOAT AS q_true_negreg_cp_cnt,
                   (SUM(CASE WHEN is_neg = 1 THEN na ELSE 0.0 END) / (SUM(na) + 1.0))::FLOAT AS q_true_negreg_cp_amt_share,
                   SUM(is_s5)::FLOAT AS q_true_s5_scam_vpa_cnt,
                   (SUM(CASE WHEN is_s5 = 1 THEN na ELSE 0.0 END) / (SUM(na) + 1.0))::FLOAT AS q_true_s5_scam_vpa_amt_share,
                   MAX(max_dp)::FLOAT AS q_true_max_payee_dp,
                   AVG(max_dp)::FLOAT AS q_true_mean_payee_dp,
                   (SUM(CASE WHEN max_dp >= 10 THEN na ELSE 0.0 END) / (SUM(na) + 1.0))::FLOAT AS q_true_burst10_amt_share,
                   (SUM(CASE WHEN max_dp >= 50 THEN na ELSE 0.0 END) / (SUM(na) + 1.0))::FLOAT AS q_true_burst50_amt_share,
                   SUM(CASE WHEN max_dp >= 10 THEN 1 ELSE 0 END)::FLOAT AS q_true_burst10_cp_cnt,
                   (SUM(CASE WHEN is_vpa30 = 1 THEN na ELSE 0.0 END) / (SUM(na) + 1.0))::FLOAT AS q_true_new_vpa30_share,
                   SUM(is_vpa90)::FLOAT AS q_true_new_vpa90_cnt
            FROM enriched
            GROUP BY 1
            """
        ).df()

        # 2. True per-quarter D3 Sessions, Shared-IP, Bindings & Mobile Changes!
        d3_q = con.execute(
            f"""
            WITH s AS (
                SELECT a.acct_idx, s.session_id, s.device_id, s.ip_address,
                       s.active_call_flag, s.screen_share_flag, s.new_payee_added,
                       s.geo_lat, s.geo_lon,
                       GREATEST(epoch(s.end_ts) - epoch(s.start_ts), 0.0) AS dur_s,
                       COALESCE(ev.ev_a11y, 0) AS ev_a11y,
                       COALESCE(ev.ev_paste, 0) AS ev_paste,
                       COALESCE(ev.ev_err, 0) AS ev_err
                FROM read_parquet('{d3p}/devices/sessions/*.parquet') s
                JOIN read_parquet('{acct_map_p}') a ON a.account_id = s.account_id
                LEFT JOIN read_parquet('{posix(ev_p)}') ev ON s.session_id = ev.session_id
                WHERE CAST(s.start_ts AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
            ),
            ip_deg AS (
                SELECT ip_address, COUNT(DISTINCT acct_idx)::FLOAT AS ip_accts
                FROM s WHERE ip_address IS NOT NULL AND ip_address != ''
                GROUP BY 1
                HAVING COUNT(DISTINCT acct_idx) BETWEEN 2 AND 100
            ),
            s_agg AS (
                SELECT s.acct_idx,
                       COUNT(*)::FLOAT AS q_true_d3_sess_cnt,
                       SUM(CASE WHEN s.active_call_flag THEN 1 ELSE 0 END)::FLOAT AS q_true_d3_call_cnt,
                       SUM(CASE WHEN s.screen_share_flag THEN 1 ELSE 0 END)::FLOAT AS q_true_d3_share_cnt,
                       SUM(CASE WHEN s.new_payee_added THEN 1 ELSE 0 END)::FLOAT AS q_true_d3_new_payee_cnt,
                       SUM(CASE WHEN s.new_payee_added AND (s.active_call_flag OR s.screen_share_flag) THEN 1 ELSE 0 END)::FLOAT AS q_true_d3_coerced_cnt,
                       COUNT(DISTINCT s.device_id)::FLOAT AS q_true_d3_uniq_dev,
                       COUNT(DISTINCT s.ip_address)::FLOAT AS q_true_d3_uniq_ip,
                       MAX(COALESCE(ip.ip_accts, 0.0))::FLOAT AS q_true_d3_shared_ip_max_accts,
                       COUNT(DISTINCT CASE WHEN ip.ip_accts >= 2 THEN s.ip_address END)::FLOAT AS q_true_d3_shared_ip_cnt,
                       SQRT(COALESCE(STDDEV(s.geo_lat), 0.0)*COALESCE(STDDEV(s.geo_lat), 0.0) + COALESCE(STDDEV(s.geo_lon), 0.0)*COALESCE(STDDEV(s.geo_lon), 0.0))::FLOAT AS q_true_d3_geo_spread,
                       SUM(s.ev_a11y)::FLOAT AS q_true_d3_a11y_cnt,
                       SUM(s.ev_paste)::FLOAT AS q_true_d3_paste_cnt,
                       AVG(s.dur_s)::FLOAT AS q_true_d3_avg_dur_s
                FROM s LEFT JOIN ip_deg ip ON s.ip_address = ip.ip_address
                GROUP BY 1
            ),
            bnd AS (
                SELECT a.acct_idx,
                       SUM(CASE WHEN CAST(b.bind_ts AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}' THEN 1 ELSE 0 END)::FLOAT AS q_true_d3_bind_cnt,
                       SUM(CASE WHEN CAST(b.bind_ts AS DATE) BETWEEN DATE '{d_e}' - INTERVAL 30 DAY AND DATE '{d_e}' THEN 1 ELSE 0 END)::FLOAT AS q_true_d3_bind_last30,
                       date_diff('day', MAX(CASE WHEN CAST(b.bind_ts AS DATE) <= DATE '{d_e}' THEN CAST(b.bind_ts AS DATE) END), DATE '{d_e}')::FLOAT AS q_true_d3_days_since_bind
                FROM read_parquet('{d3p}/devices/bindings/**/*.parquet') b
                JOIN read_parquet('{acct_map_p}') a ON a.account_id = b.account_id
                WHERE CAST(b.bind_ts AS DATE) <= DATE '{d_e}'
                GROUP BY 1
            ),
            mob AS (
                SELECT a.acct_idx,
                       SUM(CASE WHEN CAST(m.change_ts AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}' THEN 1 ELSE 0 END)::FLOAT AS q_true_d3_mob_chg_cnt,
                       date_diff('day', MAX(CASE WHEN CAST(m.change_ts AS DATE) <= DATE '{d_e}' THEN CAST(m.change_ts AS DATE) END), DATE '{d_e}')::FLOAT AS q_true_d3_days_since_mob_chg
                FROM read_parquet('{d3p}/devices/mobile_number_changes.parquet') m
                JOIN read_parquet('{acct_map_p}') a ON a.customer_id = m.customer_id
                WHERE CAST(m.change_ts AS DATE) <= DATE '{d_e}'
                GROUP BY 1
            )
            SELECT ac.acct_idx,
                   s.* EXCLUDE (acct_idx),
                   b.* EXCLUDE (acct_idx),
                   m.* EXCLUDE (acct_idx)
            FROM read_parquet('{acct_map_p}') ac
            LEFT JOIN s_agg s ON ac.acct_idx = s.acct_idx
            LEFT JOIN bnd b ON ac.acct_idx = b.acct_idx
            LEFT JOIN mob m ON ac.acct_idx = m.acct_idx
            WHERE s.acct_idx IS NOT NULL OR b.acct_idx IS NOT NULL OR m.acct_idx IS NOT NULL
            """
        ).df()

        # 3. Assemble ALL 2A + 2B + 2C + 2D + 2E tables into one clean float32 table indexed by all 1,177,060 accounts!
        con.register("tmp_net_q", net_q)
        con.register("tmp_d3_q", d3_q)
        con.execute(
            f"""
            COPY (
                SELECT ac.account_id,
                       u.* EXCLUDE (acct_idx, qtr_id),
                       b.* EXCLUDE (acct_idx, qtr_id),
                       n2.* EXCLUDE (acct_idx, qtr_id),
                       md.* EXCLUDE (acct_idx, qtr_id),
                       d4.* EXCLUDE (acct_idx, qtr_id),
                       nt.* EXCLUDE (acct_idx),
                       d3.* EXCLUDE (acct_idx)
                FROM read_parquet('{acct_map_p}') ac
                LEFT JOIN (SELECT * FROM read_parquet('{posix(p_upi)}') WHERE qtr_id = {q}) u ON ac.acct_idx = u.acct_idx
                LEFT JOIN (SELECT * FROM read_parquet('{posix(p_bal)}') WHERE qtr_id = {q}) b ON ac.acct_idx = b.acct_idx
                LEFT JOIN (SELECT * FROM read_parquet('{posix(p_d2nat)}') WHERE qtr_id = {q}) n2 ON ac.acct_idx = n2.acct_idx
                LEFT JOIN (SELECT * FROM read_parquet('{posix(p_md)}') WHERE qtr_id = {q}) md ON ac.acct_idx = md.acct_idx
                LEFT JOIN (SELECT * FROM read_parquet('{posix(p_d4)}') WHERE qtr_id = {q}) d4 ON ac.acct_idx = d4.acct_idx
                LEFT JOIN tmp_net_q nt ON ac.acct_idx = nt.acct_idx
                LEFT JOIN tmp_d3_q d3 ON ac.acct_idx = d3.acct_idx
                ORDER BY ac.acct_idx
            ) TO '{posix(out_q)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.unregister("tmp_net_q")
        con.unregister("tmp_d3_q")
        del net_q, d3_q
        gc.collect()
        ncols = len(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{posix(out_q)}')").fetchall()) - 1
        print(f"  [2D-Merge Q{q}] saved {ncols} pure quarterly features ({time.time()-qt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    # Clean up temporary intermediate Phase-2 sub-parquets to save disk!
    for f in SUB.glob("*.parquet"):
        f.unlink(missing_ok=True)


def main():
    t0 = time.time()
    print("=== PHASE 2: MERIDIAN D2B RESCUE, ZERO-H-LEAK D3/PAYEE, D4 FP-KILLERS & MULTI-DAY CASH-OUT ===", flush=True)
    check_resources("phase2_start", min_disk_gib=3.5)

    acct_map_p = OUT / "acct_idx_map.parquet"
    if not acct_map_p.exists():
        mf = pd.read_parquet(
            FEATURES_DIR / "account_master_folds.parquet",
            columns=["account_id", "customer_id", "bank_id", "native_acct_no"],
        ).reset_index(drop=True)
        mf["acct_idx"] = np.arange(len(mf), dtype=np.int32)
        mf.to_parquet(acct_map_p, index=False)
    else:
        mf = pd.read_parquet(acct_map_p)
        if "customer_id" not in mf.columns:
            c_df = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "customer_id"])
            mf = mf.merge(c_df, on="account_id", how="left")
            mf.to_parquet(acct_map_p, index=False)

    con = make_duckdb(memory_limit="6GB", threads=2)
    con.execute("SET preserve_insertion_order=false")
    try:
        p_upi, p_bal = build_2a_meridian_d2b_rescue(con, posix(acct_map_p))
        p_d2nat = build_2b_bank_native_d2_quarterly(con, posix(acct_map_p))
        p_md = build_2c_multiday_passthrough_cashout(con, posix(acct_map_p))
        p_d4 = build_2d_d4_lending_mandates(con, posix(acct_map_p))
        build_2e_true_quarterly_d3_and_merge(con, mf, posix(acct_map_p), p_upi, p_bal, p_d2nat, p_md, p_d4)
    finally:
        con.close()
        clean_duckdb_tmp()

    res = check_resources("phase2_done", min_disk_gib=2.5)
    print(f"=== PHASE 2 COMPLETE in {(time.time()-t0)/60:.1f} min | free_disk={res['free_disk_gib']:.2f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
