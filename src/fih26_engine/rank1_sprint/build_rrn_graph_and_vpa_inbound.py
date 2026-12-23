"""
Phase 1: Exact 5-Bank Directed RRN Cross-Bank Graph + Scam-Victim Receiver Propagation
         + Own-VPA Inbound D3 payee_daily_payers / network Features (Q1..Q8).

Zero half-block contamination: every edge, scam-session sender, behavioral propagation,
and inbound daily-payer burst is isolated strictly inside each 3-month quarter Q1..Q8!
Outputs:
  - features/fih26/rank1_sprint/rrn_edges_q{1..8}.parquet  (compact int32 directed edges for Stage-2 GNN)
  - features/fih26/rank1_sprint/rrn_vpa_q{1..8}.parquet    (44 new per-quarter float32 features)
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.fih26_engine.config import (
    D1_ROOT, D2A_ROOT, D2B_ROOT, D2C_ROOT, D2D_ROOT, D2E_ROOT,
    D3_ROOT, S5_ROOT, FEATURES_DIR, OUTPUT_DIR,
    check_resources, clean_duckdb_tmp, make_duckdb, posix,
)

OUT = FEATURES_DIR / "rank1_sprint"
TMP = OUT / "_tmp_legs"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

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

QTR_SQL_EXPR = lambda dt_expr: f"""
CASE
    WHEN {dt_expr} BETWEEN DATE '2024-04-01' AND DATE '2024-06-30' THEN 1
    WHEN {dt_expr} BETWEEN DATE '2024-07-01' AND DATE '2024-09-30' THEN 2
    WHEN {dt_expr} BETWEEN DATE '2024-10-01' AND DATE '2024-12-31' THEN 3
    WHEN {dt_expr} BETWEEN DATE '2025-01-01' AND DATE '2025-03-31' THEN 4
    WHEN {dt_expr} BETWEEN DATE '2025-04-01' AND DATE '2025-06-30' THEN 5
    WHEN {dt_expr} BETWEEN DATE '2025-07-01' AND DATE '2025-09-30' THEN 6
    WHEN {dt_expr} BETWEEN DATE '2025-10-01' AND DATE '2025-12-31' THEN 7
    WHEN {dt_expr} BETWEEN DATE '2026-01-01' AND DATE '2026-03-31' THEN 8
    ELSE 0
END::TINYINT
"""


def build_rrn_edges_all_quarters(con, acct_map_path: str) -> None:
    """Step 1A: Extract unmasked 12-digit RRN legs across all 5 banks -> compact per-quarter directed edges."""
    if all((OUT / f"rrn_edges_q{q}.parquet").exists() for q in range(1, 9)):
        print("[1A] All 8 per-quarter directed RRN edge tables already exist. Skipping.", flush=True)
        return

    t0 = time.time()
    # Extract bank-by-bank standardized RRN legs to temporary parquet partitioned by quarter (dc: 0=D, 1=C, 2=D2B_UNK)
    d2a_p = posix(D2A_ROOT / "raw_export" / "upi_switch_log")
    d2b_p = posix(D2B_ROOT / "raw_export" / "upi_txn")
    d2c_p = posix(D2C_ROOT / "raw_export" / "ledger")
    d2d_p = posix(D2D_ROOT / "raw_export" / "ledger")
    d2e_p = posix(D2E_ROOT / "raw_export" / "hub_log")

    bank_queries = {
        "d2a": f"""
            SELECT {QTR_SQL_EXPR("CAST(u.txn_ts AS DATE)")} AS qtr_id,
                   u.rrn::VARCHAR AS rrn,
                   a.acct_idx::INT32 AS acct_idx,
                   CASE WHEN u.rec_type = 'DEBIT' THEN 0 ELSE 1 END::TINYINT AS dc,
                   (u.amount_paise / 100.0)::FLOAT AS amt
            FROM read_parquet('{d2a_p}/*.parquet') u
            JOIN read_parquet('{acct_map_path}') a
              ON a.bank_id = 'BNK_1HVW7FN4W8' AND a.native_acct_no = CAST(u.acct_no AS VARCHAR)
            WHERE u.rrn IS NOT NULL AND LENGTH(u.rrn) = 12 AND u.resp_code = '00'
        """,
        "d2b": f"""
            SELECT {QTR_SQL_EXPR("CAST(u.txn_time AS DATE)")} AS qtr_id,
                   u.rrn::VARCHAR AS rrn,
                   a.acct_idx::INT32 AS acct_idx,
                   2::TINYINT AS dc,
                   u.amount::FLOAT AS amt
            FROM read_parquet('{d2b_p}/*.parquet') u
            JOIN read_parquet('{acct_map_path}') a
              ON a.bank_id = 'BNK_39NSYXAQ6V' AND a.native_acct_no = CAST(u.account_number AS VARCHAR)
            WHERE u.rrn IS NOT NULL AND LENGTH(u.rrn) = 12
        """,
        "d2c": f"""
            SELECT {QTR_SQL_EXPR("CAST(l.txn_date AS DATE)")} AS qtr_id,
                   l.txn_ref::VARCHAR AS rrn,
                   a.acct_idx::INT32 AS acct_idx,
                   CASE WHEN l.dr_cr = 'D' THEN 0 ELSE 1 END::TINYINT AS dc,
                   l.amt_txn::FLOAT AS amt
            FROM read_parquet('{d2c_p}/*.parquet') l
            JOIN read_parquet('{acct_map_path}') a
              ON a.bank_id = 'BNK_3KC40AK69X' AND a.native_acct_no = CAST(l.acct_no AS VARCHAR)
            WHERE l.txn_ref IS NOT NULL AND LENGTH(l.txn_ref) = 12 AND regexp_matches(l.txn_ref, '^[0-9]{{12}}$')
        """,
        "d2d": f"""
            WITH raw_d AS (
                SELECT COALESCE(TRY_STRPTIME(trn_dt, '%d-%m-%Y'), TRY_STRPTIME(trn_dt, '%d/%m/%y'), TRY_CAST(trn_dt AS DATE)) AS dt,
                       regexp_extract(mov_desc, 'UPI/([0-9]{{12}})/', 1) AS rrn,
                       CAST(acno AS VARCHAR) AS native_acct_no,
                       CASE WHEN debit_amt > 0 THEN 0 ELSE 1 END::TINYINT AS dc,
                       GREATEST(COALESCE(debit_amt, 0), COALESCE(credit_amt, 0))::FLOAT AS amt
                FROM read_parquet('{d2d_p}/*.parquet')
                WHERE mov_desc LIKE 'UPI/%'
            )
            SELECT {QTR_SQL_EXPR("r.dt")} AS qtr_id,
                   r.rrn, a.acct_idx::INT32 AS acct_idx, r.dc, r.amt
            FROM raw_d r
            JOIN read_parquet('{acct_map_path}') a
              ON a.bank_id = 'BNK_0D317PCJEW' AND a.native_acct_no = r.native_acct_no
            WHERE LENGTH(r.rrn) = 12 AND r.dt IS NOT NULL
        """,
        "d2e": f"""
            WITH raw_e AS (
                SELECT COALESCE(TRY_CAST(txn_dt_str AS DATE), CAST(TRY_STRPTIME(SUBSTR(txn_dt_str, 1, 9), '%d-%b-%y') AS DATE)) AS dt,
                       rrn::VARCHAR AS rrn,
                       CAST(dr_account AS VARCHAR) AS dr_acct,
                       CAST(cr_account AS VARCHAR) AS cr_acct,
                       TRY_CAST(txn_amount_str AS FLOAT) AS amt
                FROM read_parquet('{d2e_p}/*.parquet')
                WHERE status = 'SUCCESS' AND rrn IS NOT NULL AND LENGTH(rrn) = 12
            )
            SELECT {QTR_SQL_EXPR("r.dt")} AS qtr_id, r.rrn, a.acct_idx::INT32 AS acct_idx, 0::TINYINT AS dc, r.amt
            FROM raw_e r
            JOIN read_parquet('{acct_map_path}') a
              ON a.bank_id = 'BNK_1DKTCR5W5B' AND a.native_acct_no = r.dr_acct
            WHERE r.dt IS NOT NULL AND r.dr_acct NOT LIKE 'XX%'
            UNION ALL
            SELECT {QTR_SQL_EXPR("r.dt")} AS qtr_id, r.rrn, a.acct_idx::INT32 AS acct_idx, 1::TINYINT AS dc, r.amt
            FROM raw_e r
            JOIN read_parquet('{acct_map_path}') a
              ON a.bank_id = 'BNK_1DKTCR5W5B' AND a.native_acct_no = r.cr_acct
            WHERE r.dt IS NOT NULL AND r.cr_acct NOT LIKE 'XX%'
        """,
    }

    for bk_tag, sql in bank_queries.items():
        bt = time.time()
        out_p = TMP / f"legs_{bk_tag}.parquet"
        if out_p.exists():
            print(f"  [1A {bk_tag}] cached", flush=True)
            continue
        con.execute(f"COPY (SELECT * FROM ({sql}) WHERE qtr_id BETWEEN 1 AND 8) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        n_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{posix(out_p)}')").fetchone()[0]
        print(f"  [1A {bk_tag}] extracted {n_rows:,} RRN legs ({time.time()-bt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    # Now build per-quarter directed edges (src_idx -> dst_idx) streaming one quarter at a time!
    all_legs = posix(TMP / "legs_*.parquet")
    for q in range(1, 9):
        ep = OUT / f"rrn_edges_q{q}.parquet"
        if ep.exists():
            continue
        qt = time.time()
        con.execute(
            f"""
            COPY (
                WITH q_legs AS (
                    SELECT rrn, acct_idx, dc, amt
                    FROM read_parquet('{all_legs}')
                    WHERE qtr_id = {q}
                ),
                d_leg AS (SELECT rrn, acct_idx, amt FROM q_legs WHERE dc = 0),
                c_leg AS (SELECT rrn, acct_idx, amt FROM q_legs WHERE dc = 1),
                b_leg AS (SELECT rrn, acct_idx, amt FROM q_legs WHERE dc = 2),
                -- Exact directed edges: known D -> known C, known D -> D2B receiver, D2B sender -> known C
                e_dc AS (
                    SELECT d.acct_idx AS src_idx, c.acct_idx AS dst_idx, d.amt
                    FROM d_leg d JOIN c_leg c ON d.rrn = c.rrn AND d.acct_idx != c.acct_idx
                ),
                e_db AS (
                    SELECT d.acct_idx AS src_idx, b.acct_idx AS dst_idx, d.amt
                    FROM d_leg d JOIN b_leg b ON d.rrn = b.rrn AND d.acct_idx != b.acct_idx
                ),
                e_bc AS (
                    SELECT b.acct_idx AS src_idx, c.acct_idx AS dst_idx, c.amt
                    FROM b_leg b JOIN c_leg c ON b.rrn = c.rrn AND b.acct_idx != c.acct_idx
                ),
                -- Within-D2B pairs sharing exact RRN (bidirectional link with half-weight flag)
                e_bb AS (
                    SELECT b1.acct_idx AS src_idx, b2.acct_idx AS dst_idx, b1.amt
                    FROM b_leg b1 JOIN b_leg b2 ON b1.rrn = b2.rrn AND b1.acct_idx != b2.acct_idx
                ),
                unioned AS (
                    SELECT src_idx, dst_idx, amt, 1::TINYINT AS is_exact_dir FROM e_dc
                    UNION ALL SELECT src_idx, dst_idx, amt, 1::TINYINT AS is_exact_dir FROM e_db
                    UNION ALL SELECT src_idx, dst_idx, amt, 1::TINYINT AS is_exact_dir FROM e_bc
                    UNION ALL SELECT src_idx, dst_idx, amt, 0::TINYINT AS is_exact_dir FROM e_bb
                )
                SELECT src_idx::INT32 AS src_idx,
                       dst_idx::INT32 AS dst_idx,
                       COUNT(*)::INT16 AS n_txns,
                       SUM(amt)::FLOAT AS amt,
                       MAX(is_exact_dir)::TINYINT AS is_exact_dir
                FROM unioned
                GROUP BY 1, 2
            ) TO '{posix(ep)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        cnt = con.execute(f"SELECT COUNT(*), SUM(n_txns) FROM read_parquet('{posix(ep)}')").fetchone()
        print(f"  [1A Q{q}] built {cnt[0]:,} unique directed RRN edges ({cnt[1]:,} txns) ({time.time()-qt:.1f}s)", flush=True)
        clean_duckdb_tmp()

    # Delete temporary leg files immediately to preserve disk space!
    for f in TMP.glob("legs_*.parquet"):
        f.unlink(missing_ok=True)
    print(f"[1A DONE] 5-bank directed RRN edges complete in {time.time()-t0:.1f}s (tmp legs cleaned).", flush=True)


def build_own_vpa_to_payee_ref_map(con, acct_map_path: str) -> Path:
    """Step 1B: Map each account's own VPA(s) (D2A/D2E/S5) -> D3 payee_registry.payee_ref."""
    out_p = OUT / "own_vpa_payee_map.parquet"
    if out_p.exists():
        print("[1B] own_vpa_payee_map.parquet already cached.", flush=True)
        return out_p

    t0 = time.time()
    d2a_p = posix(D2A_ROOT / "raw_export" / "upi_switch_log")
    d2e_p = posix(D2E_ROOT / "raw_export" / "hub_log")
    d3_pr = posix(D3_ROOT / "payees" / "payee_registry.parquet")
    s5_vp = posix(S5_ROOT / "vpa_directory")

    con.execute(
        f"""
        COPY (
            WITH own_vpas AS (
                -- D2A: CREDIT leg => account is receiver (payee_vpa or payer_vpa when DEBIT)
                SELECT DISTINCT a.acct_idx, LOWER(TRIM(u.payee_vpa)) AS vpa
                FROM read_parquet('{d2a_p}/*.parquet') u
                JOIN read_parquet('{acct_map_path}') a
                  ON a.bank_id = 'BNK_1HVW7FN4W8' AND a.native_acct_no = CAST(u.acct_no AS VARCHAR)
                WHERE u.rec_type = 'CREDIT' AND u.payee_vpa IS NOT NULL AND u.payee_vpa LIKE '%@%'
                UNION
                SELECT DISTINCT a.acct_idx, LOWER(TRIM(u.payer_vpa)) AS vpa
                FROM read_parquet('{d2a_p}/*.parquet') u
                JOIN read_parquet('{acct_map_path}') a
                  ON a.bank_id = 'BNK_1HVW7FN4W8' AND a.native_acct_no = CAST(u.acct_no AS VARCHAR)
                WHERE u.rec_type = 'DEBIT' AND u.payer_vpa IS NOT NULL AND u.payer_vpa LIKE '%@%'
                UNION
                -- D2E: cr_account -> cr_vpa and dr_account -> dr_vpa
                SELECT DISTINCT a.acct_idx, LOWER(TRIM(h.cr_vpa)) AS vpa
                FROM read_parquet('{d2e_p}/*.parquet') h
                JOIN read_parquet('{acct_map_path}') a
                  ON a.bank_id = 'BNK_1DKTCR5W5B' AND a.native_acct_no = CAST(h.cr_account AS VARCHAR)
                WHERE h.cr_account NOT LIKE 'XX%' AND h.cr_vpa IS NOT NULL AND h.cr_vpa LIKE '%@%'
                UNION
                SELECT DISTINCT a.acct_idx, LOWER(TRIM(h.dr_vpa)) AS vpa
                FROM read_parquet('{d2e_p}/*.parquet') h
                JOIN read_parquet('{acct_map_path}') a
                  ON a.bank_id = 'BNK_1DKTCR5W5B' AND a.native_acct_no = CAST(h.dr_account AS VARCHAR)
                WHERE h.dr_account NOT LIKE 'XX%' AND h.dr_vpa IS NOT NULL AND h.dr_vpa LIKE '%@%'
                UNION
                -- S5 vpa_directory (covers all 5 banks for accounts seen in S5!)
                SELECT DISTINCT a.acct_idx, LOWER(TRIM(v.vpa)) AS vpa
                FROM read_parquet('{s5_vp}/*.parquet') v
                JOIN read_parquet('{acct_map_path}') a ON a.account_id = v.account_id
                WHERE v.vpa IS NOT NULL AND v.vpa LIKE '%@%'
            ),
            -- Filter out hyper-shared merchant/generic VPAs (> 5 accounts) so mapping stays clean
            vpa_deg AS (SELECT vpa FROM own_vpas GROUP BY 1 HAVING COUNT(DISTINCT acct_idx) <= 3),
            pr AS (
                SELECT LOWER(TRIM(payee_identifier)) AS vpa, payee_ref,
                       TRY_CAST(vpa_created_date AS DATE) AS vpa_created_date
                FROM read_parquet('{d3_pr}')
                WHERE payee_identifier IS NOT NULL AND payee_identifier LIKE '%@%'
            )
            SELECT DISTINCT o.acct_idx::INT32 AS acct_idx,
                            pr.payee_ref,
                            pr.vpa_created_date
            FROM own_vpas o
            JOIN vpa_deg vd ON o.vpa = vd.vpa
            JOIN pr ON o.vpa = pr.vpa
        ) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    cnt = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT acct_idx) FROM read_parquet('{posix(out_p)}')").fetchone()
    print(f"[1B DONE] Own-VPA -> D3 payee_ref map: {cnt[0]:,} links across {cnt[1]:,} accounts ({time.time()-t0:.1f}s)", flush=True)
    clean_duckdb_tmp()
    return out_p


def compute_quarterly_rrn_and_vpa_features(con, acct_map_df: pd.DataFrame, vpa_map_path: Path) -> None:
    """Step 1C: Compute 44 pure per-quarter (Q1..Q8) directed RRN + scam-receiver + inbound own-VPA features."""
    n_accts = len(acct_map_df)
    acct_ids = acct_map_df["account_id"].values
    acct_idx_s = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_ids)

    d3p = posix(D3_ROOT)
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    oof_s = posix(OUTPUT_DIR / "d3_track_c_oof_session_scores.parquet")
    ev_s = posix(OUTPUT_DIR / "d3_track_c_eval_session_scores.parquet")

    # Pre-aggregate per-session interaction coercion flags (paste_flag, a11y_service_on) once
    ev_flags_p = OUT / "_sess_a11y_paste.parquet"
    if not ev_flags_p.exists():
        t0 = time.time()
        con.execute(
            f"""
            COPY (
                SELECT session_id,
                       MAX(CASE WHEN a11y_service_on OR paste_flag THEN 1 ELSE 0 END)::TINYINT AS has_a11y_paste
                FROM read_parquet('{d3p}/interaction_logs/events/*.parquet')
                WHERE a11y_service_on OR paste_flag
                GROUP BY 1
            ) TO '{posix(ev_flags_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        print(f"[1C] Cached session a11y/paste flags ({time.time()-t0:.1f}s)", flush=True)
        clean_duckdb_tmp()

    for q in range(1, 9):
        out_q = OUT / f"rrn_vpa_q{q}.parquet"
        if out_q.exists():
            print(f"  [1C Q{q}] cached", flush=True)
            continue

        qt = time.time()
        m_s, m_e, d_s, d_e = Q_META[q]
        sc_p = oof_s if q <= 6 else ev_s
        ep = posix(OUT / f"rrn_edges_q{q}.parquet")

        # 1. Per-quarter unsupervised behavioral arrays (pt_r, fpk, cr_amt)
        tx = con.execute(
            f"""
            SELECT account_id,
                   (day_passthrough_amt / (cr_amt + 1.0))::FLOAT AS pt_r,
                   ((day_passthrough_amt / (cr_amt + 1.0)) * (rapid_cr_dr_1h_cnt / (txn_cnt + 1.0)))::FLOAT AS fpk,
                   cr_amt::FLOAT AS cr_amt
            FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q}
            """
        ).df()
        pt_v = np.zeros(n_accts, dtype=np.float32)
        fpk_v = np.zeros(n_accts, dtype=np.float32)
        hipt_v = np.zeros(n_accts, dtype=np.float32)
        ti = tx["account_id"].map(acct_idx_s).dropna()
        ri = ti.values.astype(np.int32)
        pt_v[ri] = np.nan_to_num(tx.loc[ti.index, "pt_r"].values, nan=0.0)
        fpk_v[ri] = np.nan_to_num(tx.loc[ti.index, "fpk"].values, nan=0.0)
        cr_a = np.nan_to_num(tx.loc[ti.index, "cr_amt"].values, nan=0.0)
        hipt_v[ri] = ((pt_v[ri] > 0.25) & (cr_a > 30000.0)).astype(np.float32)
        del tx, ti, ri, cr_a

        # 2. Per-quarter scam/coerced victim sender signals (from D3 sessions + Track-C OOF/eval scores + a11y/paste)
        sc_df = con.execute(
            f"""
            WITH s AS (
                SELECT s.session_id, s.account_id,
                       COALESCE(sc.sess_fraud_score, 0.0)::FLOAT AS fsc,
                       CASE WHEN s.active_call_flag THEN 1 ELSE 0 END AS c_call,
                       CASE WHEN s.screen_share_flag THEN 1 ELSE 0 END AS c_scr,
                       CASE WHEN s.new_payee_added AND (s.active_call_flag OR s.screen_share_flag) THEN 1 ELSE 0 END AS c_coerced,
                       COALESCE(ev.has_a11y_paste, 0) AS c_a11y
                FROM read_parquet('{d3p}/devices/sessions/*.parquet') s
                LEFT JOIN read_parquet('{sc_p}') sc ON s.session_id = sc.session_id
                LEFT JOIN read_parquet('{posix(ev_flags_p)}') ev ON s.session_id = ev.session_id
                WHERE CAST(s.start_ts AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                  AND (COALESCE(sc.sess_fraud_score, 0.0) >= 0.35 OR s.active_call_flag OR s.screen_share_flag OR COALESCE(ev.has_a11y_paste, 0) = 1)
            )
            SELECT account_id,
                   MAX(fsc)::FLOAT AS max_scam,
                   SUM(CASE WHEN fsc >= 0.5 THEN fsc ELSE 0.0 END)::FLOAT AS sum_scam50,
                   MAX(CASE WHEN fsc >= 0.5 THEN 1 ELSE 0 END)::FLOAT AS is_scam50,
                   MAX(CASE WHEN fsc >= 0.8 THEN 1 ELSE 0 END)::FLOAT AS is_scam80,
                   MAX(c_call)::FLOAT AS has_call,
                   MAX(c_scr)::FLOAT AS has_scr,
                   MAX(c_coerced)::FLOAT AS has_coerced,
                   MAX(c_a11y)::FLOAT AS has_a11y
            FROM s GROUP BY 1
            """
        ).df()
        scam_max = np.zeros(n_accts, dtype=np.float32)
        scam50 = np.zeros(n_accts, dtype=np.float32)
        scam80 = np.zeros(n_accts, dtype=np.float32)
        has_call = np.zeros(n_accts, dtype=np.float32)
        has_scr = np.zeros(n_accts, dtype=np.float32)
        has_a11y = np.zeros(n_accts, dtype=np.float32)
        if len(sc_df):
            si = sc_df["account_id"].map(acct_idx_s).dropna()
            sri = si.values.astype(np.int32)
            sv = sc_df.loc[si.index]
            scam_max[sri] = sv["max_scam"].values
            scam50[sri] = sv["is_scam50"].values
            scam80[sri] = sv["is_scam80"].values
            has_call[sri] = sv["has_call"].values
            has_scr[sri] = sv["has_scr"].values
            has_a11y[sri] = sv["has_a11y"].values
        del sc_df

        # 3. Vectorized sparse directed 5-bank RRN graph propagation (1-hop IN, 1-hop OUT, reciprocity, & 2-hop scam!)
        ed = pd.read_parquet(ep)
        src = ed["src_idx"].values.astype(np.int32)
        dst = ed["dst_idx"].values.astype(np.int32)
        amt = np.clip(ed["amt"].values.astype(np.float32), 0.0, 1e11)
        ntx = ed["n_txns"].values.astype(np.float32)
        ex_dir = ed["is_exact_dir"].values.astype(np.float32)
        del ed

        # Sparse matrices: G_in[dst, src] = amt (so G_in @ x aggregates over INBOUND senders src -> dst!)
        #                  G_out[src, dst] = amt (so G_out @ x aggregates over OUTBOUND receivers dst <- src!)
        G_in_amt = sparse.csr_matrix((amt, (dst, src)), shape=(n_accts, n_accts), dtype=np.float32)
        G_in_bin = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(n_accts, n_accts), dtype=np.float32)
        G_in_tx = sparse.csr_matrix((ntx, (dst, src)), shape=(n_accts, n_accts), dtype=np.float32)
        G_out_amt = G_in_amt.T.tocsr()
        G_out_bin = G_in_bin.T.tocsr()
        G_out_tx = G_in_tx.T.tocsr()

        in_deg = np.asarray(G_in_bin.sum(axis=1)).ravel().astype(np.float32)
        out_deg = np.asarray(G_out_bin.sum(axis=1)).ravel().astype(np.float32)
        in_txns = np.asarray(G_in_tx.sum(axis=1)).ravel().astype(np.float32)
        out_txns = np.asarray(G_out_tx.sum(axis=1)).ravel().astype(np.float32)
        in_amt = np.asarray(G_in_amt.sum(axis=1)).ravel().astype(np.float32)
        out_amt = np.asarray(G_out_amt.sum(axis=1)).ravel().astype(np.float32)

        # Exact round-trip reciprocity (A->B AND B->A inside same quarter!)
        recip_cnt = np.asarray(G_in_bin.multiply(G_out_bin).sum(axis=1)).ravel().astype(np.float32)

        # Helper for fast scatter-max over sparse edges
        def scatter_max(idx_arr: np.ndarray, val_arr: np.ndarray) -> np.ndarray:
            out = np.zeros(n_accts, dtype=np.float32)
            np.maximum.at(out, idx_arr, val_arr)
            return out

        # Victim-to-Mule inbound signals (src is scam/coerced victim -> dst is potential Layer-1 mule!)
        rx_scam_max = scatter_max(dst, scam_max[src])
        rx_scam_sum = G_in_bin.dot(scam_max)
        rx_scam_cnt50 = G_in_bin.dot(scam50)
        rx_scam_cnt80 = G_in_bin.dot(scam80)
        rx_scam_amt = G_in_amt.dot(scam50)
        rx_call_cnt = G_in_bin.dot(has_call)
        rx_scr_cnt = G_in_bin.dot(has_scr)
        rx_a11y_cnt = G_in_bin.dot(has_a11y)

        # 2-Hop Victim -> Layer-1 -> Layer-2 Scam Proceeds Propagation!
        l1_scam_flag = (rx_scam_cnt50 >= 1.0).astype(np.float32)
        rx_2hop_scam_cnt = G_in_bin.dot(l1_scam_flag)
        rx_2hop_scam_score = scatter_max(dst, rx_scam_max[src])

        # Inbound & Outbound high-pass-through mule chain propagation (strictly unsupervised!)
        in_hipt_cnt = G_in_bin.dot(hipt_v)
        in_hipt_amt = G_in_amt.dot(hipt_v)
        in_max_pt = scatter_max(dst, pt_v[src])
        in_wmean_pt = G_in_amt.dot(pt_v) / (in_amt + 1.0)
        in_max_fpk = scatter_max(dst, fpk_v[src])

        out_hipt_cnt = G_out_bin.dot(hipt_v)
        out_hipt_amt = G_out_amt.dot(hipt_v)
        out_max_pt = scatter_max(src, pt_v[dst])
        out_wmean_pt = G_out_amt.dot(pt_v) / (out_amt + 1.0)
        out_max_fpk = scatter_max(src, fpk_v[dst])

        # Exact-direction inbound/outbound count (excluding within-D2B ambiguous pairs)
        exact_in_deg = np.bincount(dst, weights=ex_dir, minlength=n_accts).astype(np.float32)

        del G_in_amt, G_in_bin, G_in_tx, G_out_amt, G_out_bin, G_out_tx, src, dst, amt, ntx, ex_dir
        gc.collect()

        # 4. Inbound Own-VPA D3 payee_daily_payers & D3/network per-quarter features!
        # Register temporary scam/hipt sender table for SQL join onto D3/network!
        sender_tbl = pd.DataFrame({
            "sender_acct_id": acct_ids[(scam50 > 0) | (hipt_v > 0)],
            "s_scam": scam50[(scam50 > 0) | (hipt_v > 0)],
            "s_hipt": hipt_v[(scam50 > 0) | (hipt_v > 0)],
        })
        con.register("tmp_senders", sender_tbl)
        vpa_df = con.execute(
            f"""
            WITH vm AS (
                SELECT acct_idx, payee_ref,
                       GREATEST(date_diff('day', vpa_created_date, DATE '{d_e}'), 0)::FLOAT AS vpa_age_days
                FROM read_parquet('{posix(vpa_map_path)}')
            ),
            pdp AS (
                SELECT payee_ref,
                       MAX(distinct_payers)::FLOAT AS max_dp,
                       QUANTILE_CONT(distinct_payers, 0.90)::FLOAT AS p90_dp,
                       SUM(distinct_payers)::FLOAT AS sum_dp,
                       COUNT(*)::FLOAT AS act_days,
                       SUM(CASE WHEN distinct_payers >= 3 THEN 1 ELSE 0 END)::FLOAT AS ge3_days,
                       SUM(CASE WHEN distinct_payers >= 5 THEN 1 ELSE 0 END)::FLOAT AS ge5_days
                FROM read_parquet('{d3p}/payees/payee_daily_payers-*.parquet')
                WHERE CAST(date AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
                GROUP BY 1
            ),
            in_net AS (
                SELECT n.payee_ref,
                       COUNT(DISTINCT n.account_id)::FLOAT AS in_senders,
                       SUM(n.n_txn)::FLOAT AS in_txns,
                       SUM(n.amount)::FLOAT AS in_amt,
                       SUM(CASE WHEN COALESCE(ts.s_scam, 0) > 0 THEN 1 ELSE 0 END)::FLOAT AS in_scam_senders,
                       SUM(CASE WHEN COALESCE(ts.s_hipt, 0) > 0 THEN 1 ELSE 0 END)::FLOAT AS in_hipt_senders,
                       SUM(CASE WHEN COALESCE(ts.s_hipt, 0) > 0 THEN n.amount ELSE 0.0 END)::FLOAT AS in_hipt_amt
                FROM read_parquet('{d3p}/network/*/*.parquet') n
                JOIN (SELECT DISTINCT payee_ref FROM vm) refs ON n.payee_ref = refs.payee_ref
                LEFT JOIN tmp_senders ts ON n.account_id = ts.sender_acct_id
                WHERE n.month >= {m_s} AND n.month <= {m_e}
                GROUP BY 1
            )
            SELECT vm.acct_idx,
                   1.0::FLOAT AS own_vpa_matched,
                   MIN(vm.vpa_age_days)::FLOAT AS own_vpa_age_days,
                   MAX(COALESCE(pdp.max_dp, 0))::FLOAT AS own_vpa_in_max_dp,
                   MAX(COALESCE(pdp.p90_dp, 0))::FLOAT AS own_vpa_in_p90_dp,
                   SUM(COALESCE(pdp.sum_dp, 0))::FLOAT AS own_vpa_in_sum_dp,
                   MAX(COALESCE(pdp.act_days, 0))::FLOAT AS own_vpa_in_act_days,
                   SUM(COALESCE(pdp.ge3_days, 0))::FLOAT AS own_vpa_in_ge3_days,
                   SUM(COALESCE(pdp.ge5_days, 0))::FLOAT AS own_vpa_in_ge5_days,
                   SUM(COALESCE(in_net.in_senders, 0))::FLOAT AS own_vpa_in_senders,
                   SUM(COALESCE(in_net.in_txns, 0))::FLOAT AS own_vpa_in_txns,
                   LN(1.0 + GREATEST(SUM(COALESCE(in_net.in_amt, 0)), 0.0))::FLOAT AS own_vpa_in_amt_log,
                   SUM(COALESCE(in_net.in_scam_senders, 0))::FLOAT AS own_vpa_in_scam_senders,
                   SUM(COALESCE(in_net.in_hipt_senders, 0))::FLOAT AS own_vpa_in_hipt_senders,
                   (SUM(COALESCE(in_net.in_hipt_amt, 0)) / (SUM(COALESCE(in_net.in_amt, 0)) + 1.0))::FLOAT AS own_vpa_in_hipt_share
            FROM vm
            LEFT JOIN pdp ON vm.payee_ref = pdp.payee_ref
            LEFT JOIN in_net ON vm.payee_ref = in_net.payee_ref
            GROUP BY 1
            """
        ).df()
        con.unregister("tmp_senders")
        del sender_tbl

        vpa_cols = [c for c in vpa_df.columns if c != "acct_idx"]
        vpa_mat = np.zeros((n_accts, len(vpa_cols)), dtype=np.float32)
        if len(vpa_df):
            vi = vpa_df["acct_idx"].values.astype(np.int32)
            vpa_mat[vi] = np.nan_to_num(vpa_df[vpa_cols].to_numpy(dtype=np.float32), nan=0.0)
        del vpa_df

        # Assemble clean float32 DataFrame for Quarter q
        out_df = pd.DataFrame({
            "account_id": acct_ids,
            "rrn_in_deg": in_deg,
            "rrn_out_deg": out_deg,
            "rrn_exact_in_deg": exact_in_deg,
            "rrn_in_out_deg_ratio": (in_deg / (out_deg + 1.0)).astype(np.float32),
            "rrn_in_txns": in_txns,
            "rrn_out_txns": out_txns,
            "rrn_in_amt_log": np.log1p(in_amt).astype(np.float32),
            "rrn_out_amt_log": np.log1p(out_amt).astype(np.float32),
            "rrn_retention_ratio": ((in_amt - out_amt) / (in_amt + 1.0)).astype(np.float32),
            "rrn_sym_ratio": (1.0 - np.abs(in_amt - out_amt) / (in_amt + out_amt + 1.0)).astype(np.float32),
            "rrn_recip_cnt": recip_cnt,
            "rrn_rx_scam_max_score": rx_scam_max,
            "rrn_rx_scam_sum_score": rx_scam_sum.astype(np.float32),
            "rrn_rx_scam_cnt50": rx_scam_cnt50.astype(np.float32),
            "rrn_rx_scam_cnt80": rx_scam_cnt80.astype(np.float32),
            "rrn_rx_scam_amt_log": np.log1p(rx_scam_amt).astype(np.float32),
            "rrn_rx_scam_amt_share": (rx_scam_amt / (in_amt + 1.0)).astype(np.float32),
            "rrn_rx_coerced_call_cnt": rx_call_cnt.astype(np.float32),
            "rrn_rx_screenshare_cnt": rx_scr_cnt.astype(np.float32),
            "rrn_rx_a11y_paste_cnt": rx_a11y_cnt.astype(np.float32),
            "rrn_rx_2hop_scam_cnt": rx_2hop_scam_cnt.astype(np.float32),
            "rrn_rx_2hop_scam_score": rx_2hop_scam_score,
            "rrn_in_hipt_cnt": in_hipt_cnt.astype(np.float32),
            "rrn_in_hipt_amt_share": (in_hipt_amt / (in_amt + 1.0)).astype(np.float32),
            "rrn_in_max_src_pt": in_max_pt,
            "rrn_in_wmean_src_pt": in_wmean_pt.astype(np.float32),
            "rrn_in_max_src_fpk": in_max_fpk,
            "rrn_out_hipt_cnt": out_hipt_cnt.astype(np.float32),
            "rrn_out_hipt_amt_share": (out_hipt_amt / (out_amt + 1.0)).astype(np.float32),
            "rrn_out_max_dst_pt": out_max_pt,
            "rrn_out_wmean_dst_pt": out_wmean_pt.astype(np.float32),
            "rrn_out_max_dst_fpk": out_max_fpk,
            "rrn_chain_in_x_out_pt": (in_max_pt * out_max_pt).astype(np.float32),
        })
        for j, cname in enumerate(vpa_cols):
            out_df[cname] = vpa_mat[:, j]

        out_df.to_parquet(out_q, index=False, compression="zstd")
        print(
            f"  [1C Q{q}] saved {out_df.shape[1]-1} features | rrn_active={(in_deg+out_deg>0).sum():,} | "
            f"rx_scam50={(rx_scam_cnt50>0).sum():,} | own_vpa_dp={(vpa_mat[:,2]>0).sum():,} ({time.time()-qt:.1f}s)",
            flush=True,
        )
        del out_df, vpa_mat
        clean_duckdb_tmp()

    ev_flags_p.unlink(missing_ok=True)


def main():
    t0 = time.time()
    print("=== PHASE 1: 5-BANK DIRECTED RRN GRAPH & OWN-VPA INBOUND FEATURES ===", flush=True)
    check_resources("phase1_start", min_disk_gib=4.0)

    mf = pd.read_parquet(
        FEATURES_DIR / "account_master_folds.parquet",
        columns=["account_id", "bank_id", "native_acct_no"],
    ).reset_index(drop=True)
    mf["acct_idx"] = np.arange(len(mf), dtype=np.int32)
    acct_map_p = OUT / "acct_idx_map.parquet"
    mf.to_parquet(acct_map_p, index=False)

    con = make_duckdb(memory_limit="4GB", threads=4)
    try:
        build_rrn_edges_all_quarters(con, posix(acct_map_p))
        vpa_map_p = build_own_vpa_to_payee_ref_map(con, posix(acct_map_p))
        compute_quarterly_rrn_and_vpa_features(con, mf, vpa_map_p)
    finally:
        con.close()
        clean_duckdb_tmp()

    res = check_resources("phase1_done", min_disk_gib=3.0)
    print(f"=== PHASE 1 COMPLETE in {(time.time()-t0)/60:.1f} min | free_disk={res['free_disk_gib']:.2f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
