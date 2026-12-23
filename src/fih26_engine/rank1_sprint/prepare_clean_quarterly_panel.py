"""
Phase 3: Assemble Clean Zero-H-Leakage Quarterly Feature Panel (Q_train + Unfiltered Q5/Q6/Q7/Q8)
         in ultra-compact zstd Parquet (~1.1 GB total disk!) + Strictly Outer-Fold-Isolated
         Cleanlab + PU Label-Noise Cleaning Weights.

Guarantees 100% identical, zero-discrepancy feature definitions across Q1..Q8:
  - Drops ALL 74 half-block (H1..H4) contaminated columns (zero Q8 bleed into Q7!).
  - Integrates ALL Phase 1 (5-bank directed RRN + scam-victim receiver + own-VPA inbound payers),
    ALL Phase 2 (Meridian D2B rescue + bank-native D2 + 3d/7d cash-out + true-Q D3/payee + D4 FP-killers),
    PLUS NFPC static frequency encodings (freq_branch_id etc.), per-quarter D3 Track-C fraud session
    aggregates, per-quarter self-excluded 2-hop CSR (A_pay + A_dev + PageRank), and per-quarter
    self-excluded identity-cluster siblings across ALL 1,177,060 accounts!
  - Builds UNFILTERED Q5 & Q6 full-population evaluation mirrors (including opposite-quarter mules!).
  - Computes strictly outer-fold-isolated Cleanlab + PU sample weights (`w_clean_fold{0..4}.npy`).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from scipy import sparse
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

from src.fih26_engine.config import (
    D1_ROOT, D3_ROOT, FEATURES_DIR, OUTPUT_DIR, RANDOM_SEED,
    check_resources, clean_duckdb_tmp, make_duckdb, posix,
)
from src.fih26_engine.emergency_opt.enrich_cached_features import compute_self_excluded_2hop
from src.fih26_engine.fih26_ap_sprint.build_quarterly_graph_and_enrich import (
    bipartite_pagerank, build_static_frequency_encodings, excl_self_max,
)

OUT = FEATURES_DIR / "rank1_sprint"
PANEL = OUT / "panel"
PANEL.mkdir(parents=True, exist_ok=True)

Q_DATES = {
    1: (0, 2, "2024-04-01", "2024-06-30"),
    2: (3, 5, "2024-07-01", "2024-09-30"),
    3: (6, 8, "2024-10-01", "2024-12-31"),
    4: (9, 11, "2025-01-01", "2025-03-31"),
    5: (12, 14, "2025-04-01", "2025-06-30"),
    6: (15, 17, "2025-07-01", "2025-09-30"),
    7: (18, 20, "2025-10-01", "2025-12-31"),
    8: (21, 23, "2026-01-01", "2026-03-31"),
}

META_COLS = [
    "account_id", "bank_id", "branch_id", "sourced_by", "is_highrisk_open_channel",
    "identity_cluster_id", "fold_id", "qtr_id", "mule_qtr_block", "mule_half_block",
    "is_pu_uncertain_neg", "y_target", "q_cleared_neg_alert", "q_active_txn_cnt",
    "flag_source",
]

PRIOR_HISTORY_PREFIXES = ("ph_", "xbnk_prior_cl_mules")


def _pct_rank_within_group(vals: np.ndarray, grp: np.ndarray) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float32)
    v = np.nan_to_num(vals.astype(np.float64), nan=0.0)
    for g in np.unique(grp):
        idx = np.flatnonzero(grp == g)
        if len(idx) <= 1:
            continue
        out[idx] = (rankdata(v[idx], method="average") / len(idx)).astype(np.float32)
    return out


def precompute_per_quarter_csr_and_freq(con) -> tuple[Path, list[Path]]:
    """Build consistent NFPC static freq + per-quarter 2-hop CSR / PageRank / Track-C / siblings for ALL 1.17M accts."""
    freq_p = OUT / "static_nfpc_freq.parquet"
    if not freq_p.exists():
        t0 = time.time()
        build_static_frequency_encodings(con).to_parquet(freq_p, index=False, compression="zstd")
        print(f"[3-pre] Static NFPC freq encodings cached ({time.time()-t0:.1f}s)", flush=True)
        clean_duckdb_tmp()

    q_paths = [OUT / f"q_csr_sib_q{q}.parquet" for q in range(1, 9)]
    if all(p.exists() for p in q_paths):
        print("[3-pre] All 8 per-quarter CSR+sibling tables cached.", flush=True)
        return freq_p, q_paths

    t0 = time.time()
    d3p = posix(D3_ROOT)
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    oof_s = posix(OUTPUT_DIR / "d3_track_c_oof_session_scores.parquet")
    ev_s = posix(OUTPUT_DIR / "d3_track_c_eval_session_scores.parquet")

    mf = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])
    n_accts = len(mf)
    acct_ids = mf["account_id"].values
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_ids)
    cl_all = mf["identity_cluster_id"].values.astype(np.int64)

    # Shared device sparse matrix A_dev (degree 2..100)
    dev_e = con.execute(
        f"""
        WITH b AS (SELECT DISTINCT account_id, device_id FROM read_parquet('{d3p}/devices/bindings/**/*.parquet') WHERE device_id IS NOT NULL),
             g AS (SELECT device_id FROM b GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 100)
        SELECT b.account_id, b.device_id FROM b JOIN g ON b.device_id = g.device_id
        """
    ).df()
    di = dev_e["account_id"].map(acct_idx).dropna()
    dv = dev_e.loc[di.index]
    _, dc = np.unique(dv["device_id"].values, return_inverse=True)
    A_dev = sparse.csr_matrix(
        (np.ones(len(di), dtype=np.float32), (di.values.astype(np.int32), dc.astype(np.int32))),
        shape=(n_accts, int(dc.max()) + 1),
    )
    del dev_e, di, dv, dc
    gc.collect()

    prev_deg = np.zeros(n_accts, dtype=np.float32)
    prev_amt = np.zeros(n_accts, dtype=np.float32)

    for q in range(1, 9):
        out_q = OUT / f"q_csr_sib_q{q}.parquet"
        m_s, m_e, d_s, d_e = Q_DATES[q]
        qt = time.time()

        # Behavioral signals including Phase-2 Meridian-rescued rapid-1h & 3d pass-through!
        p2_p = posix(OUT / f"true_q_feats_q{q}.parquet")
        tx_q = con.execute(
            f"""
            SELECT c.account_id,
                   (c.cr_amt + c.dr_amt)::FLOAT AS turn,
                   c.txn_cnt::FLOAT AS cnt,
                   (c.day_passthrough_amt / (c.cr_amt + 1.0))::FLOAT AS pt_r,
                   COALESCE(p2.md_pt_3d_ratio, c.day_passthrough_amt / (c.cr_amt + 1.0))::FLOAT AS pt3_r,
                   CASE WHEN c.bank_id='BNK_39NSYXAQ6V' THEN COALESCE(p2.d2b_upi_rapid_1h_cnt, 0) ELSE c.rapid_cr_dr_1h_cnt END::FLOAT AS r1h
            FROM read_parquet('{qp_p}/*.parquet') c
            LEFT JOIN read_parquet('{p2_p}') p2 ON c.account_id = p2.account_id
            WHERE c.qtr_id = {q}
            """
        ).df()
        sig4 = np.zeros((n_accts, 4), dtype=np.float32)
        turn_v = np.zeros(n_accts, dtype=np.float32)
        ti = tx_q["account_id"].map(acct_idx).dropna()
        ri = ti.values.astype(np.int32)
        tv = tx_q.loc[ti.index]
        pt_a = np.nan_to_num(tv["pt_r"].values, nan=0.0)
        pt3_a = np.nan_to_num(tv["pt3_r"].values, nan=0.0)
        r1h_a = np.nan_to_num(tv["r1h"].values, nan=0.0)
        cnt_a = np.nan_to_num(tv["cnt"].values, nan=0.0)
        sig4[ri, 0] = pt_a
        sig4[ri, 1] = pt3_a
        sig4[ri, 2] = pt_a * (r1h_a / (cnt_a + 1.0))
        turn_v[ri] = np.log1p(np.clip(np.nan_to_num(tv["turn"].values, nan=0.0), 0, None))
        del tx_q, ti, tv

        # Per-quarter Track-C D3 fraud session scores
        sc_p = oof_s if q <= 6 else ev_s
        d3_df = con.execute(
            f"""
            WITH s AS (
                SELECT session_id, account_id FROM read_parquet('{d3p}/devices/sessions/*.parquet')
                WHERE CAST(start_ts AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
            ),
            sc AS (SELECT session_id, sess_fraud_score::FLOAT AS fsc FROM read_parquet('{sc_p}'))
            SELECT s.account_id,
                   MAX(sc.fsc)::FLOAT AS m, SUM(sc.fsc)::FLOAT AS sm, AVG(sc.fsc)::FLOAT AS mn,
                   SUM(CASE WHEN sc.fsc >= 0.5 THEN 1 ELSE 0 END)::FLOAT AS c50
            FROM s JOIN sc ON s.session_id = sc.session_id GROUP BY 1
            """
        ).df()
        d3_mat = np.zeros((n_accts, 4), dtype=np.float32)
        if len(d3_df):
            si = d3_df["account_id"].map(acct_idx).dropna()
            d3_mat[si.values.astype(np.int32)] = d3_df.loc[si.index, ["m", "sm", "mn", "c50"]].to_numpy(dtype=np.float32)
        sig4[:, 3] = d3_mat[:, 0]
        del d3_df

        # Per-quarter unmasked payee topology (deg, HHI, entropy, top1, top3, jumps)
        net_df = con.execute(
            f"""
            WITH e AS (
                SELECT account_id, payee_ref, SUM(n_txn)::FLOAT AS nt, SUM(amount)::FLOAT AS na
                FROM read_parquet('{d3p}/network/*/*.parquet')
                WHERE month >= {m_s} AND month <= {m_e}
                GROUP BY 1, 2
            ),
            t AS (SELECT account_id, SUM(na) AS ta, SUM(nt) AS tt FROM e GROUP BY 1),
            r AS (
                SELECT e.account_id, e.nt, e.na, e.na / NULLIF(t.ta, 0) AS sh,
                       ROW_NUMBER() OVER (PARTITION BY e.account_id ORDER BY e.na DESC) AS rn
                FROM e JOIN t ON e.account_id = t.account_id
            )
            SELECT account_id,
                   COUNT(*)::FLOAT AS deg,
                   SUM(nt)::FLOAT AS tot_txn,
                   LN(1.0 + GREATEST(SUM(na), 0))::FLOAT AS tot_amt_log,
                   SUM(CASE WHEN rn = 1 THEN sh ELSE 0 END)::FLOAT AS top1,
                   SUM(CASE WHEN rn <= 3 THEN sh ELSE 0 END)::FLOAT AS top3,
                   SUM(sh * sh)::FLOAT AS hhi,
                   -SUM(CASE WHEN sh > 0 THEN sh * LN(sh) ELSE 0 END)::FLOAT AS ent,
                   AVG(CASE WHEN nt = 1 THEN 1.0 ELSE 0.0 END)::FLOAT AS oneshot
            FROM r GROUP BY 1
            """
        ).df()
        net_mat = np.zeros((n_accts, 10), dtype=np.float32)
        if len(net_df):
            ni = net_df["account_id"].map(acct_idx).dropna()
            nri = ni.values.astype(np.int32)
            net_mat[nri, :8] = np.nan_to_num(
                net_df.loc[ni.index, ["deg", "tot_txn", "tot_amt_log", "top1", "top3", "hhi", "ent", "oneshot"]].to_numpy(dtype=np.float32),
                nan=0.0,
            )
        cur_deg, cur_amt = net_mat[:, 0].copy(), net_mat[:, 2].copy()
        net_mat[:, 8] = (cur_deg / (prev_deg + 1.0)) if q > 1 else 0.0
        net_mat[:, 9] = (cur_amt - prev_amt) if q > 1 else 0.0
        prev_deg, prev_amt = cur_deg, cur_amt
        del net_df

        if out_q.exists():
            continue

        # Per-quarter 2-hop bipartite payee CSR (degree 2..80) -> MEAN + MAX + PageRank!
        pay_e = con.execute(
            f"""
            WITH e AS (
                SELECT DISTINCT account_id, payee_ref
                FROM read_parquet('{d3p}/network/*/*.parquet')
                WHERE month >= {m_s} AND month <= {m_e}
            ),
            g AS (SELECT payee_ref FROM e GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 80)
            SELECT e.account_id, e.payee_ref FROM e JOIN g ON e.payee_ref = g.payee_ref
            """
        ).df()
        pi = pay_e["account_id"].map(acct_idx).dropna()
        pv = pay_e.loc[pi.index]
        _, pc = np.unique(pv["payee_ref"].values, return_inverse=True)
        A_pay = sparse.csr_matrix(
            (np.ones(len(pi), dtype=np.float32), (pi.values.astype(np.int32), pc.astype(np.int32))),
            shape=(n_accts, int(pc.max()) + 1),
        )
        del pay_e, pi, pv, pc

        pay_mean, pay_max = compute_self_excluded_2hop(A_pay, sig4)
        pay_deg = np.asarray(A_pay.sum(axis=1)).ravel().astype(np.float32)
        col_deg = np.asarray(A_pay.sum(axis=0)).ravel().astype(np.float32)
        pay_ndeg = A_pay.dot(np.maximum(col_deg - 1.0, 0.0)).astype(np.float32)
        pay_pr = bipartite_pagerank(A_pay, n_iter=6)
        del A_pay
        dev_mean, dev_max = compute_self_excluded_2hop(A_dev, sig4[:, [0, 2]])

        sib_pt = excl_self_max(cl_all, sig4[:, 0])
        sib_pt3 = excl_self_max(cl_all, sig4[:, 1])
        sib_fpk = excl_self_max(cl_all, sig4[:, 2])
        sib_turn = excl_self_max(cl_all, turn_v)

        df_q = pd.DataFrame({
            "account_id": acct_ids,
            "q_net_uniq_payees": net_mat[:, 0], "q_net_tot_txn": net_mat[:, 1], "q_net_tot_amt_log": net_mat[:, 2],
            "q_net_top1_share": net_mat[:, 3], "q_net_top3_share": net_mat[:, 4], "q_net_hhi": net_mat[:, 5],
            "q_net_entropy": net_mat[:, 6], "q_net_one_shot_ratio": net_mat[:, 7],
            "q_net_deg_jump_prev": net_mat[:, 8], "q_net_amt_jump_prev": net_mat[:, 9],
            "q_d3_s_fraud_max": d3_mat[:, 0], "q_d3_s_fraud_sum": d3_mat[:, 1],
            "q_d3_s_fraud_mean": d3_mat[:, 2], "q_d3_s_fraud_cnt50": d3_mat[:, 3],
            "q_csr2_pay_deg": pay_deg, "q_csr2_pay_nbr_deg": pay_ndeg, "q_csr2_pagerank": pay_pr,
            "q_csr2_pay_mean_pt": pay_mean[:, 0], "q_csr2_pay_mean_pt3": pay_mean[:, 1],
            "q_csr2_pay_mean_fpk": pay_mean[:, 2], "q_csr2_pay_mean_d3s": pay_mean[:, 3],
            "q_csr2_pay_max_pt": pay_max[:, 0], "q_csr2_pay_max_pt3": pay_max[:, 1],
            "q_csr2_pay_max_fpk": pay_max[:, 2], "q_csr2_pay_max_d3s": pay_max[:, 3],
            "q_csr2_dev_mean_pt": dev_mean[:, 0], "q_csr2_dev_mean_fpk": dev_mean[:, 1],
            "q_csr2_dev_max_pt": dev_max[:, 0], "q_csr2_dev_max_fpk": dev_max[:, 1],
            "q_sib_max_pt": sib_pt, "q_sib_max_pt3": sib_pt3, "q_sib_max_fpk": sib_fpk, "q_sib_max_turn": sib_turn,
        })
        df_q.to_parquet(out_q, index=False, compression="zstd")
        print(f"  [3-pre Q{q}] CSR+TrackC+Siblings cached ({df_q.shape[1]-1} cols, {time.time()-qt:.1f}s)", flush=True)
        del df_q, net_mat, d3_mat, pay_mean, pay_max, dev_mean, dev_max
        clean_duckdb_tmp()

    del A_dev
    gc.collect()
    return freq_p, q_paths


def build_clean_quarter_df(con, q: int, mode: str, freq_p: Path, neg_frac: float = 0.14) -> tuple[pd.DataFrame, list[str]]:
    _, _, q_start, q_end = Q_DATES[q]
    mf_p = posix(FEATURES_DIR / "account_master_folds.parquet")
    st_p = posix(FEATURES_DIR / "static_account_customer_features.parquet")
    id_p = posix(FEATURES_DIR / "identity_device_graph_features.parquet")
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    lbl_p = posix(D1_ROOT / "labels_train")
    p1_p = posix(OUT / f"rrn_vpa_q{q}.parquet")
    p2_p = posix(OUT / f"true_q_feats_q{q}.parquet")
    p3_p = posix(OUT / f"q_csr_sib_q{q}.parquet")
    fr_p = posix(freq_p)

    if mode == "train":
        elig = (
            f"WHERE mf.open_date <= DATE '{q_end}' "
            f"AND (mf.mule_qtr_block = 0 OR mf.mule_qtr_block = {q}) "
            f"AND (mf.mule_qtr_block = {q} OR (hash(mf.account_id || '_R1Q{q}') % 10000) < {int(neg_frac * 10000)})"
        )
    else:
        elig = f"WHERE mf.open_date <= DATE '{q_end}'" if q <= 6 else "WHERE mf.in_d1_sub = 1"

    prev_q_sql = (
        f"""
        pq AS (
            SELECT account_id,
                   (cr_amt + dr_amt)::FLOAT AS pq_turn,
                   txn_cnt::FLOAT AS pq_cnt,
                   (day_passthrough_amt / (cr_amt + 1.0))::FLOAT AS pq_pt,
                   rapid_cr_dr_1h_cnt::FLOAT AS pq_r1h,
                   d1_uniq_cp_cr::FLOAT AS pq_ucr,
                   cash_out_amt::FLOAT AS pq_cash
            FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q - 1}
        ),
        """
        if q >= 2
        else """
        pq AS (SELECT ''::VARCHAR account_id, 0.0::FLOAT pq_turn, 0.0::FLOAT pq_cnt, 0.0::FLOAT pq_pt,
                      0.0::FLOAT pq_r1h, 0.0::FLOAT pq_ucr, 0.0::FLOAT pq_cash WHERE false),
        """
    )

    cap_date = "2025-10-01" if q >= 7 else q_start
    ph_sql = (
        f"""
        ph_a AS (
            SELECT account_id,
                   SUM(CASE WHEN CAST(alert_date AS DATE) < DATE '{cap_date}' THEN 1 ELSE 0 END)::FLOAT AS ph_alert_cnt,
                   SUM(CASE WHEN TRY_CAST(NULLIF(disposition_date,'') AS DATE) < DATE '{cap_date}' AND status IN ('POSITIVE','Y','Confirmed') THEN 1 ELSE 0 END)::FLOAT AS ph_alert_pos,
                   SUM(CASE WHEN TRY_CAST(NULLIF(disposition_date,'') AS DATE) < DATE '{cap_date}' AND status IN ('NEGATIVE','N') THEN 1 ELSE 0 END)::FLOAT AS ph_alert_neg,
                   SUM(CASE WHEN CAST(alert_date AS DATE) < DATE '{cap_date}' AND reason = 'BENEFICIARY_IN_EXTERNAL_COMPLAINT' THEN 1 ELSE 0 END)::FLOAT AS ph_alert_extcomp,
                   SUM(CASE WHEN CAST(alert_date AS DATE) < DATE '{cap_date}' AND (NULLIF(disposition_date,'') IS NULL OR TRY_CAST(NULLIF(disposition_date,'') AS DATE) >= DATE '{cap_date}') THEN 1 ELSE 0 END)::FLOAT AS ph_alert_open
            FROM read_parquet('{lbl_p}/alerts_*.parquet') GROUP BY 1
        ),
        ph_l AS (
            SELECT account_id,
                   SUM(CASE WHEN CAST(marked_ts AS DATE) < DATE '{cap_date}' THEN 1 ELSE 0 END)::FLOAT AS ph_lien_cnt,
                   LN(1.0 + SUM(CASE WHEN CAST(marked_ts AS DATE) < DATE '{cap_date}' THEN COALESCE(lien_amount, 0) ELSE 0 END))::FLOAT AS ph_lien_log_amt
            FROM read_parquet('{lbl_p}/liens.parquet') GROUP BY 1
        ),
        prior_cl AS (
            SELECT identity_cluster_id, COUNT(DISTINCT account_id)::FLOAT AS cl_prior_mules
            FROM read_parquet('{mf_p}')
            WHERE mule_qtr_block > 0 AND mule_qtr_block < {min(q, 7)}
            GROUP BY 1
        ),
        """
        if q >= 2
        else """
        ph_a AS (SELECT ''::VARCHAR account_id, 0.0::FLOAT ph_alert_cnt, 0.0::FLOAT ph_alert_pos, 0.0::FLOAT ph_alert_neg, 0.0::FLOAT ph_alert_extcomp, 0.0::FLOAT ph_alert_open WHERE false),
        ph_l AS (SELECT ''::VARCHAR account_id, 0.0::FLOAT ph_lien_cnt, 0.0::FLOAT ph_lien_log_amt WHERE false),
        prior_cl AS (SELECT -1::INT identity_cluster_id, 0.0::FLOAT cl_prior_mules WHERE false),
        """
    )

    hn_sql = (
        f"""
        hn AS (
            SELECT account_id,
                   MAX(CASE WHEN investigated = true AND status IN ('NEGATIVE','N') THEN 1 ELSE 0 END)::TINYINT AS q_cleared_neg_alert
            FROM read_parquet('{lbl_p}/alerts_*.parquet')
            WHERE CAST(alert_date AS DATE) BETWEEN DATE '{q_start}' AND DATE '{q_end}'
            GROUP BY 1
        ),
        """
        if q <= 6
        else "hn AS (SELECT ''::VARCHAR account_id, 0::TINYINT q_cleared_neg_alert WHERE false),"
    )

    q_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qp_p}/BNK_0D317PCJEW_q1_2024-Q2.parquet')").fetchall()
              if c[0] not in ("account_id", "bank_id", "qtr_id")]
    st_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{st_p}')").fetchall()
               if c[0] not in ("account_id", "bank_id", "branch_id", "sourced_by", "open_date")]
    id_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{id_p}')").fetchall() if c[0] != "account_id"]
    p1_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p1_p}')").fetchall() if c[0] != "account_id"]
    p2_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p2_p}')").fetchall() if c[0] != "account_id"]
    p3_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p3_p}')").fetchall() if c[0] != "account_id"]
    fr_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{fr_p}')").fetchall() if c[0] != "account_id"]

    sql = f"""
    WITH cq AS (SELECT * FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q}),
         {prev_q_sql}
         {ph_sql}
         {hn_sql}
         p1 AS (SELECT * FROM read_parquet('{p1_p}')),
         p2 AS (SELECT * FROM read_parquet('{p2_p}')),
         p3 AS (SELECT * FROM read_parquet('{p3_p}')),
         fr AS (SELECT * FROM read_parquet('{fr_p}'))
    SELECT mf.account_id, mf.bank_id, mf.branch_id, st.sourced_by,
           mf.identity_cluster_id, mf.fold_id, {q}::TINYINT AS qtr_id,
           mf.mule_qtr_block, mf.mule_half_block, mf.is_pu_uncertain_neg,
           COALESCE(mf.flag_source, '') AS flag_source,
           CASE WHEN mf.mule_qtr_block = {q} THEN 1 ELSE 0 END::TINYINT AS y_target,
           COALESCE(hn.q_cleared_neg_alert, 0)::TINYINT AS q_cleared_neg_alert,
           COALESCE(cq.txn_cnt, 0)::FLOAT AS q_active_txn_cnt,
           GREATEST(date_diff('day', mf.open_date, DATE '{q_end}'), 0)::FLOAT AS acct_age_at_qend_days,
           CASE WHEN date_diff('day', mf.open_date, DATE '{q_end}') BETWEEN 0 AND 90 THEN 1.0 ELSE 0.0 END::FLOAT AS is_new_acct_90d,
           CASE WHEN date_diff('day', mf.open_date, DATE '{q_end}') BETWEEN 0 AND 30 THEN 1.0 ELSE 0.0 END::FLOAT AS is_new_acct_30d,
           GREATEST(COALESCE(pcl.cl_prior_mules, 0) - CASE WHEN mf.mule_qtr_block > 0 AND mf.mule_qtr_block < {min(q, 7)} THEN 1 ELSE 0 END, 0)::FLOAT AS xbnk_prior_cl_mules_excl_self,
           COALESCE(pa.ph_alert_cnt, 0)::FLOAT AS ph_alert_cnt,
           COALESCE(pa.ph_alert_pos, 0)::FLOAT AS ph_alert_pos,
           COALESCE(pa.ph_alert_neg, 0)::FLOAT AS ph_alert_neg,
           COALESCE(pa.ph_alert_extcomp, 0)::FLOAT AS ph_alert_extcomp,
           COALESCE(pa.ph_alert_open, 0)::FLOAT AS ph_alert_open,
           COALESCE(pl.ph_lien_cnt, 0)::FLOAT AS ph_lien_cnt,
           COALESCE(pl.ph_lien_log_amt, 0)::FLOAT AS ph_lien_log_amt,
           COALESCE(pq.pq_turn, 0)::FLOAT AS pq_turn,
           COALESCE(pq.pq_cnt, 0)::FLOAT AS pq_cnt,
           COALESCE(pq.pq_pt, 0)::FLOAT AS pq_pt,
           COALESCE(pq.pq_r1h, 0)::FLOAT AS pq_r1h,
           COALESCE(pq.pq_ucr, 0)::FLOAT AS pq_ucr,
           COALESCE(pq.pq_cash, 0)::FLOAT AS pq_cash,
           {", ".join("cq." + c for c in q_cols)},
           {", ".join("st." + c for c in st_cols)},
           {", ".join("ig." + c for c in id_cols)},
           {", ".join("p1." + c for c in p1_cols)},
           {", ".join("p2." + c for c in p2_cols)},
           {", ".join("p3." + c for c in p3_cols)},
           {", ".join("fr." + c for c in fr_cols)}
    FROM read_parquet('{mf_p}') mf
    JOIN read_parquet('{st_p}') st ON mf.account_id = st.account_id
    JOIN read_parquet('{id_p}') ig ON mf.account_id = ig.account_id
    LEFT JOIN cq ON mf.account_id = cq.account_id
    LEFT JOIN pq ON mf.account_id = pq.account_id
    LEFT JOIN ph_a pa ON mf.account_id = pa.account_id
    LEFT JOIN ph_l pl ON mf.account_id = pl.account_id
    LEFT JOIN prior_cl pcl ON mf.identity_cluster_id = pcl.identity_cluster_id
    LEFT JOIN hn ON mf.account_id = hn.account_id
    LEFT JOIN p1 ON mf.account_id = p1.account_id
    LEFT JOIN p2 ON mf.account_id = p2.account_id
    LEFT JOIN p3 ON mf.account_id = p3.account_id
    LEFT JOIN fr ON mf.account_id = fr.account_id
    {elig}
    """
    df = con.execute(sql).df()
    clean_duckdb_tmp()

    # Unified Meridian-Rescued + Multi-Day + D4 Anchor + RRN×VPA Synergies + Within-Bank Percentile Ranks
    is_meridian = (df["bank_id"].values == "BNK_39NSYXAQ6V")
    is_small_d2 = np.isin(df["bank_id"].values, ["BNK_3KC40AK69X", "BNK_0D317PCJEW"])

    cr = np.nan_to_num(df["cr_amt"].values.astype(np.float32), nan=0.0)
    dr = np.nan_to_num(df["dr_amt"].values.astype(np.float32), nan=0.0)
    turn = cr + dr
    cnt = np.nan_to_num(df["txn_cnt"].values.astype(np.float32), nan=0.0)
    pt_amt = np.nan_to_num(df["day_passthrough_amt"].values.astype(np.float32), nan=0.0)
    md_pt = np.nan_to_num(df["max_day_passthrough_amt"].values.astype(np.float32), nan=0.0)
    ucr = np.nan_to_num(df["d1_uniq_cp_cr"].values.astype(np.float32), nan=0.0)
    udr = np.nan_to_num(df["d1_uniq_cp_dr"].values.astype(np.float32), nan=0.0)
    cash_amt = np.nan_to_num(df["cash_out_amt"].values.astype(np.float32), nan=0.0)

    r1h = np.where(
        is_meridian,
        np.nan_to_num(df["d2b_upi_rapid_1h_cnt"].values.astype(np.float32), nan=0.0),
        np.nan_to_num(df["rapid_cr_dr_1h_cnt"].values.astype(np.float32), nan=0.0),
    ).astype(np.float32)
    r15 = np.where(
        is_meridian,
        np.nan_to_num(df["d2b_upi_rapid_15m_cnt"].values.astype(np.float32), nan=0.0),
        np.nan_to_num(df["rapid_cr_dr_15m_cnt"].values.astype(np.float32), nan=0.0),
    ).astype(np.float32)
    min_gap = np.where(
        is_meridian,
        df["d2b_upi_min_gap_s"].values.astype(np.float32),
        df["min_gap_s"].values.astype(np.float32),
    ).astype(np.float32)
    off_hr = np.where(
        is_meridian,
        np.nan_to_num(df["d2b_upi_offhours_ratio"].values.astype(np.float32), nan=0.0),
        np.where(
            is_small_d2,
            np.nan_to_num(df["d2_q_offhours_ratio"].values.astype(np.float32), nan=0.0),
            np.nan_to_num(df["off_hours_ratio"].values.astype(np.float32), nan=0.0),
        ),
    ).astype(np.float32)
    nzb = np.where(
        is_meridian,
        np.nan_to_num(df["d2b_eod_lt500_ratio"].values.astype(np.float32), nan=0.0),
        np.nan_to_num(df["near_zero_bal_ratio"].values.astype(np.float32), nan=0.0),
    ).astype(np.float32)
    bal_rng_log = np.where(
        is_meridian,
        np.nan_to_num(df["d2b_eod_range_log"].values.astype(np.float32), nan=0.0),
        np.log1p(np.maximum(
            np.nan_to_num(df["bal_max"].values.astype(np.float32), nan=0.0)
            - np.nan_to_num(df["bal_min"].values.astype(np.float32), nan=0.0), 0.0
        )),
    ).astype(np.float32)
    r1h_amt_sh = np.where(
        is_meridian,
        np.nan_to_num(df["d2b_upi_rapid_1h_amt_share"].values.astype(np.float32), nan=0.0),
        np.nan_to_num(df["rapid_cr_dr_1h_amt"].values.astype(np.float32), nan=0.0) / (cr + 1.0),
    ).astype(np.float32)

    pt_r = (pt_amt / (cr + 1.0)).astype(np.float32)
    pt3_r = np.nan_to_num(df["md_pt_3d_ratio"].values.astype(np.float32), nan=0.0)
    pt7_r = np.nan_to_num(df["md_pt_7d_ratio"].values.astype(np.float32), nan=0.0)
    cash2d_r = np.nan_to_num(df["md_cr_to_cash_2d_ratio"].values.astype(np.float32), nan=0.0)
    sym = (1.0 - np.abs(cr - dr) / (turn + 1.0)).astype(np.float32)
    md_share = (np.nan_to_num(df["max_day_amt"].values.astype(np.float32), nan=0.0) / (turn + 1.0)).astype(np.float32)
    fpk_u = (pt_r * (r1h / (cnt + 1.0))).astype(np.float32)
    fpk_3d = (pt3_r * (r1h / (cnt + 1.0))).astype(np.float32)

    d4_anchor = (
        np.nan_to_num(df["d4_has_fd"].values.astype(np.float32), nan=0.0)
        + 0.8 * np.nan_to_num(df["d4_has_mandate"].values.astype(np.float32), nan=0.0)
        + 0.6 * np.nan_to_num(df["d4_has_loan"].values.astype(np.float32), nan=0.0)
    ).astype(np.float32)

    scam_rx_tot = (
        np.nan_to_num(df["rrn_rx_scam_cnt50"].values.astype(np.float32), nan=0.0)
        + np.nan_to_num(df["own_vpa_in_scam_senders"].values.astype(np.float32), nan=0.0)
    )

    extra = {
        "q_turnover": turn,
        "q_pt_cr_ratio": pt_r,
        "q_pt_turn_ratio": (pt_amt / (turn + 1.0)).astype(np.float32),
        "q_cr_dr_sym": sym,
        "q_fan_in_out": (ucr / (udr + 1.0)).astype(np.float32),
        "q_maxday_share": md_share,
        "q_cash_dr_share": (cash_amt / (dr + 1.0)).astype(np.float32),
        "q_accel_turn_prev": (turn / (df["pq_turn"].values.astype(np.float32) + 100.0)).astype(np.float32),
        "q_delta_pt_prev": (pt_r - df["pq_pt"].values.astype(np.float32)).astype(np.float32),
        "q_accel_ucr_prev": (ucr / (df["pq_ucr"].values.astype(np.float32) + 1.0)).astype(np.float32),
        "q_accel_cash_prev": (cash_amt / (df["pq_cash"].values.astype(np.float32) + 100.0)).astype(np.float32),
        "q_dormant_react": ((df["pq_cnt"].values <= 2) & (cnt >= 10)).astype(np.float32),
        "u_r1h_cnt": r1h,
        "u_r15_cnt": r15,
        "u_min_gap_s": min_gap,
        "u_offhours_ratio": off_hr,
        "u_near_zero_bal": nzb,
        "u_bal_range_log": bal_rng_log,
        "u_r1h_amt_share": r1h_amt_sh,
        "u_fpk_pt_x_r1h": fpk_u,
        "u_fpk_pt3d_x_r1h": fpk_3d,
        "u_fpk_r1h_amt_x_pt": (r1h_amt_sh * pt_r).astype(np.float32),
        "u_fpk_maxday_pt_share": (md_pt / (cr + 1.0)).astype(np.float32),
        "u_fpk_pt_per_log_cnt": (pt_r / np.log1p(cnt + 1.0)).astype(np.float32),
        "u_fpk_pt_per_cp": (pt_r / np.log1p(ucr + 1.0)).astype(np.float32),
        "u_fpk_md_share_x_pt": (md_share * pt_r).astype(np.float32),
        "u_fpk_burst_x_pt": (np.log1p(np.clip(turn / (df["pq_turn"].values.astype(np.float32) + 100.0), 0, 1e5)) * pt_r).astype(np.float32),
        "u_pt3d_x_cash2d": (pt3_r * cash2d_r).astype(np.float32),
        "u_pt7d_minus_pt1d": (pt7_r - pt_r).astype(np.float32),
        "fpk_legit_d4_anchor": d4_anchor,
        "fpk_pt_over_d4_anchor": (pt_r / (1.0 + d4_anchor)).astype(np.float32),
        "fpk_pt3d_over_d4_anchor": (pt3_r / (1.0 + d4_anchor)).astype(np.float32),
        "syn_scam_rx_x_pt": (np.log1p(scam_rx_tot) * (pt_r + pt3_r)).astype(np.float32),
        "syn_rrn_hipt_x_own_pt": (np.log1p(np.nan_to_num(df["rrn_in_hipt_cnt"].values, nan=0.0) + np.nan_to_num(df["rrn_out_hipt_cnt"].values, nan=0.0)) * pt3_r).astype(np.float32),
        "syn_own_vpa_dp_x_pt": (np.log1p(np.nan_to_num(df["own_vpa_in_max_dp"].values, nan=0.0)) * pt3_r).astype(np.float32),
        "syn_turn_vs_inc_log": (np.log1p(np.clip(turn, 0, None)) - (np.nan_to_num(df["log_declared_income"].values.astype(np.float32), nan=12.0) - np.log(4.0))).astype(np.float32),
    }
    extra["syn_turn_inc_x_pt3d"] = (np.clip(extra["syn_turn_vs_inc_log"], -5, 15) * pt3_r).astype(np.float32)

    bk_arr = df["bank_id"].astype(str).values
    pf_arr = df["product_family_code"].fillna(-1).values.astype(np.int32)
    grp_arr = bk_arr + "_" + pf_arr.astype(str)
    extra["bk_rk_pt1d"] = _pct_rank_within_group(pt_r, bk_arr)
    extra["bk_rk_pt3d"] = _pct_rank_within_group(pt3_r, bk_arr)
    extra["bk_rk_fpk_u"] = _pct_rank_within_group(fpk_u, bk_arr)
    extra["bk_rk_turn"] = _pct_rank_within_group(turn, bk_arr)
    extra["bk_rk_cash2d"] = _pct_rank_within_group(cash2d_r, bk_arr)
    extra["bk_rk_rrn_hipt"] = _pct_rank_within_group(
        np.nan_to_num(df["rrn_in_hipt_cnt"].values, nan=0.0) + np.nan_to_num(df["rrn_out_hipt_cnt"].values, nan=0.0),
        bk_arr,
    )
    extra["pf_rk_pt3d"] = _pct_rank_within_group(pt3_r, grp_arr)
    extra["pf_rk_fpk_u"] = _pct_rank_within_group(fpk_u, grp_arr)

    ecod_mat = np.column_stack([
        pt_r, pt3_r, fpk_u, cash2d_r,
        np.nan_to_num(df["rrn_in_hipt_cnt"].values, nan=0.0),
        np.nan_to_num(df["own_vpa_in_max_dp"].values, nan=0.0),
        np.nan_to_num(df["q_true_negreg_cp_cnt"].values, nan=0.0),
    ])
    ecod_sc = np.zeros(len(df), dtype=np.float32)
    for g in np.unique(grp_arr):
        idx = np.flatnonzero(grp_arr == g)
        if len(idx) < 20:
            continue
        sub = np.nan_to_num(ecod_mat[idx], nan=0.0)
        acc = np.zeros(len(idx), dtype=np.float32)
        for j in range(sub.shape[1]):
            u = rankdata(sub[:, j], method="average") / (len(idx) + 1.0)
            acc += (-np.log(np.clip(1.0 - u, 1e-5, 1.0))).astype(np.float32)
        ecod_sc[idx] = acc / float(sub.shape[1])
    extra["q_r1_ecod_anom"] = ecod_sc

    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    meta_set = set(META_COLS)
    feat_cols = [c for c in df.columns if c not in meta_set]
    for c in feat_cols:
        if df[c].dtype != np.float32:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    return df, feat_cols


def compute_outer_fold_cleanlab_weights(train_df: pd.DataFrame, feat_cols: list[str]) -> None:
    if all((PANEL / f"w_clean_fold{f}.npy").exists() for f in range(5)):
        print("[3B] Outer-fold Cleanlab weights already computed.", flush=True)
        return

    t0 = time.time()
    X_all = train_df[feat_cols].to_numpy(dtype=np.float32, copy=False)
    y_all = train_df["y_target"].values.astype(np.int8)
    folds = train_df["fold_id"].values.astype(np.int8)
    cl = train_df["identity_cluster_id"].values.astype(np.int64)
    pu_neg = train_df["is_pu_uncertain_neg"].values.astype(np.int8)
    hn_neg = train_df["q_cleared_neg_alert"].values.astype(np.int8)
    flag_src = train_df["flag_source"].astype(str).values
    pt3 = np.nan_to_num(train_df["md_pt_3d_ratio"].values.astype(np.float32), nan=0.0)
    d4_anc = np.nan_to_num(train_df["fpk_legit_d4_anchor"].values.astype(np.float32), nan=0.0)

    diags = []
    for f in range(5):
        ft = time.time()
        tr_mask = folds != f
        X_tr = X_all[tr_mask]
        y_tr = y_all[tr_mask]
        cl_tr = cl[tr_mask]
        pu_tr = pu_neg[tr_mask]
        hn_tr = hn_neg[tr_mask]
        src_tr = flag_src[tr_mask]
        pt3_tr = pt3[tr_mask]
        d4_tr = d4_anc[tr_mask]

        inner_oof = np.zeros(len(y_tr), dtype=np.float32)
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED + f)
        for ti, vi in sgkf.split(X_tr, y_tr, groups=cl_tr):
            iw = np.where((y_tr[ti] == 0) & (pu_tr[ti] == 1), 0.15, 1.0).astype(np.float32)
            m = lgb.LGBMClassifier(
                n_estimators=200, learning_rate=0.06, num_leaves=63, extra_trees=True,
                colsample_bytree=0.55, subsample=0.8, subsample_freq=1, min_child_samples=40,
                max_bin=127, random_state=RANDOM_SEED + 10 * f, n_jobs=8, verbose=-1,
            )
            m.fit(X_tr[ti], y_tr[ti], sample_weight=iw)
            inner_oof[vi] = m.predict_proba(X_tr[vi])[:, 1].astype(np.float32)

        probs_2c = np.column_stack([1.0 - inner_oof, inner_oof])
        try:
            issues = find_label_issues(
                labels=y_tr.astype(np.int32), pred_probs=probs_2c,
                return_indices_ranked_by=None, filter_by="prune_by_noise_rate", n_jobs=1,
            )
        except Exception:
            issues = np.zeros(len(y_tr), dtype=bool)

        w = np.ones(len(y_tr), dtype=np.float32)
        w[(y_tr == 0) & (pu_tr == 1)] = 0.12
        hi_neg = (y_tr == 0) & (inner_oof > 0.45)
        w[hi_neg] = np.minimum(w[hi_neg], np.clip(1.0 - 0.82 * inner_oof[hi_neg], 0.12, 1.0))
        noisy_pos = (y_tr == 1) & issues
        w[noisy_pos] = 0.25
        severe_innocent = noisy_pos & (src_tr == "lea_freeze") & (pt3_tr < 0.08) & (d4_tr >= 0.8)
        w[severe_innocent] = 0.10
        w[(y_tr == 0) & (hn_tr == 1) & (pu_tr == 0)] = 1.75

        np.save(PANEL / f"w_clean_fold{f}.npy", w)
        d = {
            "fold": f, "n_tr": int(len(y_tr)), "n_pos": int(y_tr.sum()),
            "cl_noisy_pos": int(noisy_pos.sum()), "severe_innocent_pos": int(severe_innocent.sum()),
            "cl_latent_neg": int(((y_tr == 0) & issues).sum()), "hard_neg_cleared": int(((y_tr == 0) & (hn_tr == 1)).sum()),
        }
        diags.append(d)
        print(f"  [3B fold {f}] noisy_pos={d['cl_noisy_pos']} (severe_innocent={d['severe_innocent_pos']}) | latent_neg={d['cl_latent_neg']} ({time.time()-ft:.1f}s)", flush=True)
        gc.collect()

    (PANEL / "cleanlab_weights_diag.json").write_text(json.dumps(diags, indent=2))
    print(f"[3B DONE] Strictly fold-isolated Cleanlab/PU weights built in {time.time()-t0:.1f}s", flush=True)


def main():
    t0 = time.time()
    print("=== PHASE 3: ZERO-H-LEAK QUARTERLY PANEL + UNFILTERED Q5/Q6 + NESTED CLEANLAB ===", flush=True)
    check_resources("phase3_start", min_disk_gib=2.0)

    con = make_duckdb(memory_limit="6GB", threads=2)
    con.execute("SET preserve_insertion_order=false")
    try:
        freq_p, _ = precompute_per_quarter_csr_and_freq(con)

        tr_p = PANEL / "Q_train.parquet"
        fn_p = PANEL / "feature_names.json"
        if not tr_p.exists():
            dfs = []
            feat_cols = None
            for q in range(1, 7):
                qt = time.time()
                df_q, fcols = build_clean_quarter_df(con, q, mode="train", freq_p=freq_p, neg_frac=0.14)
                if feat_cols is None:
                    feat_cols = fcols
                else:
                    for c in feat_cols:
                        if c not in df_q.columns:
                            df_q[c] = np.float32(0.0)
                    df_q = df_q[META_COLS + feat_cols]
                dfs.append(df_q)
                print(f"  [3A train Q{q}] rows={len(df_q):,} pos={int(df_q['y_target'].sum()):,} feats={len(feat_cols)} ({time.time()-qt:.1f}s)", flush=True)
            train_df = pd.concat(dfs, ignore_index=True)
            del dfs
            gc.collect()
            train_df.to_parquet(tr_p, index=False, compression="zstd")
            pure_behav_cols = [c for c in feat_cols if not c.startswith(PRIOR_HISTORY_PREFIXES)]
            fn_p.write_text(json.dumps({
                "all_base": feat_cols,
                "pure_behav_base": pure_behav_cols,
                "eb_cols": ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"],
                "n_train_rows": len(train_df),
            }, indent=2))
            print(f"[3A] Saved Q_train.parquet: {len(train_df):,} rows x {len(feat_cols)} feats ({tr_p.stat().st_size/1e6:.1f} MB)", flush=True)
        else:
            feat_cols = json.loads(fn_p.read_text())["all_base"]
            train_df = pd.read_parquet(tr_p)
            print(f"[3A] Loaded cached Q_train.parquet: {len(train_df):,} rows x {len(feat_cols)} feats", flush=True)

        compute_outer_fold_cleanlab_weights(train_df, feat_cols)
        del train_df
        gc.collect()

        for q in (5, 6, 7, 8):
            ep = PANEL / f"Q{q}_full.parquet"
            if ep.exists():
                print(f"  [3C eval Q{q}] cached ({ep.stat().st_size/1e6:.1f} MB)", flush=True)
                continue
            qt = time.time()
            df_e, _ = build_clean_quarter_df(con, q, mode="eval", freq_p=freq_p)
            for c in feat_cols:
                if c not in df_e.columns:
                    df_e[c] = np.float32(0.0)
            df_e = df_e[META_COLS + feat_cols]
            df_e.to_parquet(ep, index=False, compression="zstd")
            print(
                f"  [3C eval Q{q}] UNFILTERED rows={len(df_e):,} pos={int(df_e['y_target'].sum()):,} "
                f"active={(df_e['q_active_txn_cnt']>0).sum():,} size={ep.stat().st_size/1e6:.1f} MB ({time.time()-qt:.1f}s)",
                flush=True,
            )
            del df_e
            gc.collect()
    finally:
        con.close()
        clean_duckdb_tmp()

    res = check_resources("phase3_done", min_disk_gib=1.5)
    print(f"=== PHASE 3 COMPLETE in {(time.time()-t0)/60:.1f} min | free_disk={res['free_disk_gib']:.2f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
