"""
Stage 3 (~4-5 min): Build TRUE PER-QUARTER (Q1..Q8) Graph, Relational, Counterparty Topology,
Self-Excluded 2-Hop CSR (MEAN+MAX+PageRank), Temporal Graph Degree Bursts, D3 Fraud Sessions,
Quarterly Identity-Cluster Siblings, NFPC Frequency Encodings, and Unsupervised ECOD Anomaly Scores!
Saves compact float32 per-quarter enrichment matrices under `features/fih26/fih26_ap_sprint/` (zero overwrite of prior matrices).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from src.fih26_engine.config import D1_ROOT, D3_ROOT, FEATURES_DIR, OUTPUT_DIR, clean_duckdb_tmp, make_duckdb, posix
from src.fih26_engine.emergency_opt.enrich_cached_features import compute_self_excluded_2hop

QDIR = FEATURES_DIR / "emergency_ap_quarterly"
OUT = FEATURES_DIR / "fih26_ap_sprint"
OUT.mkdir(parents=True, exist_ok=True)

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


def excl_self_max(cl: np.ndarray, v: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(v.astype(np.float64), nan=0.0)
    order = np.lexsort((-v, cl))
    cl_s, v_s = cl[order], v[order]
    first = np.r_[True, cl_s[1:] != cl_s[:-1]]
    grp = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    sizes = np.diff(np.r_[starts, len(cl_s)])
    max1 = v_s[starts]
    max2 = np.where(sizes > 1, v_s[np.minimum(starts + 1, len(v_s) - 1)], 0.0)
    is_top = np.zeros(len(cl_s), dtype=bool)
    is_top[starts] = True
    res_s = np.where(is_top, max2[grp], max1[grp])
    res = np.empty_like(res_s)
    res[order] = res_s
    return res.astype(np.float32)


def bipartite_pagerank(A: sparse.csr_matrix, n_iter: int = 6, damping: float = 0.85) -> np.ndarray:
    """Fast 6-iteration bipartite PageRank on Account x Entity sparse matrix."""
    n = A.shape[0]
    rs = np.asarray(A.sum(axis=1)).ravel()
    cs = np.asarray(A.sum(axis=0)).ravel()
    inv_r = np.where(rs > 0, 1.0 / rs, 0.0).astype(np.float32)
    inv_c = np.where(cs > 0, 1.0 / cs, 0.0).astype(np.float32)
    W = sparse.diags(inv_r) @ A
    P = sparse.diags(inv_c) @ A.T
    pr = np.full(n, 1.0 / n, dtype=np.float32)
    base = (1.0 - damping) / n
    for _ in range(n_iter):
        pr = base + damping * W.dot(P.dot(pr))
    return (pr * n).astype(np.float32)


def compute_group_ecod(vals_mat: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Fast label-free right-tail ECOD anomaly score strictly within each (bank_id, product_family) peer group."""
    n, k = vals_mat.shape
    score = np.zeros(n, dtype=np.float32)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 20:
            continue
        sub = np.nan_to_num(vals_mat[idx], nan=0.0)
        acc = np.zeros(len(idx), dtype=np.float32)
        for j in range(k):
            u = rankdata(sub[:, j], method="average") / (len(idx) + 1.0)
            acc += (-np.log(np.clip(1.0 - u, 1e-5, 1.0))).astype(np.float32)
        score[idx] = acc / float(k)
    return score


def build_static_frequency_encodings(con) -> pd.DataFrame:
    """NFPC Phase 2 label-free frequency encodings across all 1.17M accounts."""
    d1p = posix(D1_ROOT)
    mf_p = posix(FEATURES_DIR / "account_master_folds.parquet")
    st_p = posix(FEATURES_DIR / "static_account_customer_features.parquet")
    sql = f"""
    WITH ac AS (
        SELECT mf.account_id, mf.bank_id, mf.branch_id, st.sourced_by, st.product_family_code,
               st.open_channel_risk_ord,
               COALESCE(c.pin, '') AS pin, COALESCE(c.district, '') AS district,
               COALESCE(c.occupation, '') AS occupation
        FROM read_parquet('{mf_p}') mf
        JOIN read_parquet('{st_p}') st ON mf.account_id = st.account_id
        LEFT JOIN read_parquet('{d1p}/customers/customers.parquet') c ON mf.customer_id = c.customer_id
    )
    SELECT account_id,
           LN(1.0 + COUNT(*) OVER (PARTITION BY branch_id))::FLOAT AS freq_branch_id,
           LN(1.0 + COUNT(*) OVER (PARTITION BY CASE WHEN sourced_by='' THEN '__EMPTY__' ELSE sourced_by END))::FLOAT AS freq_sourced_by,
           LN(1.0 + COUNT(*) OVER (PARTITION BY pin))::FLOAT AS freq_pin,
           LN(1.0 + COUNT(*) OVER (PARTITION BY district))::FLOAT AS freq_district,
           LN(1.0 + COUNT(*) OVER (PARTITION BY occupation))::FLOAT AS freq_occupation,
           LN(1.0 + COUNT(*) OVER (PARTITION BY bank_id, product_family_code))::FLOAT AS freq_bank_prod,
           LN(1.0 + COUNT(*) OVER (PARTITION BY bank_id, pin))::FLOAT AS freq_bank_pin,
           LN(1.0 + COUNT(*) OVER (PARTITION BY branch_id, open_channel_risk_ord))::FLOAT AS freq_branch_chan
    FROM ac
    """
    return con.execute(sql).df()


def main():
    t0 = time.time()
    if (OUT / "extra_feature_names.json").exists() and (OUT / "EX_Q8_full.npy").exists():
        print("Quarterly graph enrichment already built! Skipping.")
        return

    con = make_duckdb()
    con.execute("SET preserve_insertion_order=false; SET memory_limit='4.2GB'; SET threads=4;")
    d3p = posix(D3_ROOT)
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    oof_s = posix(OUTPUT_DIR / "d3_track_c_oof_session_scores.parquet")
    ev_s = posix(OUTPUT_DIR / "d3_track_c_eval_session_scores.parquet")

    mf = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "bank_id", "identity_cluster_id"])
    st = pd.read_parquet(FEATURES_DIR / "static_account_customer_features.parquet", columns=["account_id", "product_family_code"])
    n_accts = len(mf)
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=mf["account_id"].values)
    cl_all = mf["identity_cluster_id"].values.astype(np.int64)
    pf_all = st.set_index("account_id")["product_family_code"].reindex(mf["account_id"].values).fillna(-1).values.astype(np.int32)
    grp_all = mf["bank_id"].astype(str).values + "_" + pf_all.astype(str)

    # 1. Frequency encodings (label-free, static across all 1.17M accounts)
    freq_df = build_static_frequency_encodings(con).set_index("account_id").reindex(mf["account_id"].values).fillna(0)
    freq_cols = list(freq_df.columns)
    freq_mat = freq_df.to_numpy(dtype=np.float32)
    del freq_df
    print(f"[1] Static frequency encodings built: {len(freq_cols)} cols ({time.time()-t0:.1f}s)", flush=True)

    # 2. Shared Device Sparse Matrix A_dev (degree 2..100)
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
    A_dev = sparse.csr_matrix((np.ones(len(di), dtype=np.float32), (di.values.astype(np.int32), dc.astype(np.int32))),
                              shape=(n_accts, int(dc.max()) + 1))
    del dev_e, di, dv, dc
    gc.collect()

    extra_names = freq_cols + [
        # Per-quarter unmasked payee topology (10)
        "q_net_uniq_payees", "q_net_tot_txn", "q_net_tot_amt_log", "q_net_top1_share", "q_net_top3_share",
        "q_net_hhi", "q_net_entropy", "q_net_one_shot_ratio", "q_net_deg_jump_prev", "q_net_amt_jump_prev",
        # Per-quarter D3 fraud session scores (4)
        "q_d3_s_fraud_max", "q_d3_s_fraud_sum", "q_d3_s_fraud_mean", "q_d3_s_fraud_cnt50",
        # Per-quarter self-excluded 2-hop CSR graph (A_pay MEAN+MAX + PageRank + deg + A_dev MEAN+MAX = 15)
        "q_csr2_pay_deg", "q_csr2_pay_nbr_deg", "q_csr2_pagerank",
        "q_csr2_pay_mean_pt", "q_csr2_pay_mean_r1h", "q_csr2_pay_mean_fpk", "q_csr2_pay_mean_d3s",
        "q_csr2_pay_max_pt", "q_csr2_pay_max_r1h", "q_csr2_pay_max_fpk", "q_csr2_pay_max_d3s",
        "q_csr2_dev_mean_pt", "q_csr2_dev_mean_fpk", "q_csr2_dev_max_pt", "q_csr2_dev_max_fpk",
        # Per-quarter self-excluded identity-cluster siblings (4)
        "q_sib_max_pt", "q_sib_max_r1h", "q_sib_max_fpk", "q_sib_max_turn",
        # Label-free within-peer ECOD unsupervised anomaly scores (2)
        "q_ecod_behav_anom", "q_ecod_graph_anom",
    ]

    # Store per-quarter full 1.17M-row extra array briefly for Q_train assembly & prev-q deg/amt deltas
    prev_deg = np.zeros(n_accts, dtype=np.float32)
    prev_amt = np.zeros(n_accts, dtype=np.float32)

    # Load Q_train metadata once so we slice matching rows as we go (never holds all 8 quarters in RAM at once!)
    meta_qtr = pd.read_parquet(QDIR / "meta_Q_train.parquet", columns=["account_id", "qtr_id"])
    EX_tr_full = np.empty((len(meta_qtr), len(extra_names)), dtype=np.float32)

    for q in range(1, 9):
        qt = time.time()
        m_s, m_e, d_s, d_e = Q_META[q]

        # A. Per-quarter behavioral signals for ALL accounts (for 2-hop CSR, siblings, & ECOD)
        tx_q = con.execute(
            f"""
            SELECT account_id,
                   (cr_amt + dr_amt)::FLOAT AS turn,
                   txn_cnt::FLOAT AS cnt,
                   (day_passthrough_amt / (cr_amt + 1.0))::FLOAT AS pt_r,
                   rapid_cr_dr_1h_cnt::FLOAT AS r1h,
                   d1_uniq_cp_cr::FLOAT AS ucr,
                   near_zero_bal_ratio::FLOAT AS nzb
            FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q}
            """
        ).df()
        sig4 = np.zeros((n_accts, 4), dtype=np.float32)
        turn_v = np.zeros(n_accts, dtype=np.float32)
        ucr_v = np.zeros(n_accts, dtype=np.float32)
        nzb_v = np.zeros(n_accts, dtype=np.float32)
        ti = tx_q["account_id"].map(acct_idx).dropna()
        tv = tx_q.loc[ti.index]
        ri = ti.values.astype(np.int32)
        pt_a = np.nan_to_num(tv["pt_r"].values, nan=0.0)
        r1h_a = np.nan_to_num(tv["r1h"].values, nan=0.0)
        cnt_a = np.nan_to_num(tv["cnt"].values, nan=0.0)
        fpk_a = pt_a * (r1h_a / (cnt_a + 1.0))
        sig4[ri, 0] = pt_a
        sig4[ri, 1] = np.log1p(np.clip(r1h_a, 0, None))
        sig4[ri, 2] = fpk_a
        turn_v[ri] = np.log1p(np.clip(np.nan_to_num(tv["turn"].values, nan=0.0), 0, None))
        ucr_v[ri] = np.log1p(np.clip(np.nan_to_num(tv["ucr"].values, nan=0.0), 0, None))
        nzb_v[ri] = np.nan_to_num(tv["nzb"].values, nan=0.0)
        del tx_q, ti, tv

        # B. Per-quarter D3 Track-C fraud session scores (OOF for Q1..Q6, eval for Q7..Q8!)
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
        si = d3_df["account_id"].map(acct_idx).dropna()
        d3_mat[si.values.astype(np.int32)] = d3_df.loc[si.index, ["m", "sm", "mn", "c50"]].to_numpy(dtype=np.float32)
        sig4[:, 3] = d3_mat[:, 0]
        del d3_df, si

        # C. Per-quarter unmasked counterparty topology from D3/network (month m_s..m_e)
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
                   SUM(na)::FLOAT AS tot_amt,
                   MAX(CASE WHEN rn = 1 THEN sh ELSE 0 END)::FLOAT AS top1,
                   SUM(CASE WHEN rn <= 3 THEN sh ELSE 0 END)::FLOAT AS top3,
                   SUM(sh * sh)::FLOAT AS hhi,
                   (-SUM(CASE WHEN sh > 0 THEN sh * LN(sh) ELSE 0 END))::FLOAT AS ent,
                   (SUM(CASE WHEN nt = 1 THEN 1 ELSE 0 END)::FLOAT / NULLIF(COUNT(*), 0))::FLOAT AS oneshot
            FROM r GROUP BY 1
            """
        ).df()
        clean_duckdb_tmp()
        net_mat = np.zeros((n_accts, 10), dtype=np.float32)
        ni = net_df["account_id"].map(acct_idx).dropna()
        nri = ni.values.astype(np.int32)
        nv = net_df.loc[ni.index]
        curr_deg = np.nan_to_num(nv["deg"].values, nan=0.0).astype(np.float32)
        curr_amt = np.nan_to_num(nv["tot_amt"].values, nan=0.0).astype(np.float32)
        net_mat[nri, 0] = curr_deg
        net_mat[nri, 1] = np.nan_to_num(nv["tot_txn"].values, nan=0.0)
        net_mat[nri, 2] = np.log1p(np.clip(curr_amt, 0, None))
        net_mat[nri, 3] = np.nan_to_num(nv["top1"].values, nan=0.0)
        net_mat[nri, 4] = np.nan_to_num(nv["top3"].values, nan=0.0)
        net_mat[nri, 5] = np.nan_to_num(nv["hhi"].values, nan=0.0)
        net_mat[nri, 6] = np.nan_to_num(nv["ent"].values, nan=0.0)
        net_mat[nri, 7] = np.nan_to_num(nv["oneshot"].values, nan=0.0)
        # Temporal graph jumps vs previous quarter!
        net_mat[:, 8] = (net_mat[:, 0] + 1.0) / (prev_deg + 1.0) if q >= 2 else 1.0
        net_mat[:, 9] = np.log1p(np.clip(net_mat[:, 2], 0, None)) - np.log1p(np.clip(prev_amt, 0, None)) if q >= 2 else 0.0
        prev_deg = net_mat[:, 0].copy()
        prev_amt = net_mat[:, 2].copy()
        del net_df, ni, nv
        gc.collect()

        # D. Per-quarter sparse A_pay_Q{q} (shared payees degree 2..80) -> Self-excluded 2-hop CSR + PageRank!
        edges = con.execute(
            f"""
            WITH e AS (
                SELECT account_id, payee_ref, LOG10(1.0 + SUM(amount))::FLOAT AS w
                FROM read_parquet('{d3p}/network/*/*.parquet')
                WHERE month >= {m_s} AND month <= {m_e}
                GROUP BY 1, 2
            ),
            deg AS (SELECT payee_ref FROM e GROUP BY 1 HAVING COUNT(DISTINCT account_id) BETWEEN 2 AND 80)
            SELECT e.account_id, e.payee_ref, e.w FROM e JOIN deg ON e.payee_ref = deg.payee_ref
            """
        ).df()
        clean_duckdb_tmp()
        ei = edges["account_id"].map(acct_idx).dropna()
        ev = edges.loc[ei.index]
        _, ec = np.unique(ev["payee_ref"].values, return_inverse=True)
        A_pay = sparse.csr_matrix((ev["w"].values.astype(np.float32), (ei.values.astype(np.int32), ec.astype(np.int32))),
                                  shape=(n_accts, int(ec.max()) + 1))
        del edges, ei, ev, ec
        gc.collect()

        pay_deg = np.asarray((A_pay > 0).sum(axis=1)).ravel().astype(np.float32)
        pay_nbr_deg = ((A_pay > 0).dot(np.asarray((A_pay > 0).sum(axis=0)).ravel().astype(np.float32))) / np.maximum(pay_deg, 1.0)
        pr_vec = bipartite_pagerank(A_pay, n_iter=6)
        pay_mean, pay_max = compute_self_excluded_2hop(A_pay, sig4)
        dev_mean, dev_max = compute_self_excluded_2hop(A_dev, sig4[:, [0, 2]])
        del A_pay
        gc.collect()

        # E. Per-quarter self-excluded identity-cluster siblings (4)
        sib_pt = excl_self_max(cl_all, sig4[:, 0])
        sib_r1 = excl_self_max(cl_all, sig4[:, 1])
        sib_fk = excl_self_max(cl_all, sig4[:, 2])
        sib_tn = excl_self_max(cl_all, turn_v)

        # F. Label-free within-(bank_id, product_family) ECOD unsupervised anomaly scores (2)
        ecod_behav = compute_group_ecod(np.column_stack([sig4[:, 0], sig4[:, 1], sig4[:, 2], turn_v, ucr_v, nzb_v]), grp_all)
        ecod_graph = compute_group_ecod(np.column_stack([pay_mean[:, 0], pay_max[:, 0], pay_mean[:, 2], pr_vec, net_mat[:, 0], net_mat[:, 8]]), grp_all)

        EX_all = np.column_stack([
            freq_mat,
            net_mat,
            d3_mat,
            pay_deg, pay_nbr_deg.astype(np.float32), pr_vec,
            pay_mean, pay_max, dev_mean, dev_max,
            sib_pt, sib_r1, sib_fk, sib_tn,
            ecod_behav, ecod_graph,
        ]).astype(np.float32)
        EX_all = np.clip(np.nan_to_num(EX_all, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)

        # Slice into Q_train (if q <= 6)
        if q <= 6:
            qm = meta_qtr["qtr_id"].values == q
            q_gidx = meta_qtr.loc[qm, "account_id"].map(acct_idx).values.astype(np.int32)
            EX_tr_full[qm] = EX_all[q_gidx]

        # Slice into Q5..Q8 full panels
        if q >= 5:
            m_full = pd.read_parquet(QDIR / f"meta_Q{q}_full.parquet", columns=["account_id"])
            f_gidx = m_full["account_id"].map(acct_idx).values.astype(np.int32)
            np.save(OUT / f"EX_Q{q}_full.npy", EX_all[f_gidx])

        print(f"  [Q{q} Graph+Enrich] shape={EX_all.shape} | pay_max_pt mean={pay_max[:,0].mean():.4f} | pr max={pr_vec.max():.2f} ({time.time()-qt:.1f}s)", flush=True)
        del EX_all, net_mat, d3_mat, pay_mean, pay_max, dev_mean, dev_max
        gc.collect()

    np.save(OUT / "EX_Q_train.npy", EX_tr_full)
    (OUT / "extra_feature_names.json").write_text(json.dumps(extra_names, indent=1))
    con.close()
    clean_duckdb_tmp()
    print(f"[DONE build_quarterly_graph_and_enrich] +{len(extra_names)} true quarterly graph/freq/anom feats in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
