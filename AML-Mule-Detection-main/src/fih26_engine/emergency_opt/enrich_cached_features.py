"""
Fast (~90s) enrichment appended onto features/fih26/emergency_opt/X_H{1..4}.npy:
  1. Cross-track OOF/Eval D3 Track-C fraud session risk (`d3_s_fraud_max`, `sum`, `cnt50`).
  2. Within-(bank_id, product_family) peer deviations + turnover/declared-income & legitimacy ratios
     (directly disambiguates MSME/business hard false positives inside Top 1%).
  3. Exact SELF-EXCLUDED 2-hop CSR Graph v2 (Account-Payee & Account-Device):
     propagates `day_passthrough_cr_ratio_6m`, `rapid_cr_dr_1h_6m`, `max_day_passthrough_6m`,
     `prior_risk` (strictly < H_start), and `d3_s_fraud_max` using BOTH weighted MEAN and MAX!
  4. Refined half-block PU weight table (`pu_weight_H{1..3}.npy`) distinguishing bank-cleared
     NEGATIVE alerts (w=1.0 hard negatives) from POSITIVE/open alerts & liens (w=0.10).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.fih26_engine.config import D1_ROOT, D3_ROOT, FEATURES_DIR, OUTPUT_DIR, clean_duckdb_tmp, make_duckdb, posix

FE = FEATURES_DIR / "emergency_opt"
HALF_MONTHS = {
    1: (0, 5, "2024-04-01", "2024-09-30"),
    2: (6, 11, "2024-10-01", "2025-03-31"),
    3: (12, 17, "2025-04-01", "2025-09-30"),
    4: (18, 23, "2025-10-01", "2026-03-31"),
}


def compute_d3_session_risk(con) -> dict[int, pd.DataFrame]:
    d3p = posix(D3_ROOT)
    oof_p = posix(OUTPUT_DIR / "d3_track_c_oof_session_scores.parquet")
    ev_p = posix(OUTPUT_DIR / "d3_track_c_eval_session_scores.parquet")
    out = {}
    for h, (_, _, ds, de) in HALF_MONTHS.items():
        sc_p = oof_p if h < 4 else ev_p
        df = con.execute(
            f"""
            WITH s AS (
                SELECT session_id, account_id
                FROM read_parquet('{d3p}/devices/sessions/*.parquet')
                WHERE CAST(start_ts AS DATE) BETWEEN DATE '{ds}' AND DATE '{de}'
            ),
            sc AS (SELECT session_id, sess_fraud_score::FLOAT AS fsc FROM read_parquet('{sc_p}'))
            SELECT s.account_id,
                   MAX(sc.fsc)::FLOAT AS d3_s_fraud_max,
                   SUM(sc.fsc)::FLOAT AS d3_s_fraud_sum,
                   AVG(sc.fsc)::FLOAT AS d3_s_fraud_mean,
                   SUM(CASE WHEN sc.fsc >= 0.5 THEN 1 ELSE 0 END)::FLOAT AS d3_s_fraud_cnt50
            FROM s JOIN sc ON s.session_id = sc.session_id
            GROUP BY 1
            """
        ).df()
        out[h] = df
    return out


def compute_self_excluded_2hop(A: sparse.csr_matrix, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact self-excluded 2-hop bipartite neighbor weighted MEAN and approximate MAX:
      Let W = row_norm(A), P = col_norm(A^T) -> 2-hop transition M = W @ P.
      Self weight diag_i = sum_j W_ij * P_ji.
      Self-excluded mean = (M @ X - diag[:,None] * X) / max(1 - diag, eps) for rows with 1 - diag > 1e-4.
      For MAX: compute per-entity (payee/device) top-2 values across connected accounts so self is excluded!
    """
    n, k = X.shape
    X_clean = np.nan_to_num(X.astype(np.float32), nan=0.0)
    rs = np.asarray(A.sum(axis=1)).ravel()
    cs = np.asarray(A.sum(axis=0)).ravel()
    inv_r = np.where(rs > 0, 1.0 / rs, 0.0).astype(np.float32)
    inv_c = np.where(cs > 0, 1.0 / cs, 0.0).astype(np.float32)
    W = sparse.diags(inv_r) @ A
    P = sparse.diags(inv_c) @ A.T
    # Exact self-loop diagonal diag(W @ P) = row-wise sum of (W * P^T)
    diag = np.asarray(W.multiply(P.T).sum(axis=1)).ravel().astype(np.float32)
    raw_mean = W.dot(P.dot(X_clean))
    denom = np.maximum(1.0 - diag, 1e-4)
    has_other = (rs > 0) & ((1.0 - diag) > 1e-3)
    mean_excl = np.where(has_other[:, None], (raw_mean - diag[:, None] * X_clean) / denom[:, None], 0.0).astype(np.float32)

    # Exact self-excluded 2-hop MAX via CSC (entity -> accounts) top-2 tracking!
    Ac = A.tocsc()
    indptr, indices = Ac.indptr, Ac.indices
    n_ent = A.shape[1]
    ent_max1 = np.zeros((n_ent, k), dtype=np.float32)
    ent_max2 = np.zeros((n_ent, k), dtype=np.float32)
    ent_arg1 = np.full((n_ent, k), -1, dtype=np.int32)
    # Vectorized via COO sort per feature (fast for ~10-20M edges & k=5!)
    coo = A.tocoo()
    rows, cols = coo.row, coo.col
    for j in range(k):
        vals = X_clean[rows, j]
        # Only care about positive signals for max!
        nz = vals > 0
        if not nz.any():
            continue
        r_nz, c_nz, v_nz = rows[nz], cols[nz], vals[nz]
        order = np.lexsort((-v_nz, c_nz))
        c_s, r_s, v_s = c_nz[order], r_nz[order], v_nz[order]
        first = np.r_[True, c_s[1:] != c_s[:-1]]
        starts = np.flatnonzero(first)
        sizes = np.diff(np.r_[starts, len(c_s)])
        u_c = c_s[starts]
        ent_max1[u_c, j] = v_s[starts]
        ent_arg1[u_c, j] = r_s[starts]
        ge2 = sizes >= 2
        if ge2.any():
            ent_max2[u_c[ge2], j] = v_s[starts[ge2] + 1]

    # Project back to accounts excluding self
    max_excl = np.zeros((n, k), dtype=np.float32)
    for j in range(k):
        v_other = np.where(ent_arg1[cols, j] == rows, ent_max2[cols, j], ent_max1[cols, j])
        np.maximum.at(max_excl[:, j], rows, v_other)
    return mean_excl, max_excl


def build_refined_pu_weights(con) -> dict[int, pd.DataFrame]:
    """Per (account_id, half_block) refined PU flags for H1..H3 (strictly inside each half-block)."""
    lbl = posix(D1_ROOT / "labels_train")
    out = {}
    for h in (1, 2, 3):
        _, _, ds, de = HALF_MONTHS[h]
        df = con.execute(
            f"""
            WITH a AS (
                SELECT account_id,
                       MAX(CASE WHEN status IN ('POSITIVE','Y','Confirmed','') OR investigated = false THEN 1 ELSE 0 END) AS has_pos_or_open_alert,
                       MAX(CASE WHEN investigated = true AND status IN ('NEGATIVE','N') THEN 1 ELSE 0 END) AS has_cleared_neg_alert
                FROM read_parquet('{lbl}/alerts_*.parquet')
                WHERE CAST(alert_date AS DATE) BETWEEN DATE '{ds}' AND DATE '{de}'
                GROUP BY 1
            ),
            l AS (
                SELECT account_id, 1 AS has_lien
                FROM read_parquet('{lbl}/liens.parquet')
                WHERE CAST(marked_ts AS DATE) BETWEEN DATE '{ds}' AND DATE '{de}'
                GROUP BY 1
            )
            SELECT COALESCE(a.account_id, l.account_id) AS account_id,
                   COALESCE(a.has_pos_or_open_alert, 0)::INT8 AS pu_pos_open_alert,
                   COALESCE(a.has_cleared_neg_alert, 0)::INT8 AS pu_cleared_neg_alert,
                   COALESCE(l.has_lien, 0)::INT8 AS pu_has_lien
            FROM a FULL OUTER JOIN l ON a.account_id = l.account_id
            """
        ).df()
        out[h] = df
    return out


def main():
    t0 = time.time()
    fn = json.loads((FE / "feature_names.json").read_text())
    if fn.get("enriched_v2"):
        print("Already enriched_v2! Skipping.")
        return

    con = make_duckdb()
    d3p = posix(D3_ROOT)
    mf = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "bank_id"])
    st = pd.read_parquet(FEATURES_DIR / "static_account_customer_features.parquet",
                         columns=["account_id", "product_family_code", "log_declared_income"])
    n_accts = len(mf)
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=mf["account_id"].values)

    # 1. D3 session risk
    d3_sr = compute_d3_session_risk(con)
    print(f"[1] D3 session risk computed ({time.time()-t0:.1f}s)", flush=True)

    # 2. Refined PU weights for H1..H3
    pu_tabs = build_refined_pu_weights(con)
    for h in (1, 2, 3):
        meta_h = pd.read_parquet(FE / f"meta_H{h}.parquet")
        pm = meta_h[["account_id", "y_target", "is_pu_uncertain_neg"]].merge(pu_tabs[h], on="account_id", how="left").fillna(0)
        y = pm["y_target"].values
        # Downweight uncertain unlabelled positives (POSITIVE/open alert or lien or is_pu_uncertain_neg),
        # EXCEPT preserve bank-cleared NEGATIVE alerts (with no lien/pos alert) at weight 1.2 (hard true negatives!)
        is_unc = (pm["is_pu_uncertain_neg"].values == 1) | (pm["pu_pos_open_alert"].values == 1) | (pm["pu_has_lien"].values == 1)
        is_hard_neg = (y == 0) & (~is_unc) & (pm["pu_cleared_neg_alert"].values == 1)
        w = np.ones(len(pm), dtype=np.float32)
        w[(y == 0) & is_unc] = 0.12
        w[is_hard_neg] = 1.25
        np.save(FE / f"pu_weight_H{h}.npy", w)
        print(f"  [PU H{h}] unc_neg={int(((y==0)&is_unc).sum()):,} hard_neg={int(is_hard_neg.sum()):,}", flush=True)

    # 3. Shared device sparse matrix A_dev (degree 2..100)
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

    # Load prior risk table per half-block directly from existing X_H{h} or quick DuckDB
    base_cols = fn["base_plus_new"]
    idx_pt = base_cols.index("day_passthrough_cr_ratio_6m")
    idx_r1h = base_cols.index("rapid_cr_dr_1h_6m")
    idx_mdpt = base_cols.index("max_day_passthrough_6m")
    idx_turn = base_cols.index("turnover_6m")
    idx_ucr = base_cols.index("d1_uniq_cp_cr_6m")
    idx_mda = base_cols.index("max_day_amt_6m")
    idx_pos = base_cols.index("pos_ratio_6m")
    idx_merch = base_cols.index("merch_dr_share_6m")
    idx_ph_pos = base_cols.index("ph_alert_pos")
    idx_ph_lien = base_cols.index("ph_lien_cnt")
    idx_ph_ext = base_cols.index("ph_alert_extcomp")
    idx_top1 = base_cols.index("net_top1_share") if "net_top1_share" in base_cols else None

    st_map = st.set_index("account_id")
    extra_col_names = [
        "d3_s_fraud_max", "d3_s_fraud_sum", "d3_s_fraud_mean", "d3_s_fraud_cnt50",
        "pf_peer_log_turn_z", "pf_peer_pt_diff", "pf_peer_r1h_ratio", "pf_peer_ucr_ratio", "pf_peer_mda_z",
        "turn_to_declared_inc_log", "legit_merch_pos_share", "int_turn_inc_x_pt", "int_d3s_x_pt",
        "int_fanin_x_pt", "int_fanin_x_top1",
        "xbnk_csr2_pay_mean_pt", "xbnk_csr2_pay_mean_r1h", "xbnk_csr2_pay_mean_mdpt",
        "xbnk_csr2_pay_mean_prisk", "xbnk_csr2_pay_mean_d3s",
        "xbnk_csr2_pay_max_pt", "xbnk_csr2_pay_max_r1h", "xbnk_csr2_pay_max_mdpt",
        "xbnk_csr2_pay_max_prisk", "xbnk_csr2_pay_max_d3s",
        "xbnk_csr2_dev_mean_pt", "xbnk_csr2_dev_mean_r1h", "xbnk_csr2_dev_mean_prisk",
        "xbnk_csr2_dev_max_pt", "xbnk_csr2_dev_max_r1h", "xbnk_csr2_dev_max_prisk",
    ]

    for h in (1, 2, 3, 4):
        ht = time.time()
        m_start, m_end, _, _ = HALF_MONTHS[h]
        meta_h = pd.read_parquet(FE / f"meta_H{h}.parquet")
        X_old = np.load(FE / f"X_H{h}.npy")
        ids = meta_h["account_id"].values

        # Full-account behavioral vector for 2-hop CSR propagation (from full txn_halfblock so H1/H2 20% sampling doesn't bias graph!)
        h_name = {1: "H1_2024_04_09", 2: "H2_2024_10_2025_03", 3: "H3_2025_04_09", 4: "H4_EVAL_2025_10_2026_03"}[h]
        tx_full = pd.read_parquet(
            FEATURES_DIR / "txn_halfblocks_d1_full" / f"H{h}_{h_name}.parquet",
            columns=["account_id", "day_passthrough_cr_ratio_6m", "rapid_cr_dr_1h_6m", "max_day_passthrough_6m"],
        )
        sig5 = np.zeros((n_accts, 5), dtype=np.float32)
        ti = tx_full["account_id"].map(acct_idx).dropna()
        tv = tx_full.loc[ti.index]
        ri = ti.values.astype(np.int32)
        sig5[ri, 0] = np.nan_to_num(tv["day_passthrough_cr_ratio_6m"].values, nan=0.0)
        sig5[ri, 1] = np.log1p(np.clip(np.nan_to_num(tv["rapid_cr_dr_1h_6m"].values, nan=0.0), 0, None))
        sig5[ri, 2] = np.log1p(np.clip(np.nan_to_num(tv["max_day_passthrough_6m"].values, nan=0.0), 0, None))

        # Prior risk for ALL accounts (from alerts/liens strictly < H_start)
        if h > 1:
            s_d = HALF_MONTHS[h][2]
            lbl = posix(D1_ROOT / "labels_train")
            pr_df = con.execute(
                f"""
                WITH a AS (
                    SELECT account_id,
                           SUM(CASE WHEN TRY_CAST(NULLIF(disposition_date,'') AS DATE) < DATE '{s_d}' AND status IN ('POSITIVE','Y','Confirmed') THEN 1 ELSE 0 END)
                         + SUM(CASE WHEN CAST(alert_date AS DATE) < DATE '{s_d}' AND reason = 'BENEFICIARY_IN_EXTERNAL_COMPLAINT' THEN 2 ELSE 0 END) AS r
                    FROM read_parquet('{lbl}/alerts_*.parquet') GROUP BY 1
                ),
                l AS (
                    SELECT account_id, COUNT(*) AS r
                    FROM read_parquet('{lbl}/liens.parquet')
                    WHERE CAST(marked_ts AS DATE) < DATE '{s_d}' GROUP BY 1
                )
                SELECT COALESCE(a.account_id, l.account_id) AS account_id,
                       LN(1.0 + COALESCE(a.r, 0) + COALESCE(l.r, 0))::FLOAT AS prisk
                FROM a FULL OUTER JOIN l ON a.account_id = l.account_id
                """
            ).df()
            pi = pr_df["account_id"].map(acct_idx).dropna()
            sig5[pi.values.astype(np.int32), 3] = pr_df.loc[pi.index, "prisk"].values.astype(np.float32)

        # D3 session fraud max for ALL accounts in this half-block
        d3_h = d3_sr[h]
        si = d3_h["account_id"].map(acct_idx).dropna()
        sig5[si.values.astype(np.int32), 4] = d3_h.loc[si.index, "d3_s_fraud_max"].values.astype(np.float32)

        # Build A_pay (degree 2..80) for this half-block
        edges = con.execute(
            f"""
            WITH e AS (
                SELECT account_id, payee_ref, LOG10(1.0 + SUM(amount))::FLOAT AS w
                FROM read_parquet('{d3p}/network/*/*.parquet')
                WHERE month >= {m_start} AND month <= {m_end}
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

        pay_mean, pay_max = compute_self_excluded_2hop(A_pay, sig5)
        dev_mean, dev_max = compute_self_excluded_2hop(A_dev, sig5[:, [0, 1, 3]])
        del A_pay
        gc.collect()

        # Gather into current H rows
        row_gidx = pd.Series(ids).map(acct_idx).values.astype(np.int32)
        d3_re = d3_h.set_index("account_id").reindex(ids)
        d3_max = d3_re["d3_s_fraud_max"].fillna(0).values.astype(np.float32)
        d3_sum = d3_re["d3_s_fraud_sum"].fillna(0).values.astype(np.float32)
        d3_mean = d3_re["d3_s_fraud_mean"].fillna(0).values.astype(np.float32)
        d3_c50 = d3_re["d3_s_fraud_cnt50"].fillna(0).values.astype(np.float32)

        # Within-(bank_id, product_family) peer deviations
        st_re = st_map.reindex(ids)
        pf = st_re["product_family_code"].fillna(-1).values.astype(np.int32)
        log_inc = np.nan_to_num(st_re["log_declared_income"].values.astype(np.float32), nan=12.0)
        grp_key = meta_h["bank_id"].astype(str).values + "_" + pf.astype(str)

        turn = np.nan_to_num(X_old[:, idx_turn], nan=0.0)
        lturn = np.log1p(np.clip(turn, 0, None))
        pt = np.nan_to_num(X_old[:, idx_pt], nan=0.0)
        r1h = np.nan_to_num(X_old[:, idx_r1h], nan=0.0)
        ucr = np.nan_to_num(X_old[:, idx_ucr], nan=0.0)
        lmda = np.log1p(np.clip(np.nan_to_num(X_old[:, idx_mda], nan=0.0), 0, None))

        def grp_z(v):
            s = pd.Series(v)
            mu = s.groupby(grp_key).transform("mean").values.astype(np.float32)
            sd = np.maximum(s.groupby(grp_key).transform("std").values.astype(np.float32), 0.1)
            return ((v - mu) / sd).astype(np.float32)

        def grp_diff(v):
            mu = pd.Series(v).groupby(grp_key).transform("mean").values.astype(np.float32)
            return (v - mu).astype(np.float32)

        def grp_ratio(v):
            mu = np.maximum(pd.Series(v).groupby(grp_key).transform("mean").values.astype(np.float32), 1.0)
            return (v / mu).astype(np.float32)

        pf_turn_z = grp_z(lturn)
        pf_pt_diff = grp_diff(pt)
        pf_r1h_rat = grp_ratio(r1h)
        pf_ucr_rat = grp_ratio(ucr)
        pf_mda_z = grp_z(lmda)

        turn_inc = (lturn - log_inc).astype(np.float32)
        legit_sh = (np.nan_to_num(X_old[:, idx_pos], nan=0.0) + np.nan_to_num(X_old[:, idx_merch], nan=0.0)).astype(np.float32)
        int_ti_pt = (np.clip(turn_inc, -5, 15) * pt).astype(np.float32)
        int_d3s_pt = (d3_max * pt).astype(np.float32)
        int_fi_pt = (np.log1p(np.clip(ucr, 0, None)) * pt).astype(np.float32)
        top1_sh = np.nan_to_num(X_old[:, idx_top1], nan=0.0) if idx_top1 is not None else np.zeros(len(ids), dtype=np.float32)
        int_fi_top1 = (np.log1p(np.clip(ucr, 0, None)) * top1_sh).astype(np.float32)

        X_add = np.column_stack([
            d3_max, d3_sum, d3_mean, d3_c50,
            pf_turn_z, pf_pt_diff, pf_r1h_rat, pf_ucr_rat, pf_mda_z,
            turn_inc, legit_sh, int_ti_pt, int_d3s_pt, int_fi_pt, int_fi_top1,
            pay_mean[row_gidx], pay_max[row_gidx],
            dev_mean[row_gidx], dev_max[row_gidx],
        ]).astype(np.float32)
        # Clip extreme float32 values to prevent XGBoost/NN overflow
        X_new = np.hstack([np.clip(X_old, -1e9, 1e9), np.clip(X_add, -1e9, 1e9)]).astype(np.float32)
        np.save(FE / f"X_H{h}.npy", X_new)
        print(f"  [Enriched H{h}] X={X_new.shape} (+{X_add.shape[1]} feats) in {time.time()-ht:.1f}s", flush=True)
        del X_old, X_add, X_new, pay_mean, pay_max, dev_mean, dev_max
        gc.collect()

    con.close()
    clean_duckdb_tmp()
    fn["base_plus_new"] = base_cols + extra_col_names
    fn["all"] = fn["base_plus_new"] + ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]
    fn["new"] = fn["new"] + extra_col_names
    fn["enriched_v2"] = True
    (FE / "feature_names.json").write_text(json.dumps(fn, indent=1))
    print(f"[DONE enrich_cached_features] total(+EB)={len(fn['all'])} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
