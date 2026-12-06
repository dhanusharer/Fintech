"""
Step 1 (~90s): Build 3-month Quarterly Feature Panel (Q1..Q6 train -> Q5/Q6 full OOF -> Q7 Public & Q8 Private eval)
directly from already-cached Parquets (`txn_quarterly_d1_full/*_q{1..8}.parquet` + static + identity/device +
CSR/payee/D3 half-block context + strictly causal < q_start prior alert/lien history + 8 MSME FP-killer ratios
+ within-(bank_id, product_family) quarterly peer deviations).
Zero 445M-row raw transaction rescans!
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.fih26_engine.config import D1_ROOT, FEATURES_DIR, clean_duckdb_tmp, make_duckdb, posix

OUT = FEATURES_DIR / "emergency_ap_quarterly"
OUT.mkdir(parents=True, exist_ok=True)

Q_DATES = {
    1: ("2024-04-01", "2024-06-30", 1),
    2: ("2024-07-01", "2024-09-30", 1),
    3: ("2024-10-01", "2024-12-31", 2),
    4: ("2025-01-01", "2025-03-31", 2),
    5: ("2025-04-01", "2025-06-30", 3),
    6: ("2025-07-01", "2025-09-30", 3),
    7: ("2025-10-01", "2025-12-31", 4),
    8: ("2026-01-01", "2026-03-31", 4),
}

META_COLS = [
    "account_id", "bank_id", "branch_id", "sourced_by", "is_highrisk_open_channel",
    "identity_cluster_id", "fold_id", "qtr_id", "mule_qtr_block", "mule_half_block",
    "is_pu_uncertain_neg", "y_target", "q_active_txn_cnt",
]


def build_quarter(con, q: int, neg_frac: float = 1.0, shard: tuple[int, int] | None = None) -> tuple[pd.DataFrame, list[str]]:
    q_start, q_end, h_id = Q_DATES[q]
    mf_p = posix(FEATURES_DIR / "account_master_folds.parquet")
    st_p = posix(FEATURES_DIR / "static_account_customer_features.parquet")
    id_p = posix(FEATURES_DIR / "identity_device_graph_features.parquet")
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    csr_p = posix(FEATURES_DIR / "csr_graph_halfblocks" / f"H{h_id}_csr_graph.parquet")
    net_p = posix(FEATURES_DIR / "unmasked_payee_halfblocks" / f"H{h_id}_payee_net.parquet")
    d3_p = posix(FEATURES_DIR / "d3_telemetry_halfblocks" / f"H{h_id}_d3_telemetry.parquet")
    d2_p = posix(FEATURES_DIR / "d2_raw_deltas_halfblocks.parquet")
    lbl_p = posix(D1_ROOT / "labels_train")

    if q <= 6:
        elig = f"WHERE mf.open_date <= DATE '{q_end}' AND (mf.mule_qtr_block = 0 OR mf.mule_qtr_block = {q})"
        if neg_frac < 1.0:
            elig += f" AND (mf.mule_qtr_block = {q} OR (hash(mf.account_id || '_Q{q}') % 10000) < {int(neg_frac * 10000)})"
    else:
        elig = "WHERE mf.in_d1_sub = 1"
    if shard is not None:
        elig += f" AND (hash(mf.account_id) % {shard[1]}) = {shard[0]}"

    prev_q_sql = (
        f"""
        pq AS (
            SELECT account_id,
                   (cr_amt + dr_amt)::FLOAT AS pq_turn,
                   txn_cnt::FLOAT AS pq_cnt,
                   (day_passthrough_amt / (cr_amt + 1.0))::FLOAT AS pq_pt,
                   rapid_cr_dr_1h_cnt::FLOAT AS pq_r1h,
                   d1_uniq_cp_cr::FLOAT AS pq_ucr
            FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q - 1}
        ),
        """
        if q >= 2
        else """
        pq AS (SELECT ''::VARCHAR AS account_id, 0.0::FLOAT AS pq_turn, 0.0::FLOAT AS pq_cnt,
                      0.0::FLOAT AS pq_pt, 0.0::FLOAT AS pq_r1h, 0.0::FLOAT AS pq_ucr WHERE false),
        """
    )

    # Strictly causal prior label history (< q_start, capped at <= 2025-09-30 naturally since labels_train ends 2025-09-30!)
    # For Q8, q_start is 2026-01-01, so labels_train still only has <= 2025-09-30 (exact same as Q7 -> 100% symmetric between Q7 & Q8!)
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
        ph_a AS (SELECT ''::VARCHAR AS account_id, 0.0::FLOAT ph_alert_cnt, 0.0::FLOAT ph_alert_pos, 0.0::FLOAT ph_alert_neg, 0.0::FLOAT ph_alert_extcomp, 0.0::FLOAT ph_alert_open WHERE false),
        ph_l AS (SELECT ''::VARCHAR AS account_id, 0.0::FLOAT ph_lien_cnt, 0.0::FLOAT ph_lien_log_amt WHERE false),
        prior_cl AS (SELECT -1::INT AS identity_cluster_id, 0.0::FLOAT cl_prior_mules WHERE false),
        """
    )

    # Cleared-negative alert flag inside current quarter (training hard-negative weight ONLY, never a feature!)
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
        else "hn AS (SELECT ''::VARCHAR AS account_id, 0::TINYINT AS q_cleared_neg_alert WHERE false),"
    )

    q_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qp_p}/BNK_0D317PCJEW_q1_2024-Q2.parquet')").fetchall()
              if c[0] not in ("account_id", "bank_id", "qtr_id")]
    st_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{st_p}')").fetchall()
               if c[0] not in ("account_id", "bank_id", "branch_id", "sourced_by", "open_date")]
    id_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{id_p}')").fetchall() if c[0] != "account_id"]
    csr_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{csr_p}')").fetchall()
                if c[0] not in ("account_id", "half_block")]
    net_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{net_p}')").fetchall()
                if c[0] not in ("account_id", "half_block")]
    d3_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d3_p}')").fetchall()
               if c[0] not in ("account_id", "half_block")]
    d2_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d2_p}')").fetchall()
               if c[0] not in ("account_id", "half_block")]

    sql = f"""
    WITH cq AS (SELECT * FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q}),
         {prev_q_sql}
         {ph_sql}
         {hn_sql}
         d2 AS (SELECT * FROM read_parquet('{d2_p}') WHERE half_block = {h_id})
    SELECT mf.account_id, mf.bank_id, mf.branch_id, st.sourced_by,
           mf.identity_cluster_id, mf.fold_id, {q}::TINYINT AS qtr_id,
           mf.mule_qtr_block, mf.mule_half_block, mf.is_pu_uncertain_neg,
           CASE WHEN mf.mule_qtr_block = {q} THEN 1 ELSE 0 END::TINYINT AS y_target,
           COALESCE(hn.q_cleared_neg_alert, 0)::TINYINT AS q_cleared_neg_alert,
           COALESCE(cq.txn_cnt, 0)::FLOAT AS q_active_txn_cnt,
           GREATEST(date_diff('day', mf.open_date, DATE '{q_end}'), 0)::FLOAT AS acct_age_at_qend_days,
           CASE WHEN date_diff('day', mf.open_date, DATE '{q_end}') BETWEEN 0 AND 90 THEN 1.0 ELSE 0.0 END::FLOAT AS is_new_acct_90d,
           CASE WHEN date_diff('day', mf.open_date, DATE '{q_end}') BETWEEN 0 AND 30 THEN 1.0 ELSE 0.0 END::FLOAT AS is_new_acct_30d,
           -- Strictly self-excluded prior cluster mules!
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
           {", ".join("cq." + c for c in q_cols)},
           {", ".join("st." + c for c in st_cols)},
           {", ".join("ig." + c for c in id_cols)},
           {", ".join("cs." + c for c in csr_cols)},
           {", ".join("nt." + c for c in net_cols)},
           {", ".join("d3." + c for c in d3_cols)},
           {", ".join("d2." + c for c in d2_cols)}
    FROM read_parquet('{mf_p}') mf
    JOIN read_parquet('{st_p}') st ON mf.account_id = st.account_id
    JOIN read_parquet('{id_p}') ig ON mf.account_id = ig.account_id
    LEFT JOIN cq ON mf.account_id = cq.account_id
    LEFT JOIN pq ON mf.account_id = pq.account_id
    LEFT JOIN ph_a pa ON mf.account_id = pa.account_id
    LEFT JOIN ph_l pl ON mf.account_id = pl.account_id
    LEFT JOIN prior_cl pcl ON mf.identity_cluster_id = pcl.identity_cluster_id
    LEFT JOIN hn ON mf.account_id = hn.account_id
    LEFT JOIN read_parquet('{csr_p}') cs ON mf.account_id = cs.account_id
    LEFT JOIN read_parquet('{net_p}') nt ON mf.account_id = nt.account_id
    LEFT JOIN read_parquet('{d3_p}') d3 ON mf.account_id = d3.account_id
    LEFT JOIN d2 ON mf.account_id = d2.account_id
    {elig}
    """
    df = con.execute(sql).df()
    clean_duckdb_tmp()

    # Derived quarterly ratios + previous-quarter deltas + 8 MSME Top-3k FP-killer ratios!
    cr = np.nan_to_num(df["cr_amt"].values.astype(np.float32), nan=0.0)
    dr = np.nan_to_num(df["dr_amt"].values.astype(np.float32), nan=0.0)
    turn = cr + dr
    cnt = np.nan_to_num(df["txn_cnt"].values.astype(np.float32), nan=0.0)
    pt_amt = np.nan_to_num(df["day_passthrough_amt"].values.astype(np.float32), nan=0.0)
    md_pt = np.nan_to_num(df["max_day_passthrough_amt"].values.astype(np.float32), nan=0.0)
    r1h = np.nan_to_num(df["rapid_cr_dr_1h_cnt"].values.astype(np.float32), nan=0.0)
    r1h_amt = np.nan_to_num(df["rapid_cr_dr_1h_amt"].values.astype(np.float32), nan=0.0)
    ucr = np.nan_to_num(df["d1_uniq_cp_cr"].values.astype(np.float32), nan=0.0)
    udr = np.nan_to_num(df["d1_uniq_cp_dr"].values.astype(np.float32), nan=0.0)

    pt_r = (pt_amt / (cr + 1.0)).astype(np.float32)
    pt_turn_r = (pt_amt / (turn + 1.0)).astype(np.float32)
    sym = (1.0 - np.abs(cr - dr) / (turn + 1.0)).astype(np.float32)
    fan_io = (ucr / (udr + 1.0)).astype(np.float32)
    md_share = (np.nan_to_num(df["max_day_amt"].values.astype(np.float32), nan=0.0) / (turn + 1.0)).astype(np.float32)

    df["q_turnover"] = turn
    df["q_pt_cr_ratio"] = pt_r
    df["q_pt_turn_ratio"] = pt_turn_r
    df["q_cr_dr_sym"] = sym
    df["q_fan_in_out"] = fan_io
    df["q_maxday_share"] = md_share
    df["q_accel_turn_prev"] = (turn / (df["pq_turn"].values.astype(np.float32) + 100.0)).astype(np.float32)
    df["q_delta_pt_prev"] = (pt_r - df["pq_pt"].values.astype(np.float32)).astype(np.float32)
    df["q_delta_r1h_prev"] = (r1h - df["pq_r1h"].values.astype(np.float32)).astype(np.float32)
    df["q_accel_ucr_prev"] = (ucr / (df["pq_ucr"].values.astype(np.float32) + 1.0)).astype(np.float32)
    df["q_dormant_react"] = ((df["pq_cnt"].values <= 2) & (cnt >= 10)).astype(np.float32)

    # 8 MSME Top-3k FP-killer ratios (32x separation between true mules & Meridian merchants!)
    df["fpk_pt_x_r1h_rate"] = (pt_r * (r1h / (cnt + 1.0))).astype(np.float32)
    df["fpk_pt_per_log_cnt"] = (pt_r / np.log1p(cnt + 1.0)).astype(np.float32)
    df["fpk_r1h_per_cp"] = (r1h / (ucr + 1.0)).astype(np.float32)
    df["fpk_pt_per_cp"] = (pt_r / np.log1p(ucr + 1.0)).astype(np.float32)
    df["fpk_maxday_pt_share"] = (md_pt / (cr + 1.0)).astype(np.float32)
    df["fpk_r1h_amt_x_pt"] = ((r1h_amt / (cr + 1.0)) * pt_r).astype(np.float32)
    df["fpk_turn_per_txn"] = np.log1p(turn / (cnt + 1.0)).astype(np.float32)
    df["fpk_cp_per_txn"] = ((ucr + udr) / (cnt + 1.0)).astype(np.float32)
    df["fpk_md_share_x_pt"] = (md_share * pt_r).astype(np.float32)
    df["fpk_burst_x_pt"] = (np.log1p(np.clip(df["q_accel_turn_prev"].values, 0, 1e5)) * pt_r).astype(np.float32)

    # Declared income ratio + within-(bank_id, product_family) quarterly peer deviations
    log_inc = np.nan_to_num(df["log_declared_income"].values.astype(np.float32), nan=12.0)
    lturn = np.log1p(np.clip(turn, 0, None))
    df["q_turn_vs_inc_log"] = (lturn - (log_inc - np.log(4.0))).astype(np.float32)
    df["q_turn_inc_x_pt"] = (np.clip(df["q_turn_vs_inc_log"].values, -5, 15) * pt_r).astype(np.float32)

    pf = df["product_family_code"].fillna(-1).values.astype(np.int32)
    grp = df["bank_id"].astype(str).values + "_" + pf.astype(str)
    for arr, cname, mode in [
        (lturn, "q_pf_turn_z", "z"),
        (pt_r, "q_pf_pt_diff", "diff"),
        (r1h, "q_pf_r1h_ratio", "ratio"),
        (ucr, "q_pf_ucr_ratio", "ratio"),
        (df["fpk_pt_x_r1h_rate"].values, "q_pf_fpk_diff", "diff"),
    ]:
        s = pd.Series(arr)
        mu = s.groupby(grp).transform("mean").values.astype(np.float32)
        if mode == "z":
            sd = np.maximum(s.groupby(grp).transform("std").values.astype(np.float32), 0.1)
            df[cname] = ((arr - mu) / sd).astype(np.float32)
        elif mode == "diff":
            df[cname] = (arr - mu).astype(np.float32)
        else:
            df[cname] = (arr / np.maximum(mu, 1.0)).astype(np.float32)

    drop_meta = set(META_COLS) | {"q_cleared_neg_alert"}
    feat_cols = [c for c in df.columns if c not in drop_meta]
    return df, feat_cols


def main():
    t0 = time.time()
    feat_cols = None

    if not (OUT / "X_Q_train.npy").exists():
        con = make_duckdb()
        con.execute("SET preserve_insertion_order=false;")
        tr_X_list, tr_meta_list, tr_w_list = [], [], []
        for q in (1, 2, 3, 4, 5, 6):
            nf = 0.18 if q <= 4 else 0.50
            df, fcols = build_quarter(con, q, neg_frac=nf)
            if feat_cols is None:
                feat_cols = fcols
            X = np.clip(df[feat_cols].to_numpy(dtype=np.float32, copy=True), -1e9, 1e9)
            y = df["y_target"].values.astype(np.int8)
            pu = df["is_pu_uncertain_neg"].values.astype(np.int8)
            cn = df["q_cleared_neg_alert"].values.astype(np.int8)
            w = np.ones(len(df), dtype=np.float32)
            w[(y == 0) & (pu == 1)] = 0.15
            w[(y == 0) & (pu == 0) & (cn == 1)] = 1.35
            tr_X_list.append(X)
            tr_w_list.append(w)
            tr_meta_list.append(df[META_COLS].copy())
            print(f"  [Train Q{q}] rows={len(df):,} pos={int(y.sum()):,} feats={len(feat_cols)} ({time.time()-t0:.1f}s)", flush=True)
            del df
            gc.collect()
        con.close()
        clean_duckdb_tmp()

        X_tr_all = np.vstack(tr_X_list)
        w_tr_all = np.concatenate(tr_w_list)
        meta_tr_all = pd.concat(tr_meta_list, ignore_index=True)
        del tr_X_list, tr_w_list, tr_meta_list
        gc.collect()
        np.save(OUT / "X_Q_train.npy", X_tr_all)
        np.save(OUT / "w_Q_train.npy", w_tr_all)
        meta_tr_all.to_parquet(OUT / "meta_Q_train.parquet", index=False)
        print(f"[SAVED TRAIN] X_Q_train={X_tr_all.shape} pos={int(meta_tr_all['y_target'].sum()):,} ({time.time()-t0:.1f}s)", flush=True)
        del X_tr_all, w_tr_all, meta_tr_all
        gc.collect()
    else:
        print("[SKIP TRAIN] X_Q_train.npy already cached.", flush=True)

    # Full-population evaluation panels: Q5, Q6, Q7, Q8 (2-sharded DuckDB -> <2 GiB RAM!)
    for q in (5, 6, 7, 8):
        if (OUT / f"X_Q{q}_full.npy").exists() and feat_cols is not None:
            continue
        parts_X, parts_m = [], []
        for si in (0, 1):
            con = make_duckdb()
            con.execute("SET preserve_insertion_order=false; SET memory_limit='4.0GB'; SET threads=4;")
            df_s, fcols = build_quarter(con, q, neg_frac=1.0, shard=(si, 2))
            con.close()
            clean_duckdb_tmp()
            if feat_cols is None:
                feat_cols = fcols
            parts_X.append(np.clip(df_s[feat_cols].to_numpy(dtype=np.float32, copy=True), -1e9, 1e9))
            parts_m.append(df_s[META_COLS].copy())
            del df_s
            gc.collect()
        X = np.vstack(parts_X)
        m_full = pd.concat(parts_m, ignore_index=True)
        del parts_X, parts_m
        gc.collect()
        np.save(OUT / f"X_Q{q}_full.npy", X)
        m_full.to_parquet(OUT / f"meta_Q{q}_full.parquet", index=False)
        print(f"  [Full Q{q}] rows={len(m_full):,} pos={int(m_full['y_target'].sum()):,} active={(m_full['q_active_txn_cnt']>0).sum():,} ({time.time()-t0:.1f}s)", flush=True)
        del m_full, X
        gc.collect()

    (OUT / "feature_names.json").write_text(json.dumps({
        "base": feat_cols,
        "all": feat_cols + ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"],
    }, indent=1))
    print(f"[DONE build_quarterly_panel] total_feats(+EB)={len(feat_cols)+3} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
