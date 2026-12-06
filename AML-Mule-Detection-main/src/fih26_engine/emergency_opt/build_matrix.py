"""
Emergency sprint: build cached train/eval matrices with new leakage-safe features.
New feature families (all strictly < half-block start, or within the half-block window for behaviour):
  1. Prior label-history: alerts / liens / complaints recorded strictly BEFORE the window start.
  2. Quarterly peak/burst extras from cached txn_quarterly_d1_full (q1..q8).
  3. Self-excluded identity-cluster sibling behaviour + sibling prior-risk.
  4. Self-count fix for xbnk_prior_half_cluster_mules on H4 (variant column stored separately).
Outputs -> features/fih26/emergency_opt/
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.fih26_engine.config import FEATURES_DIR, make_duckdb, posix, clean_duckdb_tmp
from src.fih26_engine.models.train_track_a_d1 import assemble_half_block_dataframe

OUT = FEATURES_DIR / "emergency_opt"
OUT.mkdir(parents=True, exist_ok=True)
LBL = "MULE_X_COMPLETE_DATA/CORE/D1_Core_Banking/labels_train"
H_START = {1: "2024-04-01", 2: "2024-10-01", 3: "2025-04-01", 4: "2025-10-01"}
H_NAME = {1: "H1_2024_04_09", 2: "H2_2024_10_2025_03", 3: "H3_2025_04_09", 4: "H4_EVAL_2025_10_2026_03"}
META = ["account_id", "bank_id", "branch_id", "sourced_by", "is_highrisk_open_channel", "identity_cluster_id",
        "fold_id", "half_block", "mule_qtr_block", "mule_half_block", "is_pu_uncertain_neg", "y_target"]
META_ALL = {"account_id", "bank_id", "branch_id", "native_acct_no", "sourced_by", "identity_cluster_id", "fold_id",
            "mule_half_block", "mule_qtr_block", "is_pu_uncertain_neg", "half_block", "y_target"}


def prior_history(con, h: int) -> pd.DataFrame:
    s = H_START[h]
    sql = f"""
    WITH a AS (
        SELECT account_id, CAST(alert_date AS DATE) d, TRY_CAST(NULLIF(disposition_date, '') AS DATE) dd,
               status, reason, source
        FROM read_parquet('{LBL}/alerts_*.parquet')
    ),
    aa AS (
        SELECT account_id,
            SUM(CASE WHEN d < DATE '{s}' THEN 1 ELSE 0 END)::FLOAT ph_alert_cnt,
            SUM(CASE WHEN d < DATE '{s}' AND d >= DATE '{s}' - INTERVAL 6 MONTH THEN 1 ELSE 0 END)::FLOAT ph_alert_6m,
            SUM(CASE WHEN dd < DATE '{s}' AND status IN ('POSITIVE','Y','Confirmed') THEN 1 ELSE 0 END)::FLOAT ph_alert_pos,
            SUM(CASE WHEN dd < DATE '{s}' AND status IN ('NEGATIVE','N') THEN 1 ELSE 0 END)::FLOAT ph_alert_neg,
            SUM(CASE WHEN d < DATE '{s}' AND (dd IS NULL OR dd >= DATE '{s}') THEN 1 ELSE 0 END)::FLOAT ph_alert_open,
            SUM(CASE WHEN d < DATE '{s}' AND reason = 'BENEFICIARY_IN_EXTERNAL_COMPLAINT' THEN 1 ELSE 0 END)::FLOAT ph_alert_extcomp,
            SUM(CASE WHEN d < DATE '{s}' AND reason = 'RAPID_PASS_THROUGH' THEN 1 ELSE 0 END)::FLOAT ph_alert_rpt,
            SUM(CASE WHEN d < DATE '{s}' AND reason = 'NEW_ACCOUNT_HIGH_INFLOW' THEN 1 ELSE 0 END)::FLOAT ph_alert_newinflow,
            SUM(CASE WHEN d < DATE '{s}' AND source = 'model' THEN 1 ELSE 0 END)::FLOAT ph_alert_model,
            date_diff('day', MAX(CASE WHEN d < DATE '{s}' THEN d END), DATE '{s}')::FLOAT ph_alert_days_since
        FROM a GROUP BY 1
    ),
    l AS (
        SELECT account_id, CAST(marked_ts AS DATE) d, lien_type, lien_amount,
               TRY_CAST(release_date AS DATE) rd
        FROM read_parquet('{LBL}/liens.parquet')
    ),
    ll AS (
        SELECT account_id,
            SUM(CASE WHEN d < DATE '{s}' THEN 1 ELSE 0 END)::FLOAT ph_lien_cnt,
            SUM(CASE WHEN d < DATE '{s}' AND d >= DATE '{s}' - INTERVAL 6 MONTH THEN 1 ELSE 0 END)::FLOAT ph_lien_6m,
            SUM(CASE WHEN d < DATE '{s}' AND lien_type LIKE '%FREEZE%' THEN 1 ELSE 0 END)::FLOAT ph_lien_freeze,
            SUM(CASE WHEN d < DATE '{s}' AND (rd IS NULL OR rd >= DATE '{s}') THEN 1 ELSE 0 END)::FLOAT ph_lien_active,
            LN(1.0 + SUM(CASE WHEN d < DATE '{s}' THEN COALESCE(lien_amount, 0) ELSE 0 END))::FLOAT ph_lien_log_amt,
            date_diff('day', MAX(CASE WHEN d < DATE '{s}' THEN d END), DATE '{s}')::FLOAT ph_lien_days_since
        FROM l GROUP BY 1
    ),
    cc AS (
        SELECT account_id, SUM(CASE WHEN CAST(complaint_ts AS DATE) < DATE '{s}' THEN 1 ELSE 0 END)::FLOAT ph_complaint_cnt
        FROM read_parquet('{LBL}/complaints.parquet') GROUP BY 1
    ),
    ids AS (SELECT account_id FROM aa UNION SELECT account_id FROM ll UNION SELECT account_id FROM cc)
    SELECT ids.account_id, aa.* EXCLUDE (account_id), ll.* EXCLUDE (account_id), cc.ph_complaint_cnt
    FROM ids LEFT JOIN aa USING (account_id) LEFT JOIN ll USING (account_id) LEFT JOIN cc USING (account_id)
    """
    return con.execute(sql).df()


def quarterly_extras(con, h: int) -> pd.DataFrame:
    qa, qb = 2 * h - 1, 2 * h
    qp = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    sql = f"""
    WITH q AS (
        SELECT account_id, qtr_id,
               rapid_cr_dr_1h_cnt::FLOAT r1h, rapid_cr_dr_15m_cnt::FLOAT r15,
               day_passthrough_amt / (cr_amt + 1.0) AS ptr,
               rapid_cr_dr_1h_amt / (cr_amt + 1.0) AS r1h_amt_sh,
               max_day_passthrough_amt::FLOAT mdpt, d1_uniq_cp_cr::FLOAT ucr, d1_uniq_cp_dr::FLOAT udr,
               near_zero_bal_ratio::FLOAT nzb, both_cr_dr_days::FLOAT bcd, max_dormant_gap_days::FLOAT mdg,
               cr_amt::FLOAT cra, dr_amt::FLOAT dra, txn_cnt::FLOAT tc, n_distinct_amts::FLOAT nda
        FROM read_parquet('{qp}/*.parquet') WHERE qtr_id IN ({qa}, {qb})
    )
    SELECT account_id,
        MAX(r1h) q_max_rapid1h, MIN(r1h) q_min_rapid1h, MAX(r15) q_max_rapid15m,
        MAX(ptr) q_max_pt_ratio, MIN(ptr) q_min_pt_ratio, MAX(r1h_amt_sh) q_max_rapid1h_amt_share,
        MAX(mdpt) q_max_maxday_pt, MAX(ucr) q_max_uniq_cp_cr, MAX(udr) q_max_uniq_cp_dr,
        MAX(nzb) q_max_near_zero_bal, MAX(bcd) q_max_both_crdr_days, MAX(mdg) q_max_dormant_gap,
        LN((SUM(CASE WHEN qtr_id = {qb} THEN dra ELSE 0 END) + 1.0) / (SUM(CASE WHEN qtr_id = {qa} THEN dra ELSE 0 END) + 1.0)) q_dr_amt_logratio,
        LN((SUM(CASE WHEN qtr_id = {qb} THEN ucr ELSE 0 END) + 1.0) / (SUM(CASE WHEN qtr_id = {qa} THEN ucr ELSE 0 END) + 1.0)) q_ucr_logratio,
        ABS(SUM(CASE WHEN qtr_id = {qb} THEN cra ELSE 0 END) - SUM(CASE WHEN qtr_id = {qa} THEN cra ELSE 0 END))
            / (SUM(cra) + 1.0) q_cr_asym,
        MAX(nda / (tc + 1.0)) q_max_distinct_amt_ratio,
        COUNT(*)::FLOAT q_active_qtrs
    FROM q GROUP BY 1
    """
    df = con.execute(sql).df()
    for c in df.columns:
        if c != "account_id":
            df[c] = df[c].astype(np.float32)
    return df


def excl_self_max(cl: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Max of v over OTHER members of the same cluster (NaN if singleton)."""
    v = np.nan_to_num(v.astype(np.float64), nan=-np.inf)
    order = np.lexsort((-v, cl))
    cl_s, v_s = cl[order], v[order]
    first = np.r_[True, cl_s[1:] != cl_s[:-1]]
    grp = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    sizes = np.diff(np.r_[starts, len(cl_s)])
    max1 = v_s[starts]
    max2 = np.where(sizes > 1, v_s[np.minimum(starts + 1, len(v_s) - 1)], -np.inf)
    is_top = np.zeros(len(cl_s), dtype=bool)
    is_top[starts] = True
    res_s = np.where(is_top, max2[grp], max1[grp])
    res = np.empty_like(res_s)
    res[order] = res_s
    res[~np.isfinite(res)] = np.nan
    return res.astype(np.float32)


def cluster_sibling_feats(h: int, mf: pd.DataFrame, ph: pd.DataFrame) -> pd.DataFrame:
    tx = pd.read_parquet(FEATURES_DIR / "txn_halfblocks_d1_full" / f"H{h}_{H_NAME[h]}.parquet",
                         columns=["account_id", "day_passthrough_cr_ratio_6m", "rapid_cr_dr_1h_6m", "turnover_6m"])
    d = mf[["account_id", "identity_cluster_id"]].merge(tx, on="account_id", how="left")
    d = d.merge(ph[["account_id", "ph_alert_pos", "ph_lien_cnt", "ph_alert_extcomp"]], on="account_id", how="left")
    cl = d["identity_cluster_id"].values.astype(np.int64)
    out = pd.DataFrame({"account_id": d["account_id"].values})
    out["sib_max_pt"] = excl_self_max(cl, d["day_passthrough_cr_ratio_6m"].values)
    out["sib_max_rapid1h"] = excl_self_max(cl, d["rapid_cr_dr_1h_6m"].values)
    out["sib_max_log_turn"] = excl_self_max(cl, np.log1p(np.clip(d["turnover_6m"].fillna(0).values, 0, None)))
    risk = (d["ph_alert_pos"].fillna(0) + d["ph_lien_cnt"].fillna(0) + d["ph_alert_extcomp"].fillna(0)).values
    out["sib_max_prior_risk"] = excl_self_max(cl, risk)
    sz = pd.Series(cl).map(pd.Series(cl).value_counts()).values
    out["sib_sum_prior_risk"] = (pd.Series(risk).groupby(cl).transform("sum").values - risk).astype(np.float32)
    out["sib_n"] = (sz - 1).astype(np.float32)
    return out


def main():
    t0 = time.time()
    con = make_duckdb()
    mf = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])
    new_tables = {}
    for h in (1, 2, 3, 4):
        ph = prior_history(con, h)
        qx = quarterly_extras(con, h)
        sib = cluster_sibling_feats(h, mf, ph)
        if h == 1:  # no observable history before data start -> structurally missing
            for c in ph.columns:
                if c != "account_id":
                    ph[c] = np.nan
        new_tables[h] = (ph, qx, sib)
        print(f"[new feats H{h}] prior={ph.shape} qtr={qx.shape} sib={sib.shape} ({time.time()-t0:.0f}s)", flush=True)
    con.close()
    clean_duckdb_tmp()

    base_cols = None
    new_cols = None
    row_counts = {}
    for h in (1, 2, 3, 4):
        frac = 0.20 if h in (1, 2) else 1.0
        df = assemble_half_block_dataframe(h, include_advanced=True, mode="D1_GLOBAL", neg_sample_frac=frac)
        if base_cols is None:
            base_cols = [c for c in df.columns if c not in META_ALL]
        ids = df["account_id"].values
        ph, qx, sib = new_tables[h]
        add = {}
        for t in (ph, qx, sib):
            ti = t.set_index("account_id").reindex(ids)
            for c in ti.columns:
                add[c] = ti[c].values.astype(np.float32)
        # zero-fill label-history counts for accounts with no records (except H1 = structurally NaN)
        for c in list(add.keys()):
            if c.startswith("ph_") and h > 1 and not c.endswith("days_since"):
                add[c] = np.nan_to_num(add[c], nan=0.0)
        if new_cols is None:
            new_cols = list(add.keys())
        # interactions on new signal
        pt = np.nan_to_num(df["day_passthrough_cr_ratio_6m"].values.astype(np.float32), nan=0.0)
        risk = np.nan_to_num(add["ph_alert_pos"], nan=0) + np.nan_to_num(add["ph_lien_cnt"], nan=0) + np.nan_to_num(add["ph_alert_extcomp"], nan=0)
        add["int_prior_risk_x_pt"] = (np.log1p(risk) * pt).astype(np.float32)
        add["int_q_rapid1h_x_newacct"] = (np.log1p(np.nan_to_num(add["q_max_rapid1h"], nan=0)) * df["is_new_acct_90d"].values.astype(np.float32)).astype(np.float32)
        if "int_prior_risk_x_pt" not in new_cols:
            new_cols += ["int_prior_risk_x_pt", "int_q_rapid1h_x_newacct"]

        X = np.empty((len(df), len(base_cols) + len(new_cols)), dtype=np.float32)
        for j, c in enumerate(base_cols):
            X[:, j] = df[c].values.astype(np.float32) if c in df.columns else np.nan
        for j, c in enumerate(new_cols):
            X[:, len(base_cols) + j] = add[c]
        np.save(OUT / f"X_H{h}.npy", X)
        if h == 4:
            # Self-count fix variant for xbnk_prior_half_cluster_mules (H4 only; train halves never contained earlier mules)
            j = base_cols.index("xbnk_prior_half_cluster_mules")
            self_prior = ((df["mule_half_block"].values > 0) & (df["mule_half_block"].values < 4)).astype(np.float32)
            np.save(OUT / "H4_prior_cl_fixed.npy", np.maximum(X[:, j] - self_prior, 0.0).astype(np.float32))
        m = df[[c for c in META if c in df.columns]].copy()
        m.to_parquet(OUT / f"meta_H{h}.parquet", index=False)
        row_counts[h] = len(df)
        print(f"[assembled H{h}] rows={len(df):,} pos={int(df['y_target'].sum()):,} X={X.shape} ({time.time()-t0:.0f}s)", flush=True)
        del df, X, add
        gc.collect()

    feat_names = base_cols + new_cols + ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]
    (OUT / "feature_names.json").write_text(json.dumps({"base_plus_new": base_cols + new_cols, "all": feat_names,
                                                         "new": new_cols, "rows": row_counts}, indent=1))
    print(f"[DONE] base={len(base_cols)} new={len(new_cols)} total(+EB)={len(feat_names)} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
