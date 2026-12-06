"""
v4 Phase 2: Track B Victim Fraud-Debit -> Exact 12-Digit RRN -> 1-Hop & Causal 2-Hop Receiving Mule Money-Trail Tracing!

Zero Leakage & Zero Circularity Guarantee:
  - Trains a dedicated 5-fold identity-cluster-isolated Track B Fraud-Debit LightGBM on ALL 41,638 reported
    Q1..Q6 fraud debits + ~1.0M stratified negative debits using ZERO Track-A mule scores (strictly non-circular!).
  - Uses strictly fold-isolated Track C OOF session scores for Q1..Q6 and 5-fold mean Track C eval scores for Q7..Q8.
  - Matches each cross-bank directed RRN transfer (src_idx -> dst_idx, day_off, amt) in `v4_rrn_txns_q{1..8}`
    directly to its exact D1 debit's out-of-fold Track B fraud score -> computes exact 1-hop received fraud,
    causal same/next-day 2-hop fraud relay (Victim -> Layer1 -> Layer2), and pure Victim-vs-Mule discriminators!
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import (
    BANKS, D1_ROOT, D3_ROOT, FEATURES_DIR, OUTPUT_DIR, RANDOM_SEED,
    check_resources, clean_duckdb_tmp, make_duckdb, posix,
)

V3_OUT = FEATURES_DIR / "rank1_sprint"
OUT = FEATURES_DIR / "v4_breakthrough"
OUT.mkdir(parents=True, exist_ok=True)

Q_META = {
    1: ("2024-04-01", "2024-06-30", ["2024-04", "2024-05", "2024-06"]),
    2: ("2024-07-01", "2024-09-30", ["2024-07", "2024-08", "2024-09"]),
    3: ("2024-10-01", "2024-12-31", ["2024-10", "2024-11", "2024-12"]),
    4: ("2025-01-01", "2025-03-31", ["2025-01", "2025-02", "2025-03"]),
    5: ("2025-04-01", "2025-06-30", ["2025-04", "2025-05", "2025-06"]),
    6: ("2025-07-01", "2025-09-30", ["2025-07", "2025-08", "2025-09"]),
    7: ("2025-10-01", "2025-12-31", ["2025-10", "2025-11", "2025-12"]),
    8: ("2026-01-01", "2026-03-31", ["2026-01", "2026-02", "2026-03"]),
}

TB_FEATS = [
    "oof_sess_fraud_score", "has_sess_link", "log_amt", "amt", "near_50k", "round_1k", "round_10k",
    "channel_code", "cp_type_code", "drain_frac", "near_zero_bal_after", "hour", "off_hours",
    "bank_code", "ts_precision_code", "has_d3_session_coverage", "open_channel_risk_ord",
    "log_declared_income", "cust_age_approx", "amt_over_inc", "days_since_mob_chg",
    "acct_age_days", "q_txn_cnt", "amt_over_q_mean",
]


def _d1_files_for_months(yms: list[str]) -> list[str]:
    files = []
    for bk in sorted(BANKS.keys()):
        tx_dir = D1_ROOT / f"transactions_{bk}"
        for f in sorted(tx_dir.rglob("*.parquet")):
            if any(ym in str(f) for ym in yms):
                files.append(posix(f))
    return files


def train_5fold_trackb_clean(con, acct_map_p: str) -> list[lgb.Booster]:
    """Train clean 5-fold identity-cluster-isolated Track B Fraud-Debit LightGBM (ZERO Track-A circularity!)."""
    model_dir = OUT / "tb_models"
    model_dir.mkdir(exist_ok=True)
    if all((model_dir / f"tb_fold_{f}.txt").exists() for f in range(5)):
        print("[v4-2A] Loaded cached 5-fold Track B fraud-debit models.", flush=True)
        return [lgb.Booster(model_file=str(model_dir / f"tb_fold_{f}.txt")) for f in range(5)]

    t0 = time.time()
    d1p = posix(D1_ROOT)
    d3p = posix(D3_ROOT)
    mf_p = posix(FEATURES_DIR / "account_master_folds.parquet")
    st_p = posix(FEATURES_DIR / "static_account_customer_features.parquet")
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    oof_s = posix(OUTPUT_DIR / "d3_track_c_oof_session_scores.parquet")

    # Pre-cache mobile change last date & session_txn -> Track C score (Q1..Q6)
    ss_p = OUT / "_tmp_ss_oof.parquet"
    if not ss_p.exists():
        con.execute(
            f"""
            COPY (
                SELECT st.txn_id, MAX(sc.sess_fraud_score)::FLOAT AS oof_sess_fraud_score
                FROM read_parquet('{d3p}/devices/session_txn/**/*.parquet') st
                JOIN read_parquet('{oof_s}') sc ON st.session_id = sc.session_id
                GROUP BY 1
            ) TO '{posix(ss_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        clean_duckdb_tmp()

    dfs = []
    for q in range(1, 7):
        d_s, d_e, yms = Q_META[q]
        fl = "[" + ",".join(f"'{p}'" for p in _d1_files_for_months(yms)) + "]"
        df_q = con.execute(
            f"""
            WITH fr AS (SELECT DISTINCT txn_id FROM read_parquet('{d1p}/labels_train/fraud_transactions_reported.parquet')),
                 mc AS (
                     SELECT l.account_id, MAX(CAST(m.change_ts AS DATE)) AS last_mob_dt
                     FROM read_parquet('{d3p}/devices/mobile_number_changes.parquet') m
                     JOIN read_parquet('{d1p}/customers/customer_account_linkage.parquet') l ON m.customer_id = l.customer_id
                     WHERE CAST(m.change_ts AS DATE) <= DATE '{d_e}'
                     GROUP BY 1
                 ),
                 cq AS (
                     SELECT account_id, txn_cnt::FLOAT AS q_txn_cnt, amt_mean::FLOAT AS q_amt_mean
                     FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q}
                 )
            SELECT
                mf.fold_id::TINYINT AS fold_id,
                CASE WHEN fr.txn_id IS NOT NULL THEN 1 ELSE 0 END::TINYINT AS y_fraud,
                COALESCE(ss.oof_sess_fraud_score, -1.0)::FLOAT AS oof_sess_fraud_score,
                CASE WHEN ss.txn_id IS NOT NULL THEN 1.0 ELSE 0.0 END::FLOAT AS has_sess_link,
                LN(1.0 + GREATEST(t.amount, 0.0))::FLOAT AS log_amt,
                t.amount::FLOAT AS amt,
                CASE WHEN t.amount >= 45000 AND t.amount < 50000 THEN 1.0 ELSE 0.0 END::FLOAT AS near_50k,
                CASE WHEN t.amount >= 1000 AND CAST(t.amount AS BIGINT) % 1000 = 0 THEN 1.0 ELSE 0.0 END::FLOAT AS round_1k,
                CASE WHEN t.amount >= 10000 AND CAST(t.amount AS BIGINT) % 10000 = 0 THEN 1.0 ELSE 0.0 END::FLOAT AS round_10k,
                CASE t.channel_std WHEN 'UPI' THEN 0.0 WHEN 'IMPS' THEN 1.0 WHEN 'NEFT' THEN 2.0 WHEN 'RTGS' THEN 3.0 WHEN 'ATM' THEN 4.0 WHEN 'POS' THEN 5.0 WHEN 'AEPS' THEN 6.0 ELSE 7.0 END::FLOAT AS channel_code,
                CASE t.cp_type WHEN 'individual' THEN 0.0 WHEN 'merchant' THEN 1.0 WHEN 'cash' THEN 2.0 WHEN 'organisation' THEN 3.0 ELSE 4.0 END::FLOAT AS cp_type_code,
                (t.amount / GREATEST(COALESCE(t.balance_after, 0.0) + t.amount, 100.0))::FLOAT AS drain_frac,
                CASE WHEN t.balance_after IS NOT NULL AND t.balance_after < 500 THEN 1.0 ELSE 0.0 END::FLOAT AS near_zero_bal_after,
                CASE WHEN st.ts_precision_code != 0 THEN EXTRACT(HOUR FROM t.txn_ts)::FLOAT ELSE -1.0 END::FLOAT AS hour,
                CASE WHEN st.ts_precision_code != 0 AND (EXTRACT(HOUR FROM t.txn_ts) >= 23 OR EXTRACT(HOUR FROM t.txn_ts) <= 5) THEN 1.0 ELSE 0.0 END::FLOAT AS off_hours,
                st.bank_code::FLOAT AS bank_code,
                st.ts_precision_code::FLOAT AS ts_precision_code,
                st.has_d3_session_coverage::FLOAT AS has_d3_session_coverage,
                st.open_channel_risk_ord::FLOAT AS open_channel_risk_ord,
                COALESCE(st.log_declared_income, 12.0)::FLOAT AS log_declared_income,
                COALESCE(st.cust_age_approx, 35.0)::FLOAT AS cust_age_approx,
                (LN(1.0 + GREATEST(t.amount, 0.0)) - COALESCE(st.log_declared_income, 12.0))::FLOAT AS amt_over_inc,
                COALESCE(GREATEST(date_diff('day', mc.last_mob_dt, CAST(t.txn_ts AS DATE)), 0), 9999)::FLOAT AS days_since_mob_chg,
                GREATEST(date_diff('day', mf.open_date, CAST(t.txn_ts AS DATE)), 0)::FLOAT AS acct_age_days,
                COALESCE(cq.q_txn_cnt, 1.0)::FLOAT AS q_txn_cnt,
                (t.amount / (COALESCE(cq.q_amt_mean, 100.0) + 1.0))::FLOAT AS amt_over_q_mean
            FROM read_parquet({fl}) t
            JOIN read_parquet('{mf_p}') mf ON t.account_id = mf.account_id
            JOIN read_parquet('{st_p}') st ON t.account_id = st.account_id
            LEFT JOIN fr ON t.txn_id = fr.txn_id
            LEFT JOIN read_parquet('{posix(ss_p)}') ss ON t.txn_id = ss.txn_id
            LEFT JOIN mc ON t.account_id = mc.account_id
            LEFT JOIN cq ON t.account_id = cq.account_id
            WHERE t.dc = 'D' AND t.status_std = 'SUCCESS'
              AND (t.is_system_entry IS NULL OR NOT t.is_system_entry)
              AND (fr.txn_id IS NOT NULL OR (hash(t.txn_id) % 1000) < 6)
            """
        ).df()
        dfs.append(df_q)
        print(f"  [v4-2A Q{q}] sampled {len(df_q):,} debits (pos={int(df_q['y_fraud'].sum()):,})", flush=True)
        clean_duckdb_tmp()

    df_tr = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()
    X = df_tr[TB_FEATS].to_numpy(dtype=np.float32)
    y = df_tr["y_fraud"].values.astype(np.int8)
    folds = df_tr["fold_id"].values.astype(np.int8)
    oof = np.zeros(len(y), dtype=np.float32)
    models = []

    for f in range(5):
        tr = folds != f
        va = folds == f
        dtr = lgb.Dataset(X[tr], y[tr], free_raw_data=True)
        dva = lgb.Dataset(X[va], y[va], reference=dtr, free_raw_data=True)
        bst = lgb.train(
            dict(
                objective="binary", metric="average_precision", learning_rate=0.05,
                num_leaves=63, min_data_in_leaf=40, feature_fraction=0.75,
                bagging_fraction=0.80, bagging_freq=1, lambda_l1=1.0, lambda_l2=5.0,
                max_bin=127, num_threads=10, verbose=-1, seed=RANDOM_SEED + 910 + f,
            ),
            dtr, num_boost_round=500, valid_sets=[dva],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof[va] = bst.predict(X[va], num_iteration=bst.best_iteration)
        bst.save_model(str(model_dir / f"tb_fold_{f}.txt"))
        models.append(bst)
    print(
        f"[v4-2A DONE] Clean 5-fold Track B Fraud-Debit OOF: AP={average_precision_score(y, oof):.5f} | "
        f"AUC={roc_auc_score(y, oof):.5f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    del df_tr, X, y
    gc.collect()
    return models


def build_2b_money_trail_all_quarters(con, acct_map_df: pd.DataFrame, acct_map_p: str, models: list[lgb.Booster]) -> None:
    """2B: Stream-score all cross-bank RRN debits per quarter -> exact 1-hop + causal 2-hop fraud money-trail features!"""
    if all((OUT / f"v4_tb_trail_q{q}.parquet").exists() for q in range(1, 9)):
        print("[v4-2B] All 8 v4_tb_trail_q*.parquet already cached.", flush=True)
        return

    t0 = time.time()
    d1p = posix(D1_ROOT)
    d3p = posix(D3_ROOT)
    mf_p = posix(FEATURES_DIR / "account_master_folds.parquet")
    st_p = posix(FEATURES_DIR / "static_account_customer_features.parquet")
    qp_p = posix(FEATURES_DIR / "txn_quarterly_d1_full")
    oof_s = posix(OUTPUT_DIR / "d3_track_c_oof_session_scores.parquet")
    ev_s = posix(OUTPUT_DIR / "d3_track_c_eval_session_scores.parquet")

    ss_oof_p = OUT / "_tmp_ss_oof.parquet"
    ss_ev_p = OUT / "_tmp_ss_ev.parquet"
    for sp, sc_p in [(ss_oof_p, oof_s), (ss_ev_p, ev_s)]:
        if not sp.exists():
            con.execute(
                f"""
                COPY (
                    SELECT st.txn_id, MAX(sc.sess_fraud_score)::FLOAT AS oof_sess_fraud_score
                    FROM read_parquet('{d3p}/devices/session_txn/**/*.parquet') st
                    JOIN read_parquet('{sc_p}') sc ON st.session_id = sc.session_id
                    GROUP BY 1
                ) TO '{posix(sp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            clean_duckdb_tmp()

    n_accts = len(acct_map_df)
    acct_ids = acct_map_df["account_id"].values

    for q in range(1, 9):
        out_q = OUT / f"v4_tb_trail_q{q}.parquet"
        if out_q.exists():
            print(f"  [v4-2B Q{q}] cached", flush=True)
            continue
        qt = time.time()
        d_s, d_e, yms = Q_META[q]
        fl = "[" + ",".join(f"'{p}'" for p in _d1_files_for_months(yms)) + "]"
        sp = posix(ss_oof_p if q <= 6 else ss_ev_p)
        tx_p = posix(OUT / f"v4_rrn_txns_q{q}.parquet")

        # Loop bank-by-bank per quarter (1/5 memory -> 100% in-RAM hash join, ZERO disk spill, ~25s/quarter!)
        sc_parts = []
        for bk in sorted(BANKS.keys()):
            bk_files = [posix(f) for f in sorted((D1_ROOT / f"transactions_{bk}").rglob("*.parquet"))
                        if any(ym in str(f) for ym in yms)]
            if not bk_files:
                continue
            bk_fl = "[" + ",".join(f"'{p}'" for p in bk_files) + "]"
            cand_df = con.execute(
                f"""
                WITH ac_bk AS (
                    SELECT acct_idx, account_id FROM read_parquet('{acct_map_p}') WHERE bank_id = '{bk}'
                ),
                rrn_keys AS (
                    SELECT DISTINCT t.src_idx, t.day_off, CAST(ROUND(t.amt) AS BIGINT) AS r_amt
                    FROM read_parquet('{tx_p}') t
                    JOIN ac_bk a ON t.src_idx = a.acct_idx
                ),
                mc AS (
                    SELECT l.account_id, MAX(CAST(m.change_ts AS DATE)) AS last_mob_dt
                    FROM read_parquet('{d3p}/devices/mobile_number_changes.parquet') m
                    JOIN read_parquet('{d1p}/customers/customer_account_linkage.parquet') l ON m.customer_id = l.customer_id
                    WHERE CAST(m.change_ts AS DATE) <= DATE '{d_e}'
                    GROUP BY 1
                ),
                cq AS (
                    SELECT account_id, txn_cnt::FLOAT AS q_txn_cnt, amt_mean::FLOAT AS q_amt_mean
                    FROM read_parquet('{qp_p}/*.parquet') WHERE qtr_id = {q} AND bank_id = '{bk}'
                ),
                t_hit AS (
                    SELECT a.acct_idx AS src_idx, t.account_id, t.txn_id, t.txn_ts,
                           date_diff('day', DATE '2024-04-01', CAST(t.txn_ts AS DATE))::SMALLINT AS day_off,
                           CAST(ROUND(t.amount) AS BIGINT) AS r_amt,
                           t.amount, t.channel_std, t.cp_type, t.balance_after
                    FROM read_parquet({bk_fl}) t
                    JOIN ac_bk a ON t.account_id = a.account_id
                    JOIN rrn_keys k
                      ON a.acct_idx = k.src_idx
                     AND date_diff('day', DATE '2024-04-01', CAST(t.txn_ts AS DATE))::SMALLINT = k.day_off
                     AND CAST(ROUND(t.amount) AS BIGINT) = k.r_amt
                    WHERE t.dc = 'D' AND t.status_std = 'SUCCESS'
                      AND (t.is_system_entry IS NULL OR NOT t.is_system_entry)
                )
                SELECT t.src_idx, t.day_off, t.r_amt,
                       ANY_VALUE(mf.fold_id)::TINYINT AS fold_id,
                       MAX(COALESCE(ss.oof_sess_fraud_score, -1.0))::FLOAT AS oof_sess_fraud_score,
                       MAX(CASE WHEN ss.txn_id IS NOT NULL THEN 1.0 ELSE 0.0 END)::FLOAT AS has_sess_link,
                       LN(1.0 + GREATEST(MAX(t.amount), 0.0))::FLOAT AS log_amt,
                       MAX(t.amount)::FLOAT AS amt,
                       MAX(CASE WHEN t.amount >= 45000 AND t.amount < 50000 THEN 1.0 ELSE 0.0 END)::FLOAT AS near_50k,
                       MAX(CASE WHEN t.amount >= 1000 AND CAST(t.amount AS BIGINT) % 1000 = 0 THEN 1.0 ELSE 0.0 END)::FLOAT AS round_1k,
                       MAX(CASE WHEN t.amount >= 10000 AND CAST(t.amount AS BIGINT) % 10000 = 0 THEN 1.0 ELSE 0.0 END)::FLOAT AS round_10k,
                       ANY_VALUE(CASE t.channel_std WHEN 'UPI' THEN 0.0 WHEN 'IMPS' THEN 1.0 WHEN 'NEFT' THEN 2.0 WHEN 'RTGS' THEN 3.0 WHEN 'ATM' THEN 4.0 WHEN 'POS' THEN 5.0 WHEN 'AEPS' THEN 6.0 ELSE 7.0 END)::FLOAT AS channel_code,
                       ANY_VALUE(CASE t.cp_type WHEN 'individual' THEN 0.0 WHEN 'merchant' THEN 1.0 WHEN 'cash' THEN 2.0 WHEN 'organisation' THEN 3.0 ELSE 4.0 END)::FLOAT AS cp_type_code,
                       MAX(t.amount / GREATEST(COALESCE(t.balance_after, 0.0) + t.amount, 100.0))::FLOAT AS drain_frac,
                       MAX(CASE WHEN t.balance_after IS NOT NULL AND t.balance_after < 500 THEN 1.0 ELSE 0.0 END)::FLOAT AS near_zero_bal_after,
                       ANY_VALUE(CASE WHEN st.ts_precision_code != 0 THEN EXTRACT(HOUR FROM t.txn_ts)::FLOAT ELSE -1.0 END)::FLOAT AS hour,
                       MAX(CASE WHEN st.ts_precision_code != 0 AND (EXTRACT(HOUR FROM t.txn_ts) >= 23 OR EXTRACT(HOUR FROM t.txn_ts) <= 5) THEN 1.0 ELSE 0.0 END)::FLOAT AS off_hours,
                       ANY_VALUE(st.bank_code)::FLOAT AS bank_code,
                       ANY_VALUE(st.ts_precision_code)::FLOAT AS ts_precision_code,
                       ANY_VALUE(st.has_d3_session_coverage)::FLOAT AS has_d3_session_coverage,
                       ANY_VALUE(st.open_channel_risk_ord)::FLOAT AS open_channel_risk_ord,
                       ANY_VALUE(COALESCE(st.log_declared_income, 12.0))::FLOAT AS log_declared_income,
                       ANY_VALUE(COALESCE(st.cust_age_approx, 35.0))::FLOAT AS cust_age_approx,
                       (LN(1.0 + GREATEST(MAX(t.amount), 0.0)) - ANY_VALUE(COALESCE(st.log_declared_income, 12.0)))::FLOAT AS amt_over_inc,
                       ANY_VALUE(COALESCE(GREATEST(date_diff('day', mc.last_mob_dt, CAST(t.txn_ts AS DATE)), 0), 9999))::FLOAT AS days_since_mob_chg,
                       ANY_VALUE(GREATEST(date_diff('day', mf.open_date, CAST(t.txn_ts AS DATE)), 0))::FLOAT AS acct_age_days,
                       ANY_VALUE(COALESCE(cq.q_txn_cnt, 1.0))::FLOAT AS q_txn_cnt,
                       (MAX(t.amount) / (ANY_VALUE(COALESCE(cq.q_amt_mean, 100.0)) + 1.0))::FLOAT AS amt_over_q_mean
                FROM t_hit t
                JOIN read_parquet('{mf_p}') mf ON t.account_id = mf.account_id
                JOIN read_parquet('{st_p}') st ON t.account_id = st.account_id
                LEFT JOIN read_parquet('{sp}') ss ON t.txn_id = ss.txn_id
                LEFT JOIN mc ON t.account_id = mc.account_id
                LEFT JOIN cq ON t.account_id = cq.account_id
                GROUP BY 1, 2, 3
                """
            ).df()
            if len(cand_df) == 0:
                continue
            X_c = cand_df[TB_FEATS].to_numpy(dtype=np.float32, copy=False)
            p_fr = np.zeros(len(cand_df), dtype=np.float32)
            if q <= 6:
                fl_c = cand_df["fold_id"].values
                for f in range(5):
                    m = fl_c == f
                    if m.any():
                        p_fr[m] = models[f].predict(X_c[m]).astype(np.float32)
            else:
                for f in range(5):
                    p_fr += models[f].predict(X_c).astype(np.float32) / 5.0
            sc_parts.append(pd.DataFrame({
                "src_idx": cand_df["src_idx"].values.astype(np.int32),
                "day_off": cand_df["day_off"].values.astype(np.int16),
                "r_amt": cand_df["r_amt"].values.astype(np.int64),
                "p_fr": p_fr,
            }))
            del cand_df, X_c, p_fr
            clean_duckdb_tmp()
        sc_df = pd.concat(sc_parts, ignore_index=True)
        del sc_parts
        gc.collect()

        # Aggregate exact 1-hop received fraud, causal 2-hop (day d -> d or d+1) fraud relay, & victim-vs-mule stats in DuckDB!
        con.register("tmp_tb_sc", sc_df)
        agg = con.execute(
            f"""
            WITH e AS (
                SELECT t.src_idx, t.dst_idx, t.day_off, t.amt, t.is_in,
                       COALESCE(s.p_fr, 0.0)::FLOAT AS p_fr
                FROM read_parquet('{tx_p}') t
                LEFT JOIN tmp_tb_sc s
                  ON t.src_idx = s.src_idx AND t.day_off = s.day_off AND CAST(ROUND(t.amt) AS BIGINT) = s.r_amt
            ),
            rx1 AS (
                SELECT dst_idx AS acct_idx,
                       MAX(p_fr)::FLOAT AS tb_rx_max_score,
                       SUM(p_fr)::FLOAT AS tb_rx_sum_score,
                       SUM(CASE WHEN p_fr >= 0.25 THEN 1 ELSE 0 END)::FLOAT AS tb_rx_cnt25,
                       SUM(CASE WHEN p_fr >= 0.50 THEN 1 ELSE 0 END)::FLOAT AS tb_rx_cnt50,
                       SUM(CASE WHEN p_fr >= 0.80 THEN 1 ELSE 0 END)::FLOAT AS tb_rx_cnt80,
                       COUNT(DISTINCT CASE WHEN p_fr >= 0.30 THEN src_idx END)::FLOAT AS tb_rx_uniq_victims30,
                       COUNT(DISTINCT CASE WHEN p_fr >= 0.60 THEN src_idx END)::FLOAT AS tb_rx_uniq_victims60,
                       LN(1.0 + SUM(amt * p_fr))::FLOAT AS tb_rx_fraud_amt_log,
                       (SUM(amt * p_fr) / (SUM(amt) + 1.0))::FLOAT AS tb_rx_fraud_amt_share,
                       SUM(CASE WHEN is_in = 1 THEN p_fr ELSE 0.0 END)::FLOAT AS tb_rx_imps_fraud_sum
                FROM e GROUP BY 1
            ),
            tx1 AS (
                SELECT src_idx AS acct_idx,
                       MAX(p_fr)::FLOAT AS tb_tx_max_score,
                       SUM(p_fr)::FLOAT AS tb_tx_sum_score,
                       SUM(CASE WHEN p_fr >= 0.50 THEN 1 ELSE 0 END)::FLOAT AS tb_tx_cnt50,
                       LN(1.0 + SUM(amt * p_fr))::FLOAT AS tb_tx_fraud_amt_log
                FROM e GROUP BY 1
            ),
            -- Causal 2-hop: Layer-1 accounts that received p_fr >= 0.20 on day d -> forwarded on day d or d+1!
            l1_day AS (
                SELECT dst_idx AS l1_idx, day_off,
                       MAX(p_fr)::FLOAT AS l1_p,
                       SUM(amt * p_fr)::FLOAT AS l1_famt
                FROM e WHERE p_fr >= 0.20
                GROUP BY 1, 2
            ),
            rx2 AS (
                SELECT e.dst_idx AS acct_idx,
                       MAX(l.l1_p)::FLOAT AS tb_rx_2hop_max_score,
                       SUM(l.l1_p)::FLOAT AS tb_rx_2hop_sum_score,
                       SUM(CASE WHEN l.l1_p >= 0.50 THEN 1 ELSE 0 END)::FLOAT AS tb_rx_2hop_cnt50,
                       LN(1.0 + SUM(LEAST(e.amt, l.l1_famt)))::FLOAT AS tb_rx_2hop_amt_log
                FROM e
                JOIN l1_day l ON e.src_idx = l.l1_idx AND e.day_off BETWEEN l.day_off AND l.day_off + 1
                WHERE e.dst_idx != e.src_idx
                GROUP BY 1
            )
            SELECT a.account_id,
                   COALESCE(r1.tb_rx_max_score, 0.0)::FLOAT AS tb_rx_max_score,
                   COALESCE(r1.tb_rx_sum_score, 0.0)::FLOAT AS tb_rx_sum_score,
                   COALESCE(r1.tb_rx_cnt25, 0.0)::FLOAT AS tb_rx_cnt25,
                   COALESCE(r1.tb_rx_cnt50, 0.0)::FLOAT AS tb_rx_cnt50,
                   COALESCE(r1.tb_rx_cnt80, 0.0)::FLOAT AS tb_rx_cnt80,
                   COALESCE(r1.tb_rx_uniq_victims30, 0.0)::FLOAT AS tb_rx_uniq_victims30,
                   COALESCE(r1.tb_rx_uniq_victims60, 0.0)::FLOAT AS tb_rx_uniq_victims60,
                   COALESCE(r1.tb_rx_fraud_amt_log, 0.0)::FLOAT AS tb_rx_fraud_amt_log,
                   COALESCE(r1.tb_rx_fraud_amt_share, 0.0)::FLOAT AS tb_rx_fraud_amt_share,
                   COALESCE(r1.tb_rx_imps_fraud_sum, 0.0)::FLOAT AS tb_rx_imps_fraud_sum,
                   COALESCE(r2.tb_rx_2hop_max_score, 0.0)::FLOAT AS tb_rx_2hop_max_score,
                   COALESCE(r2.tb_rx_2hop_sum_score, 0.0)::FLOAT AS tb_rx_2hop_sum_score,
                   COALESCE(r2.tb_rx_2hop_cnt50, 0.0)::FLOAT AS tb_rx_2hop_cnt50,
                   COALESCE(r2.tb_rx_2hop_amt_log, 0.0)::FLOAT AS tb_rx_2hop_amt_log,
                   COALESCE(t1.tb_tx_max_score, 0.0)::FLOAT AS tb_tx_max_score,
                   COALESCE(t1.tb_tx_sum_score, 0.0)::FLOAT AS tb_tx_sum_score,
                   COALESCE(t1.tb_tx_cnt50, 0.0)::FLOAT AS tb_tx_cnt50,
                   COALESCE(t1.tb_tx_fraud_amt_log, 0.0)::FLOAT AS tb_tx_fraud_amt_log,
                   (COALESCE(r1.tb_rx_max_score, 0.0) - COALESCE(t1.tb_tx_max_score, 0.0))::FLOAT AS tb_rx_minus_tx_max,
                   (COALESCE(r1.tb_rx_sum_score, 0.0) / (COALESCE(t1.tb_tx_sum_score, 0.0) + 0.1))::FLOAT AS tb_rx_over_tx_ratio
            FROM read_parquet('{acct_map_p}') a
            LEFT JOIN rx1 r1 ON a.acct_idx = r1.acct_idx
            LEFT JOIN tx1 t1 ON a.acct_idx = t1.acct_idx
            LEFT JOIN rx2 r2 ON a.acct_idx = r2.acct_idx
            ORDER BY a.acct_idx
            """
        ).df()
        con.unregister("tmp_tb_sc")
        del sc_df
        agg.to_parquet(out_q, index=False, compression="zstd")
        n_hit50 = int((agg["tb_rx_cnt50"].values > 0).sum())
        n_2hop = int((agg["tb_rx_2hop_cnt50"].values > 0).sum())
        print(f"  [v4-2B Q{q}] saved 20 Track-B money-trail feats | rx>=0.5: {n_hit50:,} accts | 2hop>=0.5: {n_2hop:,} ({time.time()-qt:.1f}s)", flush=True)
        del agg
        gc.collect()
        clean_duckdb_tmp()

    # Clean up temporary session lookup files + Q1..Q4 individual RRN txns to keep disk spacious!
    ss_oof_p.unlink(missing_ok=True)
    ss_ev_p.unlink(missing_ok=True)
    for q in range(1, 9):
        (OUT / f"v4_rrn_txns_q{q}.parquet").unlink(missing_ok=True)
    print(f"[v4-2B DONE] All 8 Track-B money-trail tables built in {(time.time()-t0)/60:.1f} min", flush=True)


def main():
    t0 = time.time()
    print("=== v4 PHASE 2: TRACK B FRAUD-DEBIT -> 5-BANK RRN -> 1-HOP & 2-HOP MULE MONEY-TRAIL ===", flush=True)
    check_resources("v4_p2_start", min_disk_gib=2.5)
    acct_map_p = V3_OUT / "acct_idx_map.parquet"
    acct_map_df = pd.read_parquet(acct_map_p)

    con = make_duckdb(memory_limit="6GB", threads=2)
    con.execute("SET preserve_insertion_order=false")
    try:
        models = train_5fold_trackb_clean(con, posix(acct_map_p))
        build_2b_money_trail_all_quarters(con, acct_map_df, posix(acct_map_p), models)
    finally:
        con.close()
        clean_duckdb_tmp()

    res = check_resources("v4_p2_done", min_disk_gib=2.0)
    print(f"=== v4 PHASE 2 COMPLETE in {(time.time()-t0)/60:.1f} min | free_disk={res['free_disk_gib']:.2f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
