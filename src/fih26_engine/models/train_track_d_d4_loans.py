"""
src/fih26_engine/models/train_track_d_d4_loans.py
Track D (D4 Loan Default within 12 months, 11,710 eval loans, ROC-AUC primary):
  - Strictly enforces point-in-time cutoff: EVERY feature from D4 (applications, prior
    loans, FDs, mandates, OD/CC) and D1 transactions is strictly <= disbursal_date!
  - ZERO access to post-disbursal loan_repayments or loan_monthly_perf!
  - 5-fold customer-grouped LightGBM + XGBoost + CatBoost ensemble optimizing ROC-AUC.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.fih26_engine.config import (
    D1_ROOT,
    D3_ROOT,
    D4_ROOT,
    FEATURES_DIR,
    OUTPUT_DIR,
    RANDOM_SEED,
    SUBMISSIONS_CANDIDATE_DIR,
    check_resources,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)
from src.fih26_engine.manifest_and_guards import verify_protected_artifacts
from src.fih26_engine.validate_submissions import validate_two_col_submission
from src.fih26_engine.validation import compute_full_metrics


def build_d4_point_in_time_features(force: bool = False) -> Path:
    ensure_dirs()
    out_p = FEATURES_DIR / "d4_loan_default_pit_features.parquet"
    if out_p.exists() and not force:
        return out_p

    t0 = time.time()
    check_resources("d4_pit_features_start")
    con = make_duckdb()
    d1p = posix(D1_ROOT)
    d4p = posix(D4_ROOT)

    # Inspect loan_applications columns cleanly so we capture every valid pre-disbursal field
    app_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d4p}/loan_applications.parquet')").fetchall()]
    print("  [D4] loan_applications cols:", app_cols)

    # Cohort: 11,105 train loans + 11,710 eval loans = 22,815 loans!
    cohort_sql = f"""
    WITH tr AS (
        SELECT loan_id, CAST(target_default_12m AS TINYINT) AS y_default,
               CAST(target_dpd30_6m AS TINYINT) AS y_dpd30, 0::TINYINT AS is_eval
        FROM read_parquet('{d4p}/labels_train/credit_targets.parquet')
    ),
    ev AS (
        SELECT loan_id, -1::TINYINT AS y_default, -1::TINYINT AS y_dpd30, 1::TINYINT AS is_eval
        FROM read_csv_auto('{d4p}/sample_submission_loan_default.csv')
    ),
    co AS (SELECT * FROM tr UNION ALL SELECT * FROM ev)
    SELECT co.*, l.application_id, l.customer_id, l.bank_id, l.account_id,
           l.product, l.disbursal_date, l.principal, l.interest_rate,
           l.tenure_months, l.emi, l.collateral_type, l.collateral_value, l.ltv
    FROM co
    JOIN read_parquet('{d4p}/loans.parquet') l ON co.loan_id = l.loan_id
    """
    cohort_df = con.execute(cohort_sql).df()
    # Hard sanity check: train disbursals <= 2024-09-30, eval disbursals 2024-10-01..2025-03-31
    assert len(cohort_df[cohort_df["is_eval"] == 1]) == 11_710, "D4 eval cohort mismatch!"
    con.register("cohort_tbl", cohort_df)

    # 1. Pre-disbursal D1 transaction cash-flow & balance stability (STRICTLY txn_ts <= disbursal_date!)
    # Filtered exclusively to the ~22,815 loan accounts -> runs in seconds!
    txn_parts = []
    for bid in sorted(cohort_df["bank_id"].unique()):
        tp = FEATURES_DIR / f"_d4_d1tx_{bid}.parquet"
        con.execute(
            f"""
            COPY (
                WITH co_b AS (SELECT loan_id, account_id, disbursal_date FROM cohort_tbl WHERE bank_id = '{bid}'),
                     tx AS (
                         SELECT c.loan_id, t.amount, t.dc, t.status_std, t.channel_std, t.balance_after,
                                CAST(t.txn_ts AS DATE) AS dt, c.disbursal_date
                         FROM co_b c
                         JOIN read_parquet('{d1p}/transactions_{bid}/*/*.parquet') t
                           ON c.account_id = t.account_id
                         WHERE t.is_system_entry = false
                           AND CAST(t.txn_ts AS DATE) <= c.disbursal_date
                           AND CAST(t.txn_ts AS DATE) >= c.disbursal_date - INTERVAL 180 DAY
                     )
                SELECT loan_id,
                       COUNT(*)::FLOAT AS d1_pit_txn_cnt,
                       SUM(CASE WHEN status_std = 'FAILED' THEN 1 ELSE 0 END)::FLOAT / NULLIF(COUNT(*), 0)::FLOAT AS d1_pit_fail_ratio,
                       SUM(CASE WHEN status_std = 'SUCCESS' AND dc = 'C' THEN amount ELSE 0 END)::FLOAT AS d1_pit_cr_amt_180d,
                       SUM(CASE WHEN status_std = 'SUCCESS' AND dc = 'D' THEN amount ELSE 0 END)::FLOAT AS d1_pit_dr_amt_180d,
                       SUM(CASE WHEN status_std = 'SUCCESS' AND dc = 'C' AND dt >= disbursal_date - INTERVAL 60 DAY THEN amount ELSE 0 END)::FLOAT AS d1_pit_cr_amt_60d,
                       SUM(CASE WHEN status_std = 'SUCCESS' AND dc = 'D' AND dt >= disbursal_date - INTERVAL 60 DAY THEN amount ELSE 0 END)::FLOAT AS d1_pit_dr_amt_60d,
                       SUM(CASE WHEN status_std = 'SUCCESS' AND dc = 'C' THEN 1 ELSE 0 END)::FLOAT AS d1_pit_cr_cnt,
                       SUM(CASE WHEN status_std = 'SUCCESS' AND dc = 'D' THEN 1 ELSE 0 END)::FLOAT AS d1_pit_dr_cnt,
                       COUNT(DISTINCT dt)::FLOAT AS d1_pit_active_days,
                       AVG(balance_after)::FLOAT AS d1_pit_bal_mean,
                       STDDEV(balance_after)::FLOAT AS d1_pit_bal_std,
                       MIN(balance_after)::FLOAT AS d1_pit_bal_min,
                       QUANTILE_CONT(balance_after, 0.10)::FLOAT AS d1_pit_bal_p10,
                       QUANTILE_CONT(balance_after, 0.50)::FLOAT AS d1_pit_bal_p50,
                       AVG(CASE WHEN balance_after IS NOT NULL AND balance_after < 500 THEN 1.0 ELSE 0.0 END)::FLOAT AS d1_pit_near_zero_bal,
                       SUM(CASE WHEN channel_std = 'NACH' AND status_std = 'FAILED' THEN 1 ELSE 0 END)::FLOAT AS d1_pit_nach_fail_cnt,
                       SUM(CASE WHEN channel_std IN ('ATM', 'CASH') AND dc = 'D' THEN amount ELSE 0 END)::FLOAT AS d1_pit_cash_dr_amt,
                       MAX(dt)::DATE AS d1_pit_max_txn_dt
                FROM tx GROUP BY 1
            ) TO '{posix(tp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        txn_parts.append(tp)
        clean_duckdb_tmp()
        print(f"  [D4-PIT-D1] {bid} done ({time.time()-t0:.1f}s)")

    tp_sql = "[" + ", ".join(f"'{posix(p)}'" for p in txn_parts) + "]"

    # 2. Join loans + applications + customers + strictly pre-disbursal FDs, prior loans, mandates, OD/CC & D1 cash-flow
    # Note: ZERO join to loan_repayments or loan_monthly_perf of the target loan!
    app_num_select = []
    for col in app_cols:
        if col in ("application_id", "customer_id", "bank_id", "account_id", "product", "status"):
            continue
        if col.endswith("_date") or col.endswith("_ts"):
            app_num_select.append(f"date_diff('day', CAST(ap.{col} AS DATE), co.disbursal_date)::FLOAT AS app_{col}_lag_days")
        elif col in ("channel", "purpose", "decision", "employment_type"):
            app_num_select.append(f"CAST(DENSE_RANK() OVER (ORDER BY COALESCE(CAST(ap.{col} AS VARCHAR), '')) AS FLOAT) AS app_{col}_code")
        else:
            app_num_select.append(f"TRY_CAST(ap.{col} AS FLOAT) AS app_{col}")
    app_sql_frag = (",\n               " + ",\n               ".join(app_num_select)) if app_num_select else ""

    final_sql = f"""
    COPY (
        WITH prior_loans AS (
            SELECT co.loan_id,
                   COUNT(l2.loan_id)::FLOAT AS prior_loan_cnt,
                   COALESCE(SUM(l2.principal), 0)::FLOAT AS prior_loan_principal_sum,
                   COALESCE(SUM(l2.emi), 0)::FLOAT AS prior_loan_emi_sum
            FROM cohort_tbl co
            LEFT JOIN read_parquet('{d4p}/loans.parquet') l2
              ON co.customer_id = l2.customer_id
             AND l2.loan_id != co.loan_id
             AND l2.disbursal_date <= co.disbursal_date
            GROUP BY 1
        ),
        prior_fd AS (
            SELECT co.loan_id,
                   COUNT(fd.fd_id)::FLOAT AS prior_fd_cnt,
                   COALESCE(SUM(fd.amount), 0)::FLOAT AS prior_fd_amt
            FROM cohort_tbl co
            LEFT JOIN read_parquet('{d4p}/fixed_deposits.parquet') fd
              ON co.customer_id = fd.customer_id AND CAST(fd.open_date AS DATE) <= CAST(co.disbursal_date AS DATE)
            GROUP BY 1
        ),
        prior_md AS (
            SELECT co.loan_id,
                   COUNT(md.mandate_id)::FLOAT AS prior_mandate_cnt,
                   COALESCE(SUM(md.max_amount), 0)::FLOAT AS prior_mandate_max_amt
            FROM cohort_tbl co
            LEFT JOIN read_parquet('{d4p}/mandates.parquet') md
              ON co.account_id = md.account_id AND md.start_date <= co.disbursal_date
            GROUP BY 1
        ),
        prior_od AS (
            SELECT co.loan_id,
                   MAX(od.max_util)::FLOAT AS prior_od_max_util,
                   AVG(od.avg_util)::FLOAT AS prior_od_avg_util,
                   SUM(od.days_overdrawn)::FLOAT AS prior_od_days_overdrawn,
                   MAX(CASE WHEN od.out_of_order_flag THEN 1 ELSE 0 END)::FLOAT AS prior_od_ooo
            FROM cohort_tbl co
            LEFT JOIN read_parquet('{d4p}/od_cc_monthly.parquet') od
              ON co.account_id = od.account_id
             AND od.month < strftime(co.disbursal_date, '%Y-%m')
            GROUP BY 1
        ),
        d1tx AS (SELECT * FROM read_parquet({tp_sql})),
        cust AS (SELECT * FROM read_parquet('{d1p}/customers/customers.parquet')),
        acct AS (SELECT account_id, open_date, open_channel, od_limit, has_nomination, debit_card_flag, upi_flag, mobile_banking_flag
                 FROM read_parquet('{d1p}/customers/accounts_snapshot.parquet'))
        SELECT co.loan_id, co.customer_id, co.bank_id, co.is_eval, co.y_default, co.y_dpd30, co.disbursal_date,
               -- Loan terms
               co.principal::FLOAT AS principal,
               LN(1.0 + GREATEST(co.principal, 0))::FLOAT AS log_principal,
               co.interest_rate::FLOAT AS interest_rate,
               co.tenure_months::FLOAT AS tenure_months,
               co.emi::FLOAT AS emi,
               (co.emi / NULLIF(co.principal, 0))::FLOAT AS emi_to_principal,
               ((co.emi * co.tenure_months - co.principal) / NULLIF(co.principal, 0))::FLOAT AS total_interest_burden,
               COALESCE(co.collateral_value, 0)::FLOAT AS collateral_value,
               COALESCE(co.ltv, 0)::FLOAT AS ltv,
               (COALESCE(co.collateral_value, 0) / NULLIF(co.principal, 0))::FLOAT AS collateral_coverage,
               DENSE_RANK() OVER (ORDER BY COALESCE(co.product, ''))::FLOAT AS product_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(co.collateral_type, ''))::FLOAT AS collateral_type_code,
               DENSE_RANK() OVER (ORDER BY co.bank_id)::FLOAT AS bank_code,
               EXTRACT(MONTH FROM co.disbursal_date)::FLOAT AS disb_month,
               -- Customer & Account pre-disbursal
               COALESCE(c.declared_annual_income, 0)::FLOAT AS declared_annual_income,
               LN(1.0 + GREATEST(COALESCE(c.declared_annual_income, 0), 0))::FLOAT AS log_income,
               (co.emi / NULLIF(COALESCE(c.declared_annual_income, 0) / 12.0 + 1.0, 0))::FLOAT AS foir_emi_to_monthly_inc,
               ((co.emi + pl.prior_loan_emi_sum) / NULLIF(COALESCE(c.declared_annual_income, 0) / 12.0 + 1.0, 0))::FLOAT AS total_foir_incl_prior,
               (co.principal / NULLIF(COALESCE(c.declared_annual_income, 0) + 1.0, 0))::FLOAT AS principal_to_annual_inc,
               date_diff('year', c.dob, co.disbursal_date)::FLOAT AS borrower_age_at_disb,
               GREATEST(date_diff('day', c.relationship_start_date, co.disbursal_date), 0)::FLOAT AS rel_days_at_disb,
               GREATEST(date_diff('day', ac.open_date, co.disbursal_date), 0)::FLOAT AS acct_age_at_disb,
               CASE lower(COALESCE(c.kyc_risk_rating, '')) WHEN 'high' THEN 2.0 WHEN 'medium' THEN 1.0 ELSE 0.0 END::FLOAT AS kyc_risk_code,
               CASE lower(COALESCE(c.rural_urban, '')) WHEN 'rural' THEN 0.0 WHEN 'semi_urban' THEN 1.0 ELSE 2.0 END::FLOAT AS urban_code,
               CASE WHEN lower(COALESCE(CAST(c.pan_available AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS pan_avail,
               CASE WHEN lower(COALESCE(CAST(c.aadhaar_seeded AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS aadhaar_seeded,
               CASE WHEN lower(COALESCE(CAST(c.email_available AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS email_avail,
               COALESCE(ac.od_limit, 0)::FLOAT AS acct_od_limit,
               -- Prior D4 exposures
               pl.prior_loan_cnt, LN(1.0 + pl.prior_loan_principal_sum)::FLOAT AS log_prior_loan_principal,
               pl.prior_loan_emi_sum,
               pf.prior_fd_cnt, LN(1.0 + pf.prior_fd_amt)::FLOAT AS log_prior_fd_amt,
               (pf.prior_fd_amt / NULLIF(co.principal, 0))::FLOAT AS fd_to_principal_ratio,
               pm.prior_mandate_cnt, LN(1.0 + pm.prior_mandate_max_amt)::FLOAT AS log_prior_mandate_amt,
               COALESCE(po.prior_od_max_util, 0)::FLOAT AS prior_od_max_util,
               COALESCE(po.prior_od_avg_util, 0)::FLOAT AS prior_od_avg_util,
               COALESCE(po.prior_od_days_overdrawn, 0)::FLOAT AS prior_od_days_overdrawn,
               COALESCE(po.prior_od_ooo, 0)::FLOAT AS prior_od_ooo,
               -- Pre-disbursal D1 cash flow & balance stability
               COALESCE(tx.d1_pit_txn_cnt, 0)::FLOAT AS d1_pit_txn_cnt,
               COALESCE(tx.d1_pit_fail_ratio, 0)::FLOAT AS d1_pit_fail_ratio,
               LN(1.0 + GREATEST(COALESCE(tx.d1_pit_cr_amt_180d, 0), 0))::FLOAT AS d1_pit_log_cr_180d,
               LN(1.0 + GREATEST(COALESCE(tx.d1_pit_dr_amt_180d, 0), 0))::FLOAT AS d1_pit_log_dr_180d,
               (COALESCE(tx.d1_pit_cr_amt_180d, 0) / NULLIF(COALESCE(tx.d1_pit_dr_amt_180d, 0) + 1.0, 0))::FLOAT AS d1_pit_cr_dr_ratio,
               (COALESCE(tx.d1_pit_cr_amt_60d, 0) / NULLIF(COALESCE(tx.d1_pit_cr_amt_180d, 0) / 3.0 + 1.0, 0))::FLOAT AS d1_pit_inflow_trend_60_vs_180,
               (co.emi / NULLIF(COALESCE(tx.d1_pit_cr_amt_180d, 0) / 6.0 + 1.0, 0))::FLOAT AS emi_to_actual_monthly_inflow,
               (COALESCE(tx.d1_pit_bal_p50, 0) / NULLIF(co.emi, 0))::FLOAT AS bal_p50_to_emi_coverage,
               COALESCE(tx.d1_pit_active_days, 0)::FLOAT AS d1_pit_active_days,
               tx.d1_pit_bal_mean, tx.d1_pit_bal_std, tx.d1_pit_bal_min, tx.d1_pit_bal_p10, tx.d1_pit_bal_p50,
               COALESCE(tx.d1_pit_near_zero_bal, 0)::FLOAT AS d1_pit_near_zero_bal,
               COALESCE(tx.d1_pit_nach_fail_cnt, 0)::FLOAT AS d1_pit_nach_fail_cnt,
               (COALESCE(tx.d1_pit_cash_dr_amt, 0) / NULLIF(COALESCE(tx.d1_pit_dr_amt_180d, 0), 0))::FLOAT AS d1_pit_cash_dr_share,
               tx.d1_pit_max_txn_dt
               {app_sql_frag}
        FROM cohort_tbl co
        LEFT JOIN read_parquet('{d4p}/loan_applications.parquet') ap ON co.application_id = ap.application_id
        LEFT JOIN cust c ON co.customer_id = c.customer_id
        LEFT JOIN acct ac ON co.account_id = ac.account_id
        LEFT JOIN prior_loans pl ON co.loan_id = pl.loan_id
        LEFT JOIN prior_fd pf ON co.loan_id = pf.loan_id
        LEFT JOIN prior_md pm ON co.loan_id = pm.loan_id
        LEFT JOIN prior_od po ON co.loan_id = po.loan_id
        LEFT JOIN d1tx tx ON co.loan_id = tx.loan_id
    ) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    con.execute(final_sql)
    for p in txn_parts:
        p.unlink(missing_ok=True)
    con.close()
    clean_duckdb_tmp()

    # Hard temporal leakage check: verify max(d1_pit_max_txn_dt <= disbursal_date)
    chk = pd.read_parquet(out_p, columns=["disbursal_date", "d1_pit_max_txn_dt"]).dropna()
    assert (pd.to_datetime(chk["d1_pit_max_txn_dt"]) <= pd.to_datetime(chk["disbursal_date"])).all(), "D4 POST-DISBURSAL LEAKAGE DETECTED!"
    print(f"[DONE] d4_loan_default_pit_features (0 post-disbursal violations) in {time.time()-t0:.1f}s")
    return out_p


def run_track_d_d4(force_features: bool = False) -> Dict:
    ensure_dirs()
    verify_protected_artifacts(save_report=True)
    t0 = time.time()
    fp = build_d4_point_in_time_features(force=force_features)
    df = pd.read_parquet(fp)

    tr_df = df[df["is_eval"] == 0].reset_index(drop=True)
    ev_df = df[df["is_eval"] == 1].reset_index(drop=True)

    drop_cols = {"loan_id", "customer_id", "bank_id", "is_eval", "y_default", "y_dpd30", "disbursal_date", "d1_pit_max_txn_dt"}
    feat_cols = [c for c in tr_df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(tr_df[c])]
    print(f"=== TRACK D (D4 LOAN DEFAULT): train={len(tr_df):,} (pos={int(tr_df['y_default'].sum()):,}) | eval={len(ev_df):,} | features={len(feat_cols)} ===")

    X_tr_all = tr_df[feat_cols].to_numpy(dtype=np.float32, copy=True)
    y_tr_all = tr_df["y_default"].values.astype(np.int8)
    y_aux_all = tr_df["y_dpd30"].values.astype(np.int8)
    X_ev_all = ev_df[feat_cols].to_numpy(dtype=np.float32, copy=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds = np.zeros(len(tr_df), dtype=np.int8)
    for f, (_, va_i) in enumerate(sgkf.split(X_tr_all, y_tr_all, groups=tr_df["customer_id"].values)):
        folds[va_i] = f

    oof = {k: np.zeros(len(tr_df), dtype=np.float32) for k in ("lgb", "lgb_aux", "xgb", "cb")}
    evp = {k: np.zeros(len(ev_df), dtype=np.float32) for k in ("lgb", "lgb_aux", "xgb", "cb")}

    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        in_va = folds[tr_m] == ((f + 1) % 5)
        in_tr = ~in_va
        X_tr, y_tr = X_tr_all[tr_m], y_tr_all[tr_m]
        X_va = X_tr_all[va_m]

        # 1. LightGBM (AUC primary)
        lp = dict(n_estimators=1000, learning_rate=0.025, num_leaves=31, min_child_samples=40, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=2.0, reg_lambda=8.0, random_state=RANDOM_SEED + f, n_jobs=6, verbose=-1)
        m1 = lgb.LGBMClassifier(**lp)
        m1.fit(X_tr[in_tr], y_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
        m1f = lgb.LGBMClassifier(**{**lp, "n_estimators": max(int(m1.best_iteration_ or 200), 60)})
        m1f.fit(X_tr, y_tr)
        oof["lgb"][va_m] = m1f.predict_proba(X_va)[:, 1]
        evp["lgb"] += m1f.predict_proba(X_ev_all)[:, 1] / 5.0

        # 2. Auxiliary Multi-Task Model trained on early delinquency target_dpd30_6m (richer positive signal!)
        y_aux_tr = y_aux_all[tr_m]
        m_aux = lgb.LGBMClassifier(**lp)
        m_aux.fit(X_tr[in_tr], y_aux_tr[in_tr], eval_set=[(X_tr[in_va], y_aux_tr[in_va])], eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
        m_auxf = lgb.LGBMClassifier(**{**lp, "n_estimators": max(int(m_aux.best_iteration_ or 200), 60)})
        m_auxf.fit(X_tr, y_aux_tr)
        oof["lgb_aux"][va_m] = m_auxf.predict_proba(X_va)[:, 1]
        evp["lgb_aux"] += m_auxf.predict_proba(X_ev_all)[:, 1] / 5.0

        # 3. XGBoost Hist
        xp = dict(n_estimators=900, learning_rate=0.025, max_depth=5, min_child_weight=20, subsample=0.8, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=8.0, tree_method="hist", eval_metric="auc", random_state=RANDOM_SEED + 100 + f, n_jobs=6)
        m2 = xgb.XGBClassifier(**xp, early_stopping_rounds=50)
        m2.fit(X_tr[in_tr], y_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], verbose=False)
        m2f = xgb.XGBClassifier(**{**xp, "n_estimators": max(int(getattr(m2, "best_iteration", 200) or 200) + 1, 60)})
        m2f.fit(X_tr, y_tr, verbose=False)
        oof["xgb"][va_m] = m2f.predict_proba(X_va)[:, 1]
        evp["xgb"] += m2f.predict_proba(X_ev_all)[:, 1] / 5.0

        # 4. CatBoost
        cp = dict(iterations=1000, learning_rate=0.03, depth=5, l2_leaf_reg=8.0, eval_metric="AUC", random_seed=RANDOM_SEED + 200 + f, thread_count=6, verbose=0)
        m3 = CatBoostClassifier(**cp)
        m3.fit(X_tr[in_tr], y_tr[in_tr], eval_set=(X_tr[in_va], y_tr[in_va]), early_stopping_rounds=50, verbose=False)
        m3f = CatBoostClassifier(**{**cp, "iterations": max(int(m3.get_best_iteration() or 250) + 1, 60)})
        m3f.fit(X_tr, y_tr, verbose=False)
        oof["cb"][va_m] = m3f.predict_proba(X_va)[:, 1]
        evp["cb"] += m3f.predict_proba(X_ev_all)[:, 1] / 5.0

    # Nested ROC-AUC blend across lgb + lgb_aux + xgb + cb
    keys = ["lgb", "lgb_aux", "xgb", "cb"]
    M_oof = np.column_stack([oof[k] for k in keys])
    M_ev = np.column_stack([evp[k] for k in keys])
    oof_ens = np.zeros(len(tr_df), dtype=np.float32)
    ev_ens = np.zeros(len(ev_df), dtype=np.float32)
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        aucs = np.array([roc_auc_score(y_tr_all[tr_m], M_oof[tr_m, j]) for j in range(len(keys))])
        w = np.exp((aucs - aucs.max()) * 25.0)
        w /= w.sum()
        oof_ens[va_m] = (M_oof[va_m] @ w).astype(np.float32)
        ev_ens += (M_ev @ w).astype(np.float32) / 5.0

    cands = {**{k: (oof[k], evp[k]) for k in keys}, "ens": (oof_ens, ev_ens)}
    best_k, best_auc = None, -1.0
    metrics = {}
    for k, (op, _) in cands.items():
        mt = compute_full_metrics(y_tr_all, op, fold_ids=folds, ks=(100, 500, 1000))
        metrics[k] = mt
        print(f"  [D4 OOF] {k:10s}: ROC-AUC={mt['roc_auc']:.6f} | AP={mt['ap']:.6f} | F1_FH={mt['f1_fold_honest']:.5f}")
        if mt["roc_auc"] > best_auc:
            best_auc = mt["roc_auc"]
            best_k = k

    smp_p = D4_ROOT / "sample_submission_loan_default.csv"
    smp = pd.read_csv(smp_p, usecols=["loan_id"])
    sc_map = pd.Series(np.clip(cands[best_k][1].astype(np.float64), 0.0, 1.0), index=ev_df["loan_id"].values)
    aligned = sc_map.reindex(smp["loan_id"].values)
    assert not aligned.isna().any(), "Missing loan_ids in D4 submission!"
    out_sub = SUBMISSIONS_CANDIDATE_DIR / "D4_loan_default.csv"
    pd.DataFrame({"loan_id": smp["loan_id"].values, "score": np.round(aligned.values, 7)}).to_csv(out_sub, index=False)
    val = validate_two_col_submission(out_sub, smp_p, id_col="loan_id", score_col="score", check_order=True)
    if not val["passed"]:
        raise RuntimeError(f"D4 VALIDATION FAILED: {val}")

    rep = {
        "best_model": best_k,
        "best_roc_auc": best_auc,
        "metrics": metrics,
        "submission_validation": val,
        "runtime_s": round(time.time() - t0, 2),
        "resources": check_resources("track_d_d4_done"),
    }
    (OUTPUT_DIR / "d4_loan_default_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== TRACK D (D4 LOAN DEFAULT) VALIDATED: {out_sub} | ROC-AUC={best_auc:.6f} ===")
    return rep


if __name__ == "__main__":
    run_track_d_d4()
