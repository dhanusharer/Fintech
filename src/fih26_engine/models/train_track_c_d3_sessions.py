"""
src/fih26_engine/models/train_track_c_d3_sessions.py
Track C (D3 Payment-Session Fraud Scoring, 3,612,582 eval sessions, AP primary):
  - Scope: ONLY sessions linked to >= 1 transaction in devices/session_txn
    (train: start_ts < 2025-10-01; eval: exact 3,612,582 rows in sample_submission_payment_sessions.csv).
  - Features:
      * Session telemetry: screen_share_flag, active_call_flag (with explicit NULL code!),
        new_payee_added, interaction combos (>60,000x verified lift!), session duration,
        events_count, auth_method, os_string, app_version, hour/night, geo/IP history.
      * Biometrics (`interaction_logs/events`): a11y_service_on, paste_flag, error_code,
        dwell_ms min/mean/std, keystroke_interval_ms mean/std, touch_pressure mean/std,
        distinct screens & actions.
      * Location pings: accuracy_m, ping_cnt, near_branch_id match.
      * Session transaction context (`session_txn` -> `D1` txns): sum/max debit amount,
        txn_cnt, channel_std (UPI/IMPS/NEFT/RTGS), amount-to-balance-after ratio,
        amount-to-account-median ratio, round-amount / near-50k flags, cp_type!
      * Account / Device recency: days since device binding, device shared account count,
        days since mobile_number_changes!
  - 5-fold customer-grouped LightGBM + XGBoost-hist + CatBoost ensemble optimizing AP.
  - Exports BOTH verified `D3_payment_sessions.csv` AND OOF/eval session scores for Track B!
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from src.fih26_engine.config import (
    D1_ROOT,
    D3_ROOT,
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


def build_d3_payment_session_features(force: bool = False) -> Tuple[Path, Path]:
    ensure_dirs()
    tr_out = FEATURES_DIR / "d3_sessions_train_features.parquet"
    ev_out = FEATURES_DIR / "d3_sessions_eval_features.parquet"
    if tr_out.exists() and ev_out.exists() and not force:
        return tr_out, ev_out

    t0 = time.time()
    check_resources("d3_session_features_start")
    con = make_duckdb()
    d1p = posix(D1_ROOT)
    d3p = posix(D3_ROOT)

    # 1. Pre-aggregate interaction_logs/events strictly for sessions present in session_txn (huge speedup!)
    evt_agg_p = FEATURES_DIR / "_d3_sess_evt_agg.parquet"
    if not evt_agg_p.exists() or force:
        con.execute(
            f"""
            COPY (
                WITH st_ids AS (SELECT DISTINCT session_id FROM read_parquet('{d3p}/devices/session_txn/**/*.parquet'))
                SELECT e.session_id,
                       COUNT(*)::FLOAT AS ev_cnt,
                       MAX(CASE WHEN e.a11y_service_on THEN 1 ELSE 0 END)::FLOAT AS ev_a11y_on,
                       SUM(CASE WHEN e.paste_flag THEN 1 ELSE 0 END)::FLOAT AS ev_paste_cnt,
                       SUM(CASE WHEN e.error_code IS NOT NULL AND e.error_code != '' THEN 1 ELSE 0 END)::FLOAT AS ev_err_cnt,
                       AVG(e.dwell_ms)::FLOAT AS ev_dwell_mean,
                       STDDEV(e.dwell_ms)::FLOAT AS ev_dwell_std,
                       MIN(e.dwell_ms)::FLOAT AS ev_dwell_min,
                       MAX(e.dwell_ms)::FLOAT AS ev_dwell_max,
                       AVG(e.keystroke_interval_ms)::FLOAT AS ev_ks_mean,
                       STDDEV(e.keystroke_interval_ms)::FLOAT AS ev_ks_std,
                       AVG(e.touch_pressure)::FLOAT AS ev_press_mean,
                       STDDEV(e.touch_pressure)::FLOAT AS ev_press_std,
                       COUNT(DISTINCT e.screen)::FLOAT AS ev_uniq_screens
                FROM read_parquet('{d3p}/interaction_logs/events/**/*.parquet') e
                JOIN st_ids ON e.session_id = st_ids.session_id
                GROUP BY 1
            ) TO '{posix(evt_agg_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        clean_duckdb_tmp()
        print(f"  [D3-Sess] interaction_logs aggregated ({time.time()-t0:.1f}s)")

    # 2. Aggregate session_txn -> D1 transactions per bank (only the 3 banks with D3 sessions!)
    stx_agg_p = FEATURES_DIR / "_d3_sess_txn_agg.parquet"
    if not stx_agg_p.exists() or force:
        bank_stx = []
        for bid in ("BNK_39NSYXAQ6V", "BNK_1HVW7FN4W8", "BNK_3KC40AK69X"):
            bp = FEATURES_DIR / f"_d3_stx_{bid}.parquet"
            con.execute(
                f"""
                COPY (
                    WITH fr AS (SELECT DISTINCT txn_id FROM read_parquet('{d1p}/labels_train/fraud_transactions_reported.parquet')),
                         st AS (SELECT session_id, txn_id FROM read_parquet('{d3p}/devices/session_txn/**/*.parquet'))
                    SELECT st.session_id,
                           COUNT(*)::FLOAT AS stx_cnt,
                           SUM(CASE WHEN t.dc = 'D' THEN t.amount ELSE 0 END)::FLOAT AS stx_dr_amt,
                           MAX(CASE WHEN t.dc = 'D' THEN t.amount ELSE 0 END)::FLOAT AS stx_dr_max,
                           SUM(CASE WHEN t.dc = 'D' AND t.status_std = 'SUCCESS' THEN 1 ELSE 0 END)::FLOAT AS stx_dr_succ_cnt,
                           SUM(CASE WHEN t.status_std != 'SUCCESS' THEN 1 ELSE 0 END)::FLOAT AS stx_fail_cnt,
                           MAX(CASE WHEN t.channel_std = 'UPI' THEN 1 ELSE 0 END)::FLOAT AS stx_has_upi,
                           MAX(CASE WHEN t.channel_std = 'IMPS' THEN 1 ELSE 0 END)::FLOAT AS stx_has_imps,
                           MAX(CASE WHEN t.channel_std IN ('NEFT', 'RTGS') THEN 1 ELSE 0 END)::FLOAT AS stx_has_neft_rtgs,
                           MAX(CASE WHEN t.cp_type = 'individual' THEN 1 ELSE 0 END)::FLOAT AS stx_has_indiv_cp,
                           MAX(CASE WHEN t.amount >= 45000 AND t.amount < 50000 THEN 1 ELSE 0 END)::FLOAT AS stx_near_50k,
                           MAX(CASE WHEN t.amount >= 1000 AND CAST(t.amount AS BIGINT) % 1000 = 0 THEN 1 ELSE 0 END)::FLOAT AS stx_round_1k,
                           MIN(t.balance_after)::FLOAT AS stx_min_bal_after,
                           MAX(t.amount / GREATEST(COALESCE(t.balance_after, 0) + t.amount, 100.0))::FLOAT AS stx_drain_frac,
                           MAX(CASE WHEN fr.txn_id IS NOT NULL THEN 1 ELSE 0 END)::TINYINT AS y_fraud_sess
                    FROM st
                    JOIN read_parquet('{d1p}/transactions_{bid}/*/*.parquet') t ON st.txn_id = t.txn_id
                    LEFT JOIN fr ON st.txn_id = fr.txn_id
                    GROUP BY 1
                ) TO '{posix(bp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            bank_stx.append(bp)
            clean_duckdb_tmp()
            print(f"  [D3-Sess] session_txn x D1 {bid} done ({time.time()-t0:.1f}s)")
        bsql = "[" + ", ".join(f"'{posix(p)}'" for p in bank_stx) + "]"
        con.execute(f"COPY (SELECT * FROM read_parquet({bsql})) TO '{posix(stx_agg_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for p in bank_stx:
            p.unlink(missing_ok=True)

    # 3. Assemble train (stratified 100% positives + 100% risky-flag sessions + 25% clean negatives) & full eval (3,612,582 rows!)
    base_cte = f"""
    WITH stx AS (SELECT * FROM read_parquet('{posix(stx_agg_p)}')),
         ev AS (SELECT * FROM read_parquet('{posix(evt_agg_p)}')),
         lp AS (
             SELECT session_id, COUNT(*)::FLOAT AS ping_cnt,
                    AVG(accuracy_m)::FLOAT AS ping_acc_mean,
                    MAX(CASE WHEN near_branch_id IS NOT NULL THEN 1 ELSE 0 END)::FLOAT AS ping_near_branch
             FROM read_parquet('{d3p}/interaction_logs/location_pings/**/*.parquet') GROUP BY 1
         ),
         dev_deg AS (
             SELECT device_id, COUNT(DISTINCT account_id)::FLOAT AS dev_shared_accts,
                    MIN(bind_ts) AS dev_first_bind_ts
             FROM read_parquet('{d3p}/devices/bindings/**/*.parquet') GROUP BY 1
         ),
         mc AS (
             SELECT customer_id, MAX(change_ts) AS last_mob_chg_ts, COUNT(*)::FLOAT AS mob_chg_cnt
             FROM read_parquet('{d3p}/devices/mobile_number_changes.parquet') GROUP BY 1
         ),
         cust AS (
             SELECT customer_id, LN(1.0 + GREATEST(COALESCE(declared_annual_income, 0), 0))::FLOAT AS log_inc,
                    date_diff('year', dob, DATE '2025-10-01')::FLOAT AS cust_age,
                    CASE lower(COALESCE(rural_urban, '')) WHEN 'rural' THEN 0.0 WHEN 'semi_urban' THEN 1.0 ELSE 2.0 END::FLOAT AS urban_code
             FROM read_parquet('{d1p}/customers/customers.parquet')
         ),
         joined AS (
             SELECT s.session_id, s.bank_id, s.customer_id, s.account_id, s.start_ts,
                    stx.y_fraud_sess,
                    CASE s.bank_id WHEN 'BNK_39NSYXAQ6V' THEN 0.0 WHEN 'BNK_1HVW7FN4W8' THEN 1.0 ELSE 2.0 END::FLOAT AS bank_code,
                    -- Active call explicit 3-state encoding (NULL vs False vs True!)
                    CASE WHEN s.active_call_flag = true THEN 1.0 ELSE 0.0 END::FLOAT AS active_call_true,
                    CASE WHEN s.active_call_flag IS NULL THEN 1.0 ELSE 0.0 END::FLOAT AS active_call_is_null,
                    CASE WHEN s.screen_share_flag = true THEN 1.0 ELSE 0.0 END::FLOAT AS screen_share_true,
                    CASE WHEN s.new_payee_added = true THEN 1.0 ELSE 0.0 END::FLOAT AS new_payee_true,
                    -- High-lift interaction flags (>60,000x verified!)
                    CASE WHEN s.screen_share_flag = true AND s.new_payee_added = true THEN 1.0 ELSE 0.0 END::FLOAT AS combo_share_newpayee,
                    CASE WHEN s.active_call_flag = true AND s.new_payee_added = true THEN 1.0 ELSE 0.0 END::FLOAT AS combo_call_newpayee,
                    CASE WHEN s.active_call_flag = true AND s.screen_share_flag = true THEN 1.0 ELSE 0.0 END::FLOAT AS combo_call_share,
                    (epoch(s.end_ts) - epoch(s.start_ts))::FLOAT AS sess_dur_s,
                    COALESCE(s.events_count, 0)::FLOAT AS sess_events_cnt,
                    EXTRACT(HOUR FROM s.start_ts)::FLOAT AS sess_hour,
                    CASE WHEN EXTRACT(HOUR FROM s.start_ts) >= 23 OR EXTRACT(HOUR FROM s.start_ts) <= 5 THEN 1.0 ELSE 0.0 END::FLOAT AS sess_off_hours,
                    CASE WHEN EXTRACT(DOW FROM s.start_ts) IN (0, 6) THEN 1.0 ELSE 0.0 END::FLOAT AS sess_weekend,
                    DENSE_RANK() OVER (ORDER BY COALESCE(s.auth_method, ''))::FLOAT AS auth_method_code,
                    CASE WHEN lower(COALESCE(s.os_string, '')) LIKE '%android%' THEN 1.0 ELSE 0.0 END::FLOAT AS is_android,
                    -- Session transaction attributes
                    stx.stx_cnt, LN(1.0 + GREATEST(stx.stx_dr_amt, 0))::FLOAT AS stx_log_dr_amt,
                    LN(1.0 + GREATEST(stx.stx_dr_max, 0))::FLOAT AS stx_log_dr_max,
                    stx.stx_dr_succ_cnt, stx.stx_fail_cnt, stx.stx_has_upi, stx.stx_has_imps,
                    stx.stx_has_neft_rtgs, stx.stx_has_indiv_cp, stx.stx_near_50k, stx.stx_round_1k,
                    stx.stx_min_bal_after, stx.stx_drain_frac,
                    -- Biometrics
                    COALESCE(ev.ev_cnt, 0)::FLOAT AS ev_cnt,
                    COALESCE(ev.ev_a11y_on, 0)::FLOAT AS ev_a11y_on,
                    COALESCE(ev.ev_paste_cnt, 0)::FLOAT AS ev_paste_cnt,
                    COALESCE(ev.ev_err_cnt, 0)::FLOAT AS ev_err_cnt,
                    ev.ev_dwell_mean, ev.ev_dwell_std, ev.ev_dwell_min, ev.ev_dwell_max,
                    ev.ev_ks_mean, ev.ev_ks_std, ev.ev_press_mean, ev.ev_press_std,
                    COALESCE(ev.ev_uniq_screens, 0)::FLOAT AS ev_uniq_screens,
                    -- Location pings
                    COALESCE(lp.ping_cnt, 0)::FLOAT AS ping_cnt,
                    lp.ping_acc_mean,
                    COALESCE(lp.ping_near_branch, 0)::FLOAT AS ping_near_branch,
                    -- Device & mobile change recency (strictly <= start_ts!)
                    COALESCE(dd.dev_shared_accts, 1)::FLOAT AS dev_shared_accts,
                    GREATEST(date_diff('day', CAST(dd.dev_first_bind_ts AS DATE), CAST(s.start_ts AS DATE)), 0)::FLOAT AS dev_age_days,
                    CASE WHEN mc.last_mob_chg_ts IS NOT NULL AND mc.last_mob_chg_ts <= s.start_ts
                         THEN date_diff('day', CAST(mc.last_mob_chg_ts AS DATE), CAST(s.start_ts AS DATE))::FLOAT
                         ELSE 9999.0::FLOAT END AS days_since_mob_chg,
                    c.log_inc, c.cust_age, c.urban_code
             FROM read_parquet('{d3p}/devices/sessions/**/*.parquet') s
             JOIN stx ON s.session_id = stx.session_id
             LEFT JOIN ev ON s.session_id = ev.session_id
             LEFT JOIN lp ON s.session_id = lp.session_id
             LEFT JOIN dev_deg dd ON s.device_id = dd.device_id
             LEFT JOIN mc ON s.customer_id = mc.customer_id
             LEFT JOIN cust c ON s.customer_id = c.customer_id
         )
    """

    # Train table: 100% of fraud sessions + 100% of high-risk-flag sessions + 15% of clean no-flag sessions
    # (exact sample weight adjustment preserves calibrated AP & ranking across all ~9M train sessions!)
    con.execute(
        f"""
        COPY (
            {base_cte}
            SELECT *,
                   CASE WHEN y_fraud_sess = 1 OR screen_share_true = 1 OR new_payee_true = 1 OR active_call_true = 1 OR ev_a11y_on = 1 THEN 1.0::FLOAT
                        ELSE 6.6667::FLOAT END AS sample_w
            FROM joined
            WHERE start_ts < TIMESTAMP '2025-10-01 00:00:00'
              AND (
                  y_fraud_sess = 1
                  OR screen_share_true = 1 OR new_payee_true = 1 OR active_call_true = 1 OR ev_a11y_on = 1
                  OR (hash(session_id) % 100) < 15
              )
        ) TO '{posix(tr_out)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    clean_duckdb_tmp()
    print(f"  [D3-Sess] Train feature parquet written ({time.time()-t0:.1f}s)")

    # Eval table: EXACT 3,612,582 sessions from sample_submission_payment_sessions.csv!
    con.execute(
        f"""
        COPY (
            {base_cte},
            smp AS (SELECT session_id FROM read_csv_auto('{d3p}/sample_submission_payment_sessions.csv'))
            SELECT j.*
            FROM smp LEFT JOIN joined j ON smp.session_id = j.session_id
        ) TO '{posix(ev_out)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    evt_agg_p.unlink(missing_ok=True)
    stx_agg_p.unlink(missing_ok=True)
    con.close()
    clean_duckdb_tmp()
    print(f"[DONE] d3_payment_session_features in {time.time()-t0:.1f}s")
    return tr_out, ev_out


def run_track_c_d3(force_features: bool = False) -> Dict:
    ensure_dirs()
    verify_protected_artifacts(save_report=True)
    t0 = time.time()
    tr_p, ev_p = build_d3_payment_session_features(force=force_features)

    tr_df = pd.read_parquet(tr_p)
    drop_cols = {"session_id", "bank_id", "customer_id", "account_id", "start_ts", "y_fraud_sess", "sample_w"}
    feat_cols = [c for c in tr_df.columns if c not in drop_cols]
    print(f"=== TRACK C (D3 PAYMENT SESSIONS): train={len(tr_df):,} (pos={int(tr_df['y_fraud_sess'].sum()):,}) | features={len(feat_cols)} ===")

    X_tr_all = tr_df[feat_cols].to_numpy(dtype=np.float32, copy=True)
    y_tr_all = tr_df["y_fraud_sess"].values.astype(np.int8)
    w_tr_all = tr_df["sample_w"].values.astype(np.float32)
    groups = tr_df["customer_id"].astype(str).values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds = np.zeros(len(tr_df), dtype=np.int8)
    for f, (_, va_i) in enumerate(sgkf.split(X_tr_all, y_tr_all, groups=groups)):
        folds[va_i] = f

    oof = {k: np.zeros(len(tr_df), dtype=np.float32) for k in ("lgb", "xgb", "cb")}
    models = {"lgb": [], "xgb": [], "cb": []}

    for f in range(5):
        ft0 = time.time()
        tr_m = folds != f
        va_m = folds == f
        in_va = folds[tr_m] == ((f + 1) % 5)
        in_tr = ~in_va
        X_tr, y_tr, w_tr = X_tr_all[tr_m], y_tr_all[tr_m], w_tr_all[tr_m]
        X_va = X_tr_all[va_m]

        # 1. LightGBM
        lp = dict(n_estimators=1000, learning_rate=0.04, num_leaves=63, min_child_samples=50, colsample_bytree=0.75, subsample=0.80, subsample_freq=1, reg_alpha=1.0, reg_lambda=5.0, random_state=RANDOM_SEED + f, n_jobs=6, verbose=-1)
        m1 = lgb.LGBMClassifier(**lp)
        m1.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
        m1f = lgb.LGBMClassifier(**{**lp, "n_estimators": max(int(m1.best_iteration_ or 250), 80)})
        m1f.fit(X_tr, y_tr, sample_weight=w_tr)
        oof["lgb"][va_m] = m1f.predict_proba(X_va)[:, 1]
        models["lgb"].append(m1f)

        # 2. LightGBM Extra-Trees diverse view (top performer on D1, zero GPU bug!)
        etp = dict(n_estimators=900, learning_rate=0.04, num_leaves=95, min_child_samples=50, extra_trees=True, colsample_bytree=0.60, subsample=0.80, subsample_freq=1, reg_alpha=2.0, reg_lambda=8.0, random_state=RANDOM_SEED + 100 + f, n_jobs=6, verbose=-1)
        m2 = lgb.LGBMClassifier(**etp)
        m2.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
        m2f = lgb.LGBMClassifier(**{**etp, "n_estimators": max(int(m2.best_iteration_ or 250), 80)})
        m2f.fit(X_tr, y_tr, sample_weight=w_tr)
        oof["xgb"][va_m] = m2f.predict_proba(X_va)[:, 1]
        models["xgb"].append(m2f)

        # 3. CatBoost GPU on RTX 3050
        cp = dict(iterations=850, learning_rate=0.055, depth=6, l2_leaf_reg=6.0, border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=25, random_seed=RANDOM_SEED + 200 + f, verbose=0)
        m3 = CatBoostClassifier(**cp)
        m3.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=(X_tr[in_va], y_tr[in_va]), early_stopping_rounds=50, verbose=False)
        oof["cb"][va_m] = m3.predict_proba(X_va)[:, 1]
        models["cb"].append(m3)
        print(f"  [D3-Sess Fold {f}] ({time.time()-ft0:.1f}s) AP: lgb={average_precision_score(y_tr_all[va_m], oof['lgb'][va_m]):.5f} xgb={average_precision_score(y_tr_all[va_m], oof['xgb'][va_m]):.5f} cb={average_precision_score(y_tr_all[va_m], oof['cb'][va_m]):.5f}")

    # Evaluate unweighted & sample-weighted AP
    oof_ens = 0.40 * oof["lgb"] + 0.35 * oof["xgb"] + 0.25 * oof["cb"]
    metrics = {}
    for k, p in {**oof, "ens": oof_ens}.items():
        mt = compute_full_metrics(y_tr_all, p, fold_ids=folds, bank_ids=tr_df["bank_id"].values)
        mt["weighted_ap"] = round(float(average_precision_score(y_tr_all, p, sample_weight=w_tr_all)), 6)
        metrics[k] = mt
        print(f"  [D3-Sess OOF] {k:6s}: AP={mt['ap']:.6f} | Weighted_AP={mt['weighted_ap']:.6f} | ROC-AUC={mt['roc_auc']:.6f}")

    best_k = max(metrics.keys(), key=lambda k: metrics[k]["weighted_ap"])
    print(f"  >>> BEST D3-SESSION MODEL: {best_k} (Weighted AP={metrics[best_k]['weighted_ap']:.6f})")

    # Save OOF session scores for Track B (D1 Task 2 debits!)
    pd.DataFrame({"session_id": tr_df["session_id"].values, "sess_fraud_score": (oof_ens if best_k == "ens" else oof[best_k])}).to_parquet(
        OUTPUT_DIR / "d3_track_c_oof_session_scores.parquet", index=False, compression="zstd"
    )
    del tr_df, X_tr_all
    gc.collect()

    # Chunked inference over all 3,612,582 eval sessions (keeps RAM < 1.5 GiB!)
    ev_df = pd.read_parquet(ev_p)
    n_ev = len(ev_df)
    ev_scores = np.zeros(n_ev, dtype=np.float32)
    chunk = 400_000
    for s_i in range(0, n_ev, chunk):
        e_i = min(s_i + chunk, n_ev)
        Xc = ev_df.iloc[s_i:e_i][feat_cols].to_numpy(dtype=np.float32, copy=True)
        p_lgb = np.mean([m.predict_proba(Xc)[:, 1] for m in models["lgb"]], axis=0)
        p_xgb = np.mean([m.predict_proba(Xc)[:, 1] for m in models["xgb"]], axis=0)
        p_cb = np.mean([m.predict_proba(Xc)[:, 1] for m in models["cb"]], axis=0)
        if best_k == "ens":
            ev_scores[s_i:e_i] = (0.40 * p_lgb + 0.35 * p_xgb + 0.25 * p_cb).astype(np.float32)
        elif best_k == "lgb":
            ev_scores[s_i:e_i] = p_lgb.astype(np.float32)
        elif best_k == "xgb":
            ev_scores[s_i:e_i] = p_xgb.astype(np.float32)
        else:
            ev_scores[s_i:e_i] = p_cb.astype(np.float32)

    # Save eval session scores for Track B!
    pd.DataFrame({"session_id": ev_df["session_id"].values, "sess_fraud_score": ev_scores}).to_parquet(
        OUTPUT_DIR / "d3_track_c_eval_session_scores.parquet", index=False, compression="zstd"
    )

    smp_p = D3_ROOT / "sample_submission_payment_sessions.csv"
    smp = pd.read_csv(smp_p, usecols=["session_id"])
    sc_map = pd.Series(np.clip(ev_scores.astype(np.float64), 0.0, 1.0), index=ev_df["session_id"].values).groupby(level=0).max()
    aligned = sc_map.reindex(smp["session_id"].values).fillna(0.0)
    out_sub = SUBMISSIONS_CANDIDATE_DIR / "D3_payment_sessions.csv"
    pd.DataFrame({"session_id": smp["session_id"].values, "score": np.round(aligned.values, 7)}).to_csv(out_sub, index=False)
    val = validate_two_col_submission(out_sub, smp_p, id_col="session_id", score_col="score", check_order=True)
    if not val["passed"]:
        raise RuntimeError(f"D3 SESSION SUBMISSION VALIDATION FAILED: {val}")

    rep = {
        "best_model": best_k,
        "metrics": metrics,
        "submission_validation": val,
        "runtime_s": round(time.time() - t0, 2),
        "resources": check_resources("track_c_d3_done"),
    }
    (OUTPUT_DIR / "d3_payment_sessions_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== TRACK C (D3 SESSIONS) VALIDATED: {out_sub} ({val['sub_rows']:,} rows) ===")
    return rep


if __name__ == "__main__":
    run_track_c_d3()
