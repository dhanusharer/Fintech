"""
src/fih26_engine/features/pass_digital_credit_raw.py
Passes H, I, J, K:
  1. Static Account, Customer, Branch, BC-Agent Geo & Recruitment-Wave Features
     (strictly excludes BANNED post-detection status/close_date/lien_amount!).
     Preserves ALL 60,418 post-snapshot submission accounts via UNION ALL.
  2. D3 Digital Channel Telemetry (sessions, interaction_logs/events, bindings,
     mobile_number_changes, location_pings, learner_engagement) + coerced-session
     victim-to-mule funnel!
  3. D4 Lending/Deposits Stability Context (strictly <= window_end).
  4. D2-A..E Raw Bank-Specific Dropped-Column Signals (reconciled without
     double-counting D1 transactions).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.fih26_engine.config import (
    BANKS,
    D1_ROOT,
    D2A_ROOT,
    D2B_ROOT,
    D2C_ROOT,
    D2D_ROOT,
    D2E_ROOT,
    D3_ROOT,
    D4_ROOT,
    FEATURES_DIR,
    S5_ROOT,
    check_resources,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)

HALF_DATES: Dict[int, Tuple[str, str]] = {
    1: ("2024-04-01", "2024-09-30"),
    2: ("2024-10-01", "2025-03-31"),
    3: ("2025-04-01", "2025-09-30"),
    4: ("2025-10-01", "2026-03-31"),
}


def build_static_account_customer_recruitment_features(force: bool = False) -> Path:
    """
    Leakage-free account, customer, branch, BC-agent geo, and onboarding recruitment features.
    Retains `sourced_by` and `branch_id` keys strictly for fold-isolated Empirical-Bayes OOF encoding!
    """
    ensure_dirs()
    out_path = FEATURES_DIR / "static_account_customer_features.parquet"
    if out_path.exists() and not force:
        return out_path

    t0 = time.time()
    check_resources("static_acct_cust_start")
    con = make_duckdb()
    d1p = posix(D1_ROOT)
    d3p = posix(D3_ROOT)

    # NOTE: Explicitly EXCLUDE status, status_code_raw, close_date, lien_amount!
    sql = f"""
    COPY (
        WITH all_a AS (
            SELECT account_id, customer_id, bank_id, branch_id, product_family, product_code,
                   scheme_type, open_date, open_channel, sourced_by, mode_of_operation,
                   has_nomination, minor_flag, debit_card_flag, cheque_book_flag,
                   upi_flag, mobile_banking_flag, internet_banking_flag, sms_alert_flag,
                   od_limit, 0::TINYINT AS is_post_snapshot
            FROM read_parquet('{d1p}/customers/accounts_snapshot.parquet')
            UNION ALL
            SELECT account_id, customer_id, bank_id, branch_id, product_family, product_code,
                   scheme_type, open_date, open_channel, sourced_by, mode_of_operation,
                   has_nomination, minor_flag, debit_card_flag, cheque_book_flag,
                   upi_flag, mobile_banking_flag, internet_banking_flag, sms_alert_flag,
                   od_limit, 1::TINYINT AS is_post_snapshot
            FROM read_parquet('{d1p}/customers/accounts_opened_after_snapshot.parquet')
        ),
        cust AS (
            SELECT customer_id, dob, declared_annual_income, pin AS cust_pin,
                   district AS cust_district, rural_urban AS cust_rural_urban,
                   kyc_risk_rating, customer_type, pan_available, aadhaar_seeded,
                   email_available, relationship_start_date
            FROM read_parquet('{d1p}/customers/customers.parquet')
        ),
        br AS (
            SELECT branch_id, pin AS br_pin, district AS br_district,
                   rural_urban AS br_rural_urban, lat AS br_lat, lon AS br_lon
            FROM read_parquet('{d1p}/reference/branches.parquet')
        ),
        bc_pin AS (
            SELECT bank_id, pin, COUNT(*)::FLOAT AS bank_bc_agents_in_pin
            FROM read_parquet('{d1p}/reference/bc_agents.parquet')
            GROUP BY 1, 2
        ),
        -- Label-free recruitment wave velocity per sourced_by & branch_id (Hidden Pattern #1!)
        src_stats AS (
            SELECT sourced_by,
                   COUNT(*)::FLOAT AS sourcer_total_accts,
                   SUM(CASE WHEN open_date >= DATE '2025-07-01' THEN 1 ELSE 0 END)::FLOAT AS sourcer_recent_opens_9m,
                   SUM(CASE WHEN open_date >= DATE '2025-10-01' THEN 1 ELSE 0 END)::FLOAT AS sourcer_post_snap_opens,
                   COUNT(DISTINCT branch_id)::FLOAT AS sourcer_n_branches
            FROM all_a WHERE sourced_by IS NOT NULL AND sourced_by != '' GROUP BY 1
        ),
        br_stats AS (
            SELECT branch_id,
                   COUNT(*)::FLOAT AS branch_total_accts,
                   SUM(CASE WHEN open_date >= DATE '2025-07-01' THEN 1 ELSE 0 END)::FLOAT AS branch_recent_opens_9m
            FROM all_a GROUP BY 1
        ),
        lrn AS (
            SELECT customer_id,
                   COUNT(*)::FLOAT AS d3_lrn_modules,
                   MAX(CASE WHEN completed THEN 1 ELSE 0 END)::FLOAT AS d3_lrn_completed,
                   AVG(quiz_score)::FLOAT AS d3_lrn_quiz_score
            FROM read_parquet('{d3p}/interaction_logs/learner_engagement.parquet')
            GROUP BY 1
        )
        SELECT
            a.account_id,
            a.bank_id,
            a.branch_id,
            COALESCE(a.sourced_by, '') AS sourced_by,
            a.open_date,
            a.is_post_snapshot::FLOAT AS is_post_snapshot,
            -- Categorical codes mapped cleanly to compact integer codes
            CASE a.bank_id
                WHEN 'BNK_1HVW7FN4W8' THEN 0
                WHEN 'BNK_39NSYXAQ6V' THEN 1
                WHEN 'BNK_3KC40AK69X' THEN 2
                WHEN 'BNK_0D317PCJEW' THEN 3
                ELSE 4 END::FLOAT AS bank_code,
            CASE a.bank_id
                WHEN 'BNK_39NSYXAQ6V' THEN 0.0  -- date-only main feed
                WHEN 'BNK_0D317PCJEW' THEN 1.0  -- minute
                ELSE 2.0 END::FLOAT AS ts_precision_code,
            CASE WHEN a.bank_id IN ('BNK_39NSYXAQ6V', 'BNK_1HVW7FN4W8', 'BNK_3KC40AK69X') THEN 1.0 ELSE 0.0 END::FLOAT AS has_d3_session_coverage,
            CASE a.open_channel
                WHEN 'TAB_EKYC' THEN 4.0
                WHEN 'BC_AGENT' THEN 3.0
                WHEN 'DIGITAL_VKYC' THEN 2.0
                WHEN 'TAB_OTHER' THEN 1.0
                ELSE 0.0 END::FLOAT AS open_channel_risk_ord,
            CASE WHEN a.open_channel IN ('TAB_EKYC', 'BC_AGENT', 'DIGITAL_VKYC') THEN 1.0 ELSE 0.0 END::FLOAT AS is_highrisk_open_channel,
            CASE a.product_family
                WHEN 'savings' THEN 0.0 WHEN 'current' THEN 1.0 WHEN 'salary' THEN 2.0
                WHEN 'bsbda' THEN 3.0 ELSE 4.0 END::FLOAT AS product_family_code,
            CASE WHEN lower(COALESCE(a.mode_of_operation, '')) LIKE '%joint%' OR lower(COALESCE(a.mode_of_operation, '')) LIKE '%either%' THEN 1.0 ELSE 0.0 END::FLOAT AS is_joint_mode,
            CASE WHEN lower(COALESCE(CAST(a.has_nomination AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS has_nomination,
            CASE WHEN lower(COALESCE(CAST(a.minor_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS minor_flag,
            CASE WHEN lower(COALESCE(CAST(a.debit_card_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS debit_card_flag,
            CASE WHEN lower(COALESCE(CAST(a.cheque_book_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS cheque_book_flag,
            CASE WHEN lower(COALESCE(CAST(a.upi_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS upi_flag,
            CASE WHEN lower(COALESCE(CAST(a.mobile_banking_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS mobile_banking_flag,
            CASE WHEN lower(COALESCE(CAST(a.internet_banking_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS internet_banking_flag,
            CASE WHEN lower(COALESCE(CAST(a.sms_alert_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS sms_alert_flag,
            ((CASE WHEN lower(COALESCE(CAST(a.debit_card_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1 ELSE 0 END)
             + (CASE WHEN lower(COALESCE(CAST(a.upi_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1 ELSE 0 END)
             + (CASE WHEN lower(COALESCE(CAST(a.mobile_banking_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1 ELSE 0 END)
             + (CASE WHEN lower(COALESCE(CAST(a.internet_banking_flag AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1 ELSE 0 END))::FLOAT AS digital_flags_cnt,
            COALESCE(a.od_limit, 0)::FLOAT AS od_limit,
            -- Customer features (no protected demographic bias; financial & KYC signals only)
            LN(1.0 + GREATEST(COALESCE(c.declared_annual_income, 0), 0))::FLOAT AS log_declared_income,
            CASE WHEN lower(COALESCE(CAST(c.pan_available AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS pan_available,
            CASE WHEN lower(COALESCE(CAST(c.aadhaar_seeded AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS aadhaar_seeded,
            CASE WHEN lower(COALESCE(CAST(c.email_available AS VARCHAR), '')) IN ('y','yes','1','true','t') THEN 1.0 ELSE 0.0 END::FLOAT AS email_available,
            CASE lower(COALESCE(c.kyc_risk_rating, ''))
                WHEN 'high' THEN 2.0 WHEN 'medium' THEN 1.0 ELSE 0.0 END::FLOAT AS kyc_risk_code,
            CASE WHEN lower(COALESCE(c.customer_type, '')) LIKE '%ind%' THEN 0.0 ELSE 1.0 END::FLOAT AS is_non_indiv_cust,
            CASE WHEN lower(COALESCE(c.cust_rural_urban, '')) = 'rural' THEN 0.0
                 WHEN lower(COALESCE(c.cust_rural_urban, '')) = 'semi_urban' THEN 1.0 ELSE 2.0 END::FLOAT AS urban_code,
            date_diff('year', c.dob, DATE '2025-10-01')::FLOAT AS cust_age_approx,
            date_diff('day', c.relationship_start_date, a.open_date)::FLOAT AS rel_to_open_days,
            -- Geo & BC agent density
            CASE WHEN c.cust_pin = br.br_pin THEN 1.0 ELSE 0.0 END::FLOAT AS cust_branch_pin_match,
            CASE WHEN c.cust_district = br.br_district THEN 1.0 ELSE 0.0 END::FLOAT AS cust_branch_dist_match,
            COALESCE(bc.bank_bc_agents_in_pin, 0)::FLOAT AS bank_bc_agents_in_pin,
            -- Recruitment wave velocity (sourcer & branch)
            COALESCE(ss.sourcer_total_accts, 0)::FLOAT AS sourcer_total_accts,
            COALESCE(ss.sourcer_recent_opens_9m, 0)::FLOAT AS sourcer_recent_opens_9m,
            (COALESCE(ss.sourcer_recent_opens_9m, 0) / NULLIF(COALESCE(ss.sourcer_total_accts, 0), 0))::FLOAT AS sourcer_recent_open_share,
            COALESCE(ss.sourcer_n_branches, 0)::FLOAT AS sourcer_n_branches,
            COALESCE(bs.branch_total_accts, 0)::FLOAT AS branch_total_accts,
            (COALESCE(bs.branch_recent_opens_9m, 0) / NULLIF(COALESCE(bs.branch_total_accts, 0), 0))::FLOAT AS branch_recent_open_share,
            -- Learner engagement
            COALESCE(lrn.d3_lrn_modules, 0)::FLOAT AS d3_lrn_modules,
            COALESCE(lrn.d3_lrn_completed, 0)::FLOAT AS d3_lrn_completed,
            lrn.d3_lrn_quiz_score
        FROM all_a a
        LEFT JOIN cust c ON a.customer_id = c.customer_id
        LEFT JOIN br ON a.branch_id = br.branch_id
        LEFT JOIN bc_pin bc ON a.bank_id = bc.bank_id AND c.cust_pin = bc.pin
        LEFT JOIN src_stats ss ON a.sourced_by = ss.sourced_by
        LEFT JOIN br_stats bs ON a.branch_id = bs.branch_id
        LEFT JOIN lrn ON a.customer_id = lrn.customer_id
    ) TO '{posix(out_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    con.execute(sql)
    con.close()
    clean_duckdb_tmp()
    print(f"[DONE] static_account_customer_features in {time.time()-t0:.1f}s")
    return out_path


def build_d3_telemetry_halfblocks(force: bool = False) -> Path:
    """
    Extracts D3 digital telemetry per (account_id, half_block) for H1..H4:
      - sessions (screen_share, active_call + NULL flag, new_payee_added, unique IP/device, geo spread)
      - interaction_logs/events (a11y_service_on, paste_flag, dwell_ms, keystroke_interval_ms, touch_pressure, errors)
      - bindings recency & bind_reason
      - mobile_number_changes recency & shared new_mobile_hash takeover indicator!
    """
    ensure_dirs()
    out_dir = FEATURES_DIR / "d3_telemetry_halfblocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "_DONE"
    if done_marker.exists() and not force:
        return out_dir

    t0 = time.time()
    check_resources("d3_telemetry_start")
    con = make_duckdb()
    d1p = posix(D1_ROOT)
    d3p = posix(D3_ROOT)

    for h_id, (d_start, d_end) in HALF_DATES.items():
        out_p = out_dir / f"H{h_id}_d3_telemetry.parquet"
        if out_p.exists() and not force:
            continue
        ht0 = time.time()

        # 1. Pre-aggregate interaction_logs/events by session_id for this half-block
        evt_p = out_dir / f"_evt_H{h_id}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT session_id,
                       MAX(CASE WHEN a11y_service_on THEN 1 ELSE 0 END)::FLOAT AS s_a11y,
                       SUM(CASE WHEN paste_flag THEN 1 ELSE 0 END)::FLOAT AS s_paste,
                       SUM(CASE WHEN error_code IS NOT NULL AND error_code != '' THEN 1 ELSE 0 END)::FLOAT AS s_err,
                       AVG(dwell_ms)::FLOAT AS s_dwell_mean,
                       AVG(keystroke_interval_ms)::FLOAT AS s_ks_mean,
                       STDDEV(touch_pressure)::FLOAT AS s_press_std
                FROM read_parquet('{d3p}/interaction_logs/events/**/*.parquet')
                WHERE event_ts >= TIMESTAMP '{d_start} 00:00:00' AND event_ts <= TIMESTAMP '{d_end} 23:59:59'
                GROUP BY 1
            ) TO '{posix(evt_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        clean_duckdb_tmp()

        # 2. Aggregate sessions + events + bindings + mobile_number_changes to account_id
        con.execute(
            f"""
            COPY (
                WITH sess AS (
                    SELECT s.account_id,
                           COUNT(*)::FLOAT AS d3_sess_cnt,
                           SUM(CASE WHEN s.active_call_flag = true THEN 1 ELSE 0 END)::FLOAT AS d3_sess_call_cnt,
                           AVG(CASE WHEN s.active_call_flag IS NULL THEN 1.0 ELSE 0.0 END)::FLOAT AS d3_sess_call_null_ratio,
                           SUM(CASE WHEN s.screen_share_flag = true THEN 1 ELSE 0 END)::FLOAT AS d3_sess_share_cnt,
                           SUM(CASE WHEN s.new_payee_added = true THEN 1 ELSE 0 END)::FLOAT AS d3_sess_new_payee_cnt,
                           SUM(CASE WHEN (s.screen_share_flag = true OR s.active_call_flag = true) AND s.new_payee_added = true THEN 1 ELSE 0 END)::FLOAT AS d3_sess_coerced_cnt,
                           COUNT(DISTINCT s.device_id)::FLOAT AS d3_sess_uniq_dev,
                           COUNT(DISTINCT s.ip_address)::FLOAT AS d3_sess_uniq_ip,
                           AVG(epoch(s.end_ts) - epoch(s.start_ts))::FLOAT AS d3_sess_avg_dur_s,
                           AVG(s.events_count)::FLOAT AS d3_sess_avg_events,
                           (COALESCE(STDDEV(s.geo_lat), 0) + COALESCE(STDDEV(s.geo_lon), 0))::FLOAT AS d3_sess_geo_spread,
                           SUM(COALESCE(e.s_a11y, 0))::FLOAT AS d3_evt_a11y_sess_cnt,
                           SUM(COALESCE(e.s_paste, 0))::FLOAT AS d3_evt_paste_cnt,
                           SUM(COALESCE(e.s_err, 0))::FLOAT AS d3_evt_err_cnt,
                           AVG(e.s_dwell_mean)::FLOAT AS d3_evt_dwell_mean,
                           AVG(e.s_ks_mean)::FLOAT AS d3_evt_ks_mean,
                           AVG(e.s_press_std)::FLOAT AS d3_evt_press_std
                    FROM read_parquet('{d3p}/devices/sessions/**/*.parquet') s
                    LEFT JOIN read_parquet('{posix(evt_p)}') e ON s.session_id = e.session_id
                    WHERE s.start_ts >= TIMESTAMP '{d_start} 00:00:00' AND s.start_ts <= TIMESTAMP '{d_end} 23:59:59'
                    GROUP BY 1
                ),
                bnd AS (
                    SELECT account_id,
                           COUNT(*)::FLOAT AS d3_bind_cnt_win,
                           COUNT(DISTINCT device_id)::FLOAT AS d3_bind_uniq_dev_win,
                           SUM(CASE WHEN bind_ts >= TIMESTAMP '{d_end} 23:59:59' - INTERVAL 30 DAY THEN 1 ELSE 0 END)::FLOAT AS d3_bind_last30_cnt,
                           MIN(date_diff('day', CAST(bind_ts AS DATE), DATE '{d_end}'))::FLOAT AS d3_days_since_bind
                    FROM read_parquet('{d3p}/devices/bindings/**/*.parquet')
                    WHERE bind_ts <= TIMESTAMP '{d_end} 23:59:59'
                    GROUP BY 1
                ),
                -- Mobile number changes mapped to primary account_id
                mc_hash_cnt AS (
                    SELECT new_mobile_hash, COUNT(DISTINCT customer_id)::FLOAT AS new_mob_shared_custs
                    FROM read_parquet('{d3p}/devices/mobile_number_changes.parquet')
                    WHERE change_ts <= TIMESTAMP '{d_end} 23:59:59' AND new_mobile_hash IS NOT NULL
                    GROUP BY 1
                ),
                mc AS (
                    SELECT l.account_id,
                           COUNT(*)::FLOAT AS d3_mob_chg_cnt_cum,
                           SUM(CASE WHEN m.change_ts >= TIMESTAMP '{d_start} 00:00:00' THEN 1 ELSE 0 END)::FLOAT AS d3_mob_chg_cnt_win,
                           MIN(date_diff('day', CAST(m.change_ts AS DATE), DATE '{d_end}'))::FLOAT AS d3_days_since_mob_chg,
                           MAX(COALESCE(h.new_mob_shared_custs, 1))::FLOAT AS xbnk_d3_mob_chg_shared_custs
                    FROM read_parquet('{d3p}/devices/mobile_number_changes.parquet') m
                    JOIN read_parquet('{d1p}/customers/customer_account_linkage.parquet') l ON m.customer_id = l.customer_id
                    LEFT JOIN mc_hash_cnt h ON m.new_mobile_hash = h.new_mobile_hash
                    WHERE m.change_ts <= TIMESTAMP '{d_end} 23:59:59'
                    GROUP BY 1
                ),
                all_ids AS (
                    SELECT account_id FROM sess
                    UNION SELECT account_id FROM bnd
                    UNION SELECT account_id FROM mc
                )
                SELECT a.account_id, {h_id}::TINYINT AS half_block,
                       COALESCE(s.d3_sess_cnt, 0)::FLOAT AS d3_sess_cnt,
                       COALESCE(s.d3_sess_call_cnt, 0)::FLOAT AS d3_sess_call_cnt,
                       s.d3_sess_call_null_ratio,
                       COALESCE(s.d3_sess_share_cnt, 0)::FLOAT AS d3_sess_share_cnt,
                       COALESCE(s.d3_sess_new_payee_cnt, 0)::FLOAT AS d3_sess_new_payee_cnt,
                       COALESCE(s.d3_sess_coerced_cnt, 0)::FLOAT AS d3_sess_coerced_cnt,
                       COALESCE(s.d3_sess_uniq_dev, 0)::FLOAT AS d3_sess_uniq_dev,
                       COALESCE(s.d3_sess_uniq_ip, 0)::FLOAT AS d3_sess_uniq_ip,
                       s.d3_sess_avg_dur_s, s.d3_sess_avg_events, s.d3_sess_geo_spread,
                       COALESCE(s.d3_evt_a11y_sess_cnt, 0)::FLOAT AS d3_evt_a11y_sess_cnt,
                       COALESCE(s.d3_evt_paste_cnt, 0)::FLOAT AS d3_evt_paste_cnt,
                       COALESCE(s.d3_evt_err_cnt, 0)::FLOAT AS d3_evt_err_cnt,
                       s.d3_evt_dwell_mean, s.d3_evt_ks_mean, s.d3_evt_press_std,
                       COALESCE(b.d3_bind_cnt_win, 0)::FLOAT AS d3_bind_cnt_win,
                       COALESCE(b.d3_bind_uniq_dev_win, 0)::FLOAT AS d3_bind_uniq_dev_win,
                       COALESCE(b.d3_bind_last30_cnt, 0)::FLOAT AS d3_bind_last30_cnt,
                       b.d3_days_since_bind,
                       COALESCE(m.d3_mob_chg_cnt_cum, 0)::FLOAT AS d3_mob_chg_cnt_cum,
                       COALESCE(m.d3_mob_chg_cnt_win, 0)::FLOAT AS d3_mob_chg_cnt_win,
                       m.d3_days_since_mob_chg,
                       COALESCE(m.xbnk_d3_mob_chg_shared_custs, 0)::FLOAT AS xbnk_d3_mob_chg_shared_custs
                FROM all_ids a
                LEFT JOIN sess s ON a.account_id = s.account_id
                LEFT JOIN bnd b ON a.account_id = b.account_id
                LEFT JOIN mc m ON a.account_id = m.account_id
            ) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        evt_p.unlink(missing_ok=True)
        clean_duckdb_tmp()
        print(f"  [D3-Telemetry] Built {out_p.name} in {time.time()-ht0:.1f}s")
        check_resources(f"d3_telemetry_H{h_id}")

    done_marker.write_text("OK", encoding="utf-8")
    con.close()
    print(f"[DONE] d3_telemetry_halfblocks in {time.time()-t0:.1f}s")
    return out_dir


def build_d4_context_and_d2_raw_deltas(force: bool = False) -> Tuple[Path, Path]:
    """
    1. Compact D4 lending/deposits stability context per (account_id, half_block) (<= window_end).
    2. Bank-specific raw D2-A..E dropped-column deltas per (account_id, half_block) —
       strictly bank-scoped (d2_single_bank_allowed=True!) and never double-counting D1.
    """
    ensure_dirs()
    d4_out = FEATURES_DIR / "d4_context_halfblocks.parquet"
    d2_out = FEATURES_DIR / "d2_raw_deltas_halfblocks.parquet"
    if d4_out.exists() and d2_out.exists() and not force:
        return d4_out, d2_out

    con = make_duckdb()
    d1p = posix(D1_ROOT)
    d4p = posix(D4_ROOT)

    # 1. D4 financial stability context (43 MB source -> instant!)
    if not d4_out.exists() or force:
        t0 = time.time()
        parts = []
        for h_id, (_, d_end) in HALF_DATES.items():
            m_end = d_end[:7]
            hp = FEATURES_DIR / f"_d4_H{h_id}.parquet"
            con.execute(
                f"""
                COPY (
                    WITH ln AS (
                        SELECT account_id, COUNT(*)::FLOAT AS d4_loan_cnt,
                               SUM(principal)::FLOAT AS d4_loan_principal_sum,
                               AVG(ltv)::FLOAT AS d4_loan_ltv_mean
                        FROM read_parquet('{d4p}/loans.parquet')
                        WHERE CAST(disbursal_date AS DATE) <= DATE '{d_end}' GROUP BY 1
                    ),
                    fd AS (
                        SELECT account_id, COUNT(*)::FLOAT AS d4_fd_cnt,
                               SUM(amount)::FLOAT AS d4_fd_amt_sum
                        FROM read_parquet('{d4p}/fixed_deposits.parquet')
                        WHERE CAST(open_date AS DATE) <= DATE '{d_end}' GROUP BY 1
                    ),
                    md AS (
                        SELECT account_id, COUNT(*)::FLOAT AS d4_mandate_cnt,
                               SUM(presentations)::FLOAT AS d4_mandate_pres,
                               SUM(bounces)::FLOAT AS d4_mandate_bounces,
                               SUM(CASE WHEN TRY_CAST(revoked_date AS DATE) IS NOT NULL AND TRY_CAST(revoked_date AS DATE) <= DATE '{d_end}' THEN 1 ELSE 0 END)::FLOAT AS d4_mandate_revoked
                        FROM read_parquet('{d4p}/mandates.parquet')
                        WHERE CAST(start_date AS DATE) <= DATE '{d_end}' GROUP BY 1
                    ),
                    od AS (
                        SELECT account_id, MAX(max_util)::FLOAT AS d4_od_max_util,
                               SUM(days_overdrawn)::FLOAT AS d4_od_days_overdrawn,
                               MAX(CASE WHEN out_of_order_flag THEN 1 ELSE 0 END)::FLOAT AS d4_od_out_of_order
                        FROM read_parquet('{d4p}/od_cc_monthly.parquet')
                        WHERE month <= '{m_end}' GROUP BY 1
                    ),
                    ids AS (
                        SELECT account_id FROM ln UNION SELECT account_id FROM fd
                        UNION SELECT account_id FROM md UNION SELECT account_id FROM od
                    )
                    SELECT i.account_id, {h_id}::TINYINT AS half_block,
                           COALESCE(ln.d4_loan_cnt, 0)::FLOAT AS d4_loan_cnt,
                           LN(1.0 + GREATEST(COALESCE(ln.d4_loan_principal_sum, 0), 0))::FLOAT AS d4_log_loan_principal,
                           COALESCE(ln.d4_loan_ltv_mean, 0)::FLOAT AS d4_loan_ltv_mean,
                           COALESCE(fd.d4_fd_cnt, 0)::FLOAT AS d4_fd_cnt,
                           LN(1.0 + GREATEST(COALESCE(fd.d4_fd_amt_sum, 0), 0))::FLOAT AS d4_log_fd_amt,
                           COALESCE(md.d4_mandate_cnt, 0)::FLOAT AS d4_mandate_cnt,
                           (COALESCE(md.d4_mandate_bounces, 0) / NULLIF(COALESCE(md.d4_mandate_pres, 0), 0))::FLOAT AS d4_mandate_bounce_ratio,
                           COALESCE(md.d4_mandate_revoked, 0)::FLOAT AS d4_mandate_revoked,
                           COALESCE(od.d4_od_max_util, 0)::FLOAT AS d4_od_max_util,
                           COALESCE(od.d4_od_days_overdrawn, 0)::FLOAT AS d4_od_days_overdrawn,
                           COALESCE(od.d4_od_out_of_order, 0)::FLOAT AS d4_od_out_of_order
                    FROM ids i
                    LEFT JOIN ln ON i.account_id = ln.account_id
                    LEFT JOIN fd ON i.account_id = fd.account_id
                    LEFT JOIN md ON i.account_id = md.account_id
                    LEFT JOIN od ON i.account_id = od.account_id
                ) TO '{posix(hp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            parts.append(hp)
        p_sql = "[" + ", ".join(f"'{posix(p)}'" for p in parts) + "]"
        con.execute(f"COPY (SELECT * FROM read_parquet({p_sql})) TO '{posix(d4_out)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for p in parts:
            p.unlink(missing_ok=True)
        print(f"[DONE] d4_context_halfblocks in {time.time()-t0:.1f}s")

    # 2. D2-A..E Raw Dropped-Column Bank Deltas (Hidden Pattern #8!)
    if not d2_out.exists() or force:
        t0 = time.time()
        parts = []
        # Map native_acct_no -> account_id per bank
        acct_map_sql = f"""
        SELECT account_id, bank_id, native_acct_no
        FROM read_parquet('{d1p}/customers/accounts_snapshot.parquet')
        UNION ALL
        SELECT account_id, bank_id, native_acct_no
        FROM read_parquet('{d1p}/customers/accounts_opened_after_snapshot.parquet')
        """

        # D2-A Sahyadri: UPI switch log (resp_code declines, unique cp_ifsc, unmasked payee_vpa)
        p_d2a = FEATURES_DIR / "_d2_raw_a.parquet"
        con.execute(
            f"""
            COPY (
                WITH am AS ({acct_map_sql}),
                     u AS (
                         SELECT acct_no,
                                CASE WHEN txn_ts < TIMESTAMP '2024-10-01' THEN 1
                                     WHEN txn_ts < TIMESTAMP '2025-04-01' THEN 2
                                     WHEN txn_ts < TIMESTAMP '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                resp_code, cp_ifsc, payee_vpa, payer_vpa
                         FROM read_parquet('{posix(D2A_ROOT)}/raw_export/upi_switch_log/**/*.parquet')
                     )
                SELECT am.account_id, u.half_block,
                       AVG(CASE WHEN u.resp_code != '00' THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_raw_decline_or_sms_ratio,
                       COUNT(DISTINCT u.cp_ifsc)::FLOAT AS d2_raw_uniq_cp_ifsc,
                       COUNT(DISTINCT u.payee_vpa)::FLOAT AS d2_raw_uniq_unmasked_cp,
                       NULL::FLOAT AS d2_raw_eod_zero_ratio,
                       NULL::FLOAT AS d2_raw_upi_rapid_1h_cnt,
                       NULL::FLOAT AS d2_raw_extra_signal
                FROM u JOIN am ON am.bank_id = 'BNK_1HVW7FN4W8' AND am.native_acct_no = u.acct_no
                GROUP BY 1, 2
            ) TO '{posix(p_d2a)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        parts.append(p_d2a)
        clean_duckdb_tmp()
        print(f"  [D2-Raw] Sahyadri D2-A done ({time.time()-t0:.1f}s)")

        # D2-B Meridian: Recovers exact UPI timestamps (off-hours + daily burst + cp_ifsc + vpa) & daily_balance zero streaks!
        p_d2b = FEATURES_DIR / "_d2_raw_b.parquet"
        con.execute(
            f"""
            COPY (
                WITH am AS ({acct_map_sql}),
                     u_day AS (
                         SELECT account_number,
                                CASE WHEN txn_time < TIMESTAMP '2024-10-01' THEN 1
                                     WHEN txn_time < TIMESTAMP '2025-04-01' THEN 2
                                     WHEN txn_time < TIMESTAMP '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                CAST(txn_time AS DATE) AS dt,
                                COUNT(*)::FLOAT AS day_upi_cnt,
                                SUM(CASE WHEN EXTRACT(HOUR FROM txn_time) >= 23 OR EXTRACT(HOUR FROM txn_time) <= 5 THEN 1 ELSE 0 END)::FLOAT AS day_off_cnt
                         FROM read_parquet('{posix(D2B_ROOT)}/raw_export/upi_txn/**/*.parquet')
                         GROUP BY 1, 2, 3
                     ),
                     u_agg AS (
                         SELECT account_number, half_block,
                                MAX(day_upi_cnt)::FLOAT AS upi_max_day_cnt,
                                (SUM(day_off_cnt) / NULLIF(SUM(day_upi_cnt), 0))::FLOAT AS upi_off_hr,
                                SUM(day_upi_cnt)::FLOAT AS upi_tot_cnt
                         FROM u_day GROUP BY 1, 2
                     ),
                     u_cp AS (
                         SELECT account_number,
                                CASE WHEN txn_time < TIMESTAMP '2024-10-01' THEN 1
                                     WHEN txn_time < TIMESTAMP '2025-04-01' THEN 2
                                     WHEN txn_time < TIMESTAMP '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                COUNT(DISTINCT cp_ifsc)::FLOAT AS uniq_ifsc
                         FROM read_parquet('{posix(D2B_ROOT)}/raw_export/upi_txn/**/*.parquet')
                         GROUP BY 1, 2
                     ),
                     db AS (
                         SELECT account_number,
                                CASE WHEN balance_date < DATE '2024-10-01' THEN 1
                                     WHEN balance_date < DATE '2025-04-01' THEN 2
                                     WHEN balance_date < DATE '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                AVG(CASE WHEN eod_balance < 500 THEN 1.0 ELSE 0.0 END)::FLOAT AS eod_zero_ratio
                         FROM read_parquet('{posix(D2B_ROOT)}/raw_export/daily_balance/**/*.parquet')
                         GROUP BY 1, 2
                     )
                SELECT am.account_id, COALESCE(u.half_block, db.half_block) AS half_block,
                       NULL::FLOAT AS d2_raw_decline_or_sms_ratio,
                       COALESCE(uc.uniq_ifsc, 0)::FLOAT AS d2_raw_uniq_cp_ifsc,
                       COALESCE(u.upi_tot_cnt, 0)::FLOAT AS d2_raw_uniq_unmasked_cp,
                       db.eod_zero_ratio AS d2_raw_eod_zero_ratio,
                       COALESCE(u.upi_max_day_cnt, 0)::FLOAT AS d2_raw_upi_rapid_1h_cnt,
                       u.upi_off_hr AS d2_raw_extra_signal
                FROM am
                LEFT JOIN db ON am.bank_id = 'BNK_39NSYXAQ6V' AND am.native_acct_no = db.account_number
                LEFT JOIN u_agg u ON am.native_acct_no = u.account_number AND db.half_block = u.half_block
                LEFT JOIN u_cp uc ON am.native_acct_no = uc.account_number AND db.half_block = uc.half_block
                WHERE am.bank_id = 'BNK_39NSYXAQ6V' AND COALESCE(u.half_block, db.half_block) IS NOT NULL
            ) TO '{posix(p_d2b)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        parts.append(p_d2b)
        clean_duckdb_tmp()
        print(f"  [D2-Raw] Meridian D2-B done ({time.time()-t0:.1f}s)")

        # D2-C Unnati SFB: txn_mnemonic diversity & value_date lag
        p_d2c = FEATURES_DIR / "_d2_raw_c.parquet"
        con.execute(
            f"""
            COPY (
                WITH am AS ({acct_map_sql}),
                     l AS (
                         SELECT acct_no,
                                CASE WHEN txn_date < DATE '2024-10-01' THEN 1
                                     WHEN txn_date < DATE '2025-04-01' THEN 2
                                     WHEN txn_date < DATE '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                txn_mnemonic,
                                date_diff('day', value_date, txn_date) AS val_lag
                         FROM read_parquet('{posix(D2C_ROOT)}/raw_export/ledger/**/*.parquet')
                     )
                SELECT am.account_id, l.half_block,
                       NULL::FLOAT AS d2_raw_decline_or_sms_ratio,
                       NULL::FLOAT AS d2_raw_uniq_cp_ifsc,
                       COUNT(DISTINCT l.txn_mnemonic)::FLOAT AS d2_raw_uniq_unmasked_cp,
                       NULL::FLOAT AS d2_raw_eod_zero_ratio,
                       NULL::FLOAT AS d2_raw_upi_rapid_1h_cnt,
                       AVG(ABS(COALESCE(l.val_lag, 0)))::FLOAT AS d2_raw_extra_signal
                FROM l JOIN am ON am.bank_id = 'BNK_3KC40AK69X' AND am.native_acct_no = l.acct_no
                GROUP BY 1, 2
            ) TO '{posix(p_d2c)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        parts.append(p_d2c)
        clean_duckdb_tmp()
        print(f"  [D2-Raw] Unnati D2-C done ({time.time()-t0:.1f}s)")

        # D2-D Deccan UCB: sms_flag suppression + tran_code diversity + off-hours post_time
        p_d2d = FEATURES_DIR / "_d2_raw_d.parquet"
        con.execute(
            f"""
            COPY (
                WITH am AS ({acct_map_sql}),
                     l AS (
                         SELECT acno,
                                COALESCE(
                                    TRY_STRPTIME(trn_dt, '%d-%m-%Y'),
                                    TRY_STRPTIME(trn_dt, '%d/%m/%y'),
                                    TRY_STRPTIME(trn_dt, '%Y-%m-%d')
                                ) AS parsed_dt,
                                sms_flag, tran_code, post_time
                         FROM read_parquet('{posix(D2D_ROOT)}/raw_export/ledger/**/*.parquet')
                     ),
                     l2 AS (
                         SELECT acno,
                                CASE WHEN parsed_dt < DATE '2024-10-01' THEN 1
                                     WHEN parsed_dt < DATE '2025-04-01' THEN 2
                                     WHEN parsed_dt < DATE '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                sms_flag, tran_code, post_time
                         FROM l WHERE parsed_dt IS NOT NULL
                     )
                SELECT am.account_id, l2.half_block,
                       AVG(CASE WHEN l2.sms_flag = 0 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_raw_decline_or_sms_ratio,
                       NULL::FLOAT AS d2_raw_uniq_cp_ifsc,
                       COUNT(DISTINCT l2.tran_code)::FLOAT AS d2_raw_uniq_unmasked_cp,
                       NULL::FLOAT AS d2_raw_eod_zero_ratio,
                       NULL::FLOAT AS d2_raw_upi_rapid_1h_cnt,
                       AVG(CASE WHEN l2.post_time >= 230000 OR l2.post_time <= 50000 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_raw_extra_signal
                FROM l2 JOIN am ON am.bank_id = 'BNK_0D317PCJEW' AND am.native_acct_no = l2.acno
                GROUP BY 1, 2
            ) TO '{posix(p_d2d)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        parts.append(p_d2d)
        clean_duckdb_tmp()
        print(f"  [D2-Raw] Deccan D2-D done ({time.time()-t0:.1f}s)")

        # D2-E Swift Payments Bank: hub_log (refund_amt, use_case, total hub legs — filtered to Swift accounts first!)
        p_d2e = FEATURES_DIR / "_d2_raw_e.parquet"
        con.execute(
            f"""
            COPY (
                WITH am AS (SELECT account_id, native_acct_no FROM ({acct_map_sql}) WHERE bank_id = 'BNK_1DKTCR5W5B'),
                     h_dr AS (
                         SELECT am.account_id,
                                CASE WHEN COALESCE(TRY_CAST(substr(h.txn_dt_str, 1, 10) AS DATE), TRY_STRPTIME(substr(h.txn_dt_str, 1, 9), '%d-%b-%y')) < DATE '2024-10-01' THEN 1
                                     WHEN COALESCE(TRY_CAST(substr(h.txn_dt_str, 1, 10) AS DATE), TRY_STRPTIME(substr(h.txn_dt_str, 1, 9), '%d-%b-%y')) < DATE '2025-04-01' THEN 2
                                     WHEN COALESCE(TRY_CAST(substr(h.txn_dt_str, 1, 10) AS DATE), TRY_STRPTIME(substr(h.txn_dt_str, 1, 9), '%d-%b-%y')) < DATE '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                COUNT(*)::FLOAT AS dr_legs,
                                SUM(CASE WHEN COALESCE(h.refund_amt, 0) > 0 THEN 1 ELSE 0 END)::FLOAT AS dr_ref_cnt,
                                COUNT(DISTINCT h.use_case)::FLOAT AS dr_uc
                         FROM read_parquet('{posix(D2E_ROOT)}/raw_export/hub_log/**/*.parquet') h
                         JOIN am ON h.dr_account = am.native_acct_no
                         GROUP BY 1, 2
                     ),
                     h_cr AS (
                         SELECT am.account_id,
                                CASE WHEN COALESCE(TRY_CAST(substr(h.txn_dt_str, 1, 10) AS DATE), TRY_STRPTIME(substr(h.txn_dt_str, 1, 9), '%d-%b-%y')) < DATE '2024-10-01' THEN 1
                                     WHEN COALESCE(TRY_CAST(substr(h.txn_dt_str, 1, 10) AS DATE), TRY_STRPTIME(substr(h.txn_dt_str, 1, 9), '%d-%b-%y')) < DATE '2025-04-01' THEN 2
                                     WHEN COALESCE(TRY_CAST(substr(h.txn_dt_str, 1, 10) AS DATE), TRY_STRPTIME(substr(h.txn_dt_str, 1, 9), '%d-%b-%y')) < DATE '2025-10-01' THEN 3 ELSE 4 END::TINYINT AS half_block,
                                COUNT(*)::FLOAT AS cr_legs,
                                SUM(CASE WHEN COALESCE(h.refund_amt, 0) > 0 THEN 1 ELSE 0 END)::FLOAT AS cr_ref_cnt,
                                COUNT(DISTINCT h.use_case)::FLOAT AS cr_uc
                         FROM read_parquet('{posix(D2E_ROOT)}/raw_export/hub_log/**/*.parquet') h
                         JOIN am ON h.cr_account = am.native_acct_no
                         GROUP BY 1, 2
                     )
                SELECT COALESCE(d.account_id, c.account_id) AS account_id,
                       COALESCE(d.half_block, c.half_block) AS half_block,
                       ((COALESCE(d.dr_ref_cnt, 0) + COALESCE(c.cr_ref_cnt, 0)) / NULLIF(COALESCE(d.dr_legs, 0) + COALESCE(c.cr_legs, 0), 0))::FLOAT AS d2_raw_decline_or_sms_ratio,
                       NULL::FLOAT AS d2_raw_uniq_cp_ifsc,
                       (COALESCE(d.dr_legs, 0) + COALESCE(c.cr_legs, 0))::FLOAT AS d2_raw_uniq_unmasked_cp,
                       NULL::FLOAT AS d2_raw_eod_zero_ratio,
                       (COALESCE(c.cr_legs, 0) / NULLIF(COALESCE(d.dr_legs, 0) + 1.0, 0))::FLOAT AS d2_raw_upi_rapid_1h_cnt,
                       GREATEST(COALESCE(d.dr_uc, 0), COALESCE(c.cr_uc, 0))::FLOAT AS d2_raw_extra_signal
                FROM h_dr d FULL OUTER JOIN h_cr c ON d.account_id = c.account_id AND d.half_block = c.half_block
            ) TO '{posix(p_d2e)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        parts.append(p_d2e)
        clean_duckdb_tmp()
        print(f"  [D2-Raw] Swift D2-E done ({time.time()-t0:.1f}s)")

        p_sql = "[" + ", ".join(f"'{posix(p)}'" for p in parts) + "]"
        con.execute(f"COPY (SELECT * FROM read_parquet({p_sql})) TO '{posix(d2_out)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        for p in parts:
            p.unlink(missing_ok=True)
        print(f"[DONE] d2_raw_deltas_halfblocks in {time.time()-t0:.1f}s")

    con.close()
    check_resources("d4_and_d2_raw_done")
    return d4_out, d2_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-d2-raw", action="store_true")
    args = parser.parse_args()
    build_static_account_customer_recruitment_features(force=args.force)
    build_d3_telemetry_halfblocks(force=args.force)
    if not args.skip_d2_raw:
        build_d4_context_and_d2_raw_deltas(force=args.force)
