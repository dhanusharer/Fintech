"""
v5 Phase 1: Untapped Multi-Source Feature & Graph Extraction (Q1..Q8, through 2026-03-31):
  1A. Shell / High-Volume / Burst-Day / NEFT-RTGS / Multi-Sender Mule Rescue (D1 transactions + static + D4)
  1B. Complete D3 Digital Channel Context (64.6M sessions, 482k device bindings, 118k mobile changes,
      23.4M UI paste/a11y/dwell events, 170.4M network edges x 110.6M payee_daily_payers fan-in!)
  1C. Raw Bank Precision Upgrades:
      - D2B Meridian 82.6M EOD Daily Balance volatility & spike-drain features
      - D2C Unnati 45.4M exact txn_time CR->DR turnaround
      - D2D Deccan 11.1M exact post_time CR->DR turnaround + sms_flag
  1D. Quarter-over-Quarter Dormant-to-Active Surge + Compact Q4..Q8 D3 Network & Shared-Device Graph Edges!
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.fih26_engine.config import (
    D1_ROOT, D2B_ROOT, D2C_ROOT, D2D_ROOT, D3_ROOT, D4_ROOT,
    FEATURES_DIR, check_resources, clean_duckdb_tmp, make_duckdb, posix,
)

V3_OUT = FEATURES_DIR / "rank1_sprint"
OUT = FEATURES_DIR / "v5_private_dominance"
TMP = OUT / "_tmp_p1"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

Q_META = {
    1: ("2024-04-01", "2024-06-30", ("2024-04", "2024-05", "2024-06"), (0, 1, 2)),
    2: ("2024-07-01", "2024-09-30", ("2024-07", "2024-08", "2024-09"), (3, 4, 5)),
    3: ("2024-10-01", "2024-12-31", ("2024-10", "2024-11", "2024-12"), (6, 7, 8)),
    4: ("2025-01-01", "2025-03-31", ("2025-01", "2025-02", "2025-03"), (9, 10, 11)),
    5: ("2025-04-01", "2025-06-30", ("2025-04", "2025-05", "2025-06"), (12, 13, 14)),
    6: ("2025-07-01", "2025-09-30", ("2025-07", "2025-08", "2025-09"), (15, 16, 17)),
    7: ("2025-10-01", "2025-12-31", ("2025-10", "2025-11", "2025-12"), (18, 19, 20)),
    8: ("2026-01-01", "2026-03-31", ("2026-01", "2026-02", "2026-03"), (21, 22, 23)),
}
BANKS = ["BNK_0D317PCJEW", "BNK_1DKTCR5W5B", "BNK_1HVW7FN4W8", "BNK_39NSYXAQ6V", "BNK_3KC40AK69X"]


def build_static_account_d4(con, acct_map_p: str) -> Path:
    out_p = TMP / "v5_static_acct_d4.parquet"
    if out_p.exists():
        print("[v5-1S] v5_static_acct_d4.parquet cached.", flush=True)
        return out_p
    t0 = time.time()
    d1c = posix(D1_ROOT / "customers")
    d4 = posix(D4_ROOT)
    con.execute(
        f"""
        COPY (
            WITH ac_all AS (
                SELECT account_id, customer_id, product_family, COALESCE(od_limit, 0.0)::DOUBLE AS od_limit
                FROM read_parquet('{d1c}/accounts_snapshot.parquet')
                UNION ALL
                SELECT account_id, customer_id, product_family, COALESCE(od_limit, 0.0)::DOUBLE AS od_limit
                FROM read_parquet('{d1c}/accounts_opened_after_snapshot.parquet')
            ),
            ac AS (
                SELECT account_id, ANY_VALUE(customer_id) AS customer_id,
                       ANY_VALUE(product_family) AS product_family, MAX(od_limit) AS od_limit
                FROM ac_all GROUP BY 1
            ),
            cu AS (
                SELECT customer_id,
                       GREATEST(COALESCE(declared_annual_income, 100000.0)::DOUBLE, 10000.0) AS decl_inc,
                       (COALESCE(customer_type, '') = 'INDIVIDUAL')::INT AS v5_is_indiv,
                       COALESCE(pan_available, 0)::INT AS v5_pan_avail,
                       COALESCE(aadhaar_seeded, 0)::INT AS v5_aadhaar_seed
                FROM read_parquet('{d1c}/customers.parquet')
            ),
            od AS (
                SELECT account_id, 1::INT AS v5_d4_has_od_cc,
                       LN(1.0 + MAX(GREATEST(COALESCE(sanctioned_limit, 0.0), 0.0)))::FLOAT AS v5_d4_od_lim_log
                FROM read_parquet('{d4}/od_cc_facilities.parquet') GROUP BY 1
            ),
            la AS (
                SELECT customer_id,
                       COUNT(*)::FLOAT AS v5_d4_loan_app_cnt,
                       SUM(CASE WHEN decision = 'rejected' THEN 1 ELSE 0 END)::FLOAT AS v5_d4_loan_rej_cnt,
                       SUM(CASE WHEN decision = 'approved' THEN 1 ELSE 0 END)::FLOAT AS v5_d4_loan_appr_cnt
                FROM read_parquet('{d4}/loan_applications.parquet') GROUP BY 1
            ),
            md AS (
                SELECT account_id,
                       (SUM(COALESCE(bounces, 0))::DOUBLE / (SUM(COALESCE(presentations, 0)) + 1.0))::FLOAT AS v5_d4_mandate_bounce_sh,
                       SUM(CASE WHEN revoked_date IS NOT NULL THEN 1 ELSE 0 END)::FLOAT AS v5_d4_mandate_revoked_cnt
                FROM read_parquet('{d4}/mandates.parquet') GROUP BY 1
            ),
            fd AS (
                SELECT account_id,
                       SUM(CASE WHEN closure_type = 'premature' THEN 1 ELSE 0 END)::FLOAT AS v5_d4_fd_premature_cnt
                FROM read_parquet('{d4}/fixed_deposits.parquet') GROUP BY 1
            )
            SELECT m.account_id,
                   COALESCE(cu.decl_inc, 100000.0)::FLOAT AS _decl_inc,
                   LN(1.0 + COALESCE(cu.decl_inc, 100000.0))::FLOAT AS v5_decl_inc_log,
                   (ac.product_family = 'CA')::FLOAT AS v5_is_ca,
                   (ac.product_family IN ('NRE', 'NRO'))::FLOAT AS v5_is_nre_nro,
                   (ac.product_family IN ('CC_ACCT', 'OD'))::FLOAT AS v5_is_cc_od_pf,
                   (ac.product_family IN ('BSBDA', 'PMJDY'))::FLOAT AS v5_is_bsbda_pmjdy,
                   COALESCE(cu.v5_is_indiv, 1)::FLOAT AS v5_is_indiv,
                   COALESCE(cu.v5_pan_avail, 0)::FLOAT AS v5_pan_avail,
                   COALESCE(cu.v5_aadhaar_seed, 0)::FLOAT AS v5_aadhaar_seed,
                   LN(1.0 + GREATEST(COALESCE(ac.od_limit, 0.0), 0.0))::FLOAT AS v5_od_limit_log,
                   COALESCE(od.v5_d4_has_od_cc, 0)::FLOAT AS v5_d4_has_od_cc,
                   COALESCE(od.v5_d4_od_lim_log, 0.0)::FLOAT AS v5_d4_od_lim_log,
                   COALESCE(la.v5_d4_loan_app_cnt, 0.0)::FLOAT AS v5_d4_loan_app_cnt,
                   COALESCE(la.v5_d4_loan_rej_cnt, 0.0)::FLOAT AS v5_d4_loan_rej_cnt,
                   COALESCE(la.v5_d4_loan_appr_cnt, 0.0)::FLOAT AS v5_d4_loan_appr_cnt,
                   COALESCE(md.v5_d4_mandate_bounce_sh, 0.0)::FLOAT AS v5_d4_mandate_bounce_sh,
                   COALESCE(md.v5_d4_mandate_revoked_cnt, 0.0)::FLOAT AS v5_d4_mandate_revoked_cnt,
                   COALESCE(fd.v5_d4_fd_premature_cnt, 0.0)::FLOAT AS v5_d4_fd_premature_cnt
            FROM read_parquet('{acct_map_p}') m
            LEFT JOIN ac USING(account_id)
            LEFT JOIN cu ON ac.customer_id = cu.customer_id
            LEFT JOIN od USING(account_id)
            LEFT JOIN la ON ac.customer_id = la.customer_id
            LEFT JOIN md USING(account_id)
            LEFT JOIN fd USING(account_id)
        ) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    print(f"[v5-1S] Built static acct+D4 features ({time.time()-t0:.1f}s)", flush=True)
    return out_p


def build_d1_burst_shell_q(con, q: int) -> Path:
    """1A: Daily/monthly burst pass-through, NEFT/RTGS, and multi-sender fan-in across all 5 banks."""
    out_p = TMP / f"v5_d1_burst_q{q}.parquet"
    if out_p.exists():
        return out_p
    t0 = time.time()
    _, _, months, _ = Q_META[q]
    bank_dfs = []
    for bk in BANKS:
        paths = [posix(D1_ROOT / f"transactions_{bk}" / f"month={mo}" / "*.parquet") for mo in months]
        arr_sql = "[" + ", ".join(f"'{p}'" for p in paths) + "]"
        bdf = con.execute(
            f"""
            WITH raw AS (
                SELECT account_id,
                       CAST(txn_ts AS DATE) AS dt,
                       EXTRACT(MONTH FROM txn_ts)::INT AS mo,
                       amount::DOUBLE AS amt,
                       dc,
                       COALESCE(channel_std, '') AS ch,
                       COALESCE(status_std, '') AS st,
                       COALESCE(is_system_entry, FALSE) AS is_sys,
                       cp_identifier
                FROM read_parquet({arr_sql})
            ),
            dy AS (
                SELECT account_id, dt,
                       SUM(CASE WHEN dc='C' THEN amt ELSE 0.0 END) AS cr,
                       SUM(CASE WHEN dc='D' THEN amt ELSE 0.0 END) AS dr,
                       COUNT(*) AS cnt,
                       COUNT(DISTINCT CASE WHEN dc='C' THEN cp_identifier END) AS cr_ucp,
                       COUNT(DISTINCT CASE WHEN dc='D' THEN cp_identifier END) AS dr_ucp
                FROM raw GROUP BY 1, 2
            ),
            dagg AS (
                SELECT account_id,
                       LN(1.0 + MAX(LEAST(cr, dr)))::FLOAT AS v5_max_day_pt_amt_log,
                       MAX(CASE WHEN cr >= 10000.0 THEN LEAST(cr, dr) / (cr + 1.0) ELSE 0.0 END)::FLOAT AS v5_max_day_pt_ratio,
                       SUM(CASE WHEN cr >= 25000.0 AND dr >= 20000.0 THEN 1 ELSE 0 END)::FLOAT AS v5_big_pt_days_25k,
                       SUM(CASE WHEN cr >= 10000.0 AND dr >= 8000.0 THEN 1 ELSE 0 END)::FLOAT AS v5_big_pt_days_10k,
                       (MAX(cr) / (AVG(cr) + 1.0))::FLOAT AS v5_peak_day_cr_over_avg,
                       (MAX(dr) / (AVG(dr) + 1.0))::FLOAT AS v5_peak_day_dr_over_avg,
                       MAX(cr_ucp)::FLOAT AS v5_max_day_cr_ucp,
                       MAX(dr_ucp)::FLOAT AS v5_max_day_dr_ucp,
                       MAX(cnt)::FLOAT AS v5_max_day_cnt,
                       SUM(CASE WHEN cr_ucp >= 3 THEN 1 ELSE 0 END)::FLOAT AS v5_days_ge3_cr_ucp
                FROM dy GROUP BY 1
            ),
            mo AS (
                SELECT account_id, mo,
                       SUM(CASE WHEN dc='C' THEN amt ELSE 0.0 END) AS cr,
                       SUM(CASE WHEN dc='D' THEN amt ELSE 0.0 END) AS dr
                FROM raw GROUP BY 1, 2
            ),
            magg AS (
                SELECT account_id,
                       MAX(CASE WHEN cr >= 5000.0 THEN LEAST(cr, dr) / (cr + 1.0) ELSE 0.0 END)::FLOAT AS v5_max_mo_pt_ratio,
                       (MAX(cr) / (SUM(cr) + 1.0))::FLOAT AS v5_max_mo_cr_sh,
                       (MAX(dr) / (SUM(dr) + 1.0))::FLOAT AS v5_max_mo_dr_sh,
                       COUNT(*)::FLOAT AS v5_active_mos
                FROM mo GROUP BY 1
            ),
            qagg AS (
                SELECT account_id,
                       SUM(CASE WHEN dc='C' THEN amt ELSE 0.0 END) AS _cr,
                       SUM(CASE WHEN dc='D' THEN amt ELSE 0.0 END) AS _dr,
                       COUNT(DISTINCT CASE WHEN dc='C' THEN cp_identifier END)::FLOAT AS v5_cr_ucp,
                       COUNT(DISTINCT CASE WHEN dc='D' THEN cp_identifier END)::FLOAT AS v5_dr_ucp,
                       SUM(CASE WHEN ch IN ('NEFT','RTGS') AND dc='C' THEN amt ELSE 0.0 END) AS _neft_cr,
                       SUM(CASE WHEN ch IN ('NEFT','RTGS') AND dc='D' THEN amt ELSE 0.0 END) AS _neft_dr,
                       SUM(CASE WHEN ch='IMPS' THEN amt ELSE 0.0 END) AS _imps,
                       SUM(CASE WHEN ch IN ('ATM','CASH','CWDL') THEN amt ELSE 0.0 END) AS _cash,
                       SUM(CASE WHEN ch='UPI' THEN amt ELSE 0.0 END) AS _upi,
                       AVG(is_sys::INT)::FLOAT AS v5_sys_entry_sh,
                       AVG((st != 'SUCCESS')::INT)::FLOAT AS v5_failed_sh
                FROM raw GROUP BY 1
            )
            SELECT q.account_id,
                   q._cr::FLOAT AS _v5_cr,
                   q._dr::FLOAT AS _v5_dr,
                   d.v5_max_day_pt_amt_log, d.v5_max_day_pt_ratio, d.v5_big_pt_days_25k, d.v5_big_pt_days_10k,
                   d.v5_peak_day_cr_over_avg, d.v5_peak_day_dr_over_avg, d.v5_max_day_cr_ucp, d.v5_max_day_dr_ucp,
                   d.v5_max_day_cnt, d.v5_days_ge3_cr_ucp,
                   m.v5_max_mo_pt_ratio, m.v5_max_mo_cr_sh, m.v5_max_mo_dr_sh, m.v5_active_mos,
                   q.v5_cr_ucp, q.v5_dr_ucp,
                   ((q.v5_cr_ucp + 1.0) / (q.v5_dr_ucp + 1.0))::FLOAT AS v5_cr_over_dr_ucp,
                   ((q._neft_cr + q._neft_dr) / (q._cr + q._dr + 1.0))::FLOAT AS v5_neft_sh,
                   LN(1.0 + q._neft_cr)::FLOAT AS v5_neft_cr_log,
                   LN(1.0 + q._neft_dr)::FLOAT AS v5_neft_dr_log,
                   (LEAST(q._neft_cr, q._neft_dr) / (q._neft_cr + 1.0))::FLOAT AS v5_neft_pt_ratio,
                   (q._imps / (q._cr + q._dr + 1.0))::FLOAT AS v5_imps_sh,
                   (q._cash / (q._cr + q._dr + 1.0))::FLOAT AS v5_cash_sh,
                   (q._upi / (q._cr + q._dr + 1.0))::FLOAT AS v5_upi_sh,
                   q.v5_sys_entry_sh, q.v5_failed_sh
            FROM qagg q
            JOIN dagg d USING(account_id)
            JOIN magg m USING(account_id)
            """
        ).fetchdf()
        bank_dfs.append(bdf)
    pd.concat(bank_dfs, ignore_index=True).to_parquet(out_p, index=False)
    print(f"  [v5-1A Q{q}] D1 burst/shell/NEFT features built ({time.time()-t0:.1f}s)", flush=True)
    return out_p


def build_d3_digital_q(con, q: int, acct_map_p: str) -> Path:
    """1B: Full D3 sessions, bindings, mobile changes, UI events, network + payee_daily_payers + Q4..Q8 edges."""
    out_p = TMP / f"v5_d3_q{q}.parquet"
    net_ep = OUT / f"v5_d3_net_edges_q{q}.parquet"
    dev_ep = OUT / f"v5_d3_dev_edges_q{q}.parquet"
    need_edges = q >= 4 and (not net_ep.exists() or not dev_ep.exists())
    if out_p.exists() and not need_edges:
        return out_p

    t0 = time.time()
    d_s, d_e, _, m_ints = Q_META[q]
    ts_e = f"{d_e} 23:59:59"
    m_in = ", ".join(str(x) for x in m_ints)
    d3 = posix(D3_ROOT)

    if not out_p.exists():
        con.execute(
            f"""
            COPY (
                WITH sess AS (
                    SELECT session_id, account_id, device_id, ip_address,
                           start_ts, end_ts, geo_lat, geo_lon,
                           active_call_flag::INT AS call_f,
                           screen_share_flag::INT AS scr_f,
                           new_payee_added::INT AS npay_f,
                           EXTRACT(HOUR FROM start_ts) AS hr
                    FROM read_parquet('{d3}/devices/sessions/*.parquet')
                    WHERE start_ts BETWEEN TIMESTAMP '{d_s} 00:00:00' AND TIMESTAMP '{ts_e}'
                ),
                -- Shared device & IP fan-out within quarter
                s_dev_deg AS (
                    SELECT device_id, COUNT(DISTINCT account_id) AS d_accts
                    FROM sess WHERE device_id IS NOT NULL GROUP BY 1
                ),
                s_ip_deg AS (
                    SELECT ip_address, COUNT(DISTINCT account_id) AS ip_accts
                    FROM sess WHERE ip_address IS NOT NULL GROUP BY 1
                ),
                s_agg AS (
                    SELECT s.account_id,
                           COUNT(*)::FLOAT AS _sess_cnt,
                           LN(1.0 + COUNT(*))::FLOAT AS d3_sess_cnt_log,
                           SUM(s.call_f)::FLOAT AS d3_active_call_cnt,
                           AVG(s.call_f)::FLOAT AS d3_active_call_sh,
                           SUM(s.scr_f)::FLOAT AS d3_screen_share_cnt,
                           SUM(s.npay_f)::FLOAT AS d3_new_payee_cnt,
                           AVG(s.npay_f)::FLOAT AS d3_new_payee_sh,
                           COUNT(DISTINCT s.device_id)::FLOAT AS d3_uniq_dev_cnt,
                           COUNT(DISTINCT s.ip_address)::FLOAT AS d3_uniq_ip_cnt,
                           AVG((s.hr < 6 OR s.hr >= 22)::INT)::FLOAT AS d3_night_sess_sh,
                           LN(1.0 + AVG(GREATEST(epoch(s.end_ts) - epoch(s.start_ts), 0.0)))::FLOAT AS d3_mean_sess_dur_log,
                           COALESCE(STDDEV(s.geo_lat), 0.0)::FLOAT AS d3_geo_lat_std,
                           COALESCE(STDDEV(s.geo_lon), 0.0)::FLOAT AS d3_geo_lon_std,
                           (COALESCE(MAX(s.geo_lat) - MIN(s.geo_lat), 0.0) + COALESCE(MAX(s.geo_lon) - MIN(s.geo_lon), 0.0))::FLOAT AS d3_geo_span_deg,
                           MAX(COALESCE(dd.d_accts, 0))::FLOAT AS d3_max_dev_shared_accts,
                           SUM(CASE WHEN COALESCE(dd.d_accts, 0) >= 3 THEN 1 ELSE 0 END)::FLOAT AS d3_cnt_dev_shared_ge3,
                           MAX(COALESCE(id.ip_accts, 0))::FLOAT AS d3_max_ip_shared_accts,
                           SUM(CASE WHEN COALESCE(id.ip_accts, 0) >= 5 THEN 1 ELSE 0 END)::FLOAT AS d3_cnt_ip_shared_ge5
                    FROM sess s
                    LEFT JOIN s_dev_deg dd USING(device_id)
                    LEFT JOIN s_ip_deg id USING(ip_address)
                    GROUP BY 1
                ),
                -- Bindings up to quarter end (causal) + within quarter
                bnd_cum AS (
                    SELECT device_id, COUNT(DISTINCT customer_id) AS bcust
                    FROM read_parquet('{d3}/devices/bindings/*.parquet')
                    WHERE bind_ts <= TIMESTAMP '{ts_e}'
                    GROUP BY 1
                ),
                bnd_agg AS (
                    SELECT b.account_id,
                           SUM(CASE WHEN b.bind_ts >= TIMESTAMP '{d_s} 00:00:00' THEN 1 ELSE 0 END)::FLOAT AS d3_bind_qtr_cnt,
                           SUM(CASE WHEN b.bind_ts >= TIMESTAMP '{d_s} 00:00:00' AND b.bind_reason IN ('NEW_PHONE','MPIN_RESET_NEW_DEVICE','SIM_REBINDING') THEN 1 ELSE 0 END)::FLOAT AS d3_risky_bind_qtr_cnt,
                           SUM(CASE WHEN b.bind_ts >= TIMESTAMP '{d_s} 00:00:00' AND b.bind_reason = 'NEW_PHONE' THEN 1 ELSE 0 END)::FLOAT AS d3_new_phone_qtr,
                           SUM(CASE WHEN b.bind_ts >= TIMESTAMP '{d_s} 00:00:00' AND b.bind_reason = 'MPIN_RESET_NEW_DEVICE' THEN 1 ELSE 0 END)::FLOAT AS d3_mpin_reset_qtr,
                           SUM(CASE WHEN b.bind_ts >= TIMESTAMP '{d_s} 00:00:00' AND b.bind_reason = 'SIM_REBINDING' THEN 1 ELSE 0 END)::FLOAT AS d3_sim_rebind_qtr,
                           MAX(COALESCE(bc.bcust, 0))::FLOAT AS d3_bind_max_shared_cust
                    FROM read_parquet('{d3}/devices/bindings/*.parquet') b
                    LEFT JOIN bnd_cum bc USING(device_id)
                    WHERE b.bind_ts <= TIMESTAMP '{ts_e}'
                    GROUP BY 1
                ),
                -- Mobile number changes (mapped via customer_id)
                mob_c AS (
                    SELECT customer_id,
                           SUM(CASE WHEN change_ts >= TIMESTAMP '{d_s} 00:00:00' THEN 1 ELSE 0 END)::FLOAT AS d3_mob_chg_qtr_cnt,
                           COUNT(*)::FLOAT AS d3_mob_chg_cum_cnt
                    FROM read_parquet('{d3}/devices/*.parquet')
                    WHERE change_ts <= TIMESTAMP '{ts_e}'
                    GROUP BY 1
                ),
                -- UI interaction events (paste_flag, a11y_service_on, dwell_ms, keystroke_interval_ms)
                ev_agg AS (
                    SELECT s.account_id,
                           LN(1.0 + COUNT(*))::FLOAT AS d3_ev_cnt_log,
                           SUM(e.paste_flag::INT)::FLOAT AS d3_ev_paste_cnt,
                           SUM(e.a11y_service_on::INT)::FLOAT AS d3_ev_a11y_cnt,
                           AVG(e.dwell_ms)::FLOAT AS d3_ev_mean_dwell_ms,
                           QUANTILE_CONT(e.dwell_ms, 0.10)::FLOAT AS d3_ev_p10_dwell_ms,
                           AVG(e.keystroke_interval_ms)::FLOAT AS d3_ev_mean_key_ms,
                           AVG((e.error_code IS NOT NULL AND e.error_code != '')::INT)::FLOAT AS d3_ev_err_sh
                    FROM read_parquet('{d3}/interaction_logs/events/*.parquet') e
                    JOIN sess s USING(session_id)
                    WHERE e.event_ts BETWEEN TIMESTAMP '{d_s} 00:00:00' AND TIMESTAMP '{ts_e}'
                    GROUP BY 1
                ),
                -- Payee daily payers + D3 network (170.4M rows x 110.6M rows!)
                pdp AS (
                    SELECT payee_ref, MAX(distinct_payers)::DOUBLE AS max_dp
                    FROM read_parquet('{d3}/payees/payee_daily_payers-*.parquet')
                    WHERE date BETWEEN TIMESTAMP '{d_s} 00:00:00' AND TIMESTAMP '{ts_e}'
                    GROUP BY 1
                ),
                net_q AS (
                    SELECT account_id, payee_ref, SUM(amount)::DOUBLE AS amt
                    FROM read_parquet('{d3}/network/**/*.parquet')
                    WHERE month IN ({m_in})
                    GROUP BY 1, 2
                ),
                net_deg AS (
                    SELECT payee_ref, COUNT(*) AS pdeg FROM net_q GROUP BY 1
                ),
                net_agg AS (
                    SELECT n.account_id,
                           COUNT(*)::FLOAT AS d3_net_n_payees,
                           LN(1.0 + SUM(n.amt))::FLOAT AS d3_net_tot_amt_log,
                           MAX(COALESCE(p.max_dp, 0.0))::FLOAT AS d3_net_max_payee_dp,
                           AVG(COALESCE(p.max_dp, 0.0))::FLOAT AS d3_net_mean_payee_dp,
                           SUM(CASE WHEN COALESCE(p.max_dp, 0.0) BETWEEN 10 AND 80 THEN 1 ELSE 0 END)::FLOAT AS d3_net_mid_fanin_cnt,
                           (SUM(CASE WHEN COALESCE(p.max_dp, 0.0) BETWEEN 5 AND 100 THEN n.amt ELSE 0.0 END) / (SUM(n.amt) + 1.0))::FLOAT AS d3_net_mid_fanin_amt_sh,
                           SUM(CASE WHEN nd.pdeg BETWEEN 2 AND 15 THEN 1 ELSE 0 END)::FLOAT AS d3_net_low_deg_payee_cnt,
                           (MAX(n.amt) / (SUM(n.amt) + 1.0))::FLOAT AS d3_net_top1_payee_amt_sh
                    FROM net_q n
                    LEFT JOIN pdp p USING(payee_ref)
                    LEFT JOIN net_deg nd USING(payee_ref)
                    GROUP BY 1
                )
                SELECT am.account_id,
                       COALESCE(sa._sess_cnt, 0.0)::FLOAT AS _d3_sess_cnt,
                       COALESCE(sa.d3_sess_cnt_log, 0.0)::FLOAT AS d3_sess_cnt_log,
                       COALESCE(sa.d3_active_call_cnt, 0.0)::FLOAT AS d3_active_call_cnt,
                       COALESCE(sa.d3_active_call_sh, 0.0)::FLOAT AS d3_active_call_sh,
                       COALESCE(sa.d3_screen_share_cnt, 0.0)::FLOAT AS d3_screen_share_cnt,
                       COALESCE(sa.d3_new_payee_cnt, 0.0)::FLOAT AS d3_new_payee_cnt,
                       COALESCE(sa.d3_new_payee_sh, 0.0)::FLOAT AS d3_new_payee_sh,
                       COALESCE(sa.d3_uniq_dev_cnt, 0.0)::FLOAT AS d3_uniq_dev_cnt,
                       COALESCE(sa.d3_uniq_ip_cnt, 0.0)::FLOAT AS d3_uniq_ip_cnt,
                       (COALESCE(sa._sess_cnt, 0.0) / (COALESCE(sa.d3_uniq_dev_cnt, 0.0) + 1.0))::FLOAT AS d3_sess_per_dev,
                       COALESCE(sa.d3_night_sess_sh, 0.0)::FLOAT AS d3_night_sess_sh,
                       COALESCE(sa.d3_mean_sess_dur_log, 0.0)::FLOAT AS d3_mean_sess_dur_log,
                       COALESCE(sa.d3_geo_lat_std, 0.0)::FLOAT AS d3_geo_lat_std,
                       COALESCE(sa.d3_geo_lon_std, 0.0)::FLOAT AS d3_geo_lon_std,
                       COALESCE(sa.d3_geo_span_deg, 0.0)::FLOAT AS d3_geo_span_deg,
                       COALESCE(sa.d3_max_dev_shared_accts, 0.0)::FLOAT AS d3_max_dev_shared_accts,
                       COALESCE(sa.d3_cnt_dev_shared_ge3, 0.0)::FLOAT AS d3_cnt_dev_shared_ge3,
                       COALESCE(sa.d3_max_ip_shared_accts, 0.0)::FLOAT AS d3_max_ip_shared_accts,
                       COALESCE(sa.d3_cnt_ip_shared_ge5, 0.0)::FLOAT AS d3_cnt_ip_shared_ge5,
                       COALESCE(ba.d3_bind_qtr_cnt, 0.0)::FLOAT AS d3_bind_qtr_cnt,
                       COALESCE(ba.d3_risky_bind_qtr_cnt, 0.0)::FLOAT AS d3_risky_bind_qtr_cnt,
                       COALESCE(ba.d3_new_phone_qtr, 0.0)::FLOAT AS d3_new_phone_qtr,
                       COALESCE(ba.d3_mpin_reset_qtr, 0.0)::FLOAT AS d3_mpin_reset_qtr,
                       COALESCE(ba.d3_sim_rebind_qtr, 0.0)::FLOAT AS d3_sim_rebind_qtr,
                       COALESCE(ba.d3_bind_max_shared_cust, 0.0)::FLOAT AS d3_bind_max_shared_cust,
                       COALESCE(mc.d3_mob_chg_qtr_cnt, 0.0)::FLOAT AS d3_mob_chg_qtr_cnt,
                       COALESCE(mc.d3_mob_chg_cum_cnt, 0.0)::FLOAT AS d3_mob_chg_cum_cnt,
                       COALESCE(ea.d3_ev_cnt_log, 0.0)::FLOAT AS d3_ev_cnt_log,
                       COALESCE(ea.d3_ev_paste_cnt, 0.0)::FLOAT AS d3_ev_paste_cnt,
                       COALESCE(ea.d3_ev_a11y_cnt, 0.0)::FLOAT AS d3_ev_a11y_cnt,
                       COALESCE(ea.d3_ev_mean_dwell_ms, -1.0)::FLOAT AS d3_ev_mean_dwell_ms,
                       COALESCE(ea.d3_ev_p10_dwell_ms, -1.0)::FLOAT AS d3_ev_p10_dwell_ms,
                       COALESCE(ea.d3_ev_mean_key_ms, -1.0)::FLOAT AS d3_ev_mean_key_ms,
                       COALESCE(ea.d3_ev_err_sh, 0.0)::FLOAT AS d3_ev_err_sh,
                       COALESCE(na.d3_net_n_payees, 0.0)::FLOAT AS d3_net_n_payees,
                       COALESCE(na.d3_net_tot_amt_log, 0.0)::FLOAT AS d3_net_tot_amt_log,
                       COALESCE(na.d3_net_max_payee_dp, 0.0)::FLOAT AS d3_net_max_payee_dp,
                       COALESCE(na.d3_net_mean_payee_dp, 0.0)::FLOAT AS d3_net_mean_payee_dp,
                       COALESCE(na.d3_net_mid_fanin_cnt, 0.0)::FLOAT AS d3_net_mid_fanin_cnt,
                       COALESCE(na.d3_net_mid_fanin_amt_sh, 0.0)::FLOAT AS d3_net_mid_fanin_amt_sh,
                       COALESCE(na.d3_net_low_deg_payee_cnt, 0.0)::FLOAT AS d3_net_low_deg_payee_cnt,
                       COALESCE(na.d3_net_top1_payee_amt_sh, 0.0)::FLOAT AS d3_net_top1_payee_amt_sh
                FROM read_parquet('{acct_map_p}') am
                LEFT JOIN s_agg sa USING(account_id)
                LEFT JOIN bnd_agg ba USING(account_id)
                LEFT JOIN mob_c mc ON am.customer_id = mc.customer_id
                LEFT JOIN ev_agg ea USING(account_id)
                LEFT JOIN net_agg na USING(account_id)
            ) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

    # Compact bipartite graph edges for Q4..Q8 (for Phase 3 D3/network + shared-device + Q7->Q8 temporal propagation!)
    if q >= 4 and not net_ep.exists():
        con.execute(
            f"""
            COPY (
                WITH nq AS (
                    SELECT am.acct_idx::INT32 AS acct_idx, n.payee_ref, SUM(n.amount)::FLOAT AS amt
                    FROM read_parquet('{d3}/network/**/*.parquet') n
                    JOIN read_parquet('{acct_map_p}') am USING(account_id)
                    WHERE n.month IN ({m_in})
                    GROUP BY 1, 2
                ),
                deg AS (SELECT payee_ref, COUNT(*) AS d FROM nq GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 250)
                SELECT nq.acct_idx, hash(nq.payee_ref)::UBIGINT AS payee_h, nq.amt
                FROM nq JOIN deg USING(payee_ref)
            ) TO '{posix(net_ep)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    if q >= 4 and not dev_ep.exists():
        con.execute(
            f"""
            COPY (
                WITH sd AS (
                    SELECT DISTINCT am.acct_idx::INT32 AS acct_idx, s.device_id
                    FROM read_parquet('{d3}/devices/sessions/*.parquet') s
                    JOIN read_parquet('{acct_map_p}') am USING(account_id)
                    WHERE s.start_ts BETWEEN TIMESTAMP '{d_s} 00:00:00' AND TIMESTAMP '{ts_e}'
                      AND s.device_id IS NOT NULL
                    UNION
                    SELECT DISTINCT am.acct_idx::INT32 AS acct_idx, b.device_id
                    FROM read_parquet('{d3}/devices/bindings/*.parquet') b
                    JOIN read_parquet('{acct_map_p}') am USING(account_id)
                    WHERE b.bind_ts <= TIMESTAMP '{ts_e}' AND b.device_id IS NOT NULL
                ),
                deg AS (SELECT device_id, COUNT(*) AS d FROM sd GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 150)
                SELECT sd.acct_idx, hash(sd.device_id)::UBIGINT AS dev_h
                FROM sd JOIN deg USING(device_id)
            ) TO '{posix(dev_ep)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    print(f"  [v5-1B Q{q}] D3 digital + network + edges built ({time.time()-t0:.1f}s)", flush=True)
    return out_p


def build_raw_bank_upgrades_q(con, q: int, acct_map_p: str) -> Path:
    """1C: D2B Meridian daily_balance + D2C Unnati exact txn_time CR->DR + D2D Deccan exact post_time CR->DR."""
    out_p = TMP / f"v5_rawbanks_q{q}.parquet"
    if out_p.exists():
        return out_p
    t0 = time.time()
    d_s, d_e, _, _ = Q_META[q]
    d2b = posix(D2B_ROOT / "raw_export")
    d2c = posix(D2C_ROOT / "raw_export")
    d2d = posix(D2D_ROOT / "raw_export")

    con.execute(
        f"""
        COPY (
            WITH am_b AS (SELECT account_id, native_acct_no FROM read_parquet('{acct_map_p}') WHERE bank_id = 'BNK_39NSYXAQ6V'),
                 am_c AS (SELECT account_id, native_acct_no FROM read_parquet('{acct_map_p}') WHERE bank_id = 'BNK_3KC40AK69X'),
                 am_d AS (SELECT account_id, native_acct_no FROM read_parquet('{acct_map_p}') WHERE bank_id = 'BNK_0D317PCJEW'),
            -- D2B Meridian EOD Daily Balance Volatility & Spike-Drain
            db_seq AS (
                SELECT ab.account_id, d.balance_date, d.eod_balance::DOUBLE AS bal,
                       LAG(d.eod_balance::DOUBLE) OVER (PARTITION BY ab.account_id ORDER BY d.balance_date) AS prev_bal
                FROM read_parquet('{d2b}/daily_balance/*.parquet') d
                JOIN am_b ab ON ab.native_acct_no = CAST(d.account_number AS VARCHAR)
                WHERE d.balance_date BETWEEN DATE '{d_s}' AND DATE '{d_e}'
            ),
            db_agg AS (
                SELECT account_id,
                       (COALESCE(STDDEV(bal), 0.0) / (AVG(GREATEST(bal, 1.0)) + 100.0))::FLOAT AS d2b_dbal_cv,
                       (MAX(bal) / (MEDIAN(GREATEST(bal, 1.0)) + 100.0))::FLOAT AS d2b_dbal_peak_over_med,
                       AVG((bal < 500.0)::INT)::FLOAT AS d2b_dbal_low500_sh,
                       AVG((bal < 100.0)::INT)::FLOAT AS d2b_dbal_zero100_sh,
                       MAX(CASE WHEN prev_bal >= 5000.0 THEN GREATEST(prev_bal - bal, 0.0) / (prev_bal + 1.0) ELSE 0.0 END)::FLOAT AS d2b_dbal_max_drop_sh,
                       SUM(CASE WHEN prev_bal >= 10000.0 AND bal <= 0.15 * prev_bal THEN 1 ELSE 0 END)::FLOAT AS d2b_dbal_spike_drain_days,
                       LN(1.0 + (QUANTILE_CONT(GREATEST(bal, 0.0), 0.90) + 10.0) / (QUANTILE_CONT(GREATEST(bal, 0.0), 0.10) + 10.0))::FLOAT AS d2b_dbal_p90_over_p10_log
                FROM db_seq GROUP BY 1
            ),
            -- D2C Unnati exact second-level CR->DR turnaround
            c_tx AS (
                SELECT ac.account_id, t.amt_txn::DOUBLE AS amt, t.dr_cr AS dc,
                       (epoch(t.txn_date::TIMESTAMP)
                        + COALESCE(TRY_CAST(split_part(t.txn_time, ':', 1) AS INT), 0) * 3600
                        + COALESCE(TRY_CAST(split_part(t.txn_time, ':', 2) AS INT), 0) * 60
                        + COALESCE(TRY_CAST(split_part(t.txn_time, ':', 3) AS INT), 0))::DOUBLE AS ts_s
                FROM read_parquet('{d2c}/ledger/*.parquet') t
                JOIN am_c ac ON ac.native_acct_no = CAST(t.acct_no AS VARCHAR)
                WHERE t.txn_date BETWEEN DATE '{d_s}' AND DATE '{d_e}' AND t.dr_cr IN ('C', 'D')
            ),
            c_seq AS (
                SELECT account_id, amt, dc, ts_s,
                       LAST_VALUE(CASE WHEN dc='C' THEN ts_s END IGNORE NULLS)
                         OVER (PARTITION BY account_id ORDER BY ts_s ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_cr_s,
                       LAST_VALUE(CASE WHEN dc='C' THEN amt END IGNORE NULLS)
                         OVER (PARTITION BY account_id ORDER BY ts_s ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_cr_amt
                FROM c_tx
            ),
            c_agg AS (
                SELECT account_id,
                       MIN(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND ts_s >= prev_cr_s THEN ts_s - prev_cr_s END)::FLOAT AS d2c_true_min_gap_s,
                       QUANTILE_CONT(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND ts_s >= prev_cr_s THEN ts_s - prev_cr_s END, 0.10)::FLOAT AS d2c_true_p10_gap_s,
                       SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 900 THEN 1 ELSE 0 END)::FLOAT AS d2c_true_r15m_cnt,
                       SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 3600 THEN 1 ELSE 0 END)::FLOAT AS d2c_true_r1h_cnt,
                       SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 21600 THEN 1 ELSE 0 END)::FLOAT AS d2c_true_r6h_cnt,
                       (SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 3600 THEN amt ELSE 0.0 END)
                        / (SUM(CASE WHEN dc='D' THEN amt ELSE 0.0 END) + 1.0))::FLOAT AS d2c_true_r1h_amt_sh,
                       SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 3600
                                 AND prev_cr_amt > 0 AND ABS(amt - prev_cr_amt) / prev_cr_amt <= 0.10 THEN 1 ELSE 0 END)::FLOAT AS d2c_true_match_1h_cnt
                FROM c_seq GROUP BY 1
            ),
            -- D2D Deccan exact post_time CR->DR turnaround + sms_flag
            d_raw AS (
                SELECT ad.account_id,
                       COALESCE(TRY_STRPTIME(t.trn_dt, '%d-%m-%Y'), TRY_STRPTIME(t.trn_dt, '%d/%m/%y'), TRY_STRPTIME(t.trn_dt, '%Y-%m-%d'))::DATE AS dt,
                       COALESCE(t.post_time, 0)::INT AS pt,
                       COALESCE(t.credit_amt, 0.0)::DOUBLE AS ca,
                       COALESCE(t.debit_amt, 0.0)::DOUBLE AS da,
                       COALESCE(t.sms_flag, 1)::INT AS sms
                FROM read_parquet('{d2d}/ledger/*.parquet') t
                JOIN am_d ad ON ad.native_acct_no = CAST(t.acno AS VARCHAR)
            ),
            d_tx AS (
                SELECT account_id,
                       CASE WHEN ca > 0 THEN 'C' ELSE 'D' END AS dc,
                       GREATEST(ca, da) AS amt,
                       sms,
                       (epoch(dt::TIMESTAMP) + (pt // 10000)*3600 + ((pt // 100) % 100)*60 + (pt % 100))::DOUBLE AS ts_s
                FROM d_raw WHERE dt BETWEEN DATE '{d_s}' AND DATE '{d_e}' AND (ca > 0 OR da > 0)
            ),
            d_seq AS (
                SELECT account_id, dc, amt, sms, ts_s,
                       LAST_VALUE(CASE WHEN dc='C' THEN ts_s END IGNORE NULLS)
                         OVER (PARTITION BY account_id ORDER BY ts_s ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_cr_s
                FROM d_tx
            ),
            d_agg AS (
                SELECT account_id,
                       MIN(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND ts_s >= prev_cr_s THEN ts_s - prev_cr_s END)::FLOAT AS d2d_true_min_gap_s,
                       SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 900 THEN 1 ELSE 0 END)::FLOAT AS d2d_true_r15m_cnt,
                       SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 3600 THEN 1 ELSE 0 END)::FLOAT AS d2d_true_r1h_cnt,
                       SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 21600 THEN 1 ELSE 0 END)::FLOAT AS d2d_true_r6h_cnt,
                       (SUM(CASE WHEN dc='D' AND prev_cr_s IS NOT NULL AND (ts_s - prev_cr_s) BETWEEN 0 AND 3600 THEN amt ELSE 0.0 END)
                        / (SUM(CASE WHEN dc='D' THEN amt ELSE 0.0 END) + 1.0))::FLOAT AS d2d_true_r1h_amt_sh,
                       AVG((sms = 0)::INT)::FLOAT AS d2d_sms_off_sh
                FROM d_seq GROUP BY 1
            )
            SELECT am.account_id,
                   COALESCE(db.d2b_dbal_cv, -1.0)::FLOAT AS d2b_dbal_cv,
                   COALESCE(db.d2b_dbal_peak_over_med, -1.0)::FLOAT AS d2b_dbal_peak_over_med,
                   COALESCE(db.d2b_dbal_low500_sh, -1.0)::FLOAT AS d2b_dbal_low500_sh,
                   COALESCE(db.d2b_dbal_zero100_sh, -1.0)::FLOAT AS d2b_dbal_zero100_sh,
                   COALESCE(db.d2b_dbal_max_drop_sh, -1.0)::FLOAT AS d2b_dbal_max_drop_sh,
                   COALESCE(db.d2b_dbal_spike_drain_days, -1.0)::FLOAT AS d2b_dbal_spike_drain_days,
                   COALESCE(db.d2b_dbal_p90_over_p10_log, -1.0)::FLOAT AS d2b_dbal_p90_over_p10_log,
                   COALESCE(ca.d2c_true_min_gap_s, -1.0)::FLOAT AS d2c_true_min_gap_s,
                   COALESCE(ca.d2c_true_p10_gap_s, -1.0)::FLOAT AS d2c_true_p10_gap_s,
                   COALESCE(ca.d2c_true_r15m_cnt, 0.0)::FLOAT AS d2c_true_r15m_cnt,
                   COALESCE(ca.d2c_true_r1h_cnt, 0.0)::FLOAT AS d2c_true_r1h_cnt,
                   COALESCE(ca.d2c_true_r6h_cnt, 0.0)::FLOAT AS d2c_true_r6h_cnt,
                   COALESCE(ca.d2c_true_r1h_amt_sh, 0.0)::FLOAT AS d2c_true_r1h_amt_sh,
                   COALESCE(ca.d2c_true_match_1h_cnt, 0.0)::FLOAT AS d2c_true_match_1h_cnt,
                   COALESCE(da.d2d_true_min_gap_s, -1.0)::FLOAT AS d2d_true_min_gap_s,
                   COALESCE(da.d2d_true_r15m_cnt, 0.0)::FLOAT AS d2d_true_r15m_cnt,
                   COALESCE(da.d2d_true_r1h_cnt, 0.0)::FLOAT AS d2d_true_r1h_cnt,
                   COALESCE(da.d2d_true_r6h_cnt, 0.0)::FLOAT AS d2d_true_r6h_cnt,
                   COALESCE(da.d2d_true_r1h_amt_sh, 0.0)::FLOAT AS d2d_true_r1h_amt_sh,
                   COALESCE(da.d2d_sms_off_sh, -1.0)::FLOAT AS d2d_sms_off_sh
            FROM read_parquet('{acct_map_p}') am
            LEFT JOIN db_agg db USING(account_id)
            LEFT JOIN c_agg ca USING(account_id)
            LEFT JOIN d_agg da USING(account_id)
        ) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    print(f"  [v5-1C Q{q}] D2B daily_balance + D2C/D2D exact CR->DR built ({time.time()-t0:.1f}s)", flush=True)
    return out_p


def main():
    t0 = time.time()
    print("=== v5 PHASE 1: D3 DIGITAL + SHELL/BURST-DAY + D2B/D2C/D2D PRECISION FEATURES (Q1..Q8) ===", flush=True)
    acct_map_p = posix(V3_OUT / "acct_idx_map.parquet")
    con = make_duckdb(memory_limit="14GB", threads=8)

    static_p = build_static_account_d4(con, acct_map_p)
    for q in range(1, 9):
        build_d1_burst_shell_q(con, q)
        build_d3_digital_q(con, q, acct_map_p)
        build_raw_bank_upgrades_q(con, q, acct_map_p)
        clean_duckdb_tmp()
    con.close()

    # Merge + compute income-to-turnover & Quarter-over-Quarter Dormant-to-Active Explosion features!
    static_df = pd.read_parquet(static_p).set_index("account_id")
    all_ids = static_df.index.values
    prev_state = None
    for q in range(1, 9):
        out_q = OUT / f"v5_p1_feats_q{q}.parquet"
        d1 = pd.read_parquet(TMP / f"v5_d1_burst_q{q}.parquet").set_index("account_id").reindex(all_ids).fillna(0.0)
        d3 = pd.read_parquet(TMP / f"v5_d3_q{q}.parquet").set_index("account_id").reindex(all_ids)
        rb = pd.read_parquet(TMP / f"v5_rawbanks_q{q}.parquet").set_index("account_id").reindex(all_ids)

        cr = d1["_v5_cr"].values.astype(np.float32)
        dr = d1["_v5_dr"].values.astype(np.float32)
        ucp = d1["v5_cr_ucp"].values.astype(np.float32)
        dpt = d1["v5_max_day_pt_ratio"].values.astype(np.float32)
        scnt = d3["_d3_sess_cnt"].values.astype(np.float32)
        npay = d3["d3_net_n_payees"].values.astype(np.float32)
        inc = static_df["_decl_inc"].values.astype(np.float32)

        cur_state = {"cr": cr, "dr": dr, "ucp": ucp, "dpt": dpt, "scnt": scnt, "npay": npay}
        if not out_q.exists():
            extra = pd.DataFrame(index=all_ids)
            extra["v5_cr_over_qtr_inc"] = np.clip(cr / (inc / 4.0 + 1000.0), 0.0, 500.0).astype(np.float32)
            extra["v5_dr_over_qtr_inc"] = np.clip(dr / (inc / 4.0 + 1000.0), 0.0, 500.0).astype(np.float32)
            extra["v5_turn_over_ann_inc"] = np.clip((cr + dr) / (inc + 1000.0), 0.0, 500.0).astype(np.float32)
            # Synergies targeting high-volume shell mules!
            extra["v5_shell_score_a"] = (np.log1p(extra["v5_cr_over_qtr_inc"].values) * dpt * np.log1p(ucp)).astype(np.float32)
            extra["v5_shell_score_b"] = (d1["v5_max_mo_pt_ratio"].values * np.log1p(ucp) * (1.0 + d1["v5_neft_sh"].values)).astype(np.float32)
            extra["v5_shell_over_d4"] = (extra["v5_shell_score_a"].values / (1.0 + 2.0 * static_df["v5_d4_has_od_cc"].values + 0.5 * static_df["v5_d4_loan_appr_cnt"].values)).astype(np.float32)
            if prev_state is not None:
                extra["v5_cr_over_prev_qtr"] = np.clip(cr / (prev_state["cr"] + 5000.0), 0.0, 200.0).astype(np.float32)
                extra["v5_dr_over_prev_qtr"] = np.clip(dr / (prev_state["dr"] + 5000.0), 0.0, 200.0).astype(np.float32)
                extra["v5_ucp_over_prev_qtr"] = np.clip((ucp + 1.0) / (prev_state["ucp"] + 1.0), 0.0, 50.0).astype(np.float32)
                extra["v5_dpt_delta_prev_qtr"] = (dpt - prev_state["dpt"]).astype(np.float32)
                extra["v5_sess_over_prev_qtr"] = np.clip((scnt + 1.0) / (prev_state["scnt"] + 1.0), 0.0, 50.0).astype(np.float32)
                extra["v5_payees_over_prev_qtr"] = np.clip((npay + 1.0) / (prev_state["npay"] + 1.0), 0.0, 50.0).astype(np.float32)
            else:
                for c in ["v5_cr_over_prev_qtr", "v5_dr_over_prev_qtr", "v5_ucp_over_prev_qtr", "v5_dpt_delta_prev_qtr", "v5_sess_over_prev_qtr", "v5_payees_over_prev_qtr"]:
                    extra[c] = np.float32(0.0)

            d1_out = d1.drop(columns=["_v5_cr", "_v5_dr"]).astype(np.float32)
            d3_out = d3.drop(columns=["_d3_sess_cnt"]).astype(np.float32)
            rb_out = rb.astype(np.float32)
            st_out = static_df.drop(columns=["_decl_inc"]).astype(np.float32)

            merged = pd.concat([d1_out, st_out, d3_out, rb_out, extra], axis=1)
            merged.insert(0, "account_id", all_ids)
            merged.to_parquet(out_q, index=False)
            print(f"  [v5-1D Q{q}] Saved {out_q.name}: {merged.shape[1]-1} new v5 features", flush=True)
            del merged, extra, d1_out, d3_out, rb_out, st_out
        prev_state = cur_state
        del d1, d3, rb
        gc.collect()

    check_resources("v5_p1_end")
    print(f"=== v5 PHASE 1 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
