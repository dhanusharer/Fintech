"""
src/research_engine/feature_engineering/mod_c_velocity.py
Module C (~55 features): Sub-Hour Velocity Bursts (1m,5m,15m,30m,1h,24h),
Inter-Arrival Gap Distribution, Direction Switching & Post-Dormancy Burst Intensity.
"""
from __future__ import annotations

from typing import List, Tuple
import duckdb
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_c_cohort(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    sql = """
    WITH ordered AS (
        SELECT
            account_id,
            ts_epoch,
            ABS(amount) AS abs_amt,
            txn_type,
            counterparty_id,
            ts_epoch - LAG(ts_epoch) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS iat,
            CASE WHEN txn_type <> LAG(txn_type) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) THEN 1.0 ELSE 0.0 END AS dir_switch,
            CASE WHEN (ts_epoch - LAG(ts_epoch) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id)) >= 30*86400.0 THEN 1 ELSE 0 END AS is_reawaken,
            COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 60 PRECEDING AND CURRENT ROW)::DOUBLE AS c_1m,
            COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 300 PRECEDING AND CURRENT ROW)::DOUBLE AS c_5m,
            COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 900 PRECEDING AND CURRENT ROW)::DOUBLE AS c_15m,
            COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 1800 PRECEDING AND CURRENT ROW)::DOUBLE AS c_30m,
            COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW)::DOUBLE AS c_1h,
            COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW)::DOUBLE AS c_24h,
            SUM(ABS(amount)) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 300 PRECEDING AND CURRENT ROW)::DOUBLE AS v_5m,
            SUM(ABS(amount)) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 900 PRECEDING AND CURRENT ROW)::DOUBLE AS v_15m,
            SUM(ABS(amount)) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW)::DOUBLE AS v_1h,
            SUM(ABS(amount)) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW)::DOUBLE AS v_24h,
            ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS rn,
            COUNT(*) OVER (PARTITION BY account_id) AS tot_n
        FROM cohort_txns
    ),
    post_dorm AS (
        SELECT
            o.account_id,
            COALESCE(MAX(o.c_24h) FILTER (WHERE o.is_reawaken = 1), 0.0) AS mc_reawaken_24h_burst_max,
            COALESCE(AVG(o.c_24h) FILTER (WHERE o.is_reawaken = 1), 0.0) AS mc_reawaken_24h_burst_mean,
            COALESCE(MAX(o.v_24h) FILTER (WHERE o.is_reawaken = 1), 0.0) AS mc_reawaken_24h_vol_max
        FROM ordered o
        GROUP BY o.account_id
    ),
    agg AS (
        SELECT
            a.account_id,
            COALESCE(MAX(c_1m), 0.0) AS mc_burst_1m_max,
            COALESCE(AVG(c_1m), 0.0) AS mc_burst_1m_mean,
            COALESCE(MAX(c_5m), 0.0) AS mc_burst_5m_max,
            COALESCE(AVG(c_5m), 0.0) AS mc_burst_5m_mean,
            COALESCE(MAX(c_15m), 0.0) AS mc_burst_15m_max,
            COALESCE(AVG(c_15m), 0.0) AS mc_burst_15m_mean,
            COALESCE(MAX(c_30m), 0.0) AS mc_burst_30m_max,
            COALESCE(AVG(c_30m), 0.0) AS mc_burst_30m_mean,
            COALESCE(MAX(c_1h), 0.0) AS mc_burst_1h_max,
            COALESCE(AVG(c_1h), 0.0) AS mc_burst_1h_mean,
            COALESCE(MAX(c_24h), 0.0) AS mc_burst_24h_max,
            COALESCE(AVG(c_24h), 0.0) AS mc_burst_24h_mean,
            COALESCE(STDDEV_SAMP(c_24h), 0.0) AS mc_burst_24h_std,
            COALESCE(QUANTILE_CONT(c_24h, 0.95), 0.0) AS mc_burst_24h_p95,
            COALESCE(MAX(v_5m), 0.0) AS mc_vol_5m_max,
            COALESCE(MAX(v_15m), 0.0) AS mc_vol_15m_max,
            COALESCE(MAX(v_1h), 0.0) AS mc_vol_1h_max,
            COALESCE(MAX(v_24h), 0.0) AS mc_vol_24h_max,
            COALESCE(AVG(v_1h), 0.0) AS mc_vol_1h_mean,
            COALESCE(AVG(v_24h), 0.0) AS mc_vol_24h_mean,

            COALESCE(MIN(iat) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_min,
            COALESCE(QUANTILE_CONT(iat, 0.05) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_p05,
            COALESCE(QUANTILE_CONT(iat, 0.10) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_p10,
            COALESCE(QUANTILE_CONT(iat, 0.25) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_p25,
            COALESCE(QUANTILE_CONT(iat, 0.50) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_p50,
            COALESCE(QUANTILE_CONT(iat, 0.75) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_p75,
            COALESCE(QUANTILE_CONT(iat, 0.90) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_p90,
            COALESCE(MAX(iat) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_max,
            COALESCE(AVG(iat) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_mean,
            COALESCE(STDDEV_SAMP(iat) FILTER (WHERE iat >= 0), 0.0) AS mc_iat_std,

            COALESCE(AVG(CASE WHEN iat <= 60 THEN 1.0 ELSE 0.0 END) FILTER (WHERE iat IS NOT NULL), 0.0) AS mc_gap_lt1m_ratio,
            COALESCE(AVG(CASE WHEN iat <= 300 THEN 1.0 ELSE 0.0 END) FILTER (WHERE iat IS NOT NULL), 0.0) AS mc_gap_lt5m_ratio,
            COALESCE(AVG(CASE WHEN iat <= 900 THEN 1.0 ELSE 0.0 END) FILTER (WHERE iat IS NOT NULL), 0.0) AS mc_gap_lt15m_ratio,
            COALESCE(AVG(CASE WHEN iat <= 3600 THEN 1.0 ELSE 0.0 END) FILTER (WHERE iat IS NOT NULL), 0.0) AS mc_gap_lt1h_ratio,
            COALESCE(AVG(CASE WHEN iat <= 86400 THEN 1.0 ELSE 0.0 END) FILTER (WHERE iat IS NOT NULL), 0.0) AS mc_gap_lt24h_ratio,
            COALESCE(AVG(CASE WHEN iat >= 7*86400 THEN 1.0 ELSE 0.0 END) FILTER (WHERE iat IS NOT NULL), 0.0) AS mc_gap_gt7d_ratio,
            COALESCE(AVG(CASE WHEN iat >= 30*86400 THEN 1.0 ELSE 0.0 END) FILTER (WHERE iat IS NOT NULL), 0.0) AS mc_gap_gt30d_ratio,
            COUNT(*) FILTER (WHERE iat IS NOT NULL AND iat <= 300)::DOUBLE AS mc_gap_lt5m_cnt,
            COUNT(*) FILTER (WHERE iat IS NOT NULL AND iat <= 3600)::DOUBLE AS mc_gap_lt1h_cnt,
            COALESCE(AVG(dir_switch) FILTER (WHERE rn > 1), 0.0) AS mc_dir_switch_rate,
            COUNT(*) FILTER (WHERE dir_switch = 1.0 AND iat <= 3600)::DOUBLE AS mc_rapid_switch_1h_cnt,
            COUNT(*) FILTER (WHERE dir_switch = 1.0 AND iat <= 300)::DOUBLE AS mc_rapid_switch_5m_cnt,

            COALESCE(AVG(iat) FILTER (WHERE rn <= tot_n / 2 AND iat >= 0), 0.0) AS _iat_first_half,
            COALESCE(AVG(iat) FILTER (WHERE rn > tot_n / 2 AND iat >= 0), 0.0) AS _iat_second_half,
            COALESCE(MAX(c_1h) FILTER (WHERE rn > tot_n / 2), 0.0) AS mc_second_half_1h_burst_max,
            COUNT(*) FILTER (WHERE c_1h >= 5)::DOUBLE AS mc_events_in_5tx_1h_bursts,
            COUNT(*) FILTER (WHERE c_24h >= 15)::DOUBLE AS mc_events_in_15tx_24h_bursts
        FROM target_accts a
        LEFT JOIN ordered o ON a.account_id = o.account_id
        GROUP BY a.account_id
    )
    SELECT
        x.* EXCLUDE (_iat_first_half, _iat_second_half),
        (x.mc_iat_p75 - x.mc_iat_p25) AS mc_iat_iqr,
        (x.mc_iat_std / NULLIF(x.mc_iat_mean, 0.0)) AS mc_iat_cv,
        (x._iat_first_half / NULLIF(x._iat_second_half, 0.0)) AS mc_velocity_accel_ratio,
        (x.mc_burst_1h_max / NULLIF(x.mc_burst_1h_mean, 0.0)) AS mc_burst_1h_peak_to_mean,
        (x.mc_burst_24h_max / NULLIF(x.mc_burst_24h_mean, 0.0)) AS mc_burst_24h_peak_to_mean,
        COALESCE(pd.mc_reawaken_24h_burst_max, 0.0) AS mc_reawaken_24h_burst_max,
        COALESCE(pd.mc_reawaken_24h_burst_mean, 0.0) AS mc_reawaken_24h_burst_mean,
        COALESCE(pd.mc_reawaken_24h_vol_max, 0.0) AS mc_reawaken_24h_vol_max
    FROM agg x
    LEFT JOIN post_dorm pd ON x.account_id = pd.account_id;
    """
    df = con.execute(sql).df().fillna(0.0)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="C_Velocity_Bursts",
            formula=f"DuckDB RANGE window / IAT distribution SQL for {c}",
            description=f"Velocity burst or inter-arrival timing indicator: {c}",
            input_columns="transaction_timestamp,amount,txn_type",
            source_table="data/transactions",
            behavioural_pattern="burst_velocity_dormancy_reawakening",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
