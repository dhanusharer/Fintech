"""
src/research_engine/feature_engineering/mod_a_txn_stats.py
Module A (~55 features): Signed Transaction Statistics, Percentiles, Dispersions & Rounding.
"""
from __future__ import annotations

from typing import List, Tuple
import duckdb
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_a_cohort(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    sql = """
    WITH base AS (
        SELECT
            account_id,
            amount,
            txn_type,
            counterparty_id,
            DATE_TRUNC('day', ts) AS txn_day
        FROM cohort_txns
    ),
    acct_agg AS (
        SELECT
            a.account_id,
            COUNT(*)::DOUBLE AS ma_txn_count,
            COUNT(*) FILTER (WHERE txn_type = 'C' AND amount >= 0)::DOUBLE AS ma_credit_count,
            COUNT(*) FILTER (WHERE txn_type = 'D' AND amount >= 0)::DOUBLE AS ma_debit_count,
            COUNT(*) FILTER (WHERE amount < 0)::DOUBLE AS ma_reversal_count,
            COUNT(*) FILTER (WHERE amount = 0)::DOUBLE AS ma_zero_amt_count,
            COUNT(*) FILTER (WHERE counterparty_id = 'BANK_INTEREST')::DOUBLE AS ma_bank_interest_count,

            COALESCE(SUM(amount) FILTER (WHERE txn_type = 'C' AND amount >= 0), 0.0) AS ma_credit_sum,
            COALESCE(SUM(amount) FILTER (WHERE txn_type = 'D' AND amount >= 0), 0.0) AS ma_debit_sum,
            COALESCE(SUM(ABS(amount)) FILTER (WHERE amount >= 0), 0.0) AS ma_gross_pos_vol,
            COALESCE(SUM(amount) FILTER (WHERE amount < 0), 0.0) AS ma_reversal_sum,
            COALESCE(SUM(CASE WHEN txn_type = 'C' THEN amount ELSE -amount END), 0.0) AS ma_net_flow,

            COALESCE(AVG(amount) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_mean,
            COALESCE(STDDEV_SAMP(amount) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_std,
            COALESCE(MIN(amount) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_min,
            COALESCE(MAX(amount) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_max,
            COALESCE(QUANTILE_CONT(amount, 0.10) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_p10,
            COALESCE(QUANTILE_CONT(amount, 0.25) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_p25,
            COALESCE(QUANTILE_CONT(amount, 0.50) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_p50,
            COALESCE(QUANTILE_CONT(amount, 0.75) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_p75,
            COALESCE(QUANTILE_CONT(amount, 0.90) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_p90,
            COALESCE(QUANTILE_CONT(amount, 0.95) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_p95,
            COALESCE(QUANTILE_CONT(amount, 0.99) FILTER (WHERE amount >= 0), 0.0) AS ma_amt_p99,

            COALESCE(AVG(amount) FILTER (WHERE txn_type = 'C' AND amount >= 0), 0.0) AS ma_cred_mean,
            COALESCE(STDDEV_SAMP(amount) FILTER (WHERE txn_type = 'C' AND amount >= 0), 0.0) AS ma_cred_std,
            COALESCE(QUANTILE_CONT(amount, 0.50) FILTER (WHERE txn_type = 'C' AND amount >= 0), 0.0) AS ma_cred_p50,
            COALESCE(QUANTILE_CONT(amount, 0.90) FILTER (WHERE txn_type = 'C' AND amount >= 0), 0.0) AS ma_cred_p90,
            COALESCE(MAX(amount) FILTER (WHERE txn_type = 'C' AND amount >= 0), 0.0) AS ma_cred_max,

            COALESCE(AVG(amount) FILTER (WHERE txn_type = 'D' AND amount >= 0), 0.0) AS ma_deb_mean,
            COALESCE(STDDEV_SAMP(amount) FILTER (WHERE txn_type = 'D' AND amount >= 0), 0.0) AS ma_deb_std,
            COALESCE(QUANTILE_CONT(amount, 0.50) FILTER (WHERE txn_type = 'D' AND amount >= 0), 0.0) AS ma_deb_p50,
            COALESCE(QUANTILE_CONT(amount, 0.90) FILTER (WHERE txn_type = 'D' AND amount >= 0), 0.0) AS ma_deb_p90,
            COALESCE(MAX(amount) FILTER (WHERE txn_type = 'D' AND amount >= 0), 0.0) AS ma_deb_max,

            COUNT(DISTINCT txn_day)::DOUBLE AS ma_active_days,
            COUNT(*) FILTER (WHERE amount >= 100 AND CAST(amount AS BIGINT) % 100 = 0)::DOUBLE AS ma_round_100_cnt,
            COUNT(*) FILTER (WHERE amount >= 500 AND CAST(amount AS BIGINT) % 500 = 0)::DOUBLE AS ma_round_500_cnt,
            COUNT(*) FILTER (WHERE amount >= 1000 AND CAST(amount AS BIGINT) % 1000 = 0)::DOUBLE AS ma_round_1000_cnt,
            COUNT(*) FILTER (WHERE amount >= 5000 AND CAST(amount AS BIGINT) % 5000 = 0)::DOUBLE AS ma_round_5000_cnt,
            COUNT(*) FILTER (WHERE amount >= 10000 AND CAST(amount AS BIGINT) % 10000 = 0)::DOUBLE AS ma_round_10000_cnt,
            COUNT(*) FILTER (WHERE amount >= 50000)::DOUBLE AS ma_large_50k_cnt,
            COUNT(*) FILTER (WHERE amount > 0 AND amount < 500)::DOUBLE AS ma_micro_500_cnt
        FROM target_accts a
        LEFT JOIN base b ON a.account_id = b.account_id
        GROUP BY a.account_id
    ),
    daily_agg AS (
        SELECT
            account_id,
            COALESCE(AVG(d_cnt), 0.0) AS ma_daily_cnt_mean,
            COALESCE(STDDEV_SAMP(d_cnt), 0.0) AS ma_daily_cnt_std,
            COALESCE(MAX(d_cnt), 0.0) AS ma_daily_cnt_max,
            COALESCE(AVG(d_vol), 0.0) AS ma_daily_vol_mean,
            COALESCE(STDDEV_SAMP(d_vol), 0.0) AS ma_daily_vol_std,
            COALESCE(MAX(d_vol), 0.0) AS ma_daily_vol_max
        FROM (
            SELECT account_id, txn_day, COUNT(*)::DOUBLE AS d_cnt, SUM(ABS(amount))::DOUBLE AS d_vol
            FROM base
            GROUP BY 1, 2
        ) d
        GROUP BY account_id
    )
    SELECT
        x.account_id,
        x.ma_txn_count,
        x.ma_credit_count,
        x.ma_debit_count,
        x.ma_reversal_count,
        x.ma_zero_amt_count,
        x.ma_bank_interest_count,
        x.ma_credit_sum,
        x.ma_debit_sum,
        x.ma_gross_pos_vol,
        x.ma_reversal_sum,
        x.ma_net_flow,
        x.ma_amt_mean,
        x.ma_amt_std,
        x.ma_amt_min,
        x.ma_amt_max,
        x.ma_amt_p10,
        x.ma_amt_p25,
        x.ma_amt_p50,
        x.ma_amt_p75,
        x.ma_amt_p90,
        x.ma_amt_p95,
        x.ma_amt_p99,
        (x.ma_amt_p75 - x.ma_amt_p25) AS ma_amt_iqr,
        (x.ma_amt_std / NULLIF(x.ma_amt_mean, 0.0)) AS ma_amt_cv,
        ((x.ma_amt_mean - x.ma_amt_p50) / NULLIF(x.ma_amt_std, 0.0)) AS ma_amt_skew_proxy,
        x.ma_cred_mean,
        x.ma_cred_std,
        x.ma_cred_p50,
        x.ma_cred_p90,
        x.ma_cred_max,
        x.ma_deb_mean,
        x.ma_deb_std,
        x.ma_deb_p50,
        x.ma_deb_p90,
        x.ma_deb_max,
        (x.ma_cred_max / NULLIF(x.ma_cred_mean, 0.0)) AS ma_cred_spike_ratio,
        (x.ma_deb_max / NULLIF(x.ma_deb_mean, 0.0)) AS ma_deb_spike_ratio,
        (x.ma_deb_p90 / NULLIF(x.ma_cred_p50, 0.0)) AS ma_micro_cred_large_deb_ratio,
        x.ma_active_days,
        (x.ma_credit_count / NULLIF(x.ma_txn_count, 0.0)) AS ma_credit_cnt_ratio,
        (x.ma_credit_sum / NULLIF(x.ma_gross_pos_vol, 0.0)) AS ma_credit_vol_ratio,
        (x.ma_reversal_count / NULLIF(x.ma_txn_count, 0.0)) AS ma_reversal_ratio,
        (x.ma_bank_interest_count / NULLIF(x.ma_txn_count, 0.0)) AS ma_bank_interest_ratio,
        (x.ma_round_100_cnt / NULLIF(x.ma_txn_count, 0.0)) AS ma_round_100_ratio,
        (x.ma_round_500_cnt / NULLIF(x.ma_txn_count, 0.0)) AS ma_round_500_ratio,
        (x.ma_round_1000_cnt / NULLIF(x.ma_txn_count, 0.0)) AS ma_round_1000_ratio,
        (x.ma_round_5000_cnt / NULLIF(x.ma_txn_count, 0.0)) AS ma_round_5000_ratio,
        (x.ma_round_10000_cnt / NULLIF(x.ma_txn_count, 0.0)) AS ma_round_10000_ratio,
        (x.ma_large_50k_cnt / NULLIF(x.ma_txn_count, 0.0)) AS ma_large_50k_ratio,
        (x.ma_micro_500_cnt / NULLIF(x.ma_txn_count, 0.0)) AS ma_micro_500_ratio,
        (x.ma_net_flow / NULLIF(x.ma_gross_pos_vol, 0.0)) AS ma_net_to_gross_ratio,
        COALESCE(d.ma_daily_cnt_mean, 0.0) AS ma_daily_cnt_mean,
        COALESCE(d.ma_daily_cnt_std, 0.0) AS ma_daily_cnt_std,
        COALESCE(d.ma_daily_cnt_max, 0.0) AS ma_daily_cnt_max,
        COALESCE(d.ma_daily_vol_mean, 0.0) AS ma_daily_vol_mean
    FROM acct_agg x
    LEFT JOIN daily_agg d ON x.account_id = d.account_id;
    """
    df = con.execute(sql).df().fillna(0.0)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="A_Transaction_Stats",
            formula=f"DuckDB SQL aggregation for {c}",
            description=f"Account-level signed transaction statistic: {c}",
            input_columns="amount,txn_type,transaction_timestamp,counterparty_id",
            source_table="data/transactions",
            behavioural_pattern="volume_dispersion_reversal_rounding",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
