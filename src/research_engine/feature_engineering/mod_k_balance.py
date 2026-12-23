"""
src/research_engine/feature_engineering/mod_k_balance.py
Module K (~35 features): Full-Corpus Recovered Balance Trajectory Intelligence
using all 397,875,323 `balance_after_transaction` observations.
"""
from __future__ import annotations

from typing import List, Tuple
import duckdb
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_k_cohort(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    sql = """
    WITH seq AS (
        SELECT
            account_id,
            ts_epoch,
            amount,
            txn_type,
            balance_after_transaction AS bal,
            LAG(balance_after_transaction) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS prev_bal,
            LEAD(balance_after_transaction) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS next_bal
        FROM cohort_txns
        WHERE balance_after_transaction IS NOT NULL
    ),
    drops AS (
        SELECT
            *,
            (bal - prev_bal) AS bal_delta,
            CASE WHEN prev_bal > 0 AND bal < prev_bal THEN (prev_bal - bal) / prev_bal ELSE 0.0 END AS rel_drawdown,
            CASE WHEN txn_type = 'C' AND bal > 0 AND next_bal IS NOT NULL THEN (bal - next_bal) / bal ELSE NULL END AS post_cred_next_drop_pct
        FROM seq
    ),
    agg AS (
        SELECT
            a.account_id,
            COUNT(d.bal)::DOUBLE AS mk_bal_obs_cnt,
            COALESCE(AVG(d.bal), 0.0) AS mk_bal_mean,
            COALESCE(STDDEV_SAMP(d.bal), 0.0) AS mk_bal_std,
            COALESCE(MIN(d.bal), 0.0) AS mk_bal_min,
            COALESCE(MAX(d.bal), 0.0) AS mk_bal_max,
            COALESCE(QUANTILE_CONT(d.bal, 0.10), 0.0) AS mk_bal_p10,
            COALESCE(QUANTILE_CONT(d.bal, 0.50), 0.0) AS mk_bal_p50,
            COALESCE(QUANTILE_CONT(d.bal, 0.90), 0.0) AS mk_bal_p90,
            COALESCE(MAX(d.bal) - MIN(d.bal), 0.0) AS mk_bal_range,
            COALESCE(QUANTILE_CONT(d.bal, 0.75) - QUANTILE_CONT(d.bal, 0.25), 0.0) AS mk_bal_iqr,
            COUNT(*) FILTER (WHERE d.bal >= 0 AND d.bal < 100)::DOUBLE AS mk_near_zero_lt100_cnt,
            COUNT(*) FILTER (WHERE d.bal >= 0 AND d.bal < 500)::DOUBLE AS mk_near_zero_lt500_cnt,
            COUNT(*) FILTER (WHERE d.bal < 0)::DOUBLE AS mk_negative_bal_cnt,
            COUNT(*) FILTER (WHERE d.prev_bal IS NOT NULL AND d.prev_bal >= 10000 AND d.bal < 500)::DOUBLE AS mk_cliff_sweep_10k_to_500_cnt,
            COUNT(*) FILTER (WHERE d.prev_bal IS NOT NULL AND d.prev_bal >= 50000 AND d.bal < 1000)::DOUBLE AS mk_cliff_sweep_50k_to_1k_cnt,
            COALESCE(MAX(d.rel_drawdown), 0.0) AS mk_max_single_step_drawdown,
            COALESCE(AVG(d.rel_drawdown) FILTER (WHERE d.rel_drawdown > 0), 0.0) AS mk_mean_pos_drawdown,
            COALESCE(QUANTILE_CONT(d.rel_drawdown, 0.95) FILTER (WHERE d.rel_drawdown > 0), 0.0) AS mk_p95_drawdown,
            COALESCE(AVG(d.post_cred_next_drop_pct), 0.0) AS mk_post_cred_next_drop_mean,
            COALESCE(QUANTILE_CONT(d.post_cred_next_drop_pct, 0.90), 0.0) AS mk_post_cred_next_drop_p90,
            COUNT(*) FILTER (WHERE d.post_cred_next_drop_pct >= 0.80)::DOUBLE AS mk_post_cred_drop_ge80pct_cnt,
            COUNT(*) FILTER (WHERE d.post_cred_next_drop_pct >= 0.95)::DOUBLE AS mk_post_cred_drop_ge95pct_cnt,
            COALESCE(STDDEV_SAMP(d.bal_delta), 0.0) AS mk_bal_delta_std,
            COALESCE(MAX(ABS(d.bal_delta)), 0.0) AS mk_bal_delta_max_abs,
            COALESCE(SUM(ABS(d.amount)), 0.0) AS _tot_turnover,
            COALESCE(SUM(CASE WHEN d.bal_delta > 0 THEN 1 ELSE 0 END)::DOUBLE, 0.0) AS _up_steps,
            COALESCE(SUM(CASE WHEN d.bal_delta < 0 THEN 1 ELSE 0 END)::DOUBLE, 0.0) AS _dn_steps
        FROM target_accts a
        LEFT JOIN drops d ON a.account_id = d.account_id
        GROUP BY a.account_id
    )
    SELECT
        x.account_id,
        x.mk_bal_obs_cnt,
        x.mk_bal_mean,
        x.mk_bal_std,
        x.mk_bal_min,
        x.mk_bal_max,
        x.mk_bal_p10,
        x.mk_bal_p50,
        x.mk_bal_p90,
        x.mk_bal_range,
        x.mk_bal_iqr,
        (x.mk_bal_std / NULLIF(ABS(x.mk_bal_mean), 0.0)) AS mk_bal_cv,
        (x.mk_near_zero_lt100_cnt / NULLIF(x.mk_bal_obs_cnt, 0.0)) AS mk_near_zero_lt100_ratio,
        (x.mk_near_zero_lt500_cnt / NULLIF(x.mk_bal_obs_cnt, 0.0)) AS mk_near_zero_lt500_ratio,
        (x.mk_negative_bal_cnt / NULLIF(x.mk_bal_obs_cnt, 0.0)) AS mk_negative_bal_ratio,
        x.mk_cliff_sweep_10k_to_500_cnt,
        x.mk_cliff_sweep_50k_to_1k_cnt,
        x.mk_max_single_step_drawdown,
        x.mk_mean_pos_drawdown,
        x.mk_p95_drawdown,
        x.mk_post_cred_next_drop_mean,
        x.mk_post_cred_next_drop_p90,
        x.mk_post_cred_drop_ge80pct_cnt,
        x.mk_post_cred_drop_ge95pct_cnt,
        (x.mk_post_cred_drop_ge80pct_cnt / NULLIF(x._up_steps, 0.0)) AS mk_post_cred_drop_80pct_rate,
        x.mk_bal_delta_std,
        x.mk_bal_delta_max_abs,
        (x._tot_turnover / NULLIF(ABS(x.mk_bal_mean) + 1.0, 0.0)) AS mk_turnover_to_bal_mean_ratio,
        (x._tot_turnover / NULLIF(x.mk_bal_p50 + 1.0, 0.0)) AS mk_turnover_to_bal_p50_ratio,
        (x.mk_bal_max / NULLIF(x.mk_bal_p50 + 1.0, 0.0)) AS mk_bal_spike_to_median_ratio,
        (x._dn_steps / NULLIF(x._up_steps + x._dn_steps, 0.0)) AS mk_bal_down_step_share,
        (x.mk_bal_range / NULLIF(x._tot_turnover + 1.0, 0.0)) AS mk_bal_range_to_turnover,
        (x.mk_bal_iqr / NULLIF(ABS(x.mk_bal_p50) + 1.0, 0.0)) AS mk_bal_robust_cv,
        (x.mk_cliff_sweep_10k_to_500_cnt / NULLIF(x.mk_bal_obs_cnt, 0.0)) AS mk_cliff_sweep_10k_rate,
        (x.mk_negative_bal_cnt) AS mk_negative_bal_cnt
    FROM agg x;
    """
    df = con.execute(sql).df().fillna(0.0)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="K_Balance_Trajectory",
            formula=f"Balance trajectory SQL for {c}",
            description=f"Full-corpus balance drawdown/sweep signal: {c}",
            input_columns="balance_after_transaction,amount,txn_type,transaction_timestamp",
            source_table="data/transactions+transactions_additional",
            behavioural_pattern="balance_drain_zero_sweeps_turnover",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
