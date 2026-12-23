"""
src/research_engine/feature_engineering/mod_b_temporal.py
Module B (~90 features): Multi-Horizon Rolling Intelligence (1d,3d,7d,14d,30d,60d,90d,180d,365d),
Dormancy Reactivation, & Goldman-Sachs Expected-Behaviour Deviation Z-Scores.
"""
from __future__ import annotations

from typing import List, Tuple
import duckdb
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec

HORIZONS = [1, 3, 7, 14, 30, 60, 90, 180, 365]


def compute_module_b_cohort(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    horizon_selects = []
    for d in HORIZONS:
        sec = d * 86400.0
        horizon_selects.append(f"""
            COUNT(*) FILTER (WHERE (cut_epoch - ts_epoch) <= {sec})::DOUBLE AS mb_{d}d_cnt,
            COALESCE(SUM(amount) FILTER (WHERE (cut_epoch - ts_epoch) <= {sec} AND txn_type='C' AND amount>=0), 0.0) AS mb_{d}d_cred_sum,
            COALESCE(SUM(amount) FILTER (WHERE (cut_epoch - ts_epoch) <= {sec} AND txn_type='D' AND amount>=0), 0.0) AS mb_{d}d_deb_sum,
            COALESCE(SUM(CASE WHEN (cut_epoch - ts_epoch) <= {sec} THEN (CASE WHEN txn_type='C' THEN amount ELSE -amount END) ELSE 0 END), 0.0) AS mb_{d}d_net,
            COALESCE(AVG(ABS(amount)) FILTER (WHERE (cut_epoch - ts_epoch) <= {sec}), 0.0) AS mb_{d}d_avg_amt,
            COALESCE(STDDEV_SAMP(ABS(amount)) FILTER (WHERE (cut_epoch - ts_epoch) <= {sec}), 0.0) AS mb_{d}d_std_amt,
            COUNT(DISTINCT DATE_TRUNC('day', ts)) FILTER (WHERE (cut_epoch - ts_epoch) <= {sec})::DOUBLE AS mb_{d}d_act_days
        """)
    h_sql = ",\n".join(horizon_selects)

    sql = f"""
    WITH tx_c AS (
        SELECT
            t.account_id,
            t.ts,
            t.ts_epoch,
            t.amount,
            t.txn_type,
            EPOCH(TRY_CAST(REPLACE(REPLACE(t.eff_cutoff, 'T', ' '), 'Z', '') AS TIMESTAMP)) AS cut_epoch
        FROM cohort_txns t
    ),
    gaps AS (
        SELECT
            account_id,
            ts_epoch - LAG(ts_epoch) OVER (PARTITION BY account_id ORDER BY ts_epoch) AS gap_sec
        FROM tx_c
    ),
    gap_agg AS (
        SELECT
            account_id,
            COALESCE(MAX(gap_sec) / 86400.0, 0.0) AS mb_max_inactivity_days,
            COUNT(*) FILTER (WHERE gap_sec >= 30*86400.0)::DOUBLE AS mb_dormant_30d_breaks,
            COUNT(*) FILTER (WHERE gap_sec >= 90*86400.0)::DOUBLE AS mb_dormant_90d_breaks
        FROM gaps
        GROUP BY account_id
    ),
    roll AS (
        SELECT
            a.account_id,
            {h_sql},
            COUNT(*)::DOUBLE AS _tot_cnt,
            COALESCE(SUM(ABS(amount)), 0.0) AS _tot_vol,
            COALESCE(AVG(ABS(amount)), 0.0) AS _hist_amt_mean,
            COALESCE(STDDEV_SAMP(ABS(amount)), 0.0) AS _hist_amt_std,
            COALESCE((MAX(cut_epoch) - MAX(ts_epoch)) / 86400.0, 9999.0) AS mb_days_since_last_txn,
            COALESCE((MAX(cut_epoch) - MAX(ts_epoch) FILTER (WHERE txn_type='C')) / 86400.0, 9999.0) AS mb_days_since_last_cred,
            COALESCE((MAX(cut_epoch) - MAX(ts_epoch) FILTER (WHERE txn_type='D')) / 86400.0, 9999.0) AS mb_days_since_last_deb,
            COALESCE((MAX(ts_epoch) - MIN(ts_epoch)) / 86400.0, 0.0) AS mb_active_span_days,
            COUNT(DISTINCT DATE_TRUNC('month', ts))::DOUBLE AS mb_active_months,
            COUNT(*) FILTER (WHERE (cut_epoch - ts_epoch) > 30*86400.0 AND (cut_epoch - ts_epoch) <= 365*86400.0)::DOUBLE AS _hist_pre30_cnt,
            COALESCE(SUM(ABS(amount)) FILTER (WHERE (cut_epoch - ts_epoch) > 30*86400.0 AND (cut_epoch - ts_epoch) <= 365*86400.0), 0.0) AS _hist_pre30_vol
        FROM target_accts a
        LEFT JOIN tx_c b ON a.account_id = b.account_id
        GROUP BY a.account_id
    )
    SELECT
        r.account_id,
        {", ".join([f"r.mb_{d}d_cnt, r.mb_{d}d_cred_sum, r.mb_{d}d_deb_sum, r.mb_{d}d_net, r.mb_{d}d_avg_amt, r.mb_{d}d_std_amt, r.mb_{d}d_act_days" for d in HORIZONS])},
        -- Growth ratios & recent concentration (12 derived)
        (r.mb_7d_cnt / NULLIF(r.mb_30d_cnt, 0.0)) AS mb_share_cnt_7d_of_30d,
        (r.mb_30d_cnt / NULLIF(r.mb_90d_cnt, 0.0)) AS mb_share_cnt_30d_of_90d,
        (r.mb_30d_cnt / NULLIF(r.mb_365d_cnt, 0.0)) AS mb_share_cnt_30d_of_365d,
        (r.mb_30d_cnt / NULLIF(r._tot_cnt, 0.0)) AS mb_share_cnt_30d_of_all,
        ((r.mb_7d_cred_sum + r.mb_7d_deb_sum) / NULLIF(r.mb_30d_cred_sum + r.mb_30d_deb_sum, 0.0)) AS mb_share_vol_7d_of_30d,
        ((r.mb_30d_cred_sum + r.mb_30d_deb_sum) / NULLIF(r.mb_365d_cred_sum + r.mb_365d_deb_sum, 0.0)) AS mb_share_vol_30d_of_365d,
        ((r.mb_30d_cred_sum + r.mb_30d_deb_sum) / NULLIF(r._tot_vol, 0.0)) AS mb_share_vol_30d_of_all,
        (r.mb_30d_cnt / NULLIF(r._hist_pre30_cnt / 11.16, 0.0)) AS mb_gs_cnt_growth_vs_baseline,
        ((r.mb_30d_cred_sum + r.mb_30d_deb_sum) / NULLIF(r._hist_pre30_vol / 11.16, 0.0)) AS mb_gs_vol_growth_vs_baseline,
        ((r.mb_30d_avg_amt - r._hist_amt_mean) / NULLIF(r._hist_amt_std, 0.0)) AS mb_gs_amt_30d_zscore,
        ((r.mb_7d_avg_amt - r._hist_amt_mean) / NULLIF(r._hist_amt_std, 0.0)) AS mb_gs_amt_7d_zscore,
        (r.mb_7d_cred_sum / NULLIF(r.mb_7d_deb_sum, 0.0)) AS mb_7d_cred_to_deb_ratio,
        -- Recency, span & dormancy features (15 features)
        r.mb_days_since_last_txn,
        r.mb_days_since_last_cred,
        r.mb_days_since_last_deb,
        (r.mb_days_since_last_deb - r.mb_days_since_last_cred) AS mb_recency_cred_deb_lag,
        r.mb_active_span_days,
        r.mb_active_months,
        (r._tot_cnt / NULLIF(r.mb_active_span_days, 0.0)) AS mb_overall_daily_freq,
        (r.mb_30d_act_days / 30.0) AS mb_30d_active_density,
        (r.mb_90d_act_days / 90.0) AS mb_90d_active_density,
        (r.mb_365d_act_days / 365.0) AS mb_365d_active_density,
        COALESCE(g.mb_max_inactivity_days, 0.0) AS mb_max_inactivity_days,
        COALESCE(g.mb_dormant_30d_breaks, 0.0) AS mb_dormant_30d_breaks,
        COALESCE(g.mb_dormant_90d_breaks, 0.0) AS mb_dormant_90d_breaks,
        ((r.mb_30d_cnt / 30.0) - (r.mb_365d_cnt / 365.0)) AS mb_rate_trend_30_vs_365,
        ((r.mb_7d_cnt / 7.0) - (r.mb_90d_cnt / 90.0)) AS mb_rate_trend_7_vs_90
    FROM roll r
    LEFT JOIN gap_agg g ON r.account_id = g.account_id;
    """
    df = con.execute(sql).df().fillna(0.0)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="B_Temporal_Intelligence",
            formula=f"Cutoff-relative window / Z-score SQL for {c}",
            description=f"Temporal horizon or behavioural shift feature: {c}",
            input_columns="transaction_timestamp,amount,txn_type,effective_cutoff_ts",
            source_table="data/transactions",
            behavioural_pattern="dormancy_change_point_rolling_shift",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
