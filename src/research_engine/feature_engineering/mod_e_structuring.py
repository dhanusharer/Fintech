"""
src/research_engine/feature_engineering/mod_e_structuring.py
Module E (~45 features): Structuring Bands, Threshold Avoidance, Exact Repeat Amounts,
Benford First-Digit Deviations & Amount Entropy.
"""
from __future__ import annotations

from typing import List, Tuple
import duckdb
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_e_cohort(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    sql = """
    WITH pos_tx AS (
        SELECT
            account_id,
            amount,
            txn_type,
            CAST(ROUND(amount, 0) AS BIGINT) AS amt_int,
            CAST(SUBSTRING(CAST(CAST(FLOOR(amount) AS BIGINT) AS VARCHAR), 1, 1) AS INTEGER) AS first_digit,
            LAG(amount) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS prev_amt
        FROM cohort_txns
        WHERE amount >= 1.0 AND counterparty_id <> 'BANK_INTEREST'
    ),
    amt_freq AS (
        SELECT account_id, amt_int, COUNT(*)::DOUBLE AS cnt
        FROM pos_tx
        GROUP BY 1, 2
    ),
    ent_agg AS (
        SELECT
            account_id,
            -SUM(p * LN(p)) AS me_amt_entropy,
            MAX(cnt) AS me_mode_amt_cnt,
            COUNT(*) FILTER (WHERE cnt >= 2)::DOUBLE AS me_distinct_repeated_amts,
            SUM(cnt) FILTER (WHERE cnt >= 3)::DOUBLE AS me_txns_in_3plus_repeats,
            SUM(cnt * cnt) / NULLIF(POWER(SUM(cnt), 2), 0.0) AS me_amt_hhi
        FROM (
            SELECT account_id, amt_int, cnt, cnt / NULLIF(SUM(cnt) OVER (PARTITION BY account_id), 0.0) AS p
            FROM amt_freq
        ) t
        GROUP BY account_id
    ),
    digit_agg AS (
        SELECT
            account_id,
            COUNT(*) FILTER (WHERE first_digit BETWEEN 1 AND 9)::DOUBLE AS _n_dig,
            COUNT(*) FILTER (WHERE first_digit = 1)::DOUBLE AS _d1,
            COUNT(*) FILTER (WHERE first_digit = 2)::DOUBLE AS _d2,
            COUNT(*) FILTER (WHERE first_digit = 3)::DOUBLE AS _d3,
            COUNT(*) FILTER (WHERE first_digit = 4)::DOUBLE AS _d4,
            COUNT(*) FILTER (WHERE first_digit = 5)::DOUBLE AS _d5,
            COUNT(*) FILTER (WHERE first_digit = 6)::DOUBLE AS _d6,
            COUNT(*) FILTER (WHERE first_digit = 7)::DOUBLE AS _d7,
            COUNT(*) FILTER (WHERE first_digit = 8)::DOUBLE AS _d8,
            COUNT(*) FILTER (WHERE first_digit = 9)::DOUBLE AS _d9
        FROM pos_tx
        GROUP BY account_id
    ),
    bands AS (
        SELECT
            a.account_id,
            COUNT(p.amount)::DOUBLE AS _n_pos,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 45000 AND 49999.99)::DOUBLE AS me_band_45k_50k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 48000 AND 49999.99)::DOUBLE AS me_band_48k_50k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 49000 AND 49999.99)::DOUBLE AS me_band_49k_50k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 50000 AND 55000)::DOUBLE AS me_band_50k_55k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 9500 AND 9999.99)::DOUBLE AS me_band_9500_10k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 19000 AND 19999.99)::DOUBLE AS me_band_19k_20k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 95000 AND 99999.99)::DOUBLE AS me_band_95k_100k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 45000 AND 49999.99 AND p.txn_type='C')::DOUBLE AS me_cred_45k_50k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 45000 AND 49999.99 AND p.txn_type='D')::DOUBLE AS me_deb_45k_50k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 48000 AND 49999.99 AND p.txn_type='C')::DOUBLE AS me_cred_48k_50k_cnt,
            COUNT(*) FILTER (WHERE p.amount BETWEEN 48000 AND 49999.99 AND p.txn_type='D')::DOUBLE AS me_deb_48k_50k_cnt,
            COUNT(*) FILTER (WHERE p.amount < 1000 AND p.txn_type='C')::DOUBLE AS me_micro_cred_lt1k_cnt,
            COUNT(*) FILTER (WHERE p.amount >= 25000 AND p.txn_type='D')::DOUBLE AS me_large_deb_ge25k_cnt,
            COUNT(*) FILTER (WHERE p.prev_amt IS NOT NULL AND ABS(p.amount - p.prev_amt) <= 1.0)::DOUBLE AS me_consec_exact_amt_cnt,
            COUNT(*) FILTER (WHERE p.prev_amt IS NOT NULL AND p.prev_amt > 0 AND ABS(p.amount - p.prev_amt)/p.prev_amt <= 0.02)::DOUBLE AS me_consec_near2pct_cnt,
            COUNT(*) FILTER (WHERE p.amt_int % 1000 = 0)::DOUBLE AS me_mult_1000_cnt,
            COUNT(*) FILTER (WHERE p.amt_int % 5000 = 0)::DOUBLE AS me_mult_5000_cnt,
            COUNT(*) FILTER (WHERE p.amt_int % 100 = 99 OR p.amt_int % 1000 IN (990, 995, 999))::DOUBLE AS me_just_below_round_cnt,
            COALESCE(QUANTILE_CONT(p.amount, 0.99), 0.0) AS _p99,
            COALESCE(QUANTILE_CONT(p.amount, 0.50), 0.0) AS _p50,
            COUNT(*) FILTER (WHERE p.amount > 100000)::DOUBLE AS me_gt_100k_cnt
        FROM target_accts a
        LEFT JOIN pos_tx p ON a.account_id = p.account_id
        GROUP BY a.account_id
    )
    SELECT
        b.account_id,
        b.me_band_45k_50k_cnt,
        (b.me_band_45k_50k_cnt / NULLIF(b._n_pos, 0.0)) AS me_band_45k_50k_ratio,
        b.me_band_48k_50k_cnt,
        (b.me_band_48k_50k_cnt / NULLIF(b._n_pos, 0.0)) AS me_band_48k_50k_ratio,
        b.me_band_49k_50k_cnt,
        (b.me_band_49k_50k_cnt / NULLIF(b._n_pos, 0.0)) AS me_band_49k_50k_ratio,
        b.me_band_50k_55k_cnt,
        (b.me_band_45k_50k_cnt / NULLIF(b.me_band_45k_50k_cnt + b.me_band_50k_55k_cnt, 0.0)) AS me_avoidance_50k_cliff_ratio,
        (b.me_band_48k_50k_cnt / NULLIF(b.me_band_48k_50k_cnt + b.me_band_50k_55k_cnt, 0.0)) AS me_avoidance_48_50_cliff_ratio,
        b.me_band_9500_10k_cnt,
        (b.me_band_9500_10k_cnt / NULLIF(b._n_pos, 0.0)) AS me_band_9500_10k_ratio,
        b.me_band_19k_20k_cnt,
        b.me_band_95k_100k_cnt,
        (b.me_band_95k_100k_cnt / NULLIF(b._n_pos, 0.0)) AS me_band_95k_100k_ratio,
        b.me_cred_45k_50k_cnt,
        b.me_deb_45k_50k_cnt,
        b.me_cred_48k_50k_cnt,
        b.me_deb_48k_50k_cnt,
        b.me_micro_cred_lt1k_cnt,
        (b.me_micro_cred_lt1k_cnt / NULLIF(b._n_pos, 0.0)) AS me_micro_cred_lt1k_ratio,
        b.me_large_deb_ge25k_cnt,
        (b.me_micro_cred_lt1k_cnt * b.me_large_deb_ge25k_cnt) / NULLIF(POWER(b._n_pos, 2), 0.0) AS me_micro_cred_to_large_deb_score,
        b.me_consec_exact_amt_cnt,
        (b.me_consec_exact_amt_cnt / NULLIF(b._n_pos, 0.0)) AS me_consec_exact_amt_ratio,
        b.me_consec_near2pct_cnt,
        (b.me_consec_near2pct_cnt / NULLIF(b._n_pos, 0.0)) AS me_consec_near2pct_ratio,
        (b.me_mult_1000_cnt / NULLIF(b._n_pos, 0.0)) AS me_mult_1000_ratio,
        (b.me_mult_5000_cnt / NULLIF(b._n_pos, 0.0)) AS me_mult_5000_ratio,
        (b.me_just_below_round_cnt / NULLIF(b._n_pos, 0.0)) AS me_just_below_round_ratio,
        b.me_gt_100k_cnt,
        (b.me_gt_100k_cnt / NULLIF(b._n_pos, 0.0)) AS me_gt_100k_ratio,
        (b._p99 / NULLIF(b._p50, 0.0)) AS me_tail_p99_to_p50_ratio,
        COALESCE(e.me_amt_entropy, 0.0) AS me_amt_entropy,
        COALESCE(e.me_mode_amt_cnt, 0.0) AS me_mode_amt_cnt,
        COALESCE(e.me_mode_amt_cnt / NULLIF(b._n_pos, 0.0), 0.0) AS me_mode_amt_share,
        COALESCE(e.me_distinct_repeated_amts, 0.0) AS me_distinct_repeated_amts,
        COALESCE(e.me_txns_in_3plus_repeats, 0.0) AS me_txns_in_3plus_repeats,
        COALESCE(e.me_txns_in_3plus_repeats / NULLIF(b._n_pos, 0.0), 0.0) AS me_txns_in_3plus_repeats_ratio,
        COALESCE(e.me_amt_hhi, 0.0) AS me_amt_hhi,
        -- Benford deviation diagnostics (computed only when n_dig >= 30; else 0.0)
        CASE WHEN COALESCE(d._n_dig, 0) >= 30 THEN COALESCE(d._d1 / NULLIF(d._n_dig, 0.0) - 0.30103, 0.0) ELSE 0.0 END AS me_benford_d1_dev,
        CASE WHEN COALESCE(d._n_dig, 0) >= 30 THEN COALESCE(d._d4 / NULLIF(d._n_dig, 0.0) - 0.09691, 0.0) ELSE 0.0 END AS me_benford_d4_dev,
        CASE WHEN COALESCE(d._n_dig, 0) >= 30 THEN COALESCE(d._d9 / NULLIF(d._n_dig, 0.0) - 0.04576, 0.0) ELSE 0.0 END AS me_benford_d9_dev,
        CASE WHEN COALESCE(d._n_dig, 0) >= 30 THEN COALESCE(
            ABS(d._d1/d._n_dig - 0.30103) + ABS(d._d2/d._n_dig - 0.17609) + ABS(d._d3/d._n_dig - 0.12494) +
            ABS(d._d4/d._n_dig - 0.09691) + ABS(d._d5/d._n_dig - 0.07918) + ABS(d._d6/d._n_dig - 0.06695) +
            ABS(d._d7/d._n_dig - 0.05799) + ABS(d._d8/d._n_dig - 0.05115) + ABS(d._d9/d._n_dig - 0.04576), 0.0) ELSE 0.0 END AS me_benford_l1_mad,
        CASE WHEN COALESCE(d._n_dig, 0) >= 30 THEN (d._d4 + d._d9) / NULLIF(d._n_dig, 0.0) ELSE 0.0 END AS me_benford_d4_d9_structuring_mass,
        CASE WHEN COALESCE(d._n_dig, 0) >= 30 THEN 1.0 ELSE 0.0 END AS me_benford_valid_sample_flag
    FROM bands b
    LEFT JOIN ent_agg e ON b.account_id = e.account_id
    LEFT JOIN digit_agg d ON b.account_id = d.account_id;
    """
    df = con.execute(sql).df().fillna(0.0)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="E_Structuring_Anomalies",
            formula=f"Structuring band / Benford / Entropy SQL for {c}",
            description=f"Experimental threshold band or amount-heaping indicator: {c}",
            input_columns="amount,txn_type",
            source_table="data/transactions",
            behavioural_pattern="structuring_threshold_avoidance_heaping",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
