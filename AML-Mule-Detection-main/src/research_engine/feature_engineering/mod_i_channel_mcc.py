"""
src/research_engine/feature_engineering/mod_i_channel_mcc.py
Module I (~40 features): Channel, MCC, Mnemonic Code, Part-Transaction-Type & Sub-Type Intelligence
leveraging the full 397.88M-row joined transactions_additional sidecar attributes.
"""
from __future__ import annotations

from typing import List, Tuple
import duckdb
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_i_cohort(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    sql = """
    WITH tx AS (
        SELECT
            account_id,
            ABS(amount) AS abs_amt,
            txn_type,
            COALESCE(channel, 'UNK') AS channel,
            COALESCE(CAST(mcc_code AS VARCHAR), 'UNK') AS mcc_code,
            COALESCE(mnemonic_code, 'UNK') AS mnemonic_code,
            COALESCE(part_transaction_type, 'UNK') AS part_type,
            COALESCE(transaction_sub_type, 'UNK') AS sub_type,
            atm_deposit_channel_code,
            ts_epoch,
            LAG(channel) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS prev_ch,
            LAG(mcc_code) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS prev_mcc
        FROM cohort_txns
    ),
    ch_freq AS (
        SELECT account_id, channel, COUNT(*)::DOUBLE AS cnt, SUM(abs_amt) AS vol
        FROM tx GROUP BY 1, 2
    ),
    ch_stats AS (
        SELECT
            account_id,
            COUNT(*)::DOUBLE AS mi_ch_nuniq,
            -SUM(p * LN(p)) AS mi_ch_entropy,
            MAX(p) AS mi_ch_top1_share,
            SUM(p * p) AS mi_ch_hhi,
            MAX(v_p) AS mi_ch_vol_top1_share
        FROM (
            SELECT
                account_id, channel,
                cnt / NULLIF(SUM(cnt) OVER (PARTITION BY account_id), 0.0) AS p,
                vol / NULLIF(SUM(vol) OVER (PARTITION BY account_id), 0.0) AS v_p
            FROM ch_freq
        ) s
        GROUP BY account_id
    ),
    mcc_freq AS (
        SELECT account_id, mcc_code, COUNT(*)::DOUBLE AS cnt
        FROM tx GROUP BY 1, 2
    ),
    mcc_stats AS (
        SELECT
            account_id,
            COUNT(*)::DOUBLE AS mi_mcc_nuniq,
            -SUM(p * LN(p)) AS mi_mcc_entropy,
            MAX(p) AS mi_mcc_top1_share,
            SUM(p * p) AS mi_mcc_hhi
        FROM (
            SELECT account_id, cnt / NULLIF(SUM(cnt) OVER (PARTITION BY account_id), 0.0) AS p FROM mcc_freq
        ) s
        GROUP BY account_id
    ),
    mne_freq AS (
        SELECT account_id, mnemonic_code, COUNT(*)::DOUBLE AS cnt
        FROM tx GROUP BY 1, 2
    ),
    mne_stats AS (
        SELECT
            account_id,
            COUNT(*)::DOUBLE AS mi_mnemonic_nuniq,
            -SUM(p * LN(p)) AS mi_mnemonic_entropy,
            MAX(p) AS mi_mnemonic_top1_share
        FROM (
            SELECT account_id, cnt / NULLIF(SUM(cnt) OVER (PARTITION BY account_id), 0.0) AS p FROM mne_freq
        ) s
        GROUP BY account_id
    ),
    agg AS (
        SELECT
            a.account_id,
            COUNT(t.abs_amt)::DOUBLE AS _n,
            COUNT(*) FILTER (WHERE t.channel IN ('UPC','UPD','UPI'))::DOUBLE AS _upi_cnt,
            COUNT(*) FILTER (WHERE t.channel IN ('IPM','IMPS'))::DOUBLE AS _imps_cnt,
            COUNT(*) FILTER (WHERE t.channel IN ('NTD','NEFT','FTD'))::DOUBLE AS _neft_cnt,
            COUNT(*) FILTER (WHERE t.channel IN ('ATW','ATM','CSD','PCA'))::DOUBLE AS _atm_cash_cnt,
            COUNT(*) FILTER (WHERE t.channel = 'CHQ')::DOUBLE AS _chq_cnt,
            COUNT(*) FILTER (WHERE t.part_type = 'CI')::DOUBLE AS _part_ci_cnt,
            COUNT(*) FILTER (WHERE t.part_type = 'BI')::DOUBLE AS _part_bi_cnt,
            COUNT(*) FILTER (WHERE t.sub_type = 'CASH')::DOUBLE AS _sub_cash_cnt,
            COUNT(*) FILTER (WHERE t.sub_type = 'CLEARING')::DOUBLE AS _sub_clear_cnt,
            COUNT(*) FILTER (WHERE t.atm_deposit_channel_code IS NOT NULL)::DOUBLE AS mi_atm_dep_code_cnt,
            COUNT(DISTINCT t.atm_deposit_channel_code)::DOUBLE AS mi_atm_dep_code_nuniq,
            COUNT(DISTINCT t.sub_type)::DOUBLE AS mi_sub_type_nuniq,
            COUNT(DISTINCT t.part_type)::DOUBLE AS mi_part_type_nuniq,
            COALESCE(AVG(CASE WHEN t.prev_ch IS NOT NULL AND t.channel <> t.prev_ch THEN 1.0 ELSE 0.0 END), 0.0) AS mi_ch_switch_rate,
            COALESCE(AVG(CASE WHEN t.prev_mcc IS NOT NULL AND t.mcc_code <> t.prev_mcc THEN 1.0 ELSE 0.0 END), 0.0) AS mi_mcc_switch_rate,
            COUNT(*) FILTER (WHERE t.txn_type='C' AND t.channel IN ('UPC','UPD','IPM'))::DOUBLE AS _cred_fast_cnt,
            COUNT(*) FILTER (WHERE t.txn_type='D' AND t.channel IN ('ATW','ATM','IPM','UPC','UPD'))::DOUBLE AS _deb_fast_cnt,
            COALESCE(SUM(t.abs_amt) FILTER (WHERE t.channel IN ('UPC','UPD','IPM')), 0.0) AS _fast_vol,
            COALESCE(SUM(t.abs_amt), 0.0) AS _tot_vol,
            COALESCE(STDDEV_SAMP(t.abs_amt), 0.0) AS _amt_std,
            COALESCE(AVG(t.abs_amt), 0.0) AS _amt_mean,
            COALESCE(MAX(t.abs_amt), 0.0) AS _amt_max
        FROM target_accts a
        LEFT JOIN tx t ON a.account_id = t.account_id
        GROUP BY a.account_id
    )
    SELECT
        x.account_id,
        COALESCE(c.mi_ch_nuniq, 0.0) AS mi_ch_nuniq,
        COALESCE(c.mi_ch_entropy, 0.0) AS mi_ch_entropy,
        COALESCE(c.mi_ch_top1_share, 0.0) AS mi_ch_top1_share,
        COALESCE(c.mi_ch_hhi, 0.0) AS mi_ch_hhi,
        COALESCE(c.mi_ch_vol_top1_share, 0.0) AS mi_ch_vol_top1_share,
        COALESCE(m.mi_mcc_nuniq, 0.0) AS mi_mcc_nuniq,
        COALESCE(m.mi_mcc_entropy, 0.0) AS mi_mcc_entropy,
        COALESCE(m.mi_mcc_top1_share, 0.0) AS mi_mcc_top1_share,
        COALESCE(m.mi_mcc_hhi, 0.0) AS mi_mcc_hhi,
        COALESCE(n.mi_mnemonic_nuniq, 0.0) AS mi_mnemonic_nuniq,
        COALESCE(n.mi_mnemonic_entropy, 0.0) AS mi_mnemonic_entropy,
        COALESCE(n.mi_mnemonic_top1_share, 0.0) AS mi_mnemonic_top1_share,
        x.mi_atm_dep_code_cnt,
        x.mi_atm_dep_code_nuniq,
        x.mi_sub_type_nuniq,
        x.mi_part_type_nuniq,
        x.mi_ch_switch_rate,
        x.mi_mcc_switch_rate,
        (x._upi_cnt / NULLIF(x._n, 0.0)) AS mi_upi_ratio,
        (x._imps_cnt / NULLIF(x._n, 0.0)) AS mi_imps_ratio,
        (x._neft_cnt / NULLIF(x._n, 0.0)) AS mi_neft_ratio,
        (x._atm_cash_cnt / NULLIF(x._n, 0.0)) AS mi_atm_cash_ratio,
        (x._chq_cnt / NULLIF(x._n, 0.0)) AS mi_chq_ratio,
        (x._part_ci_cnt / NULLIF(x._n, 0.0)) AS mi_part_ci_ratio,
        (x._part_bi_cnt / NULLIF(x._n, 0.0)) AS mi_part_bi_ratio,
        (x._sub_cash_cnt / NULLIF(x._n, 0.0)) AS mi_sub_cash_ratio,
        (x._sub_clear_cnt / NULLIF(x._n, 0.0)) AS mi_sub_clearing_ratio,
        (x.mi_atm_dep_code_cnt / NULLIF(x._n, 0.0)) AS mi_atm_dep_ratio,
        (x._cred_fast_cnt / NULLIF(x._n, 0.0)) AS mi_cred_instant_ch_ratio,
        (x._deb_fast_cnt / NULLIF(x._n, 0.0)) AS mi_deb_instant_ch_ratio,
        (x._fast_vol / NULLIF(x._tot_vol, 0.0)) AS mi_instant_ch_vol_share,
        ((x._cred_fast_cnt - x._deb_fast_cnt) / NULLIF(x._cred_fast_cnt + x._deb_fast_cnt, 0.0)) AS mi_cross_ch_in_out_asym,
        (COALESCE(c.mi_ch_nuniq, 0.0) / NULLIF(SQRT(x._n), 0.0)) AS mi_ch_norm_diversity,
        (COALESCE(m.mi_mcc_nuniq, 0.0) / NULLIF(SQRT(x._n), 0.0)) AS mi_mcc_norm_diversity,
        (COALESCE(n.mi_mnemonic_nuniq, 0.0) / NULLIF(SQRT(x._n), 0.0)) AS mi_mnemonic_norm_diversity,
        ((x._amt_max - x._amt_mean) / NULLIF(x._amt_std, 0.0)) AS mi_max_amt_zscore,
        (x._upi_cnt * x._atm_cash_cnt / NULLIF(POWER(x._n, 2), 0.0)) AS mi_upi_to_cash_interaction,
        (x._imps_cnt * x._upi_cnt / NULLIF(POWER(x._n, 2), 0.0)) AS mi_upi_imps_co_usage,
        (x.mi_ch_switch_rate * COALESCE(c.mi_ch_entropy, 0.0)) AS mi_ch_churn_intensity,
        (x.mi_mcc_switch_rate * COALESCE(m.mi_mcc_entropy, 0.0)) AS mi_mcc_churn_intensity
    FROM agg x
    LEFT JOIN ch_stats c ON x.account_id = c.account_id
    LEFT JOIN mcc_stats m ON x.account_id = m.account_id
    LEFT JOIN mne_stats n ON x.account_id = n.account_id;
    """
    df = con.execute(sql).df().fillna(0.0)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="I_Channel_MCC_Mnemonic",
            formula=f"Joined channel/MCC/mnemonic SQL for {c}",
            description=f"Channel switching, MCC anomaly, or payment-rail signal: {c}",
            input_columns="channel,mcc_code,mnemonic_code,part_transaction_type,transaction_sub_type,atm_deposit_channel_code",
            source_table="data/transactions+transactions_additional",
            behavioural_pattern="channel_switching_mcc_anomaly",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
