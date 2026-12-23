"""
src/research_engine/feature_engineering/mod_f_counterparty.py
Module F (~55 features): Counterparty Intelligence (Senders, Receivers, Entropy, Gini, HHI,
Top-K concentration, Bidirectionality, Identity Taxonomy Ratios, & Shared Counterparty Degree).
Operates directly over verified data/graph_v1/ (Protocol A) or cohort_txns (Protocol B).
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import duckdb
import numpy as np
import pandas as pd

from src.research_engine.config import DUCKDB_MEMORY_LIMIT, DUCKDB_THREADS, DUCKDB_TMP_DIR, GRAPH_V1_DIR, clean_duckdb_tmp
from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_f_from_graph_v1(account_filter_parquet: Optional[str] = None) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    clean_duckdb_tmp()
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
        con.execute(f"SET threads={DUCKDB_THREADS};")
        con.execute(f"SET temp_directory='{DUCKDB_TMP_DIR.as_posix()}';")

        edges_p = (GRAPH_V1_DIR / "edges.parquet").as_posix()
        cps_p = (GRAPH_V1_DIR / "counterparties.parquet").as_posix()
        scope_cte = (
            f"SELECT DISTINCT account_id FROM read_parquet('{account_filter_parquet}')"
            if account_filter_parquet
            else f"SELECT DISTINCT account_id FROM read_parquet('data/accounts.parquet')"
        )

        sql = f"""
        WITH accts AS ({scope_cte}),
        e_joined AS (
            SELECT
                e.account_id,
                e.counterparty_id,
                e.txn_type,
                e.resolution_status,
                e.gross_txn_count::DOUBLE AS cnt,
                e.gross_amount::DOUBLE AS vol,
                e.negative_txn_count::DOUBLE AS neg_cnt,
                EPOCH(TRY_CAST(e.first_ts AS TIMESTAMP)) AS first_ep,
                EPOCH(TRY_CAST(e.last_ts AS TIMESTAMP)) AS last_ep,
                COALESCE(c.linked_account_count, 1)::DOUBLE AS cp_linked_accts
            FROM read_parquet('{edges_p}') e
            INNER JOIN accts a ON e.account_id = a.account_id
            LEFT JOIN read_parquet('{cps_p}') c ON e.counterparty_id = c.counterparty_id
        ),
        cp_tot AS (
            SELECT
                account_id,
                counterparty_id,
                MAX(resolution_status) AS resolution_status,
                MAX(cp_linked_accts) AS cp_linked_accts,
                SUM(cnt) AS cp_cnt,
                SUM(vol) AS cp_vol,
                SUM(CASE WHEN txn_type='C' THEN vol ELSE 0.0 END) AS cp_in_vol,
                SUM(CASE WHEN txn_type='D' THEN vol ELSE 0.0 END) AS cp_out_vol,
                SUM(CASE WHEN txn_type='C' THEN 1 ELSE 0 END) AS has_in,
                SUM(CASE WHEN txn_type='D' THEN 1 ELSE 0 END) AS has_out,
                MIN(first_ep) AS cp_first_ep,
                MAX(last_ep) AS cp_last_ep
            FROM e_joined
            GROUP BY 1, 2
        ),
        cp_ranked AS (
            SELECT
                *,
                cp_vol / NULLIF(SUM(cp_vol) OVER (PARTITION BY account_id), 0.0) AS vol_share,
                cp_cnt / NULLIF(SUM(cp_cnt) OVER (PARTITION BY account_id), 0.0) AS cnt_share,
                ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY cp_vol DESC, counterparty_id) AS vol_rn,
                ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY cp_cnt DESC, counterparty_id) AS cnt_rn,
                COUNT(*) OVER (PARTITION BY account_id)::DOUBLE AS n_cps
            FROM cp_tot
        ),
        gini_parts AS (
            SELECT
                account_id,
                MAX(n_cps) AS mf_cp_total_nuniq,
                SUM(vol_share * vol_share) AS mf_cp_vol_hhi,
                SUM(cnt_share * cnt_share) AS mf_cp_cnt_hhi,
                -SUM(CASE WHEN vol_share > 0 THEN vol_share * LN(vol_share) ELSE 0.0 END) AS mf_cp_vol_entropy,
                -SUM(CASE WHEN cnt_share > 0 THEN cnt_share * LN(cnt_share) ELSE 0.0 END) AS mf_cp_cnt_entropy,
                COALESCE(MAX(CASE WHEN vol_rn = 1 THEN vol_share ELSE 0.0 END), 0.0) AS mf_cp_top1_vol_share,
                COALESCE(SUM(CASE WHEN vol_rn <= 3 THEN vol_share ELSE 0.0 END), 0.0) AS mf_cp_top3_vol_share,
                COALESCE(SUM(CASE WHEN vol_rn <= 5 THEN vol_share ELSE 0.0 END), 0.0) AS mf_cp_top5_vol_share,
                COALESCE(SUM(CASE WHEN vol_rn <= 10 THEN vol_share ELSE 0.0 END), 0.0) AS mf_cp_top10_vol_share,
                COALESCE(MAX(CASE WHEN cnt_rn = 1 THEN cnt_share ELSE 0.0 END), 0.0) AS mf_cp_top1_cnt_share,
                COALESCE(SUM(CASE WHEN cnt_rn <= 3 THEN cnt_share ELSE 0.0 END), 0.0) AS mf_cp_top3_cnt_share,
                COALESCE(SUM(CASE WHEN cnt_rn <= 5 THEN cnt_share ELSE 0.0 END), 0.0) AS mf_cp_top5_cnt_share,
                -- Gini over ascending sorted shares via rank (N - vol_rn + 1 is ascending index)
                1.0 + (1.0 / NULLIF(MAX(n_cps), 0.0)) - (2.0 * SUM((n_cps - vol_rn + 1) * vol_share) / NULLIF(MAX(n_cps), 0.0)) AS _gini_raw,
                COUNT(*) FILTER (WHERE has_in > 0)::DOUBLE AS mf_unique_senders,
                COUNT(*) FILTER (WHERE has_out > 0)::DOUBLE AS mf_unique_receivers,
                COUNT(*) FILTER (WHERE has_in > 0 AND has_out > 0)::DOUBLE AS mf_bidirectional_cps,
                COUNT(*) FILTER (WHERE cp_cnt = 1)::DOUBLE AS mf_single_txn_cps,
                COUNT(*) FILTER (WHERE cp_cnt >= 5)::DOUBLE AS mf_repeat5_cps,
                COUNT(*) FILTER (WHERE resolution_status = 'VERIFIED_INTERNAL_ACCOUNT')::DOUBLE AS mf_cp_internal_verified_cnt,
                COUNT(*) FILTER (WHERE resolution_status = 'UNRESOLVED_INTERNAL_LOOKING')::DOUBLE AS mf_cp_internal_unresolved_cnt,
                COUNT(*) FILTER (WHERE resolution_status = 'DOMESTIC_EXTERNAL_COUNTERPARTY')::DOUBLE AS mf_cp_domestic_ext_cnt,
                COUNT(*) FILTER (WHERE resolution_status = 'FOREIGN_COUNTERPARTY')::DOUBLE AS mf_cp_foreign_cnt,
                COALESCE(SUM(cp_vol) FILTER (WHERE resolution_status = 'VERIFIED_INTERNAL_ACCOUNT'), 0.0) AS _internal_vol,
                COALESCE(SUM(cp_vol) FILTER (WHERE resolution_status = 'FOREIGN_COUNTERPARTY'), 0.0) AS _foreign_vol,
                COALESCE(SUM(cp_vol), 0.0) AS _all_cp_vol,
                COALESCE(AVG(cp_linked_accts), 0.0) AS mf_cp_shared_acct_deg_mean,
                COALESCE(MAX(cp_linked_accts), 0.0) AS mf_cp_shared_acct_deg_max,
                COALESCE(QUANTILE_CONT(cp_linked_accts, 0.90), 0.0) AS mf_cp_shared_acct_deg_p90,
                COUNT(*) FILTER (WHERE cp_linked_accts >= 2)::DOUBLE AS mf_cp_shared_ge2_cnt,
                COUNT(*) FILTER (WHERE cp_linked_accts >= 10)::DOUBLE AS mf_cp_shared_ge10_cnt,
                COUNT(*) FILTER (WHERE cp_linked_accts >= 50)::DOUBLE AS mf_cp_shared_ge50_cnt,
                COALESCE(AVG((cp_last_ep - cp_first_ep) / 86400.0), 0.0) AS mf_cp_rel_span_mean_days,
                COALESCE(MAX((cp_last_ep - cp_first_ep) / 86400.0), 0.0) AS mf_cp_rel_span_max_days,
                COUNT(*) FILTER (WHERE (cp_last_ep - cp_first_ep) <= 86400.0)::DOUBLE AS mf_cp_one_day_rel_cnt,
                COALESCE(STDDEV_SAMP(cp_vol), 0.0) AS mf_cp_vol_std,
                COALESCE(AVG(cp_vol), 0.0) AS mf_cp_vol_mean,
                COALESCE(MAX(cp_vol), 0.0) AS mf_cp_vol_max,
                COALESCE(AVG(cp_cnt), 0.0) AS mf_cp_cnt_mean,
                COALESCE(MAX(cp_cnt), 0.0) AS mf_cp_cnt_max,
                COALESCE(SUM(cp_in_vol) FILTER (WHERE has_in > 0 AND has_out > 0), 0.0) AS _bidir_in_vol,
                COALESCE(SUM(cp_out_vol) FILTER (WHERE has_in > 0 AND has_out > 0), 0.0) AS _bidir_out_vol
            FROM cp_ranked
            GROUP BY account_id
        )
        SELECT
            a.account_id,
            COALESCE(g.mf_cp_total_nuniq, 0.0) AS mf_cp_total_nuniq,
            COALESCE(g.mf_unique_senders, 0.0) AS mf_unique_senders,
            COALESCE(g.mf_unique_receivers, 0.0) AS mf_unique_receivers,
            COALESCE(g.mf_unique_senders / NULLIF(g.mf_unique_receivers, 0.0), 0.0) AS mf_sender_to_receiver_ratio,
            COALESCE(g.mf_bidirectional_cps, 0.0) AS mf_bidirectional_cps,
            COALESCE(g.mf_bidirectional_cps / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_bidirectional_cp_ratio,
            COALESCE(g.mf_cp_vol_hhi, 0.0) AS mf_cp_vol_hhi,
            COALESCE(g.mf_cp_cnt_hhi, 0.0) AS mf_cp_cnt_hhi,
            COALESCE(g.mf_cp_vol_entropy, 0.0) AS mf_cp_vol_entropy,
            COALESCE(g.mf_cp_cnt_entropy, 0.0) AS mf_cp_cnt_entropy,
            COALESCE(g.mf_cp_vol_entropy / NULLIF(LN(GREATEST(g.mf_cp_total_nuniq, 2.0)), 0.0), 0.0) AS mf_cp_vol_norm_entropy,
            COALESCE(GREATEST(0.0, LEAST(1.0, g._gini_raw)), 0.0) AS mf_cp_vol_gini,
            COALESCE(g.mf_cp_top1_vol_share, 0.0) AS mf_cp_top1_vol_share,
            COALESCE(g.mf_cp_top3_vol_share, 0.0) AS mf_cp_top3_vol_share,
            COALESCE(g.mf_cp_top5_vol_share, 0.0) AS mf_cp_top5_vol_share,
            COALESCE(g.mf_cp_top10_vol_share, 0.0) AS mf_cp_top10_vol_share,
            COALESCE(g.mf_cp_top1_cnt_share, 0.0) AS mf_cp_top1_cnt_share,
            COALESCE(g.mf_cp_top3_cnt_share, 0.0) AS mf_cp_top3_cnt_share,
            COALESCE(g.mf_cp_top5_cnt_share, 0.0) AS mf_cp_top5_cnt_share,
            COALESCE(g.mf_single_txn_cps, 0.0) AS mf_single_txn_cps,
            COALESCE(g.mf_single_txn_cps / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_single_txn_cp_ratio,
            COALESCE(g.mf_repeat5_cps, 0.0) AS mf_repeat5_cps,
            COALESCE(g.mf_repeat5_cps / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_repeat5_cp_ratio,
            COALESCE(g.mf_cp_internal_verified_cnt, 0.0) AS mf_cp_internal_verified_cnt,
            COALESCE(g.mf_cp_internal_unresolved_cnt, 0.0) AS mf_cp_internal_unresolved_cnt,
            COALESCE(g.mf_cp_domestic_ext_cnt, 0.0) AS mf_cp_domestic_ext_cnt,
            COALESCE(g.mf_cp_foreign_cnt, 0.0) AS mf_cp_foreign_cnt,
            COALESCE(g.mf_cp_internal_verified_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_internal_ratio,
            COALESCE(g.mf_cp_internal_unresolved_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_unresolved_ratio,
            COALESCE(g.mf_cp_foreign_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_foreign_ratio,
            COALESCE(g._internal_vol / NULLIF(g._all_cp_vol, 0.0), 0.0) AS mf_cp_internal_vol_share,
            COALESCE(g._foreign_vol / NULLIF(g._all_cp_vol, 0.0), 0.0) AS mf_cp_foreign_vol_share,
            COALESCE(g.mf_cp_shared_acct_deg_mean, 0.0) AS mf_cp_shared_acct_deg_mean,
            COALESCE(g.mf_cp_shared_acct_deg_max, 0.0) AS mf_cp_shared_acct_deg_max,
            COALESCE(g.mf_cp_shared_acct_deg_p90, 0.0) AS mf_cp_shared_acct_deg_p90,
            COALESCE(g.mf_cp_shared_ge2_cnt, 0.0) AS mf_cp_shared_ge2_cnt,
            COALESCE(g.mf_cp_shared_ge10_cnt, 0.0) AS mf_cp_shared_ge10_cnt,
            COALESCE(g.mf_cp_shared_ge50_cnt, 0.0) AS mf_cp_shared_ge50_cnt,
            COALESCE(g.mf_cp_shared_ge2_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_shared_ge2_ratio,
            COALESCE(g.mf_cp_shared_ge10_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_shared_ge10_ratio,
            COALESCE(g.mf_cp_rel_span_mean_days, 0.0) AS mf_cp_rel_span_mean_days,
            COALESCE(g.mf_cp_rel_span_max_days, 0.0) AS mf_cp_rel_span_max_days,
            COALESCE(g.mf_cp_one_day_rel_cnt, 0.0) AS mf_cp_one_day_rel_cnt,
            COALESCE(g.mf_cp_one_day_rel_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_one_day_rel_ratio,
            COALESCE(g.mf_cp_vol_std, 0.0) AS mf_cp_vol_std,
            COALESCE(g.mf_cp_vol_mean, 0.0) AS mf_cp_vol_mean,
            COALESCE(g.mf_cp_vol_max, 0.0) AS mf_cp_vol_max,
            COALESCE(g.mf_cp_vol_std / NULLIF(g.mf_cp_vol_mean, 0.0), 0.0) AS mf_cp_vol_cv,
            COALESCE(g.mf_cp_cnt_mean, 0.0) AS mf_cp_cnt_mean,
            COALESCE(g.mf_cp_cnt_max, 0.0) AS mf_cp_cnt_max,
            COALESCE((g._bidir_in_vol + g._bidir_out_vol) / NULLIF(g._all_cp_vol, 0.0), 0.0) AS mf_bidirectional_vol_share,
            COALESCE(LEAST(g._bidir_in_vol, g._bidir_out_vol) / NULLIF(GREATEST(g._bidir_in_vol, g._bidir_out_vol), 0.0), 0.0) AS mf_bidirectional_symmetry,
            COALESCE((g.mf_unique_senders - g.mf_unique_receivers) / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_sender_receiver_asymmetry,
            COALESCE(g.mf_cp_total_nuniq / NULLIF(g._all_cp_vol / 100000.0 + 1.0, 0.0), 0.0) AS mf_cp_density_per_lakh
        FROM accts a
        LEFT JOIN gini_parts g ON a.account_id = g.account_id;
        """
        df = con.execute(sql).df().fillna(0.0)
    finally:
        con.close()
        clean_duckdb_tmp()

    specs = [
        FeatureSpec(
            feature_name=c,
            module="F_Counterparty_Intelligence",
            formula=f"Identity-aware counterparty aggregation over data/graph_v1 ({c})",
            description=f"Counterparty dispersion, churn, reciprocity, or shared-degree signal: {c}",
            input_columns="counterparty_id,txn_type,gross_amount,gross_txn_count,resolution_status,linked_account_count",
            source_table="data/graph_v1",
            behavioural_pattern="fan_in_fan_out_concentration_shared_endpoints",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
