"""
src/research_engine/feature_engineering/mod_m_branch.py
Module M (~25 features): Label-Free Branch Structural & Graph Density Intelligence.
(Supervised OOF branch encodings are strictly isolated inside Module O.)
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import duckdb
import numpy as np
import pandas as pd

from src.research_engine.config import ACCOUNTS_PATH, BRANCH_PATH, DUCKDB_MEMORY_LIMIT, DUCKDB_THREADS, DUCKDB_TMP_DIR, GRAPH_V1_DIR, clean_duckdb_tmp
from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_m(account_filter_ids: Optional[set] = None) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    clean_duckdb_tmp()
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
        con.execute(f"SET threads={DUCKDB_THREADS};")
        con.execute(f"SET temp_directory='{DUCKDB_TMP_DIR.as_posix()}';")

        edges_p = (GRAPH_V1_DIR / "edges.parquet").as_posix()
        accts_p = ACCOUNTS_PATH.as_posix()
        branch_p = BRANCH_PATH.as_posix()

        sql = f"""
        WITH acct_graph AS (
            SELECT
                account_id,
                SUM(gross_txn_count)::DOUBLE AS a_txns,
                SUM(gross_amount)::DOUBLE AS a_vol,
                COUNT(DISTINCT counterparty_id)::DOUBLE AS a_cps
            FROM read_parquet('{edges_p}')
            GROUP BY account_id
        ),
        br_acct_stats AS (
            SELECT
                a.branch_code,
                COUNT(*)::DOUBLE AS mm_br_acct_cnt,
                COUNT(*) FILTER (WHERE a.rural_branch = 'Y')::DOUBLE AS _br_rural_cnt,
                COALESCE(AVG(a.avg_balance), 0.0) AS mm_br_acct_avg_bal_mean,
                COALESCE(STDDEV_SAMP(a.avg_balance), 0.0) AS mm_br_acct_avg_bal_std,
                COALESCE(SUM(ag.a_txns), 0.0) AS mm_br_total_txns,
                COALESCE(SUM(ag.a_vol), 0.0) AS mm_br_total_vol,
                COALESCE(AVG(ag.a_vol), 0.0) AS mm_br_acct_vol_mean,
                COALESCE(AVG(ag.a_cps), 0.0) AS mm_br_acct_cps_mean,
                COALESCE(MAX(ag.a_vol), 0.0) AS mm_br_acct_vol_max
            FROM read_parquet('{accts_p}') a
            LEFT JOIN acct_graph ag ON a.account_id = ag.account_id
            GROUP BY a.branch_code
        ),
        br_cp_overlap AS (
            SELECT
                a.branch_code,
                COUNT(DISTINCT e.counterparty_id)::DOUBLE AS mm_br_distinct_cps,
                COUNT(*)::DOUBLE AS mm_br_edge_rows
            FROM read_parquet('{accts_p}') a
            JOIN read_parquet('{edges_p}') e ON a.account_id = e.account_id
            GROUP BY a.branch_code
        )
        SELECT
            a.account_id,
            COALESCE(b.branch_employee_count, 0.0)::DOUBLE AS mm_br_employee_count,
            COALESCE(b.branch_turnover, 0.0)::DOUBLE AS mm_br_turnover,
            COALESCE(b.branch_asset_size, 0.0)::DOUBLE AS mm_br_asset_size,
            CASE WHEN b.branch_type ILIKE '%rural%' THEN 1.0 ELSE 0.0 END AS mm_br_type_rural,
            CASE WHEN b.branch_type ILIKE '%urban%' OR b.branch_type ILIKE '%metro%' THEN 1.0 ELSE 0.0 END AS mm_br_type_urban_metro,
            COALESCE(bs.mm_br_acct_cnt, 0.0) AS mm_br_acct_cnt,
            COALESCE(bs.mm_br_acct_avg_bal_mean, 0.0) AS mm_br_acct_avg_bal_mean,
            COALESCE(bs.mm_br_acct_avg_bal_std, 0.0) AS mm_br_acct_avg_bal_std,
            COALESCE(bs.mm_br_total_txns, 0.0) AS mm_br_total_txns,
            COALESCE(bs.mm_br_total_vol, 0.0) AS mm_br_total_vol,
            COALESCE(bs.mm_br_acct_vol_mean, 0.0) AS mm_br_acct_vol_mean,
            COALESCE(bs.mm_br_acct_cps_mean, 0.0) AS mm_br_acct_cps_mean,
            COALESCE(bs.mm_br_acct_vol_max, 0.0) AS mm_br_acct_vol_max,
            COALESCE(bc.mm_br_distinct_cps, 0.0) AS mm_br_distinct_cps,
            COALESCE(bc.mm_br_edge_rows, 0.0) AS mm_br_edge_rows,
            COALESCE(bc.mm_br_edge_rows / NULLIF(bc.mm_br_distinct_cps, 0.0), 0.0) AS mm_br_cp_reuse_density,
            COALESCE(bs.mm_br_acct_cnt / NULLIF(b.branch_employee_count, 0.0), 0.0) AS mm_br_accts_per_employee,
            COALESCE(bs.mm_br_total_vol / NULLIF(b.branch_employee_count, 0.0), 0.0) AS mm_br_vol_per_employee,
            COALESCE(bs.mm_br_total_vol / NULLIF(b.branch_turnover, 0.0), 0.0) AS mm_br_vol_to_declared_turnover,
            COALESCE(b.branch_turnover / NULLIF(b.branch_asset_size, 0.0), 0.0) AS mm_br_turnover_to_assets,
            COALESCE((a.avg_balance - bs.mm_br_acct_avg_bal_mean) / NULLIF(bs.mm_br_acct_avg_bal_std, 0.0), 0.0) AS mm_acct_bal_vs_branch_z,
            COALESCE(ag.a_vol / NULLIF(bs.mm_br_acct_vol_mean, 0.0), 0.0) AS mm_acct_vol_vs_branch_mean_ratio,
            COALESCE(ag.a_txns / NULLIF(bs.mm_br_total_txns, 0.0), 0.0) AS mm_acct_share_of_branch_txns,
            COALESCE(ag.a_vol / NULLIF(bs.mm_br_total_vol, 0.0), 0.0) AS mm_acct_share_of_branch_vol,
            COALESCE(ag.a_cps / NULLIF(bs.mm_br_acct_cps_mean, 0.0), 0.0) AS mm_acct_cps_vs_branch_ratio
        FROM read_parquet('{accts_p}') a
        LEFT JOIN read_parquet('{branch_p}') b ON a.branch_code = b.branch_code
        LEFT JOIN br_acct_stats bs ON a.branch_code = bs.branch_code
        LEFT JOIN br_cp_overlap bc ON a.branch_code = bc.branch_code
        LEFT JOIN acct_graph ag ON a.account_id = ag.account_id;
        """
        df = con.execute(sql).df().fillna(0.0)
    finally:
        con.close()
        clean_duckdb_tmp()

    if account_filter_ids is not None:
        df = df[df["account_id"].isin(account_filter_ids)].reset_index(drop=True)

    specs = [
        FeatureSpec(
            feature_name=c,
            module="M_Branch_Intelligence",
            formula=f"Label-free branch structural aggregation ({c})",
            description=f"Branch turnover, employee workload, or counterparty overlap signal: {c}",
            input_columns="branch.parquet,accounts.parquet,data/graph_v1",
            source_table="data/branch+accounts+graph_v1",
            behavioural_pattern="branch_cluster_workload_peer_deviation",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
