"""
src/research_engine/feature_engineering/mod_h_graph_temporal.py
Module H (~45 features): Temporal Graph Motifs & IBM GFP-Style Multi-Hop Patterns
computed over pre-aggregated temporal edge intervals in data/graph_v1/edges.parquet
and verified internal account relays (fan-in/fan-out, gather-scatter, temporal overlap,
2-hop synchronized relays, reversal edges).
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import duckdb
import pandas as pd

from src.research_engine.config import DUCKDB_MEMORY_LIMIT, DUCKDB_THREADS, DUCKDB_TMP_DIR, GRAPH_V1_DIR, clean_duckdb_tmp
from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_h_from_graph_v1(account_filter_parquet: Optional[str] = None) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    clean_duckdb_tmp()
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
        con.execute(f"SET threads={DUCKDB_THREADS};")
        con.execute(f"SET temp_directory='{DUCKDB_TMP_DIR.as_posix()}';")

        edges_p = (GRAPH_V1_DIR / "edges.parquet").as_posix()
        scope_cte = (
            f"SELECT DISTINCT account_id FROM read_parquet('{account_filter_parquet}')"
            if account_filter_parquet
            else "SELECT DISTINCT account_id FROM read_parquet('data/accounts.parquet')"
        )

        sql = f"""
        WITH accts AS ({scope_cte}),
        e AS (
            SELECT
                e.account_id,
                e.counterparty_id,
                e.txn_type,
                e.resolution_status,
                e.gross_txn_count::DOUBLE AS cnt,
                e.gross_amount::DOUBLE AS vol,
                e.negative_txn_count::DOUBLE AS neg_cnt,
                e.distinct_channels::DOUBLE AS n_ch,
                e.distinct_mccs::DOUBLE AS n_mcc,
                EPOCH(TRY_CAST(e.first_ts AS TIMESTAMP)) AS f_ep,
                EPOCH(TRY_CAST(e.last_ts AS TIMESTAMP)) AS l_ep
            FROM read_parquet('{edges_p}') e
            INNER JOIN accts a ON e.account_id = a.account_id
        ),
        in_e AS (
            SELECT * FROM e WHERE txn_type = 'C'
        ),
        out_e AS (
            SELECT * FROM e WHERE txn_type = 'D'
        ),
        -- Verified internal 2-hop temporal relay (in_edge from B -> A, out_edge A -> C with causal overlap)
        int_in AS (
            SELECT account_id AS hub_acct, counterparty_id AS src_acct, vol AS in_vol, f_ep AS in_f, l_ep AS in_l
            FROM e WHERE txn_type='C' AND resolution_status='VERIFIED_INTERNAL_ACCOUNT'
        ),
        int_out AS (
            SELECT account_id AS hub_acct, counterparty_id AS dst_acct, vol AS out_vol, f_ep AS out_f, l_ep AS out_l
            FROM e WHERE txn_type='D' AND resolution_status='VERIFIED_INTERNAL_ACCOUNT'
        ),
        relay_2hop AS (
            SELECT
                i.hub_acct AS account_id,
                COUNT(*)::DOUBLE AS mh_int_2hop_pairs,
                COUNT(*) FILTER (WHERE i.src_acct = o.dst_acct)::DOUBLE AS mh_int_roundtrip_pairs,
                COUNT(*) FILTER (WHERE o.out_l >= i.in_f AND o.out_f <= i.in_l + 86400.0)::DOUBLE AS mh_int_sync_24h_relays,
                COUNT(*) FILTER (WHERE o.out_f >= i.in_f AND (o.out_f - i.in_f) <= 604800.0)::DOUBLE AS mh_int_7d_handoffs
            FROM int_in i
            JOIN int_out o ON i.hub_acct = o.hub_acct
            GROUP BY 1
        ),
        -- Inbound & Outbound temporal density profiles per account
        in_prof AS (
            SELECT
                account_id,
                COUNT(*)::DOUBLE AS mh_in_edge_cnt,
                COUNT(*) FILTER (WHERE (l_ep - f_ep) <= 86400.0)::DOUBLE AS mh_in_burst_24h_edges,
                COUNT(*) FILTER (WHERE (l_ep - f_ep) <= 604800.0)::DOUBLE AS mh_in_burst_7d_edges,
                COUNT(*) FILTER (WHERE cnt >= 3 AND (l_ep - f_ep) <= 259200.0)::DOUBLE AS mh_in_repeat_3d_edges,
                COALESCE(AVG((l_ep - f_ep)/86400.0), 0.0) AS mh_in_edge_span_mean_days,
                COALESCE(MIN(f_ep), 0.0) AS _in_min_f,
                COALESCE(MAX(l_ep), 0.0) AS _in_max_l,
                COALESCE(AVG(cnt / GREATEST((l_ep - f_ep)/86400.0, 1.0)), 0.0) AS mh_in_edge_rate_mean,
                COALESCE(MAX(cnt / GREATEST((l_ep - f_ep)/86400.0, 1.0)), 0.0) AS mh_in_edge_rate_max,
                COALESCE(SUM(vol), 0.0) AS _in_vol_sum,
                COALESCE(SUM(neg_cnt), 0.0) AS mh_in_neg_edge_txns
            FROM in_e GROUP BY account_id
        ),
        out_prof AS (
            SELECT
                account_id,
                COUNT(*)::DOUBLE AS mh_out_edge_cnt,
                COUNT(*) FILTER (WHERE (l_ep - f_ep) <= 86400.0)::DOUBLE AS mh_out_burst_24h_edges,
                COUNT(*) FILTER (WHERE (l_ep - f_ep) <= 604800.0)::DOUBLE AS mh_out_burst_7d_edges,
                COUNT(*) FILTER (WHERE cnt >= 3 AND (l_ep - f_ep) <= 259200.0)::DOUBLE AS mh_out_repeat_3d_edges,
                COALESCE(AVG((l_ep - f_ep)/86400.0), 0.0) AS mh_out_edge_span_mean_days,
                COALESCE(MIN(f_ep), 0.0) AS _out_min_f,
                COALESCE(MAX(l_ep), 0.0) AS _out_max_l,
                COALESCE(AVG(cnt / GREATEST((l_ep - f_ep)/86400.0, 1.0)), 0.0) AS mh_out_edge_rate_mean,
                COALESCE(MAX(cnt / GREATEST((l_ep - f_ep)/86400.0, 1.0)), 0.0) AS mh_out_edge_rate_max,
                COALESCE(SUM(vol), 0.0) AS _out_vol_sum,
                COALESCE(SUM(neg_cnt), 0.0) AS mh_out_neg_edge_txns
            FROM out_e GROUP BY account_id
        ),
        all_prof AS (
            SELECT
                account_id,
                COUNT(*) FILTER (WHERE neg_cnt > 0)::DOUBLE AS mh_edges_with_neg_cnt,
                COALESCE(AVG(n_ch), 0.0) AS mh_edge_mean_channels,
                COALESCE(MAX(n_ch), 0.0) AS mh_edge_max_channels,
                COALESCE(AVG(n_mcc), 0.0) AS mh_edge_mean_mccs,
                COALESCE(MAX(n_mcc), 0.0) AS mh_edge_max_mccs,
                COUNT(*) FILTER (WHERE n_ch >= 2)::DOUBLE AS mh_multi_ch_edges_cnt
            FROM e GROUP BY account_id
        )
        SELECT
            a.account_id,
            COALESCE(ip.mh_in_edge_cnt, 0.0) AS mh_in_edge_cnt,
            COALESCE(ip.mh_in_burst_24h_edges, 0.0) AS mh_in_burst_24h_edges,
            COALESCE(ip.mh_in_burst_7d_edges, 0.0) AS mh_in_burst_7d_edges,
            COALESCE(ip.mh_in_repeat_3d_edges, 0.0) AS mh_in_repeat_3d_edges,
            COALESCE(ip.mh_in_edge_span_mean_days, 0.0) AS mh_in_edge_span_mean_days,
            COALESCE(ip.mh_in_edge_rate_mean, 0.0) AS mh_in_edge_rate_mean,
            COALESCE(ip.mh_in_edge_rate_max, 0.0) AS mh_in_edge_rate_max,
            COALESCE(ip.mh_in_neg_edge_txns, 0.0) AS mh_in_neg_edge_txns,
            COALESCE(ip.mh_in_burst_24h_edges / NULLIF(ip.mh_in_edge_cnt, 0.0), 0.0) AS mh_in_burst_24h_share,
            COALESCE(ip.mh_in_repeat_3d_edges / NULLIF(ip.mh_in_edge_cnt, 0.0), 0.0) AS mh_in_repeat_3d_share,

            COALESCE(op.mh_out_edge_cnt, 0.0) AS mh_out_edge_cnt,
            COALESCE(op.mh_out_burst_24h_edges, 0.0) AS mh_out_burst_24h_edges,
            COALESCE(op.mh_out_burst_7d_edges, 0.0) AS mh_out_burst_7d_edges,
            COALESCE(op.mh_out_repeat_3d_edges, 0.0) AS mh_out_repeat_3d_edges,
            COALESCE(op.mh_out_edge_span_mean_days, 0.0) AS mh_out_edge_span_mean_days,
            COALESCE(op.mh_out_edge_rate_mean, 0.0) AS mh_out_edge_rate_mean,
            COALESCE(op.mh_out_edge_rate_max, 0.0) AS mh_out_edge_rate_max,
            COALESCE(op.mh_out_neg_edge_txns, 0.0) AS mh_out_neg_edge_txns,
            COALESCE(op.mh_out_burst_24h_edges / NULLIF(op.mh_out_edge_cnt, 0.0), 0.0) AS mh_out_burst_24h_share,
            COALESCE(op.mh_out_repeat_3d_edges / NULLIF(op.mh_out_edge_cnt, 0.0), 0.0) AS mh_out_repeat_3d_share,

            -- Gather-Scatter & Temporal Synchronization Motifs
            (COALESCE(ip.mh_in_burst_7d_edges, 0.0) * COALESCE(op.mh_out_burst_7d_edges, 0.0)) AS mh_gather_scatter_7d_product,
            (COALESCE(ip.mh_in_edge_cnt, 0.0) * COALESCE(op.mh_out_edge_cnt, 0.0)) AS mh_gather_scatter_degree_product,
            (COALESCE(LEAST(ip._in_vol_sum, op._out_vol_sum) / NULLIF(GREATEST(ip._in_vol_sum, op._out_vol_sum), 0.0), 0.0)) AS mh_gather_scatter_vol_balance,
            CASE WHEN ip._in_min_f > 0 AND op._out_min_f > 0 THEN (op._out_min_f - ip._in_min_f) / 86400.0 ELSE 0.0 END AS mh_first_in_to_first_out_days,
            CASE WHEN ip._in_max_l > 0 AND op._out_max_l > 0 THEN (op._out_max_l - ip._in_max_l) / 86400.0 ELSE 0.0 END AS mh_last_in_to_last_out_days,
            CASE WHEN ip._in_max_l > 0 AND op._out_max_l > 0 THEN
                GREATEST(0.0, LEAST(ip._in_max_l, op._out_max_l) - GREATEST(ip._in_min_f, op._out_min_f)) /
                NULLIF(GREATEST(ip._in_max_l, op._out_max_l) - LEAST(ip._in_min_f, op._out_min_f), 0.0)
            ELSE 0.0 END AS mh_in_out_temporal_iou_overlap,
            (COALESCE(op.mh_out_edge_rate_max, 0.0) / NULLIF(ip.mh_in_edge_rate_max, 0.0)) AS mh_scatter_vs_gather_speed_ratio,

            COALESCE(r.mh_int_2hop_pairs, 0.0) AS mh_int_2hop_pairs,
            COALESCE(r.mh_int_roundtrip_pairs, 0.0) AS mh_int_roundtrip_pairs,
            COALESCE(r.mh_int_sync_24h_relays, 0.0) AS mh_int_sync_24h_relays,
            COALESCE(r.mh_int_7d_handoffs, 0.0) AS mh_int_7d_handoffs,
            COALESCE(r.mh_int_roundtrip_pairs / NULLIF(r.mh_int_2hop_pairs, 0.0), 0.0) AS mh_int_roundtrip_share,
            COALESCE(r.mh_int_sync_24h_relays / NULLIF(r.mh_int_2hop_pairs, 0.0), 0.0) AS mh_int_sync_24h_share,

            COALESCE(ap.mh_edges_with_neg_cnt, 0.0) AS mh_edges_with_neg_cnt,
            COALESCE(ap.mh_edge_mean_channels, 0.0) AS mh_edge_mean_channels,
            COALESCE(ap.mh_edge_max_channels, 0.0) AS mh_edge_max_channels,
            COALESCE(ap.mh_edge_mean_mccs, 0.0) AS mh_edge_mean_mccs,
            COALESCE(ap.mh_edge_max_mccs, 0.0) AS mh_edge_max_mccs,
            COALESCE(ap.mh_multi_ch_edges_cnt, 0.0) AS mh_multi_ch_edges_cnt,
            COALESCE(ap.mh_multi_ch_edges_cnt / NULLIF(COALESCE(ip.mh_in_edge_cnt, 0.0) + COALESCE(op.mh_out_edge_cnt, 0.0), 0.0), 0.0) AS mh_multi_ch_edge_share,
            COALESCE(ap.mh_edges_with_neg_cnt / NULLIF(COALESCE(ip.mh_in_edge_cnt, 0.0) + COALESCE(op.mh_out_edge_cnt, 0.0), 0.0), 0.0) AS mh_neg_edge_share,
            (COALESCE(ip.mh_in_edge_rate_max, 0.0) + COALESCE(op.mh_out_edge_rate_max, 0.0)) AS mh_combined_peak_edge_velocity,
            (COALESCE(ip.mh_in_burst_24h_edges, 0.0) + COALESCE(op.mh_out_burst_24h_edges, 0.0)) AS mh_total_burst_24h_edges,
            (COALESCE(ip.mh_in_burst_7d_edges, 0.0) + COALESCE(op.mh_out_burst_7d_edges, 0.0)) AS mh_total_burst_7d_edges
        FROM accts a
        LEFT JOIN in_prof ip ON a.account_id = ip.account_id
        LEFT JOIN out_prof op ON a.account_id = op.account_id
        LEFT JOIN relay_2hop r ON a.account_id = r.account_id
        LEFT JOIN all_prof ap ON a.account_id = ap.account_id;
        """
        df = con.execute(sql).df().fillna(0.0)
    finally:
        con.close()
        clean_duckdb_tmp()

    specs = [
        FeatureSpec(
            feature_name=c,
            module="H_Graph_Temporal_Motifs",
            formula=f"Temporal edge-interval & gather-scatter SQL for {c}",
            description=f"Temporal graph motif or IBM-GFP relay pattern: {c}",
            input_columns="first_ts,last_ts,txn_type,gross_amount,gross_txn_count,distinct_channels,distinct_mccs",
            source_table="data/graph_v1",
            behavioural_pattern="gather_scatter_circular_temporal_handoff",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
