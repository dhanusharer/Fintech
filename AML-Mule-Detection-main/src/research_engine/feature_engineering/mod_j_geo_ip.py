"""
src/research_engine/feature_engineering/mod_j_geo_ip.py
Module J (~45 features): Full-Corpus Recovered Geographic & IP Intelligence.
Strictly validates GPS bounds ([-90,90], [-180,180], non-zero) and never treats
missing GPS/IP metadata as suspicious by itself (emits explicit coverage indicators).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import duckdb
import pandas as pd

from src.research_engine.config import DUCKDB_MEMORY_LIMIT, DUCKDB_THREADS, DUCKDB_TMP_DIR, TXN_ADD_GLOB, TXN_GLOB, clean_duckdb_tmp
from src.research_engine.feature_engineering.manifest import FeatureSpec


def build_shared_ip_lookup(cutoff_parquet: Path, out_path: Path, *, pilot_accounts_parquet: Path | None = None) -> Path:
    """
    Precompute global shared-IP account counts across all non-null IPv4 postings (< cutoff).
    Stores only IPs used by >= 2 distinct accounts so memory/disk stay tiny.
    """
    clean_duckdb_tmp()
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
        con.execute(f"SET threads={DUCKDB_THREADS};")
        con.execute(f"SET temp_directory='{DUCKDB_TMP_DIR.as_posix()}';")
        con.execute("SET preserve_insertion_order=false;")

        if pilot_accounts_parquet is not None:
            con.execute(
                f"""
                CREATE TEMP TABLE core_ip_scope AS
                SELECT t.transaction_id, t.account_id
                FROM read_parquet('{TXN_GLOB}') t
                JOIN read_parquet('{pilot_accounts_parquet.as_posix()}') p ON t.account_id = p.account_id
                WHERE CAST(t.transaction_timestamp AS VARCHAR) <= '2025-06-30T23:59:59Z';
                """
            )
            bounds = con.execute("SELECT MIN(transaction_id), MAX(transaction_id) FROM core_ip_scope").fetchone()
            con.execute(
                f"""
                COPY (
                    SELECT a.ip_address, COUNT(DISTINCT c.account_id)::INTEGER AS ip_shared_acct_cnt
                    FROM core_ip_scope c
                    JOIN read_parquet('{TXN_ADD_GLOB}') a ON c.transaction_id = a.transaction_id
                    WHERE a.ip_address IS NOT NULL
                      AND a.transaction_id >= '{bounds[0]}' AND a.transaction_id <= '{bounds[1]}'
                    GROUP BY a.ip_address
                    HAVING COUNT(DISTINCT c.account_id) >= 2
                ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )
        else:
            # Slice global shared-IP extraction by small 20M transaction_id ranges so hash tables stay <500 MB
            slice_parts = []
            slice_dir = DUCKDB_TMP_DIR / "ip_slices"
            slice_dir.mkdir(parents=True, exist_ok=True)
            for idx, s_start in enumerate(range(0, 400_000_000, 20_000_000)):
                lo, hi = f"TXN_{s_start:010d}", f"TXN_{s_start + 19_999_999:010d}"
                sp = slice_dir / f"ip_s{idx:02d}.parquet"
                con.execute(
                    f"""
                    COPY (
                        SELECT DISTINCT a.ip_address, t.account_id
                        FROM read_parquet('{TXN_GLOB}') t
                        JOIN read_parquet('{TXN_ADD_GLOB}') a ON t.transaction_id = a.transaction_id
                        WHERE a.ip_address IS NOT NULL
                          AND t.transaction_id >= '{lo}' AND t.transaction_id <= '{hi}'
                          AND a.transaction_id >= '{lo}' AND a.transaction_id <= '{hi}'
                          AND CAST(t.transaction_timestamp AS VARCHAR) <= '2025-06-30T23:59:59Z'
                    ) TO '{sp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
                    """
                )
                slice_parts.append(sp.as_posix())
            con.execute(
                f"""
                COPY (
                    SELECT ip_address, COUNT(DISTINCT account_id)::INTEGER AS ip_shared_acct_cnt
                    FROM read_parquet({slice_parts})
                    GROUP BY ip_address
                    HAVING COUNT(DISTINCT account_id) >= 2
                ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )
    finally:
        con.close()
        clean_duckdb_tmp()
    return out_path


def compute_module_j_cohort(con: duckdb.DuckDBPyConnection, shared_ip_parquet: Path) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    sql = f"""
    WITH cohort_ips AS (
        SELECT DISTINCT ip_address
        FROM cohort_txns
        WHERE ip_address IS NOT NULL
    ),
    cohort_shared_ips AS (
        SELECT s.ip_address, s.ip_shared_acct_cnt
        FROM cohort_ips ci
        INNER JOIN read_parquet('{shared_ip_parquet.as_posix()}') s ON ci.ip_address = s.ip_address
    ),
    valid_geo AS (
        SELECT
            account_id,
            ts_epoch,
            latitude AS lat,
            longitude AS lon,
            ROUND(latitude, 2) AS lat_bin,
            ROUND(longitude, 2) AS lon_bin,
            LAG(latitude) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS prev_lat,
            LAG(longitude) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS prev_lon,
            LAG(ts_epoch) OVER (PARTITION BY account_id ORDER BY ts_epoch, transaction_id) AS prev_ts
        FROM cohort_txns
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
          AND latitude BETWEEN -90.0 AND 90.0
          AND longitude BETWEEN -180.0 AND 180.0
          AND NOT (latitude = 0.0 AND longitude = 0.0)
    ),
    geo_jumps AS (
        SELECT
            *,
            CASE WHEN prev_lat IS NOT NULL THEN
                2.0 * 6371.0 * ASIN(SQRT(LEAST(1.0, GREATEST(0.0,
                    POWER(SIN(RADIANS((lat - prev_lat) / 2.0)), 2) +
                    COS(RADIANS(prev_lat)) * COS(RADIANS(lat)) *
                    POWER(SIN(RADIANS((lon - prev_lon) / 2.0)), 2)
                ))))
            ELSE NULL END AS step_km,
            (ts_epoch - prev_ts) / 3600.0 AS step_hrs
        FROM valid_geo
    ),
    geo_agg AS (
        SELECT
            account_id,
            COUNT(*)::DOUBLE AS mj_geo_valid_cnt,
            COUNT(DISTINCT CONCAT(CAST(lat_bin AS VARCHAR), '_', CAST(lon_bin AS VARCHAR)))::DOUBLE AS mj_geo_unique_grid_cnt,
            COALESCE(STDDEV_SAMP(lat), 0.0) AS mj_geo_lat_std,
            COALESCE(STDDEV_SAMP(lon), 0.0) AS mj_geo_lon_std,
            COALESCE(MAX(lat) - MIN(lat), 0.0) AS mj_geo_lat_span,
            COALESCE(MAX(lon) - MIN(lon), 0.0) AS mj_geo_lon_span,
            COALESCE(SQRT(POWER((MAX(lat)-MIN(lat))*111.0, 2) + POWER((MAX(lon)-MIN(lon))*100.0, 2)), 0.0) AS mj_geo_bbox_diag_km,
            COALESCE(AVG(step_km), 0.0) AS mj_geo_step_km_mean,
            COALESCE(MAX(step_km), 0.0) AS mj_geo_step_km_max,
            COALESCE(SUM(step_km), 0.0) AS mj_geo_step_km_total,
            COALESCE(MAX(CASE WHEN step_hrs > 0.01 AND step_km > 50.0 THEN step_km / step_hrs ELSE 0.0 END), 0.0) AS mj_geo_max_speed_kmh,
            COUNT(*) FILTER (WHERE step_hrs > 0.01 AND step_km > 100.0 AND (step_km / step_hrs) > 900.0)::DOUBLE AS mj_geo_impossible_travel_900_cnt,
            COUNT(*) FILTER (WHERE step_hrs > 0.01 AND step_km > 50.0 AND (step_km / step_hrs) > 250.0)::DOUBLE AS mj_geo_fast_jump_250_cnt,
            COUNT(*) FILTER (WHERE step_km > 100.0)::DOUBLE AS mj_geo_jump_gt100km_cnt,
            COUNT(*) FILTER (WHERE step_km > 500.0)::DOUBLE AS mj_geo_jump_gt500km_cnt,
            COALESCE(QUANTILE_CONT(step_km, 0.90), 0.0) AS mj_geo_step_km_p90,
            COALESCE(STDDEV_SAMP(step_km), 0.0) AS mj_geo_step_km_std
        FROM geo_jumps
        GROUP BY account_id
    ),
    valid_ip AS (
        SELECT
            c.account_id,
            c.ts_epoch,
            c.ip_address,
            REGEXP_EXTRACT(c.ip_address, '^(\\d+\\.\\d+\\.\\d+)', 1) AS ip_subnet24,
            REGEXP_EXTRACT(c.ip_address, '^(\\d+\\.\\d+)', 1) AS ip_subnet16,
            LAG(c.ip_address) OVER (PARTITION BY c.account_id ORDER BY c.ts_epoch, c.transaction_id) AS prev_ip,
            COALESCE(s.ip_shared_acct_cnt, 1) AS shared_acct_cnt
        FROM cohort_txns c
        LEFT JOIN cohort_shared_ips s ON c.ip_address = s.ip_address
        WHERE c.ip_address IS NOT NULL AND regexp_matches(c.ip_address, '^\\d+\\.\\d+\\.\\d+\\.\\d+$')
    ),
    ip_freq AS (
        SELECT account_id, ip_address, COUNT(*)::DOUBLE AS cnt
        FROM valid_ip
        GROUP BY 1, 2
    ),
    ip_ent AS (
        SELECT
            account_id,
            -SUM(p * LN(p)) AS mj_ip_entropy,
            MAX(p) AS mj_ip_top1_share,
            SUM(p * p) AS mj_ip_hhi
        FROM (
            SELECT account_id, cnt / NULLIF(SUM(cnt) OVER (PARTITION BY account_id), 0.0) AS p FROM ip_freq
        ) s
        GROUP BY account_id
    ),
    ip_agg AS (
        SELECT
            account_id,
            COUNT(*)::DOUBLE AS mj_ip_valid_cnt,
            COUNT(DISTINCT ip_address)::DOUBLE AS mj_ip_nuniq,
            COUNT(DISTINCT ip_subnet24)::DOUBLE AS mj_ip_subnet24_nuniq,
            COUNT(DISTINCT ip_subnet16)::DOUBLE AS mj_ip_subnet16_nuniq,
            COALESCE(AVG(CASE WHEN prev_ip IS NOT NULL AND ip_address <> prev_ip THEN 1.0 ELSE 0.0 END), 0.0) AS mj_ip_switch_rate,
            COALESCE(MAX(shared_acct_cnt), 0.0)::DOUBLE AS mj_ip_max_shared_accts,
            COALESCE(AVG(shared_acct_cnt), 0.0)::DOUBLE AS mj_ip_mean_shared_accts,
            COUNT(*) FILTER (WHERE shared_acct_cnt >= 2)::DOUBLE AS mj_ip_shared_txn_cnt,
            COUNT(DISTINCT ip_address) FILTER (WHERE shared_acct_cnt >= 2)::DOUBLE AS mj_ip_shared_ip_nuniq,
            COUNT(*) FILTER (WHERE shared_acct_cnt >= 5)::DOUBLE AS mj_ip_high_share5_txn_cnt
        FROM valid_ip
        GROUP BY account_id
    ),
    tot_cnt AS (
        SELECT a.account_id, COUNT(t.transaction_id)::DOUBLE AS _tot_txns
        FROM target_accts a
        LEFT JOIN cohort_txns t ON a.account_id = t.account_id
        GROUP BY a.account_id
    )
    SELECT
        tc.account_id,
        COALESCE(g.mj_geo_valid_cnt, 0.0) AS mj_geo_valid_cnt,
        COALESCE(g.mj_geo_valid_cnt / NULLIF(tc._tot_txns, 0.0), 0.0) AS mj_geo_coverage_ratio,
        CASE WHEN COALESCE(g.mj_geo_valid_cnt, 0.0) > 0 THEN 1.0 ELSE 0.0 END AS mj_has_geo_coverage,
        COALESCE(g.mj_geo_unique_grid_cnt, 0.0) AS mj_geo_unique_grid_cnt,
        COALESCE(g.mj_geo_unique_grid_cnt / NULLIF(g.mj_geo_valid_cnt, 0.0), 0.0) AS mj_geo_unique_per_ping,
        COALESCE(g.mj_geo_lat_std, 0.0) AS mj_geo_lat_std,
        COALESCE(g.mj_geo_lon_std, 0.0) AS mj_geo_lon_std,
        COALESCE(g.mj_geo_lat_span, 0.0) AS mj_geo_lat_span,
        COALESCE(g.mj_geo_lon_span, 0.0) AS mj_geo_lon_span,
        COALESCE(g.mj_geo_bbox_diag_km, 0.0) AS mj_geo_bbox_diag_km,
        COALESCE(g.mj_geo_step_km_mean, 0.0) AS mj_geo_step_km_mean,
        COALESCE(g.mj_geo_step_km_max, 0.0) AS mj_geo_step_km_max,
        COALESCE(g.mj_geo_step_km_total, 0.0) AS mj_geo_step_km_total,
        COALESCE(g.mj_geo_max_speed_kmh, 0.0) AS mj_geo_max_speed_kmh,
        COALESCE(g.mj_geo_impossible_travel_900_cnt, 0.0) AS mj_geo_impossible_travel_900_cnt,
        COALESCE(g.mj_geo_impossible_travel_900_cnt / NULLIF(g.mj_geo_valid_cnt, 0.0), 0.0) AS mj_geo_impossible_travel_ratio,
        COALESCE(g.mj_geo_fast_jump_250_cnt, 0.0) AS mj_geo_fast_jump_250_cnt,
        COALESCE(g.mj_geo_jump_gt100km_cnt, 0.0) AS mj_geo_jump_gt100km_cnt,
        COALESCE(g.mj_geo_jump_gt500km_cnt, 0.0) AS mj_geo_jump_gt500km_cnt,
        COALESCE(g.mj_geo_step_km_p90, 0.0) AS mj_geo_step_km_p90,
        COALESCE(g.mj_geo_step_km_std, 0.0) AS mj_geo_step_km_std,

        COALESCE(i.mj_ip_valid_cnt, 0.0) AS mj_ip_valid_cnt,
        COALESCE(i.mj_ip_valid_cnt / NULLIF(tc._tot_txns, 0.0), 0.0) AS mj_ip_coverage_ratio,
        CASE WHEN COALESCE(i.mj_ip_valid_cnt, 0.0) > 0 THEN 1.0 ELSE 0.0 END AS mj_has_ip_coverage,
        COALESCE(i.mj_ip_nuniq, 0.0) AS mj_ip_nuniq,
        COALESCE(i.mj_ip_nuniq / NULLIF(i.mj_ip_valid_cnt, 0.0), 0.0) AS mj_ip_unique_per_ping,
        COALESCE(i.mj_ip_subnet24_nuniq, 0.0) AS mj_ip_subnet24_nuniq,
        COALESCE(i.mj_ip_subnet16_nuniq, 0.0) AS mj_ip_subnet16_nuniq,
        COALESCE(i.mj_ip_subnet24_nuniq / NULLIF(i.mj_ip_nuniq, 0.0), 0.0) AS mj_ip_subnet24_to_ip_ratio,
        COALESCE(i.mj_ip_switch_rate, 0.0) AS mj_ip_switch_rate,
        COALESCE(i.mj_ip_max_shared_accts, 0.0) AS mj_ip_max_shared_accts,
        COALESCE(i.mj_ip_mean_shared_accts, 0.0) AS mj_ip_mean_shared_accts,
        COALESCE(i.mj_ip_shared_txn_cnt, 0.0) AS mj_ip_shared_txn_cnt,
        COALESCE(i.mj_ip_shared_txn_cnt / NULLIF(i.mj_ip_valid_cnt, 0.0), 0.0) AS mj_ip_shared_txn_ratio,
        COALESCE(i.mj_ip_shared_ip_nuniq, 0.0) AS mj_ip_shared_ip_nuniq,
        COALESCE(i.mj_ip_shared_ip_nuniq / NULLIF(i.mj_ip_nuniq, 0.0), 0.0) AS mj_ip_shared_ip_share,
        COALESCE(i.mj_ip_high_share5_txn_cnt, 0.0) AS mj_ip_high_share5_txn_cnt,
        COALESCE(ie.mj_ip_entropy, 0.0) AS mj_ip_entropy,
        COALESCE(ie.mj_ip_top1_share, 0.0) AS mj_ip_top1_share,
        COALESCE(ie.mj_ip_hhi, 0.0) AS mj_ip_hhi,
        (COALESCE(g.mj_geo_bbox_diag_km, 0.0) * COALESCE(i.mj_ip_subnet24_nuniq, 0.0)) AS mj_geo_ip_dispersion_product,
        (COALESCE(g.mj_geo_fast_jump_250_cnt, 0.0) * COALESCE(i.mj_ip_max_shared_accts, 0.0)) AS mj_jump_shared_ip_product
    FROM tot_cnt tc
    LEFT JOIN geo_agg g ON tc.account_id = g.account_id
    LEFT JOIN ip_agg i ON tc.account_id = i.account_id
    LEFT JOIN ip_ent ie ON tc.account_id = ie.account_id;
    """
    df = con.execute(sql).df().fillna(0.0)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="J_Geo_IP_Intelligence",
            formula=f"Valid-coord Haversine / shared-IP SQL for {c}",
            description=f"Full-corpus recovered geo or IP clustering feature: {c}",
            input_columns="latitude,longitude,ip_address,transaction_timestamp",
            source_table="data/transactions+transactions_additional",
            behavioural_pattern="impossible_travel_shared_ip_clustering",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
