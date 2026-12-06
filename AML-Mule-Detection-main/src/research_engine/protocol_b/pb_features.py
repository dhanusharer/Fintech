"""
src/research_engine/protocol_b/pb_features.py
R3 Protocol B — Cutoff-Enforced Feature & Graph Builder + Pipeline Smoke Test:
  - Strict `transaction_timestamp < eff_txn_cutoff` across ALL 397.88M transactions
  - Rebuilds `shared_ip_pb.parquet`, `edges_pb.parquet`, `cps_pb.parquet` purely from pre-cutoff transactions
  - Zero reliance on `data/graph_v1/` or `features/all_features_v4.parquet`
  - As-of audited `mod_l_pb` & `mod_m_pb` (excludes freeze, status, KYC/mobile/address/passbook dates, snapshot avg_balance, PII)
  - Clean Protocol B E0 baseline subset (`E0_PB_COLS`) reconstructed strictly pre-cutoff.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import TruncatedSVD

from src.research_engine.config import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    BRANCH_PATH,
    CUSTOMERS_PATH,
    DEMOGRAPHICS_PATH,
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    FORBIDDEN_DEMOGRAPHIC_COLS,
    FORBIDDEN_TARGET_OR_LEAKAGE_COLS,
    LINKAGE_PATH,
    NUM_COHORTS,
    PRODUCT_DETAILS_PATH,
    RANDOM_SEED,
    ROOT_DIR,
    TXN_ADD_GLOB,
    TXN_GLOB,
    check_resource_guardrails,
)
from src.research_engine.feature_engineering.manifest import FeatureSpec, validate_and_register_module_df
from src.research_engine.feature_engineering.mod_a_txn_stats import compute_module_a_cohort
from src.research_engine.feature_engineering.mod_b_temporal import compute_module_b_cohort
from src.research_engine.feature_engineering.mod_c_velocity import compute_module_c_cohort
from src.research_engine.feature_engineering.mod_d_money_flow import compute_module_d_cohort
from src.research_engine.feature_engineering.mod_e_structuring import compute_module_e_cohort
from src.research_engine.feature_engineering.mod_i_channel_mcc import compute_module_i_cohort
from src.research_engine.feature_engineering.mod_j_geo_ip import compute_module_j_cohort
from src.research_engine.feature_engineering.mod_k_balance import compute_module_k_cohort
from src.research_engine.feature_engineering.mod_p_interactions import compute_module_p
from src.research_engine.protocol_b.cutoff_and_audit import (
    PB_CUTOFF_PATH,
    PB_FEAT_DIR,
    PB_GRAPH_DIR,
    PB_MOD_DIR,
    PB_OUT_DIR,
    ensure_pb_dirs,
)

PB_TMP_DIR = PB_FEAT_DIR / "_tmp_pb"
PB_MATRIX_PATH = PB_FEAT_DIR / "full_candidate_matrix_pb.parquet"
PB_MANIFEST_PATH = PB_OUT_DIR / "pb_feature_manifest.csv"
PB_EDGES_PATH = PB_GRAPH_DIR / "edges_pb.parquet"
PB_CPS_PATH = PB_GRAPH_DIR / "cps_pb.parquet"
PB_SHARED_IP_PATH = PB_GRAPH_DIR / "shared_ip_pb.parquet"

# Forbidden post-cutoff snapshot / leakage fields audited out of Protocol B
PB_FORBIDDEN_STATIC_FIELDS = frozenset({
    "account_status",
    "freeze_date",
    "unfreeze_date",
    "last_mobile_update_date",
    "last_kyc_date",
    "kyc_compliant",
    "address_last_update_date",
    "passbook_last_update_date",
    "avg_balance",
    "monthly_avg_balance",
    "quarterly_avg_balance",
    "daily_avg_balance",
    "ml_kyc_age_days",
    "ml_mobile_upd_age_days",
    "ml_recent_mobile_upd_90d",
    "ml_stale_kyc_730d",
    "ml_kyc_compliant_flag",
    "ml_avg_balance",
    "ml_monthly_avg_bal",
    "ml_quarterly_avg_bal",
    "ml_daily_avg_bal",
    "ml_bal_month_to_quarter_ratio",
    "ml_bal_daily_to_avg_ratio",
    "ml_bal_dev_from_cust_mean",
    "mm_br_acct_avg_bal_mean",
    "mm_br_acct_avg_bal_std",
    "mm_acct_bal_vs_branch_z",
})


def _pb_duckdb() -> duckdb.DuckDBPyConnection:
    tmp_d = PB_TMP_DIR / "duck_spill"
    shutil.rmtree(tmp_d, ignore_errors=True)
    tmp_d.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
    con.execute(f"SET threads={DUCKDB_THREADS};")
    con.execute(f"SET temp_directory='{tmp_d.as_posix()}';")
    con.execute("SET preserve_insertion_order=false;")
    return con


def _clean_pb_tmp() -> None:
    tmp_d = PB_TMP_DIR / "duck_spill"
    if tmp_d.exists():
        shutil.rmtree(tmp_d, ignore_errors=True)
        tmp_d.mkdir(parents=True, exist_ok=True)


def build_shared_ip_pb(cutoff_parquet: Path, out_path: Path, *, acct_filter: Optional[Set[str]] = None) -> Path:
    """Build strictly pre-cutoff shared-IP lookup (`ts < eff_txn_cutoff`) over eligible accounts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = _pb_duckdb()
    try:
        elig_df = pd.read_parquet(cutoff_parquet)
        elig_df = elig_df[elig_df["pb_eligible"]][["account_id", "eff_txn_cutoff"]].copy()
        if acct_filter is not None:
            elig_df = elig_df[elig_df["account_id"].isin(acct_filter)].copy()
        elig_p = PB_TMP_DIR / "ip_elig_scope.parquet"
        elig_p.parent.mkdir(parents=True, exist_ok=True)
        elig_df.to_parquet(elig_p, index=False)

        slice_parts: List[str] = []
        ip_dir = PB_TMP_DIR / "ip_slices"
        shutil.rmtree(ip_dir, ignore_errors=True)
        ip_dir.mkdir(parents=True, exist_ok=True)

        step = 20_000_000
        ranges = [(0, 400_000_000)] if acct_filter is not None else [(s, s + step - 1) for s in range(0, 400_000_000, step)]
        for idx, (s0, s1) in enumerate(ranges):
            lo, hi = f"TXN_{s0:010d}", (f"TXN_{s1:010d}" if s1 < 399_999_999 else "TXN_9999999999")
            sp = ip_dir / f"ip_pb_{idx:02d}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT DISTINCT a.ip_address, t.account_id
                    FROM read_parquet('{TXN_GLOB}') t
                    INNER JOIN read_parquet('{elig_p.as_posix()}') e ON t.account_id = e.account_id
                    INNER JOIN read_parquet('{TXN_ADD_GLOB}') a ON t.transaction_id = a.transaction_id
                    WHERE a.ip_address IS NOT NULL
                      AND t.transaction_id >= '{lo}' AND t.transaction_id <= '{hi}'
                      AND a.transaction_id >= '{lo}' AND a.transaction_id <= '{hi}'
                      AND CAST(t.transaction_timestamp AS TIMESTAMP) < e.eff_txn_cutoff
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
        shutil.rmtree(ip_dir, ignore_errors=True)
        if elig_p.exists():
            elig_p.unlink()
    finally:
        con.close()
        _clean_pb_tmp()
    return out_path


def _materialize_pb_cohort_shards(
    cohort_id: Optional[int],
    elig_parquet: Path,
) -> Tuple[int, Path, float]:
    """
    Join eligible Protocol B transactions (`CAST(ts AS TIMESTAMP) < eff_txn_cutoff`) with `transactions_additional`
    via exact 1:1 `transaction_id` join under bounded <= 3.5 GB DuckDB memory. Returns `(n_joined, shard_dir, max_ts_minus_cut_s)`.
    """
    tag = "smoke" if cohort_id is None else f"c{cohort_id}"
    shard_dir = PB_TMP_DIR / f"shards_{tag}"
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    core_pq = shard_dir / "core.parquet"

    where_cohort = "" if cohort_id is None else f"WHERE (CAST(SUBSTRING(account_id, 6) AS INTEGER) % {NUM_COHORTS}) = {int(cohort_id)}"
    con = _pb_duckdb()
    try:
        con.execute(
            f"""
            COPY (
                SELECT
                    t.transaction_id,
                    t.account_id,
                    CAST(t.transaction_timestamp AS VARCHAR) AS ts_str,
                    CAST(t.transaction_timestamp AS TIMESTAMP) AS ts,
                    t.mcc_code,
                    t.channel,
                    CAST(t.amount AS DOUBLE) AS amount,
                    t.txn_type,
                    t.counterparty_id,
                    strftime(ta.obs_ref_cutoff, '%Y-%m-%dT%H:%M:%SZ') AS eff_cutoff,
                    ta.eff_txn_cutoff
                FROM read_parquet('{TXN_GLOB}') t
                INNER JOIN (
                    SELECT account_id, eff_txn_cutoff, obs_ref_cutoff
                    FROM read_parquet('{elig_parquet.as_posix()}')
                    {where_cohort}
                ) ta ON t.account_id = ta.account_id
                WHERE CAST(t.transaction_timestamp AS TIMESTAMP) < ta.eff_txn_cutoff
            ) TO '{core_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        chk = con.execute(
            f"SELECT COUNT(*), MAX(EPOCH(ts) - EPOCH(eff_txn_cutoff)) FROM read_parquet('{core_pq.as_posix()}')"
        ).fetchone()
        n_core = int(chk[0])
        max_delta_s = float(chk[1]) if chk[1] is not None else -1.0
        assert max_delta_s < 0.0, f"Protocol B strict < cutoff violated in cohort {tag}: max_delta_s={max_delta_s}"
    finally:
        con.close()
        _clean_pb_tmp()

    if n_core == 0:
        return 0, shard_dir, -1.0

    ranges = [(0, 400_000_000)] if cohort_id is None else [(s, s + 49_999_999) for s in range(0, 400_000_000, 50_000_000)]
    n_joined_tot = 0
    for idx_r, (s0, s1) in enumerate(ranges):
        lo, hi = f"TXN_{s0:010d}", (f"TXN_{s1:010d}" if s1 < 399_999_999 else "TXN_9999999999")
        out_slice = shard_dir / f"joined_{idx_r}.parquet"
        con = _pb_duckdb()
        try:
            n_cr = int(
                con.execute(
                    f"SELECT COUNT(*) FROM read_parquet('{core_pq.as_posix()}') WHERE transaction_id >= '{lo}' AND transaction_id <= '{hi}'"
                ).fetchone()[0]
            )
            if n_cr == 0:
                continue
            con.execute(
                f"""
                COPY (
                    SELECT
                        c.transaction_id,
                        c.account_id,
                        c.ts_str,
                        c.ts,
                        EPOCH(c.ts) AS ts_epoch,
                        c.mcc_code,
                        c.channel,
                        c.amount,
                        c.txn_type,
                        c.counterparty_id,
                        c.eff_cutoff,
                        c.eff_txn_cutoff,
                        a.mnemonic_code,
                        a.latitude,
                        a.longitude,
                        a.ip_address,
                        CAST(a.balance_after_transaction AS DOUBLE) AS balance_after_transaction,
                        a.part_transaction_type,
                        a.atm_deposit_channel_code,
                        a.transaction_sub_type
                    FROM read_parquet('{core_pq.as_posix()}') c
                    INNER JOIN read_parquet('{TXN_ADD_GLOB}') a
                      ON c.transaction_id = a.transaction_id
                    WHERE c.transaction_id >= '{lo}' AND c.transaction_id <= '{hi}'
                      AND a.transaction_id >= '{lo}' AND a.transaction_id <= '{hi}'
                ) TO '{out_slice.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )
            n_jr = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_slice.as_posix()}')").fetchone()[0])
            assert n_jr == n_cr, f"1:1 PB join mismatch {tag} slice {idx_r}: {n_cr} vs {n_jr}"
            n_joined_tot += n_jr
        finally:
            con.close()
            _clean_pb_tmp()

    assert n_joined_tot == n_core
    if core_pq.exists():
        core_pq.unlink()
    return n_joined_tot, shard_dir, max_delta_s


def _extract_edges_from_shard_dir(
    shard_dir: Path,
    elig_ids_parquet: Path,
    out_edges_parquet: Path,
) -> None:
    """Aggregate pre-cutoff `(account_id, counterparty_id, txn_type)` directed edges preserving cutoff proof."""
    con = _pb_duckdb()
    try:
        glob_p = (shard_dir / "joined_*.parquet").as_posix()
        con.execute(
            f"""
            COPY (
                SELECT
                    t.account_id,
                    t.counterparty_id,
                    t.txn_type,
                    CASE
                        WHEN e.account_id IS NOT NULL THEN 'VERIFIED_INTERNAL_ACCOUNT'
                        WHEN regexp_matches(t.counterparty_id, '^ACCT_[0-9]+$') THEN 'UNRESOLVED_INTERNAL_LOOKING'
                        WHEN t.counterparty_id LIKE 'CP_FOREIGN_%' THEN 'FOREIGN_COUNTERPARTY'
                        WHEN t.counterparty_id LIKE 'CP_%' THEN 'DOMESTIC_EXTERNAL_COUNTERPARTY'
                        ELSE 'UNKNOWN_ENDPOINT'
                    END AS resolution_status,
                    COUNT(*)::BIGINT AS gross_txn_count,
                    COALESCE(SUM(CASE WHEN t.amount >= 0 THEN t.amount ELSE 0.0 END), 0.0)::DOUBLE AS gross_amount,
                    COUNT(*) FILTER (WHERE t.amount < 0)::BIGINT AS negative_txn_count,
                    COUNT(DISTINCT t.channel)::BIGINT AS distinct_channels,
                    COUNT(DISTINCT t.mcc_code)::BIGINT AS distinct_mccs,
                    ARG_MIN(t.transaction_id, t.ts_epoch) AS first_txn_id,
                    ARG_MAX(t.transaction_id, t.ts_epoch) AS last_txn_id,
                    MIN(t.ts) AS first_ts,
                    MAX(t.ts) AS last_ts,
                    MAX(t.eff_txn_cutoff) AS eff_txn_cutoff
                FROM read_parquet('{glob_p}') t
                LEFT JOIN read_parquet('{elig_ids_parquet.as_posix()}') e
                  ON t.counterparty_id = e.account_id
                WHERE t.counterparty_id IS NOT NULL
                  AND TRIM(t.counterparty_id) <> ''
                  AND t.counterparty_id <> 'BANK_INTEREST'
                GROUP BY 1, 2, 3, 4
            ) TO '{out_edges_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
    finally:
        con.close()
        _clean_pb_tmp()


def compute_module_f_pb(edges_p: Path, cps_p: Path, elig_ids_p: Path) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    """Pre-cutoff Counterparty Intelligence over `edges_pb.parquet` & `cps_pb.parquet` (ZERO `graph_v1`)."""
    con = _pb_duckdb()
    try:
        sql = f"""
        WITH accts AS (SELECT DISTINCT account_id FROM read_parquet('{elig_ids_p.as_posix()}')),
        e_joined AS (
            SELECT
                e.account_id,
                e.counterparty_id,
                e.txn_type,
                e.resolution_status,
                e.gross_txn_count::DOUBLE AS cnt,
                e.gross_amount::DOUBLE AS vol,
                e.negative_txn_count::DOUBLE AS neg_cnt,
                EPOCH(e.first_ts) AS first_ep,
                EPOCH(e.last_ts) AS last_ep,
                COALESCE(c.linked_account_count, 1)::DOUBLE AS cp_linked_accts
            FROM read_parquet('{edges_p.as_posix()}') e
            INNER JOIN accts a ON e.account_id = a.account_id
            LEFT JOIN read_parquet('{cps_p.as_posix()}') c ON e.counterparty_id = c.counterparty_id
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
                COALESCE(MAX(cp_cnt), 0.0) AS mf_cp_cnt_max
            FROM cp_ranked
            GROUP BY account_id
        )
        SELECT
            a.account_id,
            COALESCE(g.mf_cp_total_nuniq, 0.0) AS mf_cp_total_nuniq,
            COALESCE(g.mf_unique_senders, 0.0) AS mf_unique_senders,
            COALESCE(g.mf_unique_receivers, 0.0) AS mf_unique_receivers,
            COALESCE(g.mf_bidirectional_cps, 0.0) AS mf_bidirectional_cps,
            COALESCE(g.mf_bidirectional_cps / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_bidirectional_cp_ratio,
            COALESCE(g.mf_unique_senders / NULLIF(g.mf_unique_receivers, 0.0), 0.0) AS mf_sender_to_receiver_ratio,
            COALESCE(g.mf_unique_senders - g.mf_unique_receivers, 0.0) AS mf_sender_minus_receiver,
            COALESCE(g.mf_cp_vol_hhi, 0.0) AS mf_cp_vol_hhi,
            COALESCE(g.mf_cp_cnt_hhi, 0.0) AS mf_cp_cnt_hhi,
            COALESCE(g.mf_cp_vol_entropy, 0.0) AS mf_cp_vol_entropy,
            COALESCE(g.mf_cp_cnt_entropy, 0.0) AS mf_cp_cnt_entropy,
            COALESCE(g.mf_cp_vol_entropy / NULLIF(LN(GREATEST(g.mf_cp_total_nuniq, 2.0)), 0.0), 0.0) AS mf_cp_norm_entropy,
            COALESCE(g.mf_cp_top1_vol_share, 0.0) AS mf_cp_top1_vol_share,
            COALESCE(g.mf_cp_top3_vol_share, 0.0) AS mf_cp_top3_vol_share,
            COALESCE(g.mf_cp_top5_vol_share, 0.0) AS mf_cp_top5_vol_share,
            COALESCE(g.mf_cp_top10_vol_share, 0.0) AS mf_cp_top10_vol_share,
            COALESCE(g.mf_cp_top1_cnt_share, 0.0) AS mf_cp_top1_cnt_share,
            COALESCE(g.mf_cp_top3_cnt_share, 0.0) AS mf_cp_top3_cnt_share,
            COALESCE(g.mf_cp_top5_cnt_share, 0.0) AS mf_cp_top5_cnt_share,
            COALESCE(GREATEST(LEAST(g._gini_raw, 1.0), 0.0), 0.0) AS mf_cp_vol_gini,
            COALESCE(g.mf_single_txn_cps, 0.0) AS mf_single_txn_cps,
            COALESCE(g.mf_single_txn_cps / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_single_txn_cp_ratio,
            COALESCE(g.mf_repeat5_cps, 0.0) AS mf_repeat5_cps,
            COALESCE(g.mf_repeat5_cps / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_repeat5_cp_ratio,
            COALESCE(g.mf_cp_internal_verified_cnt, 0.0) AS mf_cp_internal_verified_cnt,
            COALESCE(g.mf_cp_internal_unresolved_cnt, 0.0) AS mf_cp_internal_unresolved_cnt,
            COALESCE(g.mf_cp_domestic_ext_cnt, 0.0) AS mf_cp_domestic_ext_cnt,
            COALESCE(g.mf_cp_foreign_cnt, 0.0) AS mf_cp_foreign_cnt,
            COALESCE(g._internal_vol / NULLIF(g._all_cp_vol, 0.0), 0.0) AS mf_cp_internal_vol_share,
            COALESCE(g._foreign_vol / NULLIF(g._all_cp_vol, 0.0), 0.0) AS mf_cp_foreign_vol_share,
            COALESCE(g.mf_cp_internal_verified_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_internal_ratio,
            COALESCE(g.mf_cp_foreign_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_foreign_ratio,
            COALESCE(g.mf_cp_shared_acct_deg_mean, 0.0) AS mf_cp_shared_acct_deg_mean,
            COALESCE(g.mf_cp_shared_acct_deg_max, 0.0) AS mf_cp_shared_acct_deg_max,
            COALESCE(g.mf_cp_shared_acct_deg_p90, 0.0) AS mf_cp_shared_acct_deg_p90,
            COALESCE(g.mf_cp_shared_ge2_cnt, 0.0) AS mf_cp_shared_ge2_cnt,
            COALESCE(g.mf_cp_shared_ge10_cnt, 0.0) AS mf_cp_shared_ge10_cnt,
            COALESCE(g.mf_cp_shared_ge50_cnt, 0.0) AS mf_cp_shared_ge50_cnt,
            COALESCE(g.mf_cp_shared_ge2_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_shared_ge2_ratio,
            COALESCE(g.mf_cp_rel_span_mean_days, 0.0) AS mf_cp_rel_span_mean_days,
            COALESCE(g.mf_cp_rel_span_max_days, 0.0) AS mf_cp_rel_span_max_days,
            COALESCE(g.mf_cp_one_day_rel_cnt, 0.0) AS mf_cp_one_day_rel_cnt,
            COALESCE(g.mf_cp_one_day_rel_cnt / NULLIF(g.mf_cp_total_nuniq, 0.0), 0.0) AS mf_cp_one_day_rel_ratio,
            COALESCE(g.mf_cp_vol_std, 0.0) AS mf_cp_vol_std,
            COALESCE(g.mf_cp_vol_mean, 0.0) AS mf_cp_vol_mean,
            COALESCE(g.mf_cp_vol_max, 0.0) AS mf_cp_vol_max,
            COALESCE(g.mf_cp_vol_max / NULLIF(g.mf_cp_vol_mean, 0.0), 0.0) AS mf_cp_vol_spike_ratio,
            COALESCE(g.mf_cp_cnt_mean, 0.0) AS mf_cp_cnt_mean,
            COALESCE(g.mf_cp_cnt_max, 0.0) AS mf_cp_cnt_max
        FROM accts a
        LEFT JOIN gini_parts g ON a.account_id = g.account_id;
        """
        df = con.execute(sql).df().fillna(0.0)
    finally:
        con.close()
        _clean_pb_tmp()

    specs = [
        FeatureSpec(
            feature_name=c,
            module="F_Counterparty_Intelligence_PB",
            formula=f"Pre-cutoff bipartite counterparty statistic ({c})",
            description=f"Strict Protocol B (ts < eff_txn_cutoff) counterparty metric: {c}",
            input_columns="account_id,counterparty_id,amount,txn_type,eff_txn_cutoff",
            source_table="features/v5_research/protocol_b/graph/edges_pb.parquet",
            behavioural_pattern="counterparty_concentration_reuse_taxonomy",
            temporal_cutoff="protocol_b_strict_lt_cutoff",
            leakage_risk="LOW_PRE_CUTOFF_GRAPH_ONLY",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs


def _sparse_pagerank(adj: sparse.csr_matrix, alpha: float = 0.85, max_iter: int = 35, tol: float = 1e-6) -> np.ndarray:
    n = adj.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out_deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(out_deg > 0, 1.0 / np.maximum(out_deg, 1e-12), 0.0)
    P_T = (sparse.diags(inv_deg) @ adj).T.tocsr()
    dangling = (out_deg == 0).astype(np.float64)
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - alpha) / n
    for _ in range(max_iter):
        dang_sum = alpha * float(np.dot(pr, dangling)) / n
        nxt = alpha * (P_T @ pr) + teleport + dang_sum
        if np.abs(nxt - pr).sum() < tol:
            pr = nxt
            break
        pr = nxt
    return (pr * n).astype(np.float32)


def _sparse_hits(adj: sparse.csr_matrix, max_iter: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    n = adj.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    adj_t = adj.T.tocsr()
    hub = np.ones(n, dtype=np.float64) / np.sqrt(n)
    auth = np.ones(n, dtype=np.float64) / np.sqrt(n)
    for _ in range(max_iter):
        auth = adj_t @ hub
        an = np.linalg.norm(auth)
        if an > 0:
            auth /= an
        hub = adj @ auth
        hn = np.linalg.norm(hub)
        if hn > 0:
            hub /= hn
    return (hub * np.sqrt(n)).astype(np.float32), (auth * np.sqrt(n)).astype(np.float32)


def compute_module_g_pb(edges_p: Path, elig_accounts: List[str]) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    """Pre-cutoff sparse bipartite & internal topology over `edges_pb.parquet` (ZERO `graph_v1`)."""
    all_accts = list(elig_accounts)
    acct_to_idx = {a: i for i, a in enumerate(all_accts)}
    n_acct = len(all_accts)

    edf = pd.read_parquet(edges_p, columns=["account_id", "counterparty_id", "txn_type", "resolution_status", "gross_txn_count", "gross_amount"])
    edf = edf[edf["account_id"].isin(acct_to_idx)].copy()
    cps_list = edf["counterparty_id"].unique().tolist()
    cp_to_idx = {c: i for i, c in enumerate(cps_list)}
    n_cp = max(len(cps_list), 1)

    edf["a_idx"] = edf["account_id"].map(acct_to_idx).astype(np.int32)
    edf["c_idx"] = edf["counterparty_id"].map(cp_to_idx).astype(np.int32)
    w_vol = np.log1p(np.maximum(edf["gross_amount"].to_numpy(dtype=np.float64), 0.0))
    in_mask = (edf["txn_type"] == "C").to_numpy()
    out_mask = (edf["txn_type"] == "D").to_numpy()

    B_all = sparse.csr_matrix((w_vol + 1.0, (edf["a_idx"].to_numpy(), edf["c_idx"].to_numpy())), shape=(n_acct, n_cp), dtype=np.float64)
    B_all.sum_duplicates()
    B_bin = (B_all > 0).astype(np.float64)
    B_in = sparse.csr_matrix((w_vol[in_mask] + 1.0, (edf["a_idx"].to_numpy()[in_mask], edf["c_idx"].to_numpy()[in_mask])), shape=(n_acct, n_cp), dtype=np.float64)
    B_in.sum_duplicates()
    B_out = sparse.csr_matrix((w_vol[out_mask] + 1.0, (edf["a_idx"].to_numpy()[out_mask], edf["c_idx"].to_numpy()[out_mask])), shape=(n_acct, n_cp), dtype=np.float64)
    B_out.sum_duplicates()

    N = n_acct + n_cp
    c_rows = edf["c_idx"].to_numpy()[in_mask] + n_acct
    c_cols = edf["a_idx"].to_numpy()[in_mask]
    d_rows = edf["a_idx"].to_numpy()[out_mask]
    d_cols = edf["c_idx"].to_numpy()[out_mask] + n_acct
    G_dir = sparse.csr_matrix(
        (np.concatenate([w_vol[in_mask] + 1.0, w_vol[out_mask] + 1.0]), (np.concatenate([c_rows, d_rows]), np.concatenate([c_cols, d_cols]))),
        shape=(N, N),
        dtype=np.float64,
    )
    G_dir.sum_duplicates()

    pr_fwd = _sparse_pagerank(G_dir)[:n_acct]
    pr_rev = _sparse_pagerank(G_dir.T.tocsr())[:n_acct]
    hub_sc, auth_sc = _sparse_hits(G_dir)
    hub_acct, auth_acct = hub_sc[:n_acct], auth_sc[:n_acct]

    G_undir = (G_dir + G_dir.T) > 0
    _, labels = connected_components(G_undir, directed=False, return_labels=True)
    acct_comp_size = np.bincount(labels)[labels[:n_acct]].astype(np.float32)

    acct_deg = np.asarray(B_bin.sum(axis=1)).ravel().astype(np.float32)
    cp_deg = np.asarray(B_bin.sum(axis=0)).ravel().astype(np.float64)
    weighted_deg_in = np.asarray(B_in.sum(axis=1)).ravel().astype(np.float32)
    weighted_deg_out = np.asarray(B_out.sum(axis=1)).ravel().astype(np.float32)

    aa_weights = np.where(cp_deg > 1.0, 1.0 / np.log1p(cp_deg), 0.0)
    two_hop_aa_score = np.asarray(B_bin @ aa_weights).ravel().astype(np.float32)
    two_hop_raw_links = np.asarray(B_bin @ np.maximum(cp_deg - 1.0, 0.0)).ravel().astype(np.float32)
    two_hop_shared_cp_cnt = np.asarray(B_bin @ (cp_deg >= 2).astype(np.float64)).ravel().astype(np.float32)
    cp_inv = np.where(cp_deg > 0, 1.0 / cp_deg, 0.0)
    co_acct_proj_weight = np.asarray((B_bin @ sparse.diags(cp_inv)) @ (B_bin.T @ acct_deg)).ravel().astype(np.float32)

    n_svd = min(24, max(2, B_all.shape[0] - 1), max(2, B_all.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_svd, n_iter=7, random_state=RANDOM_SEED)
    dr = np.where(acct_deg > 0, 1.0 / np.sqrt(np.maximum(acct_deg, 1.0)), 0.0)
    dc = np.where(cp_deg > 0, 1.0 / np.sqrt(np.maximum(cp_deg, 1.0)), 0.0)
    emb = svd.fit_transform(sparse.diags(dr) @ B_all @ sparse.diags(dc)).astype(np.float32)
    emb24 = np.zeros((n_acct, 24), dtype=np.float32)
    emb24[:, :n_svd] = emb

    int_edf = edf[edf["resolution_status"] == "VERIFIED_INTERNAL_ACCOUNT"].copy()
    int_in_deg = np.zeros(n_acct, dtype=np.float32)
    int_out_deg = np.zeros(n_acct, dtype=np.float32)
    int_pr = np.zeros(n_acct, dtype=np.float32)
    int_2hop_cycles = np.zeros(n_acct, dtype=np.float32)
    int_triangles = np.zeros(n_acct, dtype=np.float32)
    int_comp_size = np.ones(n_acct, dtype=np.float32)

    if not int_edf.empty:
        int_edf["dst_a_idx"] = int_edf["counterparty_id"].map(acct_to_idx)
        int_edf = int_edf.dropna(subset=["dst_a_idx"])
        int_edf["dst_a_idx"] = int_edf["dst_a_idx"].astype(np.int32)
        in_i = int_edf[int_edf["txn_type"] == "C"]
        out_i = int_edf[int_edf["txn_type"] == "D"]
        r_int = np.concatenate([in_i["dst_a_idx"].to_numpy(), out_i["a_idx"].to_numpy()])
        c_int = np.concatenate([in_i["a_idx"].to_numpy(), out_i["dst_a_idx"].to_numpy()])
        if len(r_int) > 0:
            G_int = sparse.csr_matrix((np.ones(len(r_int)), (r_int, c_int)), shape=(n_acct, n_acct), dtype=np.float64)
            G_int.sum_duplicates()
            G_int_bin = (G_int > 0).astype(np.float64)
            int_in_deg = np.asarray(G_int_bin.sum(axis=0)).ravel().astype(np.float32)
            int_out_deg = np.asarray(G_int_bin.sum(axis=1)).ravel().astype(np.float32)
            int_pr = _sparse_pagerank(G_int)
            int_2hop_cycles = (G_int_bin @ G_int_bin).diagonal().astype(np.float32)
            U_int = ((G_int_bin + G_int_bin.T) > 0).astype(np.float64)
            int_triangles = ((U_int @ U_int).multiply(U_int).sum(axis=1)).A1.astype(np.float32) / 2.0
            _, int_lbls = connected_components(U_int, directed=False, return_labels=True)
            int_comp_size = np.bincount(int_lbls)[int_lbls].astype(np.float32)

    data: Dict[str, Any] = {
        "account_id": all_accts,
        "mg_bp_deg": acct_deg,
        "mg_bp_weighted_in": weighted_deg_in,
        "mg_bp_weighted_out": weighted_deg_out,
        "mg_bp_weighted_total": weighted_deg_in + weighted_deg_out,
        "mg_bp_pagerank": pr_fwd,
        "mg_bp_rev_pagerank": pr_rev,
        "mg_bp_pr_ratio": pr_fwd / np.maximum(pr_rev, 1e-6),
        "mg_bp_hits_hub": hub_acct,
        "mg_bp_hits_auth": auth_acct,
        "mg_bp_hits_ratio": hub_acct / np.maximum(auth_acct, 1e-6),
        "mg_bp_comp_size": acct_comp_size,
        "mg_bp_log_comp_size": np.log1p(acct_comp_size),
        "mg_bp_2hop_aa_score": two_hop_aa_score,
        "mg_bp_2hop_raw_links": two_hop_raw_links,
        "mg_bp_2hop_shared_cp_cnt": two_hop_shared_cp_cnt,
        "mg_bp_2hop_coacct_deg_proj": co_acct_proj_weight,
        "mg_bp_emb_norm": np.linalg.norm(emb24, axis=1),
        "mg_int_in_deg": int_in_deg,
        "mg_int_out_deg": int_out_deg,
        "mg_int_total_deg": int_in_deg + int_out_deg,
        "mg_int_pagerank": int_pr,
        "mg_int_2cycles": int_2hop_cycles,
        "mg_int_triangles": int_triangles,
        "mg_int_comp_size": int_comp_size,
        "mg_int_clustering_proxy": int_triangles / np.maximum((int_in_deg + int_out_deg) * (int_in_deg + int_out_deg - 1.0) / 2.0, 1.0),
    }
    for j in range(24):
        data[f"mg_svd_emb_{j:02d}"] = emb24[:, j]
    data["mg_svd_l1_norm"] = np.abs(emb24).sum(axis=1)
    data["mg_svd_max_comp"] = emb24.max(axis=1)
    data["mg_svd_min_comp"] = emb24.min(axis=1)
    data["mg_svd_energy_top4"] = np.sum(emb24[:, :4] ** 2, axis=1) / np.maximum(np.sum(emb24 ** 2, axis=1), 1e-8)
    data["mg_bp_aa_per_deg"] = two_hop_aa_score / np.maximum(acct_deg, 1.0)
    data["mg_bp_shared_cp_ratio"] = two_hop_shared_cp_cnt / np.maximum(acct_deg, 1.0)
    data["mg_bp_raw_links_per_deg"] = two_hop_raw_links / np.maximum(acct_deg, 1.0)
    data["mg_bp_deg_x_pr"] = np.log1p(acct_deg) * pr_fwd
    data["mg_bp_in_out_bal_ratio"] = weighted_deg_in / np.maximum(weighted_deg_out, 1.0)
    data["mg_int_deg_share_of_bp"] = (int_in_deg + int_out_deg) / np.maximum(acct_deg, 1.0)
    data["mg_int_cycle_rate"] = int_2hop_cycles / np.maximum(int_in_deg + int_out_deg, 1.0)
    data["mg_int_is_isolated"] = ((int_in_deg + int_out_deg) == 0).astype(np.float32)
    data["mg_bp_is_isolated"] = (acct_deg == 0).astype(np.float32)
    data["mg_bp_pr_minus_rev"] = pr_fwd - pr_rev
    data["mg_bp_hits_diff"] = hub_acct - auth_acct
    data["mg_bp_coacct_proj_log"] = np.log1p(co_acct_proj_weight)

    df = pd.DataFrame(data)
    specs = [
        FeatureSpec(
            feature_name=c,
            module="G_Graph_Topology_PB",
            formula=f"Pre-cutoff sparse bipartite/internal topology ({c})",
            description=f"Strict Protocol B graph centrality or spectral SVD feature: {c}",
            input_columns="edges_pb.parquet",
            source_table="features/v5_research/protocol_b/graph/edges_pb.parquet",
            behavioural_pattern="network_centrality_2hop_spectral_embedding",
            temporal_cutoff="protocol_b_strict_lt_cutoff",
            leakage_risk="LOW_PRE_CUTOFF_GRAPH_ONLY",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs


def compute_module_h_pb(edges_p: Path, elig_ids_p: Path) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    """Pre-cutoff Temporal Graph Motifs over `edges_pb.parquet` (ZERO `graph_v1`)."""
    con = _pb_duckdb()
    try:
        sql = f"""
        WITH accts AS (SELECT DISTINCT account_id FROM read_parquet('{elig_ids_p.as_posix()}')),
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
                EPOCH(e.first_ts) AS f_ep,
                EPOCH(e.last_ts) AS l_ep
            FROM read_parquet('{edges_p.as_posix()}') e
            INNER JOIN accts a ON e.account_id = a.account_id
        ),
        in_e AS (SELECT * FROM e WHERE txn_type = 'C'),
        out_e AS (SELECT * FROM e WHERE txn_type = 'D'),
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
            COALESCE(i.mh_in_edge_cnt, 0.0) AS mh_in_edge_cnt,
            COALESCE(i.mh_in_burst_24h_edges, 0.0) AS mh_in_burst_24h_edges,
            COALESCE(i.mh_in_burst_7d_edges, 0.0) AS mh_in_burst_7d_edges,
            COALESCE(i.mh_in_repeat_3d_edges, 0.0) AS mh_in_repeat_3d_edges,
            COALESCE(i.mh_in_burst_24h_edges / NULLIF(i.mh_in_edge_cnt, 0.0), 0.0) AS mh_in_burst_24h_ratio,
            COALESCE(i.mh_in_burst_7d_edges / NULLIF(i.mh_in_edge_cnt, 0.0), 0.0) AS mh_in_burst_7d_ratio,
            COALESCE(i.mh_in_edge_span_mean_days, 0.0) AS mh_in_edge_span_mean_days,
            COALESCE(i.mh_in_edge_rate_mean, 0.0) AS mh_in_edge_rate_mean,
            COALESCE(i.mh_in_edge_rate_max, 0.0) AS mh_in_edge_rate_max,
            COALESCE(i.mh_in_neg_edge_txns, 0.0) AS mh_in_neg_edge_txns,
            COALESCE(o.mh_out_edge_cnt, 0.0) AS mh_out_edge_cnt,
            COALESCE(o.mh_out_burst_24h_edges, 0.0) AS mh_out_burst_24h_edges,
            COALESCE(o.mh_out_burst_7d_edges, 0.0) AS mh_out_burst_7d_edges,
            COALESCE(o.mh_out_repeat_3d_edges, 0.0) AS mh_out_repeat_3d_edges,
            COALESCE(o.mh_out_burst_24h_edges / NULLIF(o.mh_out_edge_cnt, 0.0), 0.0) AS mh_out_burst_24h_ratio,
            COALESCE(o.mh_out_burst_7d_edges / NULLIF(o.mh_out_edge_cnt, 0.0), 0.0) AS mh_out_burst_7d_ratio,
            COALESCE(o.mh_out_edge_span_mean_days, 0.0) AS mh_out_edge_span_mean_days,
            COALESCE(o.mh_out_edge_rate_mean, 0.0) AS mh_out_edge_rate_mean,
            COALESCE(o.mh_out_edge_rate_max, 0.0) AS mh_out_edge_rate_max,
            COALESCE(o.mh_out_neg_edge_txns, 0.0) AS mh_out_neg_edge_txns,
            COALESCE((i.mh_in_edge_cnt + 1.0) * (o.mh_out_edge_cnt + 1.0), 0.0) AS mh_gather_scatter_degree_product,
            COALESCE(ABS(COALESCE(i.mh_in_edge_cnt, 0.0) - COALESCE(o.mh_out_edge_cnt, 0.0)) / NULLIF(COALESCE(i.mh_in_edge_cnt, 0.0) + COALESCE(o.mh_out_edge_cnt, 0.0), 0.0), 0.0) AS mh_gather_scatter_asym,
            CASE WHEN i._in_max_l > 0 AND o._out_max_l > 0 THEN GREATEST(LEAST(i._in_max_l, o._out_max_l) - GREATEST(i._in_min_f, o._out_min_f), 0.0) / 86400.0 ELSE 0.0 END AS mh_in_out_temporal_overlap_days,
            CASE WHEN i._in_min_f > 0 AND o._out_min_f > 0 THEN (o._out_min_f - i._in_min_f) / 86400.0 ELSE 0.0 END AS mh_first_out_minus_first_in_days,
            CASE WHEN i._in_max_l > 0 AND o._out_max_l > 0 THEN (o._out_max_l - i._in_max_l) / 86400.0 ELSE 0.0 END AS mh_last_out_minus_last_in_days,
            COALESCE(o._out_vol_sum / NULLIF(i._in_vol_sum, 0.0), 0.0) AS mh_edge_vol_out_in_ratio,
            COALESCE(r.mh_int_2hop_pairs, 0.0) AS mh_int_2hop_pairs,
            COALESCE(r.mh_int_roundtrip_pairs, 0.0) AS mh_int_roundtrip_pairs,
            COALESCE(r.mh_int_sync_24h_relays, 0.0) AS mh_int_sync_24h_relays,
            COALESCE(r.mh_int_7d_handoffs, 0.0) AS mh_int_7d_handoffs,
            COALESCE(r.mh_int_sync_24h_relays / NULLIF(r.mh_int_2hop_pairs, 0.0), 0.0) AS mh_int_sync_24h_ratio,
            COALESCE(r.mh_int_roundtrip_pairs / NULLIF(r.mh_int_2hop_pairs, 0.0), 0.0) AS mh_int_roundtrip_share,
            COALESCE(ap.mh_edges_with_neg_cnt, 0.0) AS mh_edges_with_neg_cnt,
            COALESCE(ap.mh_edge_mean_channels, 0.0) AS mh_edge_mean_channels,
            COALESCE(ap.mh_edge_max_channels, 0.0) AS mh_edge_max_channels,
            COALESCE(ap.mh_edge_mean_mccs, 0.0) AS mh_edge_mean_mccs,
            COALESCE(ap.mh_edge_max_mccs, 0.0) AS mh_edge_max_mccs,
            COALESCE(ap.mh_multi_ch_edges_cnt, 0.0) AS mh_multi_ch_edges_cnt,
            COALESCE(ap.mh_multi_ch_edges_cnt / NULLIF(COALESCE(i.mh_in_edge_cnt, 0.0) + COALESCE(o.mh_out_edge_cnt, 0.0), 0.0), 0.0) AS mh_multi_ch_edge_ratio,
            COALESCE(GREATEST(i.mh_in_edge_rate_max, o.mh_out_edge_rate_max), 0.0) AS mh_combined_peak_edge_velocity,
            COALESCE(i.mh_in_burst_24h_edges, 0.0) + COALESCE(o.mh_out_burst_24h_edges, 0.0) AS mh_total_burst_24h_edges,
            COALESCE(i.mh_in_burst_7d_edges, 0.0) + COALESCE(o.mh_out_burst_7d_edges, 0.0) AS mh_total_burst_7d_edges
        FROM accts a
        LEFT JOIN in_prof i ON a.account_id = i.account_id
        LEFT JOIN out_prof o ON a.account_id = o.account_id
        LEFT JOIN relay_2hop r ON a.account_id = r.account_id
        LEFT JOIN all_prof ap ON a.account_id = ap.account_id;
        """
        df = con.execute(sql).df().fillna(0.0)
    finally:
        con.close()
        _clean_pb_tmp()

    specs = [
        FeatureSpec(
            feature_name=c,
            module="H_Graph_Temporal_Motifs_PB",
            formula=f"Pre-cutoff edge timing/relay SQL for {c}",
            description=f"Strict Protocol B temporal motif or 2-hop relay signal: {c}",
            input_columns="edges_pb.parquet",
            source_table="features/v5_research/protocol_b/graph/edges_pb.parquet",
            behavioural_pattern="gather_scatter_synchronized_relay_motif",
            temporal_cutoff="protocol_b_strict_lt_cutoff",
            leakage_risk="LOW_PRE_CUTOFF_GRAPH_ONLY",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs


def compute_module_l_pb_audited(cutoff_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    """
    Strictly As-Of Audited Protocol B Account & Customer Profile Features:
      - Computes `ml_account_age_days` against `obs_ref_cutoff` (strictly `>= 0` across eligible cohort).
      - Clamps `effective_rel_dt = LEAST(rel_dt, open_dt)` so post-opening CRM overwrites cannot leak future dates.
      - Strictly EXCLUDES: account_status, freeze_date, unfreeze_date, last_mobile_update_date,
        last_kyc_date, kyc_compliant, address_last_update_date, passbook_last_update_date,
        accounts.*_avg_balance (replaced by dynamic Module K pre-cutoff trajectories), and PII.
    """
    elig = cutoff_df[cutoff_df["pb_eligible"]][["account_id", "customer_id", "obs_ref_cutoff"]].copy()
    accts = pd.read_parquet(
        ACCOUNTS_PATH,
        columns=[
            "account_id",
            "account_opening_date",
            "branch_pin",
            "nomination_flag",
            "cheque_allowed",
            "cheque_availed",
            "num_chequebooks",
            "rural_branch",
        ],
    )
    accts_add = pd.read_parquet(ACCOUNTS_ADD_PATH, columns=["account_id", "scheme_code"])
    cust = pd.read_parquet(
        CUSTOMERS_PATH,
        columns=[
            "customer_id",
            "relationship_start_date",
            "pan_available",
            "aadhaar_available",
            "passport_available",
            "mobile_banking_flag",
            "internet_banking_flag",
            "atm_card_flag",
            "demat_flag",
            "credit_card_flag",
            "fastag_flag",
            "customer_pin",
            "permanent_pin",
        ],
    )
    demo = pd.read_parquet(DEMOGRAPHICS_PATH, columns=["customer_id", "joint_account_flag"])
    prod = pd.read_parquet(PRODUCT_DETAILS_PATH)

    df = (
        elig.merge(accts, on="account_id", how="left")
        .merge(accts_add, on="account_id", how="left")
        .merge(cust, on="customer_id", how="left")
        .merge(demo, on="customer_id", how="left")
        .merge(prod, on="customer_id", how="left")
    )

    cut_dt = pd.to_datetime(df["obs_ref_cutoff"], errors="coerce")
    open_dt = pd.to_datetime(df["account_opening_date"], errors="coerce")
    raw_rel_dt = pd.to_datetime(df["relationship_start_date"], errors="coerce")
    eff_rel_dt = raw_rel_dt.where(raw_rel_dt <= open_dt, open_dt)

    out = pd.DataFrame({"account_id": df["account_id"]})
    out["ml_account_age_days"] = ((cut_dt - open_dt).dt.total_seconds() / 86400.0).clip(lower=0.0).fillna(0.0)
    out["ml_cust_rel_days"] = ((cut_dt - eff_rel_dt).dt.total_seconds() / 86400.0).clip(lower=0.0).fillna(0.0)
    out["ml_acct_to_cust_age_ratio"] = out["ml_account_age_days"] / np.maximum(out["ml_cust_rel_days"], 1.0)
    out["ml_is_new_acct_180d"] = (out["ml_account_age_days"] <= 180.0).astype(np.float32)
    out["ml_is_new_acct_365d"] = (out["ml_account_age_days"] <= 365.0).astype(np.float32)

    def _yn(s: pd.Series) -> np.ndarray:
        return s.astype(str).str.upper().isin(["Y", "YES", "1", "TRUE"]).astype(np.float32).to_numpy()

    out["ml_nomination_flag"] = _yn(df["nomination_flag"])
    out["ml_cheque_allowed_flag"] = _yn(df["cheque_allowed"])
    out["ml_cheque_availed_flag"] = _yn(df["cheque_availed"])
    out["ml_num_chequebooks"] = pd.to_numeric(df["num_chequebooks"], errors="coerce").fillna(0.0)
    out["ml_rural_branch_flag"] = _yn(df["rural_branch"])
    out["ml_joint_account_flag"] = _yn(df["joint_account_flag"])
    out["ml_high_risk_scheme"] = (df["scheme_code"].astype(str) == "PMJDY").astype(np.float32)

    out["ml_jpm_doc_completeness_cnt"] = _yn(df["pan_available"]) + _yn(df["aadhaar_available"]) + _yn(df["passport_available"])
    out["ml_jpm_digital_product_cnt"] = (
        _yn(df["mobile_banking_flag"])
        + _yn(df["internet_banking_flag"])
        + _yn(df["atm_card_flag"])
        + _yn(df["demat_flag"])
        + _yn(df["credit_card_flag"])
        + _yn(df["fastag_flag"])
    )
    out["ml_mobile_banking_flag"] = _yn(df["mobile_banking_flag"])
    out["ml_internet_banking_flag"] = _yn(df["internet_banking_flag"])

    out["ml_pin_branch_vs_cust_mismatch"] = (df["branch_pin"].astype(str).fillna("") != df["customer_pin"].astype(str).fillna("")).astype(np.float32)
    out["ml_pin_cust_vs_perm_mismatch"] = (df["customer_pin"].astype(str).fillna("") != df["permanent_pin"].astype(str).fillna("")).astype(np.float32)

    for c in ["loan_sum", "loan_count", "cc_sum", "od_sum", "ka_sum", "sa_sum", "sa_count"]:
        out[f"ml_prod_{c}"] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    out["ml_cust_account_count"] = df.groupby("customer_id")["account_id"].transform("count").fillna(1.0).astype(np.float32)

    for col in out.columns:
        assert col not in PB_FORBIDDEN_STATIC_FIELDS and col not in FORBIDDEN_DEMOGRAPHIC_COLS and col not in FORBIDDEN_TARGET_OR_LEAKAGE_COLS

    specs = [
        FeatureSpec(
            feature_name=c,
            module="L_Account_Customer_PB_Audited",
            formula=f"As-of audited static/opening feature ({c})",
            description=f"Protocol B audited profile feature excluding post-cutoff KYC/mobile/freeze/snapshot fields: {c}",
            input_columns="accounts,customers,product_details,demographics(non-PII)",
            source_table="data/accounts+customers+product_details",
            behavioural_pattern="new_account_opening_profile_confidence",
            temporal_cutoff="protocol_b_obs_ref_cutoff",
            leakage_risk="LOW_AS_OF_AUDITED",
        )
        for c in out.columns
        if c != "account_id"
    ]
    return out, specs


def compute_module_m_pb_audited(edges_p: Path, elig_ids_p: Path, mod_k_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    """
    Strictly Pre-Cutoff Label-Free Branch Structural Intelligence:
      - Uses ONLY `edges_pb.parquet` (ts < eff_txn_cutoff), `branch.parquet`, and pre-cutoff Module K balance (`mk_bal_mean`)
        rather than `data/graph_v1/` or end-of-extract snapshot `accounts.avg_balance`.
    """
    con = _pb_duckdb()
    try:
        con.register("mod_k_ref", mod_k_df[["account_id", "mk_bal_mean"]])
        sql = f"""
        WITH accts_el AS (
            SELECT a.account_id, a.branch_code, a.rural_branch, COALESCE(k.mk_bal_mean, 0.0) AS pre_bal_mean
            FROM read_parquet('{elig_ids_p.as_posix()}') e
            JOIN read_parquet('{ACCOUNTS_PATH.as_posix()}') a ON e.account_id = a.account_id
            LEFT JOIN mod_k_ref k ON e.account_id = k.account_id
        ),
        acct_graph AS (
            SELECT
                account_id,
                SUM(gross_txn_count)::DOUBLE AS a_txns,
                SUM(gross_amount)::DOUBLE AS a_vol,
                COUNT(DISTINCT counterparty_id)::DOUBLE AS a_cps
            FROM read_parquet('{edges_p.as_posix()}')
            GROUP BY account_id
        ),
        br_acct_stats AS (
            SELECT
                a.branch_code,
                COUNT(*)::DOUBLE AS mm_br_acct_cnt,
                COALESCE(AVG(a.pre_bal_mean), 0.0) AS mm_br_pre_bal_mean,
                COALESCE(STDDEV_SAMP(a.pre_bal_mean), 0.0) AS mm_br_pre_bal_std,
                COALESCE(SUM(ag.a_txns), 0.0) AS mm_br_total_txns,
                COALESCE(SUM(ag.a_vol), 0.0) AS mm_br_total_vol,
                COALESCE(AVG(ag.a_vol), 0.0) AS mm_br_acct_vol_mean,
                COALESCE(AVG(ag.a_cps), 0.0) AS mm_br_acct_cps_mean,
                COALESCE(MAX(ag.a_vol), 0.0) AS mm_br_acct_vol_max
            FROM accts_el a
            LEFT JOIN acct_graph ag ON a.account_id = ag.account_id
            GROUP BY a.branch_code
        ),
        br_cp_overlap AS (
            SELECT
                a.branch_code,
                COUNT(DISTINCT e.counterparty_id)::DOUBLE AS mm_br_distinct_cps,
                COUNT(*)::DOUBLE AS mm_br_edge_rows
            FROM accts_el a
            JOIN read_parquet('{edges_p.as_posix()}') e ON a.account_id = e.account_id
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
            COALESCE(bs.mm_br_pre_bal_mean, 0.0) AS mm_br_pre_bal_mean,
            COALESCE(bs.mm_br_pre_bal_std, 0.0) AS mm_br_pre_bal_std,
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
            COALESCE((a.pre_bal_mean - bs.mm_br_pre_bal_mean) / NULLIF(bs.mm_br_pre_bal_std, 0.0), 0.0) AS mm_acct_pre_bal_vs_branch_z,
            COALESCE(ag.a_vol / NULLIF(bs.mm_br_acct_vol_mean, 0.0), 0.0) AS mm_acct_vol_vs_branch_mean_ratio,
            COALESCE(ag.a_txns / NULLIF(bs.mm_br_total_txns, 0.0), 0.0) AS mm_acct_share_of_branch_txns,
            COALESCE(ag.a_vol / NULLIF(bs.mm_br_total_vol, 0.0), 0.0) AS mm_acct_share_of_branch_vol,
            COALESCE(ag.a_cps / NULLIF(bs.mm_br_acct_cps_mean, 0.0), 0.0) AS mm_acct_cps_vs_branch_ratio
        FROM accts_el a
        LEFT JOIN read_parquet('{BRANCH_PATH.as_posix()}') b ON a.branch_code = b.branch_code
        LEFT JOIN br_acct_stats bs ON a.branch_code = bs.branch_code
        LEFT JOIN br_cp_overlap bc ON a.branch_code = bc.branch_code
        LEFT JOIN acct_graph ag ON a.account_id = ag.account_id;
        """
        df = con.execute(sql).df().fillna(0.0)
    finally:
        con.close()
        _clean_pb_tmp()

    specs = [
        FeatureSpec(
            feature_name=c,
            module="M_Branch_Intelligence_PB_Audited",
            formula=f"Pre-cutoff label-free branch structural aggregation ({c})",
            description=f"Strict Protocol B branch structure over edges_pb + pre-cutoff balances: {c}",
            input_columns="branch.parquet,edges_pb.parquet,mk_bal_mean",
            source_table="features/v5_research/protocol_b/graph/edges_pb.parquet",
            behavioural_pattern="branch_cluster_workload_peer_deviation",
            temporal_cutoff="protocol_b_strict_lt_cutoff",
            leakage_risk="LOW_PRE_CUTOFF_ONLY",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs


def select_e0_pb_baseline_cols(all_cols: List[str]) -> List[str]:
    """
    Select clean, strictly pre-cutoff E0 Baseline features mirroring legacy feature families
    (core txn stats, basic 30d/span activity, channel fractions, counterparty deg/in-out flow,
    pre-cutoff balance range/std, geo spread/IPs, audited account age/profile) WITHOUT touching
    full-history `all_features_v4.parquet` or snapshot post-cutoff metadata.
    """
    core_exact = {
        "ma_txn_count", "ma_credit_count", "ma_debit_count", "ma_reversal_count", "ma_reversal_ratio",
        "ma_credit_sum", "ma_debit_sum", "ma_gross_pos_vol", "ma_net_flow", "ma_net_to_gross_ratio",
        "ma_amt_mean", "ma_amt_std", "ma_amt_max", "ma_amt_p50", "ma_amt_cv", "ma_round_1000_ratio",
        "ma_active_days", "ma_daily_cnt_mean", "ma_credit_cnt_ratio", "ma_credit_vol_ratio",
        "mb_30d_cnt", "mb_30d_cred_sum", "mb_30d_deb_sum", "mb_active_span_days", "mb_active_months",
        "mb_overall_daily_freq", "mb_days_since_last_txn", "mb_dormant_30d_breaks", "mb_dormant_90d_breaks",
        "mb_rate_trend_30_vs_365",
        "mc_burst_24h_max", "mc_burst_1h_max", "mc_iat_mean", "mc_iat_p50", "mc_dir_switch_rate",
        "md_agg_pt_24h", "md_retention_ratio_net_div_cred", "md_fifo_matched_pct_of_cred",
        "me_band_45k_50k_cnt", "me_band_48k_50k_ratio", "me_amt_entropy",
        "mf_cp_total_nuniq", "mf_unique_senders", "mf_unique_receivers", "mf_bidirectional_cp_ratio",
        "mf_cp_top1_vol_share", "mf_cp_shared_ge2_cnt",
        "mg_bp_deg", "mg_bp_weighted_in", "mg_bp_weighted_out", "mg_bp_in_out_bal_ratio",
        "mi_upi_ratio", "mi_atm_cash_ratio", "mi_neft_ratio", "mi_ch_nuniq", "mi_night_txn_ratio", "mi_weekend_txn_ratio",
        "mj_ip_nuniq", "mj_ip_max_shared_accts", "mj_geo_nuniq_bins", "mj_geo_max_jump_km", "mj_geo_spread_km",
        "mk_bal_mean", "mk_bal_std", "mk_bal_min", "mk_bal_max", "mk_bal_range", "mk_bal_cv",
        "mk_near_zero_lt500_ratio", "mk_negative_bal_ratio", "mk_turnover_to_bal_mean_ratio",
        "ml_account_age_days", "ml_cust_rel_days", "ml_is_new_acct_180d", "ml_rural_branch_flag",
        "ml_num_chequebooks", "ml_mobile_banking_flag", "ml_internet_banking_flag", "ml_jpm_doc_completeness_cnt",
        "ml_jpm_digital_product_cnt", "ml_pin_branch_vs_cust_mismatch", "ml_cust_account_count",
        "ml_high_risk_scheme", "ml_joint_account_flag", "ml_prod_loan_count", "ml_prod_sa_count",
        "mm_br_employee_count", "mm_br_turnover", "mm_br_type_rural",
    }
    banned = PB_FORBIDDEN_STATIC_FIELDS | FORBIDDEN_DEMOGRAPHIC_COLS | FORBIDDEN_TARGET_OR_LEAKAGE_COLS
    col_set = set(all_cols)
    chosen = [c for c in all_cols if c in core_exact and c not in banned]
    if len(chosen) < 70:
        chosen = [c for c in all_cols if c in col_set and c not in banned][:90]
    return chosen


def _load_pb_subslice(con: duckdb.DuckDBPyConnection, shard_dir: Path, cohort_id: Optional[int], elig_df: pd.DataFrame, sub_idx: int, num_subs: int) -> int:
    sub = elig_df if cohort_id is None else elig_df[((elig_df["acct_num"] // NUM_COHORTS) % num_subs) == sub_idx]
    if len(sub) == 0:
        return 0
    sub_tbl = sub[["account_id", "eff_cutoff_str"]].rename(columns={"eff_cutoff_str": "eff_cutoff"})
    con.register("target_accts", sub_tbl)
    aids_sql = "" if cohort_id is None else f"WHERE ((CAST(SUBSTRING(account_id, 6) AS INTEGER) // {NUM_COHORTS}) % {num_subs}) = {sub_idx}"
    glob_p = (shard_dir / "joined_*.parquet").as_posix()
    con.execute(f"CREATE OR REPLACE TEMP TABLE cohort_txns AS SELECT * FROM read_parquet('{glob_p}') {aids_sql};")
    return int(con.execute("SELECT COUNT(*) FROM cohort_txns").fetchone()[0])


def run_pb_feature_pipeline(*, smoke_test: bool = False, resume: bool = True) -> Dict[str, Any]:
    ensure_pb_dirs()
    PB_TMP_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    res0 = check_resource_guardrails(f"pb_features_{'smoke' if smoke_test else 'full'}_start")

    cut_all = pd.read_parquet(PB_CUTOFF_PATH)
    elig = cut_all[cut_all["pb_eligible"]].copy().sort_values("account_id").reset_index(drop=True)
    elig["eff_cutoff_str"] = pd.to_datetime(elig["obs_ref_cutoff"]).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    elig["acct_num"] = elig["account_id"].str.slice(5).astype(np.int64)

    if smoke_test:
        # Stratified 400-account smoke cohort across all 5 folds & pos/neg classes grouped by customer_id
        rng = np.random.default_rng(RANDOM_SEED)
        pos_sample = elig[elig["is_mule"] == 1].sample(n=min(80, int((elig["is_mule"] == 1).sum())), random_state=RANDOM_SEED)
        neg_sample = elig[elig["is_mule"] == 0].sample(n=320, random_state=RANDOM_SEED)
        cids = set(pos_sample["customer_id"]).union(set(neg_sample["customer_id"]))
        elig = elig[elig["customer_id"].isin(cids)].sort_values("account_id").reset_index(drop=True)
        work_mod_dir = PB_FEAT_DIR / "smoke_modules"
        work_edges_p = PB_FEAT_DIR / "smoke_edges_pb.parquet"
        work_cps_p = PB_FEAT_DIR / "smoke_cps_pb.parquet"
        work_ip_p = PB_FEAT_DIR / "smoke_shared_ip_pb.parquet"
        work_mat_p = PB_FEAT_DIR / "smoke_candidate_matrix_pb.parquet"
    else:
        work_mod_dir = PB_MOD_DIR
        work_edges_p = PB_EDGES_PATH
        work_cps_p = PB_CPS_PATH
        work_ip_p = PB_SHARED_IP_PATH
        work_mat_p = PB_MATRIX_PATH

    work_mod_dir.mkdir(parents=True, exist_ok=True)
    elig_ids_p = PB_TMP_DIR / f"elig_{'smoke' if smoke_test else 'full'}.parquet"
    elig[["account_id", "eff_txn_cutoff", "obs_ref_cutoff", "is_mule", "customer_id", "fold_id"]].to_parquet(elig_ids_p, index=False)

    acct_filter = set(elig["account_id"].tolist()) if smoke_test else None
    if not (resume and work_ip_p.exists()):
        build_shared_ip_pb(PB_CUTOFF_PATH, work_ip_p, acct_filter=acct_filter)

    cohort_list: List[Optional[int]] = [None] if smoke_test else list(range(NUM_COHORTS))
    chunk_dir = work_mod_dir / "_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    txn_mods = ["mod_a", "mod_b", "mod_c", "mod_d", "mod_e", "mod_i", "mod_j", "mod_k"]
    cohort_specs: Dict[str, List[FeatureSpec]] = {}
    edge_parts: List[Path] = []
    max_delta_observed = -1.0

    for c_idx in cohort_list:
        c_tag = "smoke" if c_idx is None else f"c{c_idx}"
        done_m = chunk_dir / f"{c_tag}.done"
        edge_c_p = chunk_dir / f"edges_{c_tag}.parquet"
        if resume and done_m.exists() and edge_c_p.exists() and all((chunk_dir / f"{m}_{c_tag}.parquet").exists() for m in txn_mods):
            edge_parts.append(edge_c_p)
            continue

        t_c = time.perf_counter()
        c_elig = elig if c_idx is None else elig[(elig["acct_num"] % NUM_COHORTS) == c_idx].copy()
        n_joined, shard_dir, d_max = _materialize_pb_cohort_shards(c_idx, elig_ids_p)
        max_delta_observed = max(max_delta_observed, d_max)

        # Extract strict pre-cutoff bipartite graph edges from identical shards
        _extract_edges_from_shard_dir(shard_dir, elig_ids_p, edge_c_p)
        edge_parts.append(edge_c_p)

        num_subs = 1 if smoke_test else 4
        mod_acc: Dict[str, List[pd.DataFrame]] = {m: [] for m in txn_mods}
        try:
            for sub_i in range(num_subs):
                con = _pb_duckdb()
                try:
                    n_sub = _load_pb_subslice(con, shard_dir, c_idx, c_elig, sub_i, num_subs)
                    if n_sub == 0:
                        continue
                    mod_runners = [
                        ("mod_a", lambda: compute_module_a_cohort(con)),
                        ("mod_b", lambda: compute_module_b_cohort(con)),
                        ("mod_c", lambda: compute_module_c_cohort(con)),
                        ("mod_d", lambda: compute_module_d_cohort(con)),
                        ("mod_e", lambda: compute_module_e_cohort(con)),
                        ("mod_i", lambda: compute_module_i_cohort(con)),
                        ("mod_j", lambda: compute_module_j_cohort(con, work_ip_p)),
                        ("mod_k", lambda: compute_module_k_cohort(con)),
                    ]
                    for m_name, m_fn in mod_runners:
                        df_sub, sp_c = m_fn()
                        for col in df_sub.columns:
                            if col != "account_id" and pd.api.types.is_numeric_dtype(df_sub[col]):
                                df_sub[col] = df_sub[col].astype("float32")
                        mod_acc[m_name].append(df_sub)
                        sp_p = work_mod_dir / f"{m_name}_specs.json"
                        if not sp_p.exists():
                            sp_p.write_text(json.dumps([s.__dict__ for s in sp_c]), encoding="utf-8")
                        if m_name not in cohort_specs:
                            cohort_specs[m_name] = sp_c
                finally:
                    con.close()
                    _clean_pb_tmp()
            for m_name in txn_mods:
                df_c = pd.concat(mod_acc[m_name], ignore_index=True) if mod_acc[m_name] else pd.DataFrame(columns=["account_id"])
                tmp_c = chunk_dir / f"{m_name}_{c_tag}.tmp.parquet"
                df_c.to_parquet(tmp_c, index=False)
                tmp_c.replace(chunk_dir / f"{m_name}_{c_tag}.parquet")
        finally:
            shutil.rmtree(shard_dir, ignore_errors=True)
            _clean_pb_tmp()

        done_m.write_text(json.dumps({"cohort": c_tag, "joined_txns": n_joined, "max_ts_minus_cutoff_s": d_max, "elapsed_s": round(time.perf_counter() - t_c, 2)}), encoding="utf-8")
        gc.collect()

    # Consolidate edges_pb & cps_pb and assert 0 cutoff violations across all edges
    if not (resume and work_edges_p.exists() and work_cps_p.exists()):
        con = _pb_duckdb()
        try:
            edge_str_list = [p.as_posix() for p in edge_parts]
            con.execute(
                f"COPY (SELECT * FROM read_parquet({edge_str_list})) TO '{work_edges_p.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);"
            )
            con.execute(
                f"""
                COPY (
                    SELECT counterparty_id, COUNT(DISTINCT account_id)::BIGINT AS linked_account_count
                    FROM read_parquet('{work_edges_p.as_posix()}')
                    GROUP BY counterparty_id
                ) TO '{work_cps_p.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )
            edge_chk = con.execute(
                f"SELECT COUNT(*), MAX(EPOCH(last_ts) - EPOCH(eff_txn_cutoff)) FROM read_parquet('{work_edges_p.as_posix()}')"
            ).fetchone()
            assert float(edge_chk[1]) < 0.0, f"Protocol B edge cutoff violated: {edge_chk}"
        finally:
            con.close()
            _clean_pb_tmp()

    # Consolidate Modules A..K & compute strict Protocol B Modules F, G, H, L, M, P
    manifest_rows: List[Dict[str, Any]] = []
    expected_rows = len(elig)
    for m_name in txn_mods:
        tags = ["smoke"] if smoke_test else [f"c{i}" for i in range(NUM_COHORTS)]
        df_m = pd.concat([pd.read_parquet(chunk_dir / f"{m_name}_{tg}.parquet") for tg in tags], ignore_index=True)
        df_m = elig[["account_id"]].merge(df_m, on="account_id", how="left").fillna(0.0)
        specs = cohort_specs.get(m_name)
        if not specs and (work_mod_dir / f"{m_name}_specs.json").exists():
            specs = [FeatureSpec(**r) for r in json.loads((work_mod_dir / f"{m_name}_specs.json").read_text(encoding="utf-8"))]
        m_rows = validate_and_register_module_df(df_m, specs or [], work_mod_dir / f"{m_name}.parquet", expected_rows=expected_rows)
        for r in m_rows:
            r["temporal_cutoff"] = "protocol_b_strict_lt_cutoff"
        manifest_rows.extend(m_rows)

    mod_k_df = pd.read_parquet(work_mod_dir / "mod_k.parquet")
    elig_accts_list = elig["account_id"].tolist()
    cut_subset = cut_all[cut_all["account_id"].isin(set(elig_accts_list))].copy()

    static_jobs = [
        ("mod_f", lambda: compute_module_f_pb(work_edges_p, work_cps_p, elig_ids_p)),
        ("mod_g", lambda: compute_module_g_pb(work_edges_p, elig_accts_list)),
        ("mod_h", lambda: compute_module_h_pb(work_edges_p, elig_ids_p)),
        ("mod_l", lambda: compute_module_l_pb_audited(cut_subset)),
        ("mod_m", lambda: compute_module_m_pb_audited(work_edges_p, elig_ids_p, mod_k_df)),
    ]
    for m_name, fn in static_jobs:
        df_m, sp_m = fn()
        df_m = elig[["account_id"]].merge(df_m, on="account_id", how="left").fillna(0.0)
        m_rows = validate_and_register_module_df(df_m, sp_m, work_mod_dir / f"{m_name}.parquet", expected_rows=expected_rows)
        for r in m_rows:
            r["temporal_cutoff"] = "protocol_b_strict_lt_cutoff"
        manifest_rows.extend(m_rows)

    # Merge Modules A..M and build Module P interactions
    ordered_mods = ["mod_a", "mod_b", "mod_c", "mod_d", "mod_e", "mod_f", "mod_g", "mod_h", "mod_i", "mod_j", "mod_k", "mod_l", "mod_m"]
    merged = pd.read_parquet(work_mod_dir / f"{ordered_mods[0]}.parquet")
    for m_name in ordered_mods[1:]:
        merged = merged.merge(pd.read_parquet(work_mod_dir / f"{m_name}.parquet"), on="account_id", how="inner")

    df_p, sp_p = compute_module_p(merged)
    m_rows_p = validate_and_register_module_df(df_p, sp_p, work_mod_dir / "mod_p.parquet", expected_rows=expected_rows)
    for r in m_rows_p:
        r["temporal_cutoff"] = "protocol_b_strict_lt_cutoff"
    manifest_rows.extend(m_rows_p)
    merged = merged.merge(df_p, on="account_id", how="inner")

    # Assert ZERO forbidden / post-cutoff columns present
    bad_cols = [c for c in merged.columns if c in PB_FORBIDDEN_STATIC_FIELDS or c in FORBIDDEN_DEMOGRAPHIC_COLS or c in FORBIDDEN_TARGET_OR_LEAKAGE_COLS]
    assert not bad_cols, f"Forbidden columns in Protocol B matrix: {bad_cols}"
    assert merged.columns.is_unique and len(merged) == expected_rows

    tmp_m = work_mat_p.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp_m, index=False)
    tmp_m.replace(work_mat_p)

    if not smoke_test:
        pd.DataFrame(manifest_rows).to_csv(PB_MANIFEST_PATH, index=False)

    res_end = check_resource_guardrails(f"pb_features_{'smoke' if smoke_test else 'full'}_end")
    return {
        "mode": "smoke" if smoke_test else "full",
        "rows": int(len(merged)),
        "feature_cols": int(len(merged.columns) - 1),
        "matrix_path": str(work_mat_p),
        "edges_pb_path": str(work_edges_p),
        "forbidden_cols_found": bad_cols,
        "runtime_s": round(time.perf_counter() - t_all, 2),
        "resources_end": res_end,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    res = run_pb_feature_pipeline(smoke_test=not args.full, resume=True)
    print(f"PB_FEATURES_OK | mode={res['mode']} | rows={res['rows']} | cols={res['feature_cols']} | runtime_s={res['runtime_s']}")
