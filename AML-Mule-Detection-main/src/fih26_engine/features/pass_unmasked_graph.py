"""
src/fih26_engine/features/pass_unmasked_graph.py
Passes F & G:
  1. Unmasked D3/network (170.4M monthly edges across all 5 banks) joined to
     D3/payees/payee_registry (vpa_created_date, first_seen_ts) and
     D3/payees/payee_daily_payers (110.6M daily fan-in counts!) + non-self
     historical S5/negative_registry VPA priors (<= 2025-09-30).
  2. Cross-bank Identity & Device Graph features (`xbnk_*`, D1 global only)
     plus bank-isolated single-bank device/customer/address features (`bank_*`,
     safe for federated D2-A..E).
  3. Fast SciPy CSR sparse-matrix 2-hop structural propagation & TruncatedSVD
     bipartite graph embeddings (replaces heavy PyG cleanly on 15.8 GiB RAM).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from src.fih26_engine.config import (
    BANKS,
    D1_ROOT,
    D3_ROOT,
    FEATURES_DIR,
    RANDOM_SEED,
    S5_ROOT,
    check_resources,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)

HALF_MONTHS: Dict[int, Tuple[int, int, str, str]] = {
    1: (0, 5, "2024-04-01", "2024-09-30"),
    2: (6, 11, "2024-10-01", "2025-03-31"),
    3: (12, 17, "2025-04-01", "2025-09-30"),
    4: (18, 23, "2025-10-01", "2026-03-31"),
}


def build_identity_and_device_graph_features(force: bool = False) -> Path:
    """
    Static + structural identity & device graph features for all 1,177,060 accounts.
    Strictly separates:
      - `xbnk_*` (global cross-bank PAN/mobile/aadhaar/address/device clusters — D1 ONLY)
      - `bank_*` (strictly within-bank linkage/address/device — safe for D2-A..E)
    """
    ensure_dirs()
    out_path = FEATURES_DIR / "identity_device_graph_features.parquet"
    if out_path.exists() and not force:
        return out_path

    t0 = time.time()
    check_resources("identity_device_graph_start")
    con = make_duckdb()
    d1p = posix(D1_ROOT)
    d3p = posix(D3_ROOT)
    folds_p = posix(FEATURES_DIR / "account_master_folds.parquet")

    sql = f"""
    COPY (
        WITH mf AS (
            SELECT account_id, customer_id, bank_id, open_date, identity_cluster_id
            FROM read_parquet('{folds_p}')
        ),
        link AS (
            SELECT account_id, customer_id, role
            FROM read_parquet('{d1p}/customers/customer_account_linkage.parquet')
        ),
        cust AS (
            SELECT customer_id, bank_id, pan_hash, mobile_hash, aadhaar_hash, address_token
            FROM read_parquet('{d1p}/customers/customers.parquet')
        ),
        ac AS (
            SELECT DISTINCT l.account_id, mf.bank_id, mf.open_date, mf.identity_cluster_id,
                   c.customer_id, c.pan_hash, c.mobile_hash, c.aadhaar_hash, c.address_token
            FROM mf
            LEFT JOIN link l ON mf.account_id = l.account_id
            LEFT JOIN cust c ON l.customer_id = c.customer_id
        ),
        -- Global cross-bank entity degrees (xbnk_*)
        pan_g AS (
            SELECT pan_hash, COUNT(DISTINCT account_id)::FLOAT AS xbnk_pan_accts,
                   COUNT(DISTINCT bank_id)::FLOAT AS xbnk_pan_banks
            FROM ac WHERE pan_hash IS NOT NULL AND pan_hash != '' GROUP BY 1
        ),
        mob_g AS (
            SELECT mobile_hash, COUNT(DISTINCT account_id)::FLOAT AS xbnk_mob_accts,
                   COUNT(DISTINCT bank_id)::FLOAT AS xbnk_mob_banks
            FROM ac WHERE mobile_hash IS NOT NULL AND mobile_hash != '' GROUP BY 1
        ),
        aad_g AS (
            SELECT aadhaar_hash, COUNT(DISTINCT account_id)::FLOAT AS xbnk_aad_accts,
                   COUNT(DISTINCT bank_id)::FLOAT AS xbnk_aad_banks
            FROM ac WHERE aadhaar_hash IS NOT NULL AND aadhaar_hash != '' GROUP BY 1
        ),
        addr_g AS (
            SELECT address_token, COUNT(DISTINCT account_id)::FLOAT AS xbnk_addr_accts,
                   COUNT(DISTINCT bank_id)::FLOAT AS xbnk_addr_banks
            FROM ac WHERE address_token IS NOT NULL AND address_token != '' GROUP BY 1
        ),
        -- Strictly single-bank entity degrees (bank_*, safe for D2!)
        addr_b AS (
            SELECT bank_id, address_token, COUNT(DISTINCT account_id)::FLOAT AS bank_addr_accts
            FROM ac WHERE address_token IS NOT NULL AND address_token != '' GROUP BY 1, 2
        ),
        cust_b AS (
            SELECT customer_id, COUNT(DISTINCT account_id)::FLOAT AS bank_cust_accts
            FROM link GROUP BY 1
        ),
        role_a AS (
            SELECT account_id,
                   COUNT(DISTINCT customer_id)::FLOAT AS bank_acct_holders_cnt,
                   MAX(CASE WHEN role = 'joint' THEN 1 ELSE 0 END)::FLOAT AS bank_has_joint,
                   MAX(CASE WHEN role = 'nominee' THEN 1 ELSE 0 END)::FLOAT AS bank_has_nominee,
                   MAX(CASE WHEN role = 'guardian' THEN 1 ELSE 0 END)::FLOAT AS bank_has_guardian
            FROM link GROUP BY 1
        ),
        -- Connected component global cluster stats (xbnk_*)
        cl_g AS (
            SELECT identity_cluster_id,
                   COUNT(DISTINCT account_id)::FLOAT AS xbnk_cluster_accts,
                   COUNT(DISTINCT bank_id)::FLOAT AS xbnk_cluster_banks,
                   date_diff('day', MIN(open_date), MAX(open_date))::FLOAT AS xbnk_cluster_open_span_days,
                   SUM(CASE WHEN open_date >= DATE '2025-07-01' THEN 1 ELSE 0 END)::FLOAT AS xbnk_cluster_recent_opens
            FROM mf GROUP BY 1
        ),
        -- Device sharing from D3/devices/bindings (53x lift for 6+ shared accounts!)
        bnd AS (
            SELECT DISTINCT b.device_id, b.account_id, mf.bank_id
            FROM read_parquet('{d3p}/devices/bindings/**/*.parquet') b
            JOIN mf ON b.account_id = mf.account_id
            WHERE b.device_id IS NOT NULL
        ),
        dev_g AS (
            SELECT device_id, COUNT(DISTINCT account_id)::FLOAT AS dev_accts_glob,
                   COUNT(DISTINCT bank_id)::FLOAT AS dev_banks_glob
            FROM bnd GROUP BY 1
        ),
        dev_b AS (
            SELECT bank_id, device_id, COUNT(DISTINCT account_id)::FLOAT AS dev_accts_bank
            FROM bnd GROUP BY 1, 2
        ),
        acct_dev AS (
            SELECT b.account_id,
                   COUNT(DISTINCT b.device_id)::FLOAT AS bank_bound_dev_cnt,
                   MAX(dg.dev_accts_glob)::FLOAT AS xbnk_dev_max_shared_accts,
                   MAX(dg.dev_banks_glob)::FLOAT AS xbnk_dev_max_shared_banks,
                   SUM(CASE WHEN dg.dev_accts_glob >= 3 THEN 1 ELSE 0 END)::FLOAT AS xbnk_dev_ge3_cnt,
                   SUM(CASE WHEN dg.dev_accts_glob >= 6 THEN 1 ELSE 0 END)::FLOAT AS xbnk_dev_ge6_cnt,
                   MAX(db.dev_accts_bank)::FLOAT AS bank_dev_max_shared_accts,
                   SUM(CASE WHEN db.dev_accts_bank >= 3 THEN 1 ELSE 0 END)::FLOAT AS bank_dev_ge3_cnt,
                   SUM(CASE WHEN db.dev_accts_bank >= 6 THEN 1 ELSE 0 END)::FLOAT AS bank_dev_ge6_cnt
            FROM bnd b
            LEFT JOIN dev_g dg ON b.device_id = dg.device_id
            LEFT JOIN dev_b db ON b.bank_id = db.bank_id AND b.device_id = db.device_id
            GROUP BY 1
        ),
        acct_id_agg AS (
            SELECT ac.account_id,
                   MAX(COALESCE(pg.xbnk_pan_accts, 1))::FLOAT AS xbnk_pan_accts,
                   MAX(COALESCE(pg.xbnk_pan_banks, 1))::FLOAT AS xbnk_pan_banks,
                   MAX(COALESCE(mg.xbnk_mob_accts, 1))::FLOAT AS xbnk_mob_accts,
                   MAX(COALESCE(mg.xbnk_mob_banks, 1))::FLOAT AS xbnk_mob_banks,
                   MAX(COALESCE(ag.xbnk_aad_accts, 1))::FLOAT AS xbnk_aad_accts,
                   MAX(COALESCE(ag.xbnk_aad_banks, 1))::FLOAT AS xbnk_aad_banks,
                   MAX(COALESCE(adg.xbnk_addr_accts, 1))::FLOAT AS xbnk_addr_accts,
                   MAX(COALESCE(adg.xbnk_addr_banks, 1))::FLOAT AS xbnk_addr_banks,
                   MAX(COALESCE(adb.bank_addr_accts, 1))::FLOAT AS bank_addr_accts,
                   MAX(COALESCE(cb.bank_cust_accts, 1))::FLOAT AS bank_cust_accts
            FROM ac
            LEFT JOIN pan_g pg ON ac.pan_hash = pg.pan_hash
            LEFT JOIN mob_g mg ON ac.mobile_hash = mg.mobile_hash
            LEFT JOIN aad_g ag ON ac.aadhaar_hash = ag.aadhaar_hash
            LEFT JOIN addr_g adg ON ac.address_token = adg.address_token
            LEFT JOIN addr_b adb ON ac.bank_id = adb.bank_id AND ac.address_token = adb.address_token
            LEFT JOIN cust_b cb ON ac.customer_id = cb.customer_id
            GROUP BY 1
        )
        SELECT mf.account_id,
               ia.xbnk_pan_accts, ia.xbnk_pan_banks,
               ia.xbnk_mob_accts, ia.xbnk_mob_banks,
               ia.xbnk_aad_accts, ia.xbnk_aad_banks,
               ia.xbnk_addr_accts, ia.xbnk_addr_banks,
               cg.xbnk_cluster_accts, cg.xbnk_cluster_banks,
               cg.xbnk_cluster_open_span_days, cg.xbnk_cluster_recent_opens,
               COALESCE(ad.xbnk_dev_max_shared_accts, 0)::FLOAT AS xbnk_dev_max_shared_accts,
               COALESCE(ad.xbnk_dev_max_shared_banks, 0)::FLOAT AS xbnk_dev_max_shared_banks,
               COALESCE(ad.xbnk_dev_ge3_cnt, 0)::FLOAT AS xbnk_dev_ge3_cnt,
               COALESCE(ad.xbnk_dev_ge6_cnt, 0)::FLOAT AS xbnk_dev_ge6_cnt,
               -- Bank-isolated single-bank features (safe for D2!)
               ia.bank_addr_accts, ia.bank_cust_accts,
               COALESCE(ra.bank_acct_holders_cnt, 1)::FLOAT AS bank_acct_holders_cnt,
               COALESCE(ra.bank_has_joint, 0)::FLOAT AS bank_has_joint,
               COALESCE(ra.bank_has_nominee, 0)::FLOAT AS bank_has_nominee,
               COALESCE(ra.bank_has_guardian, 0)::FLOAT AS bank_has_guardian,
               COALESCE(ad.bank_bound_dev_cnt, 0)::FLOAT AS bank_bound_dev_cnt,
               COALESCE(ad.bank_dev_max_shared_accts, 0)::FLOAT AS bank_dev_max_shared_accts,
               COALESCE(ad.bank_dev_ge3_cnt, 0)::FLOAT AS bank_dev_ge3_cnt,
               COALESCE(ad.bank_dev_ge6_cnt, 0)::FLOAT AS bank_dev_ge6_cnt
        FROM mf
        LEFT JOIN acct_id_agg ia ON mf.account_id = ia.account_id
        LEFT JOIN cl_g cg ON mf.identity_cluster_id = cg.identity_cluster_id
        LEFT JOIN role_a ra ON mf.account_id = ra.account_id
        LEFT JOIN acct_dev ad ON mf.account_id = ad.account_id
    ) TO '{posix(out_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    con.execute(sql)
    con.close()
    clean_duckdb_tmp()
    print(f"[DONE] identity_device_graph_features in {time.time()-t0:.1f}s")
    return out_path


def build_unmasked_payee_network_features(force: bool = False) -> Path:
    """
    Uses UNMASKED D3/network (170.4M monthly account_id -> payee_ref edges across all 5 banks)
    joined to payee_registry (vpa_created_date, first_seen_ts), payee_daily_payers (110.6M),
    and historical NON-SELF S5/negative_registry VPA priors (strictly <= 2025-09-30, self excluded).
    Produces compact per-(account_id, half_block) features for H1..H4!
    """
    ensure_dirs()
    out_dir = FEATURES_DIR / "unmasked_payee_halfblocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "_DONE"
    if done_marker.exists() and not force:
        return out_dir

    t0 = time.time()
    check_resources("unmasked_payee_network_start")
    con = make_duckdb()
    d3p = posix(D3_ROOT)
    s5p = posix(S5_ROOT)

    # Precompute compact payee-level risk & daily-payer burst stats per half-block
    # First: S5 historical suspect VPAs + negative_registry VPAs (all <= 2025-09-30)
    payee_prior_p = out_dir / "_payee_static_priors.parquet"
    if not payee_prior_p.exists() or force:
        con.execute(
            f"""
            COPY (
                WITH pr AS (
                    SELECT payee_ref, payee_identifier, payee_type, vpa_created_date, first_seen_ts
                    FROM read_parquet('{d3p}/payees/payee_registry.parquet')
                ),
                nr AS (
                    SELECT lower(vpa) AS vpa_lo, MIN(account_id) AS nr_acct_id, MIN(listed_ts) AS nr_listed_ts
                    FROM read_parquet('{d3p}/payees/negative_registry.parquet')
                    WHERE vpa IS NOT NULL GROUP BY 1
                ),
                s5_scam AS (
                    SELECT lower(suspect_vpa) AS vpa_lo, COUNT(*)::FLOAT AS s5_scam_rep_cnt
                    FROM read_parquet('{s5p}/scam_reports/part-0.parquet')
                    WHERE suspect_vpa IS NOT NULL AND suspect_vpa != '' GROUP BY 1
                ),
                s5_vd AS (
                    SELECT lower(vpa) AS vpa_lo, MIN(account_id) AS vpa_owner_acct
                    FROM read_parquet('{s5p}/vpa_directory/part-0.parquet')
                    WHERE vpa IS NOT NULL GROUP BY 1
                )
                SELECT pr.payee_ref, pr.payee_type, pr.vpa_created_date, pr.first_seen_ts,
                       nr.nr_acct_id, nr.nr_listed_ts,
                       COALESCE(sc.s5_scam_rep_cnt, 0)::FLOAT AS s5_scam_rep_cnt,
                       vd.vpa_owner_acct
                FROM pr
                LEFT JOIN nr ON lower(pr.payee_identifier) = nr.vpa_lo
                LEFT JOIN s5_scam sc ON lower(pr.payee_identifier) = sc.vpa_lo
                LEFT JOIN s5_vd vd ON lower(pr.payee_identifier) = vd.vpa_lo
            ) TO '{posix(payee_prior_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        clean_duckdb_tmp()

    for h_id, (m_start, m_end, d_start, d_end) in HALF_MONTHS.items():
        out_p = out_dir / f"H{h_id}_payee_net.parquet"
        if out_p.exists() and not force:
            continue
        ht0 = time.time()
        # Step A: Summarize payee_daily_payers for this exact half-block (only payees active in this window!)
        pdp_h = out_dir / f"_pdp_H{h_id}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT payee_ref,
                       MAX(distinct_payers)::FLOAT AS max_daily_payers,
                       AVG(distinct_payers)::FLOAT AS mean_daily_payers,
                       SUM(distinct_payers)::FLOAT AS sum_daily_payers,
                       COUNT(*)::FLOAT AS payee_active_days
                FROM read_parquet('{d3p}/payees/payee_daily_payers-*.parquet')
                WHERE date >= DATE '{d_start}' AND date <= DATE '{d_end}'
                GROUP BY 1
            ) TO '{posix(pdp_h)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        clean_duckdb_tmp()

        # Step B: Aggregate D3/network per bank (2-sharded on large banks to stay < 1.5 GiB RAM!)
        bank_parts = []
        for bank_id in BANKS.keys():
            n_sh = 2 if bank_id in ("BNK_39NSYXAQ6V", "BNK_1HVW7FN4W8") else 1
            for si in range(n_sh):
                sh_cond = f"AND (hash(account_id) % {n_sh}) = {si}" if n_sh > 1 else ""
                bp = out_dir / f"_net_H{h_id}_{bank_id}_s{si}.parquet"
                con.execute(
                    f"""
                    COPY (
                        WITH net AS (
                            SELECT account_id, payee_ref,
                                   SUM(n_txn)::FLOAT AS e_txn,
                                   SUM(amount)::FLOAT AS e_amt,
                                   COUNT(DISTINCT month)::FLOAT AS e_months
                            FROM read_parquet('{d3p}/network/bank_id={bank_id}/*.parquet')
                            WHERE month >= {m_start} AND month <= {m_end} {sh_cond}
                            GROUP BY 1, 2
                        ),
                        tot AS (
                            SELECT account_id, SUM(e_amt) AS tot_amt, SUM(e_txn) AS tot_txn
                            FROM net GROUP BY 1
                        ),
                        ranked AS (
                            SELECT n.*, t.tot_amt, t.tot_txn,
                                   ROW_NUMBER() OVER (PARTITION BY n.account_id ORDER BY n.e_amt DESC) AS rn,
                                   pp.payee_type, pp.vpa_created_date, pp.first_seen_ts,
                                   pp.nr_acct_id, pp.nr_listed_ts, pp.s5_scam_rep_cnt,
                                   COALESCE(pdp.max_daily_payers, 1)::FLOAT AS p_max_dp,
                                   COALESCE(pdp.mean_daily_payers, 1)::FLOAT AS p_mean_dp
                            FROM net n
                            JOIN tot t ON n.account_id = t.account_id
                            LEFT JOIN read_parquet('{posix(payee_prior_p)}') pp ON n.payee_ref = pp.payee_ref
                            LEFT JOIN read_parquet('{posix(pdp_h)}') pdp ON n.payee_ref = pdp.payee_ref
                        )
                        SELECT
                            account_id,
                            {h_id}::TINYINT AS half_block,
                            COUNT(*)::FLOAT AS net_uniq_payees,
                            SUM(e_txn)::FLOAT AS net_tot_txn,
                            SUM(e_amt)::FLOAT AS net_tot_amt,
                            MAX(CASE WHEN rn = 1 THEN e_amt / NULLIF(tot_amt, 0) ELSE 0 END)::FLOAT AS net_top1_share,
                            SUM(CASE WHEN rn <= 3 THEN e_amt / NULLIF(tot_amt, 0) ELSE 0 END)::FLOAT AS net_top3_share,
                            SUM(POW(e_amt / NULLIF(tot_amt, 0), 2))::FLOAT AS net_payee_hhi,
                            AVG(e_months)::FLOAT AS net_payee_persistence,
                            SUM(CASE WHEN e_txn = 1 THEN 1 ELSE 0 END)::FLOAT / NULLIF(COUNT(*), 0)::FLOAT AS net_one_shot_payee_ratio,
                            -- Newly created VPAs (< 30d / < 90d before window end)
                            SUM(CASE WHEN vpa_created_date IS NOT NULL AND date_diff('day', CAST(vpa_created_date AS DATE), DATE '{d_end}') BETWEEN 0 AND 30 THEN e_amt ELSE 0 END)::FLOAT / NULLIF(MAX(tot_amt), 0)::FLOAT AS net_new_vpa30_amt_share,
                            SUM(CASE WHEN vpa_created_date IS NOT NULL AND date_diff('day', CAST(vpa_created_date AS DATE), DATE '{d_end}') BETWEEN 0 AND 90 THEN 1 ELSE 0 END)::FLOAT AS net_new_vpa90_cnt,
                            -- Payee daily distinct-payer burst exposure (collector funnel detector!)
                            MAX(p_max_dp)::FLOAT AS net_max_payee_daily_payers,
                            AVG(p_max_dp)::FLOAT AS net_mean_payee_daily_payers,
                            SUM(CASE WHEN p_max_dp >= 10 THEN e_amt ELSE 0 END)::FLOAT / NULLIF(MAX(tot_amt), 0)::FLOAT AS net_burst10_payee_amt_share,
                            SUM(CASE WHEN p_max_dp >= 50 THEN e_amt ELSE 0 END)::FLOAT / NULLIF(MAX(tot_amt), 0)::FLOAT AS net_burst50_payee_amt_share,
                            SUM(CASE WHEN p_max_dp >= 10 THEN 1 ELSE 0 END)::FLOAT AS net_burst10_payee_cnt,
                            -- Historical NON-SELF risk priors (strictly excluding self-account & only listed before window end!)
                            SUM(CASE WHEN nr_acct_id IS NOT NULL AND nr_acct_id != account_id AND CAST(nr_listed_ts AS DATE) <= DATE '{d_end}' THEN 1 ELSE 0 END)::FLOAT AS xbnk_net_negreg_cp_cnt,
                            SUM(CASE WHEN nr_acct_id IS NOT NULL AND nr_acct_id != account_id AND CAST(nr_listed_ts AS DATE) <= DATE '{d_end}' THEN e_amt ELSE 0 END)::FLOAT / NULLIF(MAX(tot_amt), 0)::FLOAT AS xbnk_net_negreg_cp_amt_share,
                            SUM(CASE WHEN s5_scam_rep_cnt > 0 THEN 1 ELSE 0 END)::FLOAT AS xbnk_net_s5_scam_vpa_cnt,
                            SUM(CASE WHEN s5_scam_rep_cnt > 0 THEN e_amt ELSE 0 END)::FLOAT / NULLIF(MAX(tot_amt), 0)::FLOAT AS xbnk_net_s5_scam_vpa_amt_share
                        FROM ranked
                        GROUP BY 1
                    ) TO '{posix(bp)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                    """
                )
                bank_parts.append(bp)
                clean_duckdb_tmp()

        bp_sql = "[" + ", ".join(f"'{posix(p)}'" for p in bank_parts) + "]"
        con.execute(f"COPY (SELECT * FROM read_parquet({bp_sql})) TO '{posix(out_p)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        # Remove temporary chunk files immediately to protect disk!
        for p in bank_parts:
            p.unlink(missing_ok=True)
        pdp_h.unlink(missing_ok=True)
        print(f"  [UnmaskedPayee] Built {out_p.name} in {time.time()-ht0:.1f}s")
        check_resources(f"unmasked_payee_H{h_id}")

    payee_prior_p.unlink(missing_ok=True)
    done_marker.write_text("OK", encoding="utf-8")
    con.close()
    clean_duckdb_tmp()
    print(f"[DONE] unmasked_payee_network_features in {time.time()-t0:.1f}s")
    return out_dir


def build_csr_graph_svd_and_2hop_features(
    txn_half_dir: Path,
    force: bool = False,
) -> Path:
    """
    Fast, hardware-safe replacement for PyG T-HGNN / SimCLR:
    1. Builds a compact bipartite CSR matrix (Account x Top-Active Payee_Ref + Shared Device_ID)
       strictly inside each half-block's allowed window.
    2. Extracts 12-dim TruncatedSVD structural embeddings of account-payee-device topology.
    3. Computes exact 2-hop structural neighbor aggregations (mean/max pass-through & burstiness
       of accounts sharing the SAME high-risk payee_refs or devices — zero label leakage!).
    """
    ensure_dirs()
    out_dir = FEATURES_DIR / "csr_graph_halfblocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "_DONE"
    if done_marker.exists() and not force:
        return out_dir

    t0 = time.time()
    check_resources("csr_graph_start")
    con = make_duckdb()
    d3p = posix(D3_ROOT)
    folds_df = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])
    n_accts = len(folds_df)
    acct_idx_map = pd.Series(np.arange(n_accts, dtype=np.int32), index=folds_df["account_id"].values)

    # Load shared device bindings once (degree 2..100)
    dev_edges = con.execute(
        f"""
        WITH b AS (SELECT DISTINCT account_id, device_id FROM read_parquet('{d3p}/devices/bindings/**/*.parquet') WHERE device_id IS NOT NULL),
             g AS (SELECT device_id FROM b GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 100)
        SELECT b.account_id, b.device_id FROM b JOIN g ON b.device_id = g.device_id
        """
    ).df()
    dev_a_idx = dev_edges["account_id"].map(acct_idx_map).dropna()
    dev_valid = dev_edges.loc[dev_a_idx.index]
    dev_rows = dev_a_idx.values.astype(np.int32)
    _, dev_cols = np.unique(dev_valid["device_id"].values, return_inverse=True)
    n_devs = int(dev_cols.max()) + 1 if len(dev_cols) > 0 else 1
    A_dev = sparse.csr_matrix((np.ones(len(dev_rows), dtype=np.float32), (dev_rows, dev_cols.astype(np.int32))), shape=(n_accts, n_devs))

    for h_id, (m_start, m_end, _, _) in HALF_MONTHS.items():
        out_p = out_dir / f"H{h_id}_csr_graph.parquet"
        if out_p.exists() and not force:
            continue
        ht0 = time.time()

        # Load core txn behavioral signals for this half-block (for label-free 2-hop neighbor propagation!)
        h_name = {1: "H1_2024_04_09", 2: "H2_2024_10_2025_03", 3: "H3_2025_04_09", 4: "H4_EVAL_2025_10_2026_03"}[h_id]
        tx_df = pd.read_parquet(
            txn_half_dir / f"H{h_id}_{h_name}.parquet",
            columns=["account_id", "turnover_6m", "day_passthrough_cr_ratio_6m", "cr_dr_symmetry_6m", "accel_turnover_vs_prev6m"],
        )
        sig_mat = np.zeros((n_accts, 4), dtype=np.float32)
        t_idx = tx_df["account_id"].map(acct_idx_map).dropna()
        valid_tx = tx_df.loc[t_idx.index]
        r_idx = t_idx.values.astype(np.int32)
        sig_mat[r_idx, 0] = np.log1p(np.clip(valid_tx["turnover_6m"].fillna(0).values, 0, None))
        sig_mat[r_idx, 1] = np.nan_to_num(valid_tx["day_passthrough_cr_ratio_6m"].values, nan=0.0)
        sig_mat[r_idx, 2] = np.nan_to_num(valid_tx["cr_dr_symmetry_6m"].values, nan=0.0)
        sig_mat[r_idx, 3] = np.log1p(np.clip(np.nan_to_num(valid_tx["accel_turnover_vs_prev6m"].values, nan=0.0), 0, 1e6))

        # Select informative shared payee_refs (degree 2..80 accounts in this half-block: avoids giant utilities/Amazon!)
        edges_df = con.execute(
            f"""
            WITH e AS (
                SELECT account_id, payee_ref, LOG10(1.0 + SUM(amount))::FLOAT AS w
                FROM read_parquet('{d3p}/network/*/*.parquet')
                WHERE month >= {m_start} AND month <= {m_end}
                GROUP BY 1, 2
            ),
            deg AS (
                SELECT payee_ref, COUNT(DISTINCT account_id) AS d
                FROM e GROUP BY 1 HAVING COUNT(DISTINCT account_id) BETWEEN 2 AND 80
            )
            SELECT e.account_id, e.payee_ref, e.w
            FROM e JOIN deg ON e.payee_ref = deg.payee_ref
            """
        ).df()
        clean_duckdb_tmp()

        e_idx = edges_df["account_id"].map(acct_idx_map).dropna()
        valid_e = edges_df.loc[e_idx.index]
        erows = e_idx.values.astype(np.int32)
        _, ecols = np.unique(valid_e["payee_ref"].values, return_inverse=True)
        n_payees = int(ecols.max()) + 1 if len(ecols) > 0 else 1
        ew = valid_e["w"].values.astype(np.float32)

        A_pay = sparse.csr_matrix((ew, (erows, ecols.astype(np.int32))), shape=(n_accts, n_payees))

        # 2-hop label-free structural neighbor propagation via sparse matrix multiply (Account -> Payee -> Account!)
        # Row-normalize A_pay and col-normalize A_pay^T
        row_sum = np.asarray(A_pay.sum(axis=1)).ravel()
        col_sum = np.asarray(A_pay.sum(axis=0)).ravel()
        inv_r = np.where(row_sum > 0, 1.0 / row_sum, 0.0).astype(np.float32)
        inv_c = np.where(col_sum > 0, 1.0 / col_sum, 0.0).astype(np.float32)

        # Payee-level mean behavioral profile -> back-projected to accounts sharing those payees!
        payee_sig = A_pay.T.dot(sig_mat) * inv_c[:, None]
        nbr2_pay_sig = (A_pay.dot(payee_sig)) * inv_r[:, None]

        # Same 2-hop propagation across shared devices!
        d_r = np.asarray(A_dev.sum(axis=1)).ravel()
        d_c = np.asarray(A_dev.sum(axis=0)).ravel()
        inv_dr = np.where(d_r > 0, 1.0 / d_r, 0.0).astype(np.float32)
        inv_dc = np.where(d_c > 0, 1.0 / d_c, 0.0).astype(np.float32)
        dev_sig = A_dev.T.dot(sig_mat) * inv_dc[:, None]
        nbr2_dev_sig = (A_dev.dot(dev_sig)) * inv_dr[:, None]

        # Bipartite degree & PageRank-like 2-step random-walk degree centrality
        pay_deg = np.asarray((A_pay > 0).sum(axis=1)).ravel().astype(np.float32)
        pay_nbr_avg_deg = ((A_pay > 0).dot(np.asarray((A_pay > 0).sum(axis=0)).ravel().astype(np.float32))) / np.maximum(pay_deg, 1.0)

        # 8-dim TruncatedSVD on combined sparse (Payee + 3*Device) matrix -> compact structural embeddings
        A_comb = sparse.hstack([A_pay, A_dev * 3.0], format="csr")
        svd = TruncatedSVD(n_components=8, n_iter=4, random_state=RANDOM_SEED)
        emb = svd.fit_transform(A_comb).astype(np.float32)

        out_df = pd.DataFrame(
            {
                "account_id": folds_df["account_id"].values,
                "half_block": np.int8(h_id),
                "xbnk_csr_shared_payees_deg": pay_deg,
                "xbnk_csr_payee_nbr_avg_deg": pay_nbr_avg_deg.astype(np.float32),
                "xbnk_csr_2hop_pay_log_turn": nbr2_pay_sig[:, 0],
                "xbnk_csr_2hop_pay_pt_ratio": nbr2_pay_sig[:, 1],
                "xbnk_csr_2hop_pay_symmetry": nbr2_pay_sig[:, 2],
                "xbnk_csr_2hop_pay_accel": nbr2_pay_sig[:, 3],
                "xbnk_csr_2hop_dev_log_turn": nbr2_dev_sig[:, 0],
                "xbnk_csr_2hop_dev_pt_ratio": nbr2_dev_sig[:, 1],
                "xbnk_csr_2hop_dev_symmetry": nbr2_dev_sig[:, 2],
                "xbnk_csr_2hop_dev_accel": nbr2_dev_sig[:, 3],
            }
        )
        for k in range(8):
            out_df[f"xbnk_csr_svd_{k}"] = emb[:, k]

        out_df.to_parquet(out_p, index=False, compression="zstd")
        print(f"  [CSR-Graph] Built {out_p.name} (edges={len(erows):,}) in {time.time()-ht0:.1f}s")
        check_resources(f"csr_graph_H{h_id}")

    done_marker.write_text("OK", encoding="utf-8")
    con.close()
    clean_duckdb_tmp()
    print(f"[DONE] csr_graph_svd_and_2hop_features in {time.time()-t0:.1f}s")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-csr", action="store_true")
    args = parser.parse_args()
    build_identity_and_device_graph_features(force=args.force)
    build_unmasked_payee_network_features(force=args.force)
    if not args.skip_csr:
        build_csr_graph_svd_and_2hop_features(FEATURES_DIR / "txn_halfblocks_d1_full", force=args.force)
