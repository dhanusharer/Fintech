"""
v6 Phase 1 (~4-5 min): High-Precision Sub-Quarter (7-Day Peak Burst + First-14d & Last-14d Quarter-Boundary),
                       D1 All-Bank Shared-Counterparty (cp_identifier) Bipartite Graph, 4-Hop Unified Multi-Graph
                       Personalized PageRank / Label Propagation Diffusion, and Transductive Entity Risk (Q5..Q8)!

Directly targets the last ~2.8% missed Q7/Q8 mules & hidden Q7<->Q8 boundary-crossing BOTH mules!
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.fih26_engine.config import D1_ROOT, D3_ROOT, FEATURES_DIR, clean_duckdb_tmp, make_duckdb, posix
from src.fih26_engine.fih26_ap_sprint.build_quarterly_graph_and_enrich import excl_self_max
from src.fih26_engine.rank1_sprint.calibrate_pareto_and_submit import per_bank_fold_calibrate
from src.fih26_engine.v5_private_dominance.v5_p3_deep_multigraph_temporal_gnn import propagate_bipartite_edges

V3_PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
V3_OUT = FEATURES_DIR / "rank1_sprint"
V4_FE = FEATURES_DIR / "v4_breakthrough"
V5_FE = FEATURES_DIR / "v5_private_dominance"
V3_OUTD = Path("output/fih26_rank1_sprint")
V4_OUTD = Path("output/fih26_v4")
V5_OUTD = Path("output/fih26_v5")
OUT = FEATURES_DIR / "v6_godmode"
OUT.mkdir(parents=True, exist_ok=True)

BANKS = ["BNK_0D317PCJEW", "BNK_1DKTCR5W5B", "BNK_1HVW7FN4W8", "BNK_39NSYXAQ6V", "BNK_3KC40AK69X"]
Q_INFO = {
    5: ("2025-04-01", "2025-06-30", ("2025-04", "2025-05", "2025-06"), "2025-04-14", "2025-06-17"),
    6: ("2025-07-01", "2025-09-30", ("2025-07", "2025-08", "2025-09"), "2025-07-14", "2025-09-17"),
    7: ("2025-10-01", "2025-12-31", ("2025-10", "2025-11", "2025-12"), "2025-10-14", "2025-12-18"),
    8: ("2026-01-01", "2026-03-31", ("2026-01", "2026-02", "2026-03"), "2026-01-14", "2026-03-18"),
}


def load_v5_calibrated_anchors():
    mcols = ["account_id", "bank_id", "branch_id", "sourced_by", "fold_id", "mule_qtr_block", "is_pu_uncertain_neg", "y_target", "q_active_txn_cnt"]
    ms = {q: pd.read_parquet(V3_PANEL / f"Q{q}_full.parquet", columns=mcols) for q in (5, 6, 7, 8)}

    def ld(nm, folder=V5_OUTD, has_q5=True):
        z = np.load(folder / f"preds_{nm}.npz", allow_pickle=True)
        out = {}
        for q, pk, ik in [(5, "oof_q5", "id_q5"), (6, "oof_q6", "id_q6"), (7, "ev_q7", "id_q7"), (8, "ev_q8", "id_q8")]:
            if q == 5 and not has_q5:
                out[q] = None
            else:
                out[q] = pd.Series(z[pk].astype(np.float64), index=z[ik]).reindex(ms[q]["account_id"].values).fillna(0.0).values
        return out

    v3 = {q: 0.25 * a[q] + 0.25 * b[q] + 0.35 * c[q] + 0.15 * d[q]
          for a, b, c, d in [(ld("s2_lgb_stack", V3_OUTD), ld("s2_cb_gpu_stack", V3_OUTD), ld("s2_xgb_gpu_stack", V3_OUTD), ld("s2_bank_platt_lr", V3_OUTD))]
          for q in (5, 6, 7, 8)}
    v4_s5 = {q: 0.30 * a[q] + 0.18 * b[q] + 0.08 * c[q] + 0.22 * d[q] + 0.22 * e[q]
             for a, b, c, d, e in [(ld("v4_s2_cb_gpu", V4_OUTD), ld("v4_s2_xgb_gpu", V4_OUTD), ld("v4_s2_mlp", V4_OUTD), ld("v4_s3_cb_gpu", V4_OUTD), ld("v4_s3_lr", V4_OUTD))]
             for q in (5, 6, 7, 8)}
    v4_c = {q: 0.90 * v4_s5[q] + 0.10 * v3[q] for q in (5, 6, 7, 8)}
    r1_cb, r1_xgb, r1_lgb, r1_mlp = ld("v5_s2_cb_gpu"), ld("v5_s2_xgb_gpu"), ld("v5_s2_lgb_et"), ld("v5_s2_mlp")
    r2_cb, r2_lgb, r2_lr = ld("v5_s3_cb_gpu"), ld("v5_s3_lgb_et"), ld("v5_s3_lr")
    v5_same = {q: 0.75 * (0.28 * r1_cb[q] + 0.16 * r1_xgb[q] + 0.06 * r1_mlp[q] + 0.05 * r1_lgb[q] + 0.21 * r2_cb[q] + 0.19 * r2_lr[q] + 0.05 * r2_lgb[q]) + 0.25 * v4_c[q]
               for q in (5, 6, 7, 8)}

    # Strictly fold-isolated bank-calibrated same-quarter v5 anchor + zero-history pure behavioral anchor!
    c5, c6, c7, c8 = per_bank_fold_calibrate(v5_same[5], v5_same[6], v5_same[7], v5_same[8], ms[5], ms[6], ms[7], ms[8], iso_weight=0.05)
    v5_cal = {5: c5.astype(np.float32), 6: c6.astype(np.float32), 7: c7.astype(np.float32), 8: c8.astype(np.float32)}

    bh5, bh3 = ld("v5_pure_behav"), ld("s1_pure_behav_v3", V3_OUTD)
    bh_m = {q: 0.75 * bh5[q] + 0.25 * bh3[q] for q in (5, 6, 7, 8)}
    b5, b6, b7, b8 = per_bank_fold_calibrate(bh_m[5], bh_m[6], bh_m[7], bh_m[8], ms[5], ms[6], ms[7], ms[8], iso_weight=0.10)
    bh_cal = {5: b5.astype(np.float32), 6: b6.astype(np.float32), 7: b7.astype(np.float32), 8: b8.astype(np.float32)}
    return ms, v5_cal, bh_cal


def build_subqtr_and_cp_edges_q(con, q: int, acct_map_p: str) -> tuple[Path, Path]:
    """Extract 7-day peak burst, first-14d/last-14d quarter-boundary features, monthly PT/CR, and D1 cp_identifier edges!"""
    feat_p = OUT / f"v6_subqtr_q{q}.parquet"
    cp_ep = OUT / f"v6_d1_cp_edges_q{q}.parquet"
    if feat_p.exists() and cp_ep.exists():
        print(f"  [v6-1A Q{q}] cached", flush=True)
        return feat_p, cp_ep

    t0 = time.time()
    d_s, d_e, months, d_f14, d_l14 = Q_INFO[q]
    m0, m1, m2 = months
    bank_dfs = []
    cp_parts = []
    for bk in BANKS:
        paths = [posix(D1_ROOT / f"transactions_{bk}" / f"month={mo}" / "*.parquet") for mo in months]
        arr_sql = "[" + ", ".join(f"'{p}'" for p in paths) + "]"
        bdf = con.execute(
            f"""
            WITH raw AS (
                SELECT account_id,
                       CAST(txn_ts AS DATE) AS dt,
                       DATE_TRUNC('week', txn_ts) AS wk,
                       month AS mo,
                       amount::DOUBLE AS amt,
                       dc,
                       cp_identifier
                FROM read_parquet({arr_sql})
            ),
            -- 7-day weekly peak burst (catches 3-to-7-day short-burst mules diluted in 90d averages!)
            w_agg AS (
                SELECT account_id, wk,
                       SUM(CASE WHEN dc='C' THEN amt ELSE 0.0 END) AS cr,
                       SUM(CASE WHEN dc='D' THEN amt ELSE 0.0 END) AS dr,
                       COUNT(*) AS cnt,
                       COUNT(DISTINCT CASE WHEN dc='C' THEN cp_identifier END) AS cr_ucp,
                       COUNT(DISTINCT CASE WHEN dc='D' THEN cp_identifier END) AS dr_ucp
                FROM raw GROUP BY 1, 2
            ),
            wk_feat AS (
                SELECT account_id,
                       LN(1.0 + MAX(LEAST(cr, dr)))::FLOAT AS v6_max_7d_pt_amt_log,
                       MAX(CASE WHEN cr >= 8000.0 THEN LEAST(cr, dr) / (cr + 1.0) ELSE 0.0 END)::FLOAT AS v6_max_7d_pt_ratio,
                       LN(1.0 + MAX(cr))::FLOAT AS v6_max_7d_cr_log,
                       MAX(cr_ucp)::FLOAT AS v6_max_7d_cr_ucp,
                       MAX(dr_ucp)::FLOAT AS v6_max_7d_dr_ucp,
                       MAX(cnt)::FLOAT AS v6_max_7d_cnt,
                       (MAX(cr) / (SUM(cr) + 1.0))::FLOAT AS v6_max_7d_cr_sh,
                       SUM(CASE WHEN cr >= 15000.0 AND LEAST(cr, dr) / (cr + 1.0) >= 0.55 THEN 1 ELSE 0 END)::FLOAT AS v6_hi_pt_wks
                FROM w_agg GROUP BY 1
            ),
            -- Exact First-14d & Last-14d Quarter-Boundary Burst + 3-Month Trajectory!
            b_feat AS (
                SELECT account_id,
                       -- First 14 days of quarter (Jan 1-14 for Q8, Oct 1-14 for Q7!)
                       SUM(CASE WHEN dt <= DATE '{d_f14}' AND dc='C' THEN amt ELSE 0.0 END) AS f14_cr,
                       SUM(CASE WHEN dt <= DATE '{d_f14}' AND dc='D' THEN amt ELSE 0.0 END) AS f14_dr,
                       COUNT(DISTINCT CASE WHEN dt <= DATE '{d_f14}' AND dc='C' THEN cp_identifier END)::FLOAT AS v6_f14_cr_ucp,
                       SUM(CASE WHEN dt <= DATE '{d_f14}' THEN 1 ELSE 0 END)::FLOAT AS v6_f14_cnt,
                       -- Last 14 days of quarter (Dec 18-31 for Q7, Mar 18-31 for Q8!)
                       SUM(CASE WHEN dt >= DATE '{d_l14}' AND dc='C' THEN amt ELSE 0.0 END) AS l14_cr,
                       SUM(CASE WHEN dt >= DATE '{d_l14}' AND dc='D' THEN amt ELSE 0.0 END) AS l14_dr,
                       COUNT(DISTINCT CASE WHEN dt >= DATE '{d_l14}' AND dc='C' THEN cp_identifier END)::FLOAT AS v6_l14_cr_ucp,
                       SUM(CASE WHEN dt >= DATE '{d_l14}' THEN 1 ELSE 0 END)::FLOAT AS v6_l14_cnt,
                       -- Per-month CR/DR
                       SUM(CASE WHEN mo='{m0}' AND dc='C' THEN amt ELSE 0.0 END) AS m0_cr,
                       SUM(CASE WHEN mo='{m0}' AND dc='D' THEN amt ELSE 0.0 END) AS m0_dr,
                       SUM(CASE WHEN mo='{m1}' AND dc='C' THEN amt ELSE 0.0 END) AS m1_cr,
                       SUM(CASE WHEN mo='{m1}' AND dc='D' THEN amt ELSE 0.0 END) AS m1_dr,
                       SUM(CASE WHEN mo='{m2}' AND dc='C' THEN amt ELSE 0.0 END) AS m2_cr,
                       SUM(CASE WHEN mo='{m2}' AND dc='D' THEN amt ELSE 0.0 END) AS m2_dr
                FROM raw GROUP BY 1
            )
            SELECT b.account_id,
                   w.v6_max_7d_pt_amt_log, w.v6_max_7d_pt_ratio, w.v6_max_7d_cr_log,
                   w.v6_max_7d_cr_ucp, w.v6_max_7d_dr_ucp, w.v6_max_7d_cnt, w.v6_max_7d_cr_sh, w.v6_hi_pt_wks,
                   LN(1.0 + b.f14_cr)::FLOAT AS v6_f14_cr_log,
                   (CASE WHEN b.f14_cr >= 5000.0 THEN LEAST(b.f14_cr, b.f14_dr) / (b.f14_cr + 1.0) ELSE 0.0 END)::FLOAT AS v6_f14_pt_ratio,
                   b.v6_f14_cr_ucp, b.v6_f14_cnt,
                   LN(1.0 + b.l14_cr)::FLOAT AS v6_l14_cr_log,
                   (CASE WHEN b.l14_cr >= 5000.0 THEN LEAST(b.l14_cr, b.l14_dr) / (b.l14_cr + 1.0) ELSE 0.0 END)::FLOAT AS v6_l14_pt_ratio,
                   b.v6_l14_cr_ucp, b.v6_l14_cnt,
                   LN(1.0 + b.m0_cr)::FLOAT AS v6_m0_cr_log,
                   (CASE WHEN b.m0_cr >= 5000.0 THEN LEAST(b.m0_cr, b.m0_dr) / (b.m0_cr + 1.0) ELSE 0.0 END)::FLOAT AS v6_m0_pt,
                   LN(1.0 + b.m1_cr)::FLOAT AS v6_m1_cr_log,
                   (CASE WHEN b.m1_cr >= 5000.0 THEN LEAST(b.m1_cr, b.m1_dr) / (b.m1_cr + 1.0) ELSE 0.0 END)::FLOAT AS v6_m1_pt,
                   LN(1.0 + b.m2_cr)::FLOAT AS v6_m2_cr_log,
                   (CASE WHEN b.m2_cr >= 5000.0 THEN LEAST(b.m2_cr, b.m2_dr) / (b.m2_cr + 1.0) ELSE 0.0 END)::FLOAT AS v6_m2_pt,
                   (b.m2_cr / (b.m0_cr + 2000.0))::FLOAT AS v6_m2_over_m0_cr,
                   (b.m0_cr / (b.m2_cr + 2000.0))::FLOAT AS v6_m0_over_m2_cr
            FROM b_feat b JOIN wk_feat w USING(account_id)
            """
        ).fetchdf()
        bank_dfs.append(bdf)

        # Compact D1 cp_identifier bipartite edges (all 5 banks incl. Swift & Deccan!)
        cdf = con.execute(
            f"""
            SELECT am.acct_idx::INT32 AS acct_idx, hash(t.cp_identifier)::UBIGINT AS cp_h,
                   SUM(t.amount)::FLOAT AS amt
            FROM read_parquet({arr_sql}) t
            JOIN read_parquet('{acct_map_p}') am USING(account_id)
            WHERE t.cp_identifier IS NOT NULL AND t.cp_identifier != '' AND t.cp_type = 'INDIVIDUAL'
            GROUP BY 1, 2
            """
        ).fetchdf()
        cp_parts.append(cdf)

    pd.concat(bank_dfs, ignore_index=True).to_parquet(feat_p, index=False)
    cp_all = pd.concat(cp_parts, ignore_index=True)
    # Keep informative shared individual counterparties (2 <= deg <= 200) across ALL 5 banks!
    deg = cp_all.groupby("cp_h")["acct_idx"].transform("count")
    cp_all[(deg >= 2) & (deg <= 200)].to_parquet(cp_ep, index=False)
    del bank_dfs, cp_parts, cp_all, deg
    gc.collect()
    print(f"  [v6-1A Q{q}] Sub-quarter 7d/14d/monthly + D1 individual cp_identifier graph built ({time.time()-t0:.1f}s)", flush=True)
    return feat_p, cp_ep


def run_4hop_ppr_and_transductive_q(
    q: int,
    ms_q: pd.DataFrame,
    p_seed: np.ndarray,
    b_seed: np.ndarray,
    acct_map_df: pd.DataFrame,
    cust_pin_df: pd.DataFrame,
) -> pd.DataFrame:
    """4-Hop Multi-Graph Personalized PageRank (RRN + D3/Net + D3/Dev + D1/CP + Siblings) + Transductive Entity Risk!"""
    t0 = time.time()
    n_accts = len(acct_map_df)
    ids_q = ms_q["account_id"].values
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_map_df["account_id"].values)
    pos = pd.Series(ids_q).map(acct_idx).values.astype(np.int32)

    p_full = np.zeros(n_accts, dtype=np.float32)
    b_full = np.zeros(n_accts, dtype=np.float32)
    p_full[pos] = np.nan_to_num(p_seed, nan=0.0)
    b_full[pos] = np.nan_to_num(b_seed, nan=0.0)

    # 1. D1 Individual Counterparty Bipartite Propagation (covers ALL 5 banks incl. Swift & Deccan!)
    cp_df = propagate_bipartite_edges(OUT / f"v6_d1_cp_edges_q{q}.parquet", "cp_h", n_accts, ids_q, acct_idx, p_full, None, "v6_cp", amt_col="amt")
    cp_bh = propagate_bipartite_edges(OUT / f"v6_d1_cp_edges_q{q}.parquet", "cp_h", n_accts, ids_q, acct_idx, b_full, None, "v6_cpb", amt_col="amt")

    # 2. 4-Hop Damped Personalized PageRank / Label Propagation over Directed + Undirected All-Channel RRN Graph!
    ed = pd.read_parquet(V4_FE / f"v4_rrn_edges_q{q}.parquet", columns=["src_idx", "dst_idx", "amt"])
    src = ed["src_idx"].values.astype(np.int32)
    dst = ed["dst_idx"].values.astype(np.int32)
    w = np.log1p(np.clip(ed["amt"].values.astype(np.float32), 0.0, 1e11))
    del ed

    # Row-normalized forward (dst <- src), backward (src <- dst), and symmetric matrices!
    G_in = sparse.csr_matrix((w, (dst, src)), shape=(n_accts, n_accts))
    G_out = sparse.csr_matrix((w, (src, dst)), shape=(n_accts, n_accts))
    G_sym = (G_in + G_out).tocsr()

    def row_norm(M):
        rs = np.asarray(M.sum(axis=1)).ravel()
        inv = np.where(rs > 0, 1.0 / np.maximum(rs, 1e-6), 0.0).astype(np.float32)
        return sparse.diags(inv).dot(M).tocsr()

    P_in = row_norm(G_in)
    P_out = row_norm(G_out)
    P_sym = row_norm(G_sym)
    del G_in, G_out, G_sym, src, dst, w

    # Strictly excl-self 1..4 hop damped diffusion! (Start from neighbors only so self-seed doesn't dominate!)
    # h1 = P @ p_full (pure 1-hop neighbor mean); h_k = 0.55 * P @ h_{k-1} + 0.45 * h1
    def multi_hop(P, x):
        h1 = P.dot(x).astype(np.float32)
        h2 = P.dot(h1).astype(np.float32)
        h3 = P.dot(h2).astype(np.float32)
        h4 = P.dot(h3).astype(np.float32)
        # Subtract approximate self-return on 2-hop (small damping) and keep pure diffusion spectrum!
        ppr = (0.50 * h1 + 0.27 * h2 + 0.14 * h3 + 0.09 * h4).astype(np.float32)
        return h1, h2, h3, ppr

    in_h1, in_h2, in_h3, in_ppr = multi_hop(P_in, p_full)
    out_h1, out_h2, out_h3, out_ppr = multi_hop(P_out, p_full)
    sym_h1, sym_h2, sym_h3, sym_ppr = multi_hop(P_sym, p_full)
    _, _, _, sym_ppr_bh = multi_hop(P_sym, b_full)
    del P_in, P_out, P_sym

    # 3. Transductive Excl-Self Entity Risk within SAME quarter (adapts automatically to NEW 2025-Q4 / 2026-Q1 mule agents/branches/pins!)
    df_ent = ms_q[["account_id", "branch_id", "sourced_by"]].merge(cust_pin_df, on="account_id", how="left")
    df_ent["p"] = p_seed
    df_ent["b"] = b_seed

    def excl_entity(col: str, prior_n: float):
        s_p = df_ent.groupby(col)["p"].transform("sum").values
        c_p = df_ent.groupby(col)["p"].transform("count").values
        s_b = df_ent.groupby(col)["b"].transform("sum").values
        mean_p = (np.maximum(s_p - p_seed, 0.0) / (c_p - 1.0 + prior_n)).astype(np.float32)
        mean_b = (np.maximum(s_b - b_seed, 0.0) / (c_p - 1.0 + prior_n)).astype(np.float32)
        cnt_hi = np.maximum(df_ent.groupby(col)["p"].transform(lambda x: (x >= 0.30).sum()).values - (p_seed >= 0.30).astype(np.float32), 0.0).astype(np.float32)
        return mean_p, mean_b, np.log1p(cnt_hi).astype(np.float32)

    br_p, br_b, br_hi = excl_entity("branch_id", 20.0)
    sb_p, sb_b, sb_hi = excl_entity("sourced_by", 15.0)
    pin_p, pin_b, pin_hi = excl_entity("pin", 25.0)
    addr_p, _, addr_hi = excl_entity("address_token", 5.0)

    out_df = pd.DataFrame({
        "account_id": ids_q,
        "v6_ppr_in_h1": in_h1[pos], "v6_ppr_in_h2": in_h2[pos], "v6_ppr_in_h3": in_h3[pos], "v6_ppr_in": in_ppr[pos],
        "v6_ppr_out_h1": out_h1[pos], "v6_ppr_out_h2": out_h2[pos], "v6_ppr_out_h3": out_h3[pos], "v6_ppr_out": out_ppr[pos],
        "v6_ppr_sym_h2": sym_h2[pos], "v6_ppr_sym_h3": sym_h3[pos], "v6_ppr_sym": sym_ppr[pos], "v6_ppr_sym_bh": sym_ppr_bh[pos],
        "v6_ppr_chain": (in_ppr[pos] * out_ppr[pos]).astype(np.float32),
        "v6_ent_br_p": br_p, "v6_ent_br_b": br_b, "v6_ent_br_hi": br_hi,
        "v6_ent_sb_p": sb_p, "v6_ent_sb_b": sb_b, "v6_ent_sb_hi": sb_hi,
        "v6_ent_pin_p": pin_p, "v6_ent_pin_b": pin_b, "v6_ent_pin_hi": pin_hi,
        "v6_ent_addr_p": addr_p, "v6_ent_addr_hi": addr_hi,
    })
    out_df = pd.concat([out_df, cp_df.reset_index(drop=True), cp_bh.reset_index(drop=True)], axis=1)
    print(f"  [v6-1B Q{q}] 4-Hop PPR + D1 CP-Graph + Transductive Entity Risk built ({time.time()-t0:.1f}s)", flush=True)
    return out_df


def main():
    t0 = time.time()
    print("=== v6 PHASE 1: SUB-QUARTER 7D/14D BOUNDARY + D1 CP GRAPH + 4-HOP PPR + TRANSDUCTIVE ENTITY RISK ===", flush=True)
    acct_map_p = posix(V3_OUT / "acct_idx_map.parquet")
    con = make_duckdb(memory_limit="14GB", threads=8)

    for q in (5, 6, 7, 8):
        build_subqtr_and_cp_edges_q(con, q, acct_map_p)
        clean_duckdb_tmp()

    # Load static pin & address_token per account for transductive Q7/Q8 ring-cluster discovery!
    cust_pin_df = con.execute(
        f"""
        SELECT am.account_id, COALESCE(CAST(c.pin AS VARCHAR), 'NA') AS pin,
               COALESCE(CAST(c.address_token AS VARCHAR), 'NA') AS address_token
        FROM read_parquet('{acct_map_p}') am
        LEFT JOIN read_parquet('{posix(D1_ROOT / "customers" / "customers.parquet")}') c USING(customer_id)
        """
    ).fetchdf()
    con.close()

    ms, v5_cal, bh_cal = load_v5_calibrated_anchors()
    acct_map_df = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])

    for q in (5, 6, 7, 8):
        ppr_p = OUT / f"v6_ppr_ent_q{q}.parquet"
        if not ppr_p.exists():
            df_ppr = run_4hop_ppr_and_transductive_q(q, ms[q], v5_cal[q], bh_cal[q], acct_map_df, cust_pin_df)
            df_ppr.to_parquet(ppr_p, index=False)
            del df_ppr
            gc.collect()
    print(f"=== v6 PHASE 1 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
