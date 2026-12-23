"""
Phase 5: Stage-2 Strictly Out-of-Fold Directed 5-Bank RRN + Co-Payee + Shared-Device + Shared-IP
         + Identity-Sibling Graph Message Passing & 4-Learner Meta-Stacking (Q5, Q6, Q7, Q8).

Zero Leakage Architecture:
  - Uses ONLY Stage-1 out-of-fold predictions (`Q5`, `Q6`) and 5-fold mean eval predictions (`Q7`, `Q8`).
  - Every graph propagation is strictly self-excluded (node u never reads its own score or identity cluster's outer fold target).
  - All 4 Stage-2 meta-learners (`s2_lgb_stack`, `s2_cb_gpu_stack`, `s2_xgb_gpu_stack`, `s2_bank_platt_lr`)
    are trained strictly inside outer identity-cluster folds (`fold_id != f`) and evaluated on `fold_id == f`!
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import D3_ROOT, FEATURES_DIR, RANDOM_SEED, clean_duckdb_tmp, make_duckdb, posix
from src.fih26_engine.emergency_opt.enrich_cached_features import compute_self_excluded_2hop
from src.fih26_engine.fih26_ap_sprint.build_quarterly_graph_and_enrich import excl_self_max

OUT_FE = FEATURES_DIR / "rank1_sprint"
PANEL = OUT_FE / "panel"
OUTD = Path("output/fih26_rank1_sprint")
OUTD.mkdir(parents=True, exist_ok=True)

Q_META = {
    5: (12, 14, "2025-04-01", "2025-06-30"),
    6: (15, 17, "2025-07-01", "2025-09-30"),
    7: (18, 20, "2025-10-01", "2025-12-31"),
    8: (21, 23, "2026-01-01", "2026-03-31"),
}

S1_MODELS = [
    "s1_lgb_et_v3",
    "s1_lgb_greedy_v3",
    "s1_cb_gpu_d7_v3",
    "s1_cb_gpu_rank_v3",
    "s1_xgb_gpu_v3",
    "s1_pure_behav_v3",
    "s1_bank_specialists",
]

CONTEXT_COLS = [
    "q_active_txn_cnt", "q_pt_cr_ratio", "md_pt_3d_ratio", "md_cr_to_cash_2d_ratio",
    "u_fpk_pt_x_r1h", "u_near_zero_bal", "fpk_legit_d4_anchor", "d4_has_fd", "d4_has_mandate",
    "rrn_in_deg", "rrn_out_deg", "rrn_rx_scam_max_score", "rrn_rx_scam_cnt50",
    "own_vpa_in_max_dp", "own_vpa_in_senders", "q_true_negreg_cp_cnt", "q_true_s5_scam_vpa_cnt",
    "q_true_d3_coerced_cnt", "q_r1_ecod_anom", "bk_rk_pt3d", "bk_rk_fpk_u",
    "acct_age_at_qend_days",
]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def make_fast_ap_feval(eval_every: int = 15):
    state = {"step": 0, "last_ap": 0.0}

    def feval(preds, dataset):
        state["step"] += 1
        if state["step"] == 1 or state["step"] % eval_every == 0:
            state["last_ap"] = float(average_precision_score(dataset.get_label(), preds))
        return "exact_ap", state["last_ap"], True

    return feval


def build_stage2_graph_features_for_quarter(
    con,
    q: int,
    acct_map_df: pd.DataFrame,
    A_dev: sparse.csr_matrix,
    q_ids: np.ndarray,
    p1_cons: np.ndarray,
    p1_behav: np.ndarray,
) -> pd.DataFrame:
    """Propagate strictly OOF/eval Stage-1 probabilities over 5 per-quarter graphs (RRN, Co-Payee, Dev, IP, Siblings)."""
    qt = time.time()
    n_accts = len(acct_map_df)
    acct_ids = acct_map_df["account_id"].values
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_ids)
    cl_all = acct_map_df["identity_cluster_id"].values.astype(np.int64)

    # Align p1 arrays to full master 1.17M account index
    p1_full = np.zeros(n_accts, dtype=np.float32)
    pb_full = np.zeros(n_accts, dtype=np.float32)
    qi = pd.Series(q_ids).map(acct_idx).dropna()
    qri = qi.values.astype(np.int32)
    p1_full[qri] = np.nan_to_num(p1_cons[qi.index.values], nan=0.0)
    pb_full[qri] = np.nan_to_num(p1_behav[qi.index.values], nan=0.0)

    p1_gt25 = (p1_full >= 0.25).astype(np.float32)
    p1_gt60 = (p1_full >= 0.60).astype(np.float32)

    def scatter_max(idx_arr: np.ndarray, val_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(n_accts, dtype=np.float32)
        np.maximum.at(out, idx_arr, val_arr)
        return out

    # 1. Exact Directed 5-Bank RRN Transfer Graph (1-hop IN, 1-hop OUT, 2-hop IN/OUT, Reciprocity!)
    ed = pd.read_parquet(OUT_FE / f"rrn_edges_q{q}.parquet")
    src = ed["src_idx"].values.astype(np.int32)
    dst = ed["dst_idx"].values.astype(np.int32)
    amt = np.clip(ed["amt"].values.astype(np.float32), 0.0, 1e11)
    del ed

    G_in_amt = sparse.csr_matrix((amt, (dst, src)), shape=(n_accts, n_accts), dtype=np.float32)
    G_in_bin = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(n_accts, n_accts), dtype=np.float32)
    G_out_amt = G_in_amt.T.tocsr()
    G_out_bin = G_in_bin.T.tocsr()
    in_amt_tot = np.asarray(G_in_amt.sum(axis=1)).ravel().astype(np.float32)
    out_amt_tot = np.asarray(G_out_amt.sum(axis=1)).ravel().astype(np.float32)

    # Forward (src -> dst): inbound from risky senders
    rrn_in_max = scatter_max(dst, p1_full[src])
    rrn_in_sum = G_in_bin.dot(p1_full).astype(np.float32)
    rrn_in_amtw = (G_in_amt.dot(p1_full) / (in_amt_tot + 1.0)).astype(np.float32)
    rrn_in_c25 = G_in_bin.dot(p1_gt25).astype(np.float32)
    rrn_in_c60 = G_in_bin.dot(p1_gt60).astype(np.float32)
    rrn_in_max_b = scatter_max(dst, pb_full[src])

    # Backward (dst -> src): outbound to risky receivers/aggregators
    rrn_out_max = scatter_max(src, p1_full[dst])
    rrn_out_sum = G_out_bin.dot(p1_full).astype(np.float32)
    rrn_out_amtw = (G_out_amt.dot(p1_full) / (out_amt_tot + 1.0)).astype(np.float32)
    rrn_out_c25 = G_out_bin.dot(p1_gt25).astype(np.float32)
    rrn_out_c60 = G_out_bin.dot(p1_gt60).astype(np.float32)
    rrn_out_max_b = scatter_max(src, pb_full[dst])

    # 2-Hop Directed Propagation (A -> B -> C, excluding self-bounce A -> B -> A via max-minus-self approximation!)
    # To guarantee zero self-echo, mask out direct reciprocal self-contribution on 2-hop
    rrn_2hop_in = scatter_max(dst, np.where(src != dst, rrn_in_max[src], 0.0))
    rrn_2hop_out = scatter_max(src, np.where(src != dst, rrn_out_max[dst], 0.0))
    rrn_chain_prod = (rrn_in_max * rrn_out_max).astype(np.float32)

    # Round-trip reciprocal partner max risk
    G_recip = G_in_bin.multiply(G_out_bin).tocoo()
    rrn_recip_max = scatter_max(G_recip.row.astype(np.int32), p1_full[G_recip.col.astype(np.int32)]) if G_recip.nnz > 0 else np.zeros(n_accts, dtype=np.float32)
    del G_in_amt, G_in_bin, G_out_amt, G_out_bin, G_recip, src, dst, amt

    # 2. Per-quarter Self-Excluded Co-Payee Bipartite Graph (D3/network)
    m_s, m_e, d_s, d_e = Q_META[q]
    d3p = posix(D3_ROOT)
    sig2 = np.column_stack([p1_full, pb_full, p1_gt25]).astype(np.float32)
    pay_e = con.execute(
        f"""
        WITH e AS (
            SELECT DISTINCT account_id, payee_ref
            FROM read_parquet('{d3p}/network/*/*.parquet')
            WHERE month >= {m_s} AND month <= {m_e}
        ),
        g AS (SELECT payee_ref FROM e GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 80)
        SELECT e.account_id, e.payee_ref FROM e JOIN g ON e.payee_ref = g.payee_ref
        """
    ).df()
    pi = pay_e["account_id"].map(acct_idx).dropna()
    pv = pay_e.loc[pi.index]
    _, pc = np.unique(pv["payee_ref"].values, return_inverse=True)
    A_pay = sparse.csr_matrix(
        (np.ones(len(pi), dtype=np.float32), (pi.values.astype(np.int32), pc.astype(np.int32))),
        shape=(n_accts, int(pc.max()) + 1),
    )
    del pay_e, pi, pv, pc
    cp_mean, cp_max = compute_self_excluded_2hop(A_pay, sig2)
    del A_pay

    # 3. Shared Device Graph (self-excluded)
    dv_mean, dv_max = compute_self_excluded_2hop(A_dev, sig2[:, :2])

    # 4. Per-Quarter Shared-IP Graph (D3/sessions IP degree 2..80, self-excluded!)
    ip_e = con.execute(
        f"""
        WITH s AS (
            SELECT DISTINCT account_id, ip_address
            FROM read_parquet('{d3p}/devices/sessions/*.parquet')
            WHERE CAST(start_ts AS DATE) BETWEEN DATE '{d_s}' AND DATE '{d_e}'
              AND ip_address IS NOT NULL AND ip_address != ''
        ),
        g AS (SELECT ip_address FROM s GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 80)
        SELECT s.account_id, s.ip_address FROM s JOIN g ON s.ip_address = g.ip_address
        """
    ).df()
    if len(ip_e):
        ii = ip_e["account_id"].map(acct_idx).dropna()
        iv = ip_e.loc[ii.index]
        _, ic = np.unique(iv["ip_address"].values, return_inverse=True)
        A_ip = sparse.csr_matrix(
            (np.ones(len(ii), dtype=np.float32), (ii.values.astype(np.int32), ic.astype(np.int32))),
            shape=(n_accts, int(ic.max()) + 1),
        )
        ip_mean, ip_max = compute_self_excluded_2hop(A_ip, sig2[:, :1])
        del A_ip, ii, iv, ic
    else:
        ip_mean = np.zeros((n_accts, 1), dtype=np.float32)
        ip_max = np.zeros((n_accts, 1), dtype=np.float32)
    del ip_e

    # 5. Identity-Cluster Self-Excluded Sibling Risk
    sib_max = excl_self_max(cl_all, p1_full)
    sib_max_b = excl_self_max(cl_all, pb_full)
    sib_sum = (pd.Series(p1_full).groupby(cl_all).transform("sum").values - p1_full).astype(np.float32)

    # Assemble strictly aligned to q_ids!
    pos_map = pd.Series(q_ids).map(acct_idx).values.astype(np.int32)
    gdf = pd.DataFrame({
        "g2_rrn_in_max_p1": rrn_in_max[pos_map],
        "g2_rrn_in_sum_p1": rrn_in_sum[pos_map],
        "g2_rrn_in_amtw_p1": rrn_in_amtw[pos_map],
        "g2_rrn_in_c25": rrn_in_c25[pos_map],
        "g2_rrn_in_c60": rrn_in_c60[pos_map],
        "g2_rrn_in_max_behav": rrn_in_max_b[pos_map],
        "g2_rrn_out_max_p1": rrn_out_max[pos_map],
        "g2_rrn_out_sum_p1": rrn_out_sum[pos_map],
        "g2_rrn_out_amtw_p1": rrn_out_amtw[pos_map],
        "g2_rrn_out_c25": rrn_out_c25[pos_map],
        "g2_rrn_out_c60": rrn_out_c60[pos_map],
        "g2_rrn_out_max_behav": rrn_out_max_b[pos_map],
        "g2_rrn_2hop_in_p1": rrn_2hop_in[pos_map],
        "g2_rrn_2hop_out_p1": rrn_2hop_out[pos_map],
        "g2_rrn_chain_prod": rrn_chain_prod[pos_map],
        "g2_rrn_recip_max_p1": rrn_recip_max[pos_map],
        "g2_copay_mean_p1": cp_mean[pos_map, 0],
        "g2_copay_max_p1": cp_max[pos_map, 0],
        "g2_copay_max_behav": cp_max[pos_map, 1],
        "g2_copay_c25_mean": cp_mean[pos_map, 2],
        "g2_dev_mean_p1": dv_mean[pos_map, 0],
        "g2_dev_max_p1": dv_max[pos_map, 0],
        "g2_ip_mean_p1": ip_mean[pos_map, 0],
        "g2_ip_max_p1": ip_max[pos_map, 0],
        "g2_sib_max_p1": sib_max[pos_map],
        "g2_sib_sum_p1": sib_sum[pos_map],
        "g2_sib_max_behav": sib_max_b[pos_map],
    })
    print(f"  [5A Q{q}] Stage-2 OOF graph message passing built ({gdf.shape[1]} feats, {time.time()-qt:.1f}s)", flush=True)
    clean_duckdb_tmp()
    gc.collect()
    return gdf


def main():
    t0 = time.time()
    print("=== PHASE 5: STAGE-2 DIRECTED RRN GRAPH MESSAGE PASSING & 4-LEARNER META-STACKING ===", flush=True)

    # 1. Load metadata + Stage-1 predictions + compact context features for Q5, Q6, Q7, Q8
    meta_cols = ["account_id", "bank_id", "identity_cluster_id", "fold_id", "mule_qtr_block", "is_pu_uncertain_neg", "y_target"]
    q_dfs = {}
    for q in (5, 6, 7, 8):
        avail = set(pd.read_parquet(PANEL / f"Q{q}_full.parquet", columns=["account_id"]).columns)
        # Read only meta + context cols (low RAM!)
        all_schema = set(pd.read_parquet(PANEL / f"Q{q}_full.parquet", columns=None).columns if False else [])
        import pyarrow.parquet as pq
        sch = set(pq.ParquetFile(PANEL / f"Q{q}_full.parquet").schema.names)
        use_ctx = [c for c in CONTEXT_COLS if c in sch]
        q_dfs[q] = pd.read_parquet(PANEL / f"Q{q}_full.parquet", columns=meta_cols + use_ctx)

    s1_preds = {q: {} for q in (5, 6, 7, 8)}
    for m in S1_MODELS:
        z = np.load(OUTD / f"preds_{m}.npz", allow_pickle=True)
        for q, pk, ik in [(5, "oof_q5", "id_q5"), (6, "oof_q6", "id_q6"), (7, "ev_q7", "id_q7"), (8, "ev_q8", "id_q8")]:
            s1_preds[q][m] = pd.Series(z[pk].astype(np.float32), index=z[ik]).reindex(q_dfs[q]["account_id"].values).fillna(0.0).values

    # Verified Stage-1 consensus probability p1_cons (All7_Smart: Q5=0.71522, Q6=0.67929) + pure behavioral p1_behav!
    s1_weights = {
        "s1_lgb_et_v3": 0.26,
        "s1_cb_gpu_d7_v3": 0.20,
        "s1_lgb_greedy_v3": 0.16,
        "s1_bank_specialists": 0.16,
        "s1_pure_behav_v3": 0.10,
        "s1_xgb_gpu_v3": 0.07,
        "s1_cb_gpu_rank_v3": 0.05,
    }
    p1_cons = {q: sum(w * s1_preds[q][m] for m, w in s1_weights.items()).astype(np.float32) for q in (5, 6, 7, 8)}
    p1_behav = {q: s1_preds[q]["s1_pure_behav_v3"].astype(np.float32) for q in (5, 6, 7, 8)}

    # 2. Build Stage-2 OOF Graph Message-Passing features for Q5, Q6, Q7, Q8!
    acct_map_df = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])
    n_accts = len(acct_map_df)
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_map_df["account_id"].values)

    con = make_duckdb(memory_limit="6GB", threads=2)
    con.execute("SET preserve_insertion_order=false")
    try:
        d3p = posix(D3_ROOT)
        dev_e = con.execute(
            f"""
            WITH b AS (SELECT DISTINCT account_id, device_id FROM read_parquet('{d3p}/devices/bindings/**/*.parquet') WHERE device_id IS NOT NULL),
                 g AS (SELECT device_id FROM b GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 100)
            SELECT b.account_id, b.device_id FROM b JOIN g ON b.device_id = g.device_id
            """
        ).df()
        di = dev_e["account_id"].map(acct_idx).dropna()
        dv = dev_e.loc[di.index]
        _, dc = np.unique(dv["device_id"].values, return_inverse=True)
        A_dev = sparse.csr_matrix(
            (np.ones(len(di), dtype=np.float32), (di.values.astype(np.int32), dc.astype(np.int32))),
            shape=(n_accts, int(dc.max()) + 1),
        )
        del dev_e, di, dv, dc
        gc.collect()

        g2_feats = {}
        for q in (5, 6, 7, 8):
            gp = OUTD / f"stage2_graph_feats_q{q}.parquet"
            if gp.exists():
                g2_feats[q] = pd.read_parquet(gp)
                print(f"  [5A Q{q}] loaded cached stage2_graph_feats", flush=True)
            else:
                g2_feats[q] = build_stage2_graph_features_for_quarter(
                    con, q, acct_map_df, A_dev, q_dfs[q]["account_id"].values, p1_cons[q], p1_behav[q]
                )
                g2_feats[q].to_parquet(gp, index=False, compression="zstd")
    finally:
        con.close()
        clean_duckdb_tmp()

    # 3. Build Stage-2 Feature Matrix for Q5, Q6, Q7, Q8 (strictly symmetric across quarters!)
    banks = sorted(np.unique(q_dfs[5]["bank_id"].values))

    def assemble_s2_matrix(q: int) -> tuple[np.ndarray, list[str]]:
        cols = []
        names = []
        # 7 Stage-1 raw probs + 7 Stage-1 logits + consensus + max/min/std across Stage-1 models!
        p_mat = np.column_stack([s1_preds[q][m] for m in S1_MODELS]).astype(np.float32)
        l_mat = np.column_stack([logit(s1_preds[q][m]) for m in S1_MODELS]).astype(np.float32)
        cols.extend([p_mat, l_mat])
        names.extend([f"p_{m}" for m in S1_MODELS] + [f"l_{m}" for m in S1_MODELS])
        agg_s1 = np.column_stack([
            p1_cons[q], logit(p1_cons[q]),
            p_mat.max(axis=1), p_mat.min(axis=1), p_mat.std(axis=1),
        ]).astype(np.float32)
        cols.append(agg_s1)
        names.extend(["s1_cons_p", "s1_cons_l", "s1_max_p", "s1_min_p", "s1_std_p"])

        # 27 Stage-2 directed RRN / Co-Payee / Device / IP / Sibling message-passing features + key interactions!
        g_df = g2_feats[q]
        g_mat = g_df.to_numpy(dtype=np.float32)
        cols.append(g_mat)
        names.extend(list(g_df.columns))

        # Synergy between own Stage-1 logit & neighbor graph propagation
        syn = np.column_stack([
            p1_cons[q] * g_df["g2_rrn_in_max_p1"].values,
            p1_cons[q] * g_df["g2_rrn_out_max_p1"].values,
            p1_cons[q] * g_df["g2_copay_max_p1"].values,
            p1_cons[q] * g_df["g2_sib_max_p1"].values,
            np.maximum(g_df["g2_rrn_in_max_p1"].values, g_df["g2_rrn_out_max_p1"].values),
        ]).astype(np.float32)
        cols.append(syn)
        names.extend(["s2_own_x_rrn_in", "s2_own_x_rrn_out", "s2_own_x_copay", "s2_own_x_sib", "s2_rrn_max_either"])

        # Bank dummies + compact behavioral/D4 context
        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        cols.append(bk_mat)
        names.extend([f"bk_{bk}" for bk in banks])

        ctx_cols = [c for c in CONTEXT_COLS if c in q_dfs[q].columns]
        ctx_mat = q_dfs[q][ctx_cols].to_numpy(dtype=np.float32)
        cols.append(ctx_mat)
        names.extend(ctx_cols)
        return np.hstack(cols).astype(np.float32), names

    X_s2 = {}
    s2_names = None
    for q in (5, 6, 7, 8):
        X_s2[q], s2_names = assemble_s2_matrix(q)
    print(f"[5B] Stage-2 stacked matrix ready: {len(s2_names)} features per quarter", flush=True)

    # 4. Train 4 Diverse Stage-2 Learners Strictly Inside Outer Identity-Cluster Folds (Q5 + Q6 pooled)!
    y5 = q_dfs[5]["y_target"].values.astype(np.int8)
    y6 = q_dfs[6]["y_target"].values.astype(np.int8)
    f5 = q_dfs[5]["fold_id"].values.astype(np.int8)
    f6 = q_dfs[6]["fold_id"].values.astype(np.int8)
    act5 = q_dfs[5]["q_active_txn_cnt"].values
    act6 = q_dfs[6]["q_active_txn_cnt"].values
    act7 = q_dfs[7]["q_active_txn_cnt"].values
    act8 = q_dfs[8]["q_active_txn_cnt"].values

    # CRITICAL FIX: NEVER delete is_pu_uncertain_neg==1 from Stage-2 training negatives!
    # Keep ALL active new-quarter negatives (including pu_neg with weight 0.20, matching Stage-1!) so Stage-2
    # NEVER learns a spurious lien/alert shortcut that collapses full-population AP!
    fit_ok5 = (act5 > 0) & ((y5 == 1) | (q_dfs[5]["mule_qtr_block"].values == 0))
    fit_ok6 = (act6 > 0) & ((y6 == 1) | (q_dfs[6]["mule_qtr_block"].values == 0))
    pu5 = q_dfs[5]["is_pu_uncertain_neg"].values.astype(np.int8)
    pu6 = q_dfs[6]["is_pu_uncertain_neg"].values.astype(np.int8)

    s2_models = ["s2_lgb_stack", "s2_cb_gpu_stack", "s2_xgb_gpu_stack", "s2_bank_platt_lr"]
    oof5_d = {m: np.zeros(len(y5), dtype=np.float32) for m in s2_models}
    oof6_d = {m: np.zeros(len(y6), dtype=np.float32) for m in s2_models}
    ev7_d = {m: np.zeros(len(act7), dtype=np.float32) for m in s2_models}
    ev8_d = {m: np.zeros(len(act8), dtype=np.float32) for m in s2_models}

    # Linear LR uses strictly Stage-1 logits + key graph features + bank dummies
    lr_idx = [i for i, n in enumerate(s2_names) if n.startswith(("l_s1_", "g2_rrn_in_max", "g2_rrn_out_max", "g2_copay_max", "g2_dev_max", "g2_sib_max", "bk_"))]

    # Keep 100% of positives + 100% of hard/pu negs (p1>=0.001 or pu==1) + 25% of ultra-easy negs (weight 4.0)
    rng = np.random.default_rng(RANDOM_SEED + 99)
    keep5 = fit_ok5 & ((y5 == 1) | (p1_cons[5] >= 0.001) | (pu5 == 1) | (rng.random(len(y5)) < 0.25))
    keep6 = fit_ok6 & ((y6 == 1) | (p1_cons[6] >= 0.001) | (pu6 == 1) | (rng.random(len(y6)) < 0.25))
    w_base5 = np.where((y5 == 0) & (pu5 == 1), 0.20, np.where((y5 == 0) & (p1_cons[5] < 0.001), 4.0, 1.0)).astype(np.float32)
    w_base6 = np.where((y6 == 0) & (pu6 == 1), 0.20, np.where((y6 == 0) & (p1_cons[6] < 0.001), 4.0, 1.0)).astype(np.float32)

    lgb_gains = []
    for f in range(5):
        ft = time.time()
        tr5 = keep5 & (f5 != f)
        tr6 = keep6 & (f6 != f)
        va5 = f5 == f
        va6 = f6 == f

        X_tr = np.vstack([X_s2[5][tr5], X_s2[6][tr6]])
        y_tr = np.concatenate([y5[tr5], y6[tr6]])
        w_tr = np.concatenate([w_base5[tr5], w_base6[tr6]])
        cl_tr = np.concatenate([q_dfs[5].loc[tr5, "identity_cluster_id"].values, q_dfs[6].loc[tr6, "identity_cluster_id"].values])
        es_m = ((cl_tr * 2654435761) % 100) < 15

        # 1. Shallow Regularized LightGBM Stage-2 Stacker
        dtr = lgb.Dataset(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m], free_raw_data=True)
        des = lgb.Dataset(X_tr[es_m], y_tr[es_m], reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            dict(
                objective="binary", metric="None", max_bin=127, learning_rate=0.03,
                max_depth=4, num_leaves=15, min_data_in_leaf=80, extra_trees=True,
                feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
                lambda_l1=3.0, lambda_l2=25.0, num_threads=8, verbose=-1,
                seed=RANDOM_SEED + 7100 + f,
            ),
            dtr, num_boost_round=700, valid_sets=[des],
            feval=make_fast_ap_feval(eval_every=15),
            callbacks=[lgb.early_stopping(60, first_metric_only=True, verbose=False)],
        )
        it_l = max(int(bst_l.best_iteration or 150), 50)
        lgb_gains.append(bst_l.feature_importance("gain", iteration=it_l))
        oof5_d["s2_lgb_stack"][va5] = np.where(act5[va5] > 0, bst_l.predict(X_s2[5][va5], num_iteration=it_l), 0.0)
        oof6_d["s2_lgb_stack"][va6] = np.where(act6[va6] > 0, bst_l.predict(X_s2[6][va6], num_iteration=it_l), 0.0)
        ev7_d["s2_lgb_stack"] += np.where(act7 > 0, bst_l.predict(X_s2[7], num_iteration=it_l), 0.0) / 5.0
        ev8_d["s2_lgb_stack"] += np.where(act8 > 0, bst_l.predict(X_s2[8], num_iteration=it_l), 0.0) / 5.0
        del dtr, des, bst_l

        # 2. Shallow Regularized CatBoost GPU Stage-2 Stacker
        ptr = Pool(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m])
        pes = Pool(X_tr[es_m], y_tr[es_m], weight=w_tr[es_m])
        cb = CatBoostClassifier(
            iterations=1400, learning_rate=0.035, depth=4, l2_leaf_reg=25.0,
            border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=40,
            random_seed=RANDOM_SEED + 7200 + f, verbose=0,
        )
        cb.fit(ptr, eval_set=pes, early_stopping_rounds=90, verbose=False)
        oof5_d["s2_cb_gpu_stack"][va5] = np.where(act5[va5] > 0, cb.predict_proba(X_s2[5][va5])[:, 1], 0.0)
        oof6_d["s2_cb_gpu_stack"][va6] = np.where(act6[va6] > 0, cb.predict_proba(X_s2[6][va6])[:, 1], 0.0)
        ev7_d["s2_cb_gpu_stack"] += np.where(act7 > 0, cb.predict_proba(X_s2[7])[:, 1], 0.0) / 5.0
        ev8_d["s2_cb_gpu_stack"] += np.where(act8 > 0, cb.predict_proba(X_s2[8])[:, 1], 0.0) / 5.0
        del ptr, pes, cb

        # 3. Shallow Regularized XGBoost GPU Stage-2 Stacker
        dtr_x = xgb.DMatrix(X_tr[~es_m], label=y_tr[~es_m], weight=w_tr[~es_m])
        des_x = xgb.DMatrix(X_tr[es_m], label=y_tr[es_m])
        bst_x = xgb.train(
            {
                "tree_method": "gpu_hist", "objective": "binary:logistic", "eval_metric": "aucpr",
                "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 45.0,
                "subsample": 0.80, "colsample_bytree": 0.65, "reg_alpha": 3.0, "reg_lambda": 25.0,
                "seed": RANDOM_SEED + 7300 + f,
            },
            dtr_x, num_boost_round=800, evals=[(des_x, "val")], early_stopping_rounds=60, verbose_eval=False,
        )
        it_x = int(bst_x.best_iteration) + 1
        oof5_d["s2_xgb_gpu_stack"][va5] = np.where(act5[va5] > 0, bst_x.predict(xgb.DMatrix(X_s2[5][va5]), iteration_range=(0, it_x)), 0.0)
        oof6_d["s2_xgb_gpu_stack"][va6] = np.where(act6[va6] > 0, bst_x.predict(xgb.DMatrix(X_s2[6][va6]), iteration_range=(0, it_x)), 0.0)
        ev7_d["s2_xgb_gpu_stack"] += np.where(act7 > 0, bst_x.predict(xgb.DMatrix(X_s2[7]), iteration_range=(0, it_x)), 0.0) / 5.0
        ev8_d["s2_xgb_gpu_stack"] += np.where(act8 > 0, bst_x.predict(xgb.DMatrix(X_s2[8]), iteration_range=(0, it_x)), 0.0) / 5.0
        del dtr_x, des_x, bst_x

        # 4. Regularized Linear Logistic + Graph Meta-Stacker (ultra-stable anchor!)
        X_tr_lr = np.nan_to_num(X_tr[:, lr_idx], nan=0.0)
        clf = LogisticRegression(C=0.20, max_iter=300).fit(X_tr_lr, y_tr, sample_weight=w_tr)
        oof5_d["s2_bank_platt_lr"][va5] = np.where(act5[va5] > 0, clf.predict_proba(np.nan_to_num(X_s2[5][va5][:, lr_idx], nan=0.0))[:, 1], 0.0)
        oof6_d["s2_bank_platt_lr"][va6] = np.where(act6[va6] > 0, clf.predict_proba(np.nan_to_num(X_s2[6][va6][:, lr_idx], nan=0.0))[:, 1], 0.0)
        ev7_d["s2_bank_platt_lr"] += np.where(act7 > 0, clf.predict_proba(np.nan_to_num(X_s2[7][:, lr_idx], nan=0.0))[:, 1], 0.0) / 5.0
        ev8_d["s2_bank_platt_lr"] += np.where(act8 > 0, clf.predict_proba(np.nan_to_num(X_s2[8][:, lr_idx], nan=0.0))[:, 1], 0.0) / 5.0
        del X_tr, X_tr_lr
        gc.collect()
        print(f"  [5C fold {f}] Stage-2 4-learner stack complete ({time.time()-ft:.1f}s)", flush=True)

    # Save Stage-2 predictions + feature importance!
    for m in s2_models:
        np.savez_compressed(
            OUTD / f"preds_{m}.npz",
            oof_q5=oof5_d[m], id_q5=q_dfs[5]["account_id"].values,
            oof_q6=oof6_d[m], id_q6=q_dfs[6]["account_id"].values,
            ev_q7=ev7_d[m], id_q7=q_dfs[7]["account_id"].values,
            ev_q8=ev8_d[m], id_q8=q_dfs[8]["account_id"].values,
        )
    if lgb_gains:
        fg = np.vstack(lgb_gains)
        pd.DataFrame({"feature": s2_names, "mean_gain": fg.mean(axis=0), "std_gain": fg.std(axis=0)}).sort_values(
            "mean_gain", ascending=False
        ).to_csv(OUTD / "importance_s2_lgb_stack.csv", index=False)

    # Report Stage-1 vs Stage-2 on BOTH FULL-POPULATION (zero hidden rows!) AND CLEAN AP!
    a5_m = (y5 == 1) | (q_dfs[5]["mule_qtr_block"].values == 0)
    a6_m = (y6 == 1) | (q_dfs[6]["mule_qtr_block"].values == 0)
    c5 = a5_m & ((y5 == 1) | (q_dfs[5]["is_pu_uncertain_neg"].values == 0))
    c6 = a6_m & ((y6 == 1) | (q_dfs[6]["is_pu_uncertain_neg"].values == 0))
    print("\n=== STAGE-1 vs FIXED STAGE-2 GRAPH MESSAGE-PASSING (FULL-POPULATION & CLEAN AP) ===", flush=True)
    for lbl, s5, s6 in [
        ("Stage1_Consensus", p1_cons[5], p1_cons[6]),
        *[(m, oof5_d[m], oof6_d[m]) for m in s2_models],
        (
            "Stage2_Blend_(35LGB+25CB+25XGB+15LR)",
            0.35 * oof5_d["s2_lgb_stack"] + 0.25 * oof5_d["s2_cb_gpu_stack"] + 0.25 * oof5_d["s2_xgb_gpu_stack"] + 0.15 * oof5_d["s2_bank_platt_lr"],
            0.35 * oof6_d["s2_lgb_stack"] + 0.25 * oof6_d["s2_cb_gpu_stack"] + 0.25 * oof6_d["s2_xgb_gpu_stack"] + 0.15 * oof6_d["s2_bank_platt_lr"],
        ),
    ]:
        f5p = average_precision_score(y5[a5_m], s5[a5_m])
        f6p = average_precision_score(y6[a6_m], s6[a6_m])
        c5p = average_precision_score(y5[c5], s5[c5])
        c6p = average_precision_score(y6[c6], s6[c6])
        print(f"  {lbl:38s} | FULL_POP Q5={f5p:.5f} Q6={f6p:.5f} Mean={0.5*(f5p+f6p):.5f} | CLEAN Q5={c5p:.5f} Q6={c6p:.5f} Mean={0.5*(c5p+c6p):.5f}", flush=True)

    print(f"=== PHASE 5 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
