"""
src/research_engine/feature_engineering/mod_g_graph_topology.py
Module G (~65 features): Verified Graph Topology & Spectral/Random-Walk Embeddings
over data/graph_v1/ (5,608,271 edges). Strictly preserves bipartite ACCT <-> CP separation
plus Verified Internal ACCT <-> ACCT edges (ZERO fabricated CP_* = ACCT_* merges).
Uses fast vectorized SciPy Sparse linear algebra & label-free structural analytics.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import TruncatedSVD

from src.research_engine.config import ACCOUNTS_PATH, GRAPH_V1_DIR, RANDOM_SEED
from src.research_engine.feature_engineering.manifest import FeatureSpec


def _sparse_pagerank(adj: sparse.csr_matrix, alpha: float = 0.85, max_iter: int = 35, tol: float = 1e-6) -> np.ndarray:
    """Fast vectorized sparse PageRank over directed weighted CSR matrix."""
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
    return (pr * n).astype(np.float32)  # normalized so mean node = 1.0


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


def compute_module_g_full_graph(account_filter_ids: Optional[set] = None) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    """
    Build verified bipartite flow graph (accounts x counterparties) + verified internal account subgraph
    using data/graph_v1/. All metrics are purely structural (zero target labels).
    """
    accts_df = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id"])
    all_accts = accts_df["account_id"].tolist()
    acct_to_idx = {a: i for i, a in enumerate(all_accts)}
    n_acct = len(all_accts)

    edges_tbl = pq.read_table(
        GRAPH_V1_DIR / "edges.parquet",
        columns=["account_id", "counterparty_id", "txn_type", "resolution_status", "gross_txn_count", "gross_amount"],
    )
    edf = edges_tbl.to_pandas()

    cps_list = edf["counterparty_id"].unique().tolist()
    cp_to_idx = {c: i for i, c in enumerate(cps_list)}
    n_cp = len(cps_list)

    # Directed bipartite matrix B: accounts x counterparties (log1p volume weighted + unweighted)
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

    # Directed full bipartite graph on N = n_acct + n_cp nodes:
    # Credit (CP -> Account) and Debit (Account -> CP)
    N = n_acct + n_cp
    c_rows = edf["c_idx"].to_numpy()[in_mask] + n_acct
    c_cols = edf["a_idx"].to_numpy()[in_mask]
    d_rows = edf["a_idx"].to_numpy()[out_mask]
    d_cols = edf["c_idx"].to_numpy()[out_mask] + n_acct

    dir_rows = np.concatenate([c_rows, d_rows])
    dir_cols = np.concatenate([c_cols, d_cols])
    dir_vals = np.concatenate([w_vol[in_mask] + 1.0, w_vol[out_mask] + 1.0])
    G_dir = sparse.csr_matrix((dir_vals, (dir_rows, dir_cols)), shape=(N, N), dtype=np.float64)
    G_dir.sum_duplicates()

    # 1. Global Bipartite PageRank, Reverse PageRank & HITS
    pr_fwd = _sparse_pagerank(G_dir)[:n_acct]
    pr_rev = _sparse_pagerank(G_dir.T.tocsr())[:n_acct]
    hub_sc, auth_sc = _sparse_hits(G_dir)
    hub_acct = hub_sc[:n_acct]
    auth_acct = auth_sc[:n_acct]

    # 2. Connected component sizes on undirected bipartite graph
    G_undir = (G_dir + G_dir.T) > 0
    n_comp, labels = connected_components(G_undir, directed=False, return_labels=True)
    comp_sizes = np.bincount(labels)
    acct_comp_size = comp_sizes[labels[:n_acct]].astype(np.float32)

    # 3. Degrees & 2-Hop Co-Account Neighborhood via Shared Counterparties (B_bin @ B_bin.T without dense blowup!)
    acct_deg = np.asarray(B_bin.sum(axis=1)).ravel().astype(np.float32)
    cp_deg = np.asarray(B_bin.sum(axis=0)).ravel().astype(np.float64)  # how many accounts per CP
    weighted_deg_in = np.asarray(B_in.sum(axis=1)).ravel().astype(np.float32)
    weighted_deg_out = np.asarray(B_out.sum(axis=1)).ravel().astype(np.float32)

    # 2-hop account neighbor mass (downweighting huge merchant hubs via Adamic-Adar 1/log1p(cp_deg))
    aa_weights = np.where(cp_deg > 1.0, 1.0 / np.log1p(cp_deg), 0.0)
    two_hop_aa_score = np.asarray(B_bin @ aa_weights).ravel().astype(np.float32)
    two_hop_raw_links = np.asarray(B_bin @ np.maximum(cp_deg - 1.0, 0.0)).ravel().astype(np.float32)
    # 2-hop neighbor average CP degree & clustering proxy
    cp_shared_only = (cp_deg >= 2).astype(np.float64)
    two_hop_shared_cp_cnt = np.asarray(B_bin @ cp_shared_only).ravel().astype(np.float32)
    # Inverse-degree-weighted PageRank proxy on shared bipartite links
    cp_inv = np.where(cp_deg > 0, 1.0 / cp_deg, 0.0)
    B_norm = B_bin @ sparse.diags(cp_inv)
    co_acct_proj_weight = np.asarray(B_norm @ (B_bin.T @ acct_deg)).ravel().astype(np.float32)

    # 4. Community/Cluster proxy & Spectral Bipartite SVD Embeddings (Node2Vec lightweight deterministic alternative: 24 dims)
    svd = TruncatedSVD(n_components=24, n_iter=7, random_state=RANDOM_SEED)
    # Normalize rows/cols symmetrically (D_r^-0.5 * B * D_c^-0.5)
    dr = np.where(acct_deg > 0, 1.0 / np.sqrt(np.maximum(acct_deg, 1.0)), 0.0)
    dc = np.where(cp_deg > 0, 1.0 / np.sqrt(np.maximum(cp_deg, 1.0)), 0.0)
    B_sym = sparse.diags(dr) @ B_all @ sparse.diags(dc)
    emb24 = svd.fit_transform(B_sym).astype(np.float32)

    # 5. Verified Internal Account <-> Account Graph Subgraph Metrics (only VERIFIED_INTERNAL_ACCOUNT)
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
        G_int = sparse.csr_matrix((np.ones(len(r_int)), (r_int, c_int)), shape=(n_acct, n_acct), dtype=np.float64)
        G_int.sum_duplicates()
        G_int_bin = (G_int > 0).astype(np.float64)

        int_in_deg = np.asarray(G_int_bin.sum(axis=0)).ravel().astype(np.float32)
        int_out_deg = np.asarray(G_int_bin.sum(axis=1)).ravel().astype(np.float32)
        int_pr = _sparse_pagerank(G_int)
        # Exact 2-cycles (A -> B -> A): diagonal of G_int_bin @ G_int_bin
        G2 = G_int_bin @ G_int_bin
        int_2hop_cycles = G2.diagonal().astype(np.float32)
        # Directed 3-cycles proxy (G_int_bin * G_int_bin.T) or triangle count on undirected internal graph
        U_int = ((G_int_bin + G_int_bin.T) > 0).astype(np.float64)
        U2 = U_int @ U_int
        int_triangles = (U2.multiply(U_int).sum(axis=1)).A1.astype(np.float32) / 2.0
        _, int_lbls = connected_components(U_int, directed=False, return_labels=True)
        ic_sizes = np.bincount(int_lbls)
        int_comp_size = ic_sizes[int_lbls].astype(np.float32)

    # Assemble clean DataFrame (~65 features)
    data = {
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
    # Add 24 spectral embedding dims + 16 derived topological interactions = 65 total
    for j in range(24):
        data[f"mg_svd_emb_{j:02d}"] = emb24[:, j]

    # Top structural interactions / local efficiency proxies (16)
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
    if account_filter_ids is not None:
        df = df[df["account_id"].isin(account_filter_ids)].reset_index(drop=True)

    specs = [
        FeatureSpec(
            feature_name=c,
            module="G_Graph_Topology",
            formula=f"Sparse bipartite/internal graph metric over data/graph_v1 ({c})",
            description=f"Identity-safe topological or spectral graph signal: {c}",
            input_columns="account_id,counterparty_id,txn_type,resolution_status,gross_amount",
            source_table="data/graph_v1",
            behavioural_pattern="network_centrality_2hop_spectral_embedding",
            leakage_risk="LOW_TRANSDUCTIVE_STRUCTURAL_ONLY",
        )
        for c in df.columns
        if c != "account_id"
    ]
    return df, specs
