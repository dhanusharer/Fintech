"""
src/services/graph_intelligence.py
Workstream 1 — Multi-hop temporal transaction graph extraction & NetworkX analytics
over the pre-aggregated DuckDB edge index (`data/graph_v1/`).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import duckdb
import networkx as nx

from src.core.config import settings
from src.core.exceptions import AccountNotFoundError
from src.data.store import account_store
from src.schemas.graph_v3 import (
    GraphAnalyticsSummary,
    GraphCommunitySummary,
    GraphCyclePattern,
    GraphEdgeDetail,
    GraphIntelligenceResponse,
    GraphNodeDetail,
    SharedCounterpartyLink,
)


def _compute_hhi(values: List[float]) -> float:
    total = sum(v for v in values if v > 0)
    if total <= 0:
        return 0.0
    return round(sum((v / total) ** 2 for v in values if v > 0), 6)


class GraphIntelligenceService:
    """Multi-hop ego-graph builder + deterministic NetworkX topology analytics."""

    def __init__(self, graph_dir: Optional[Path] = None):
        self._graph_dir_override = Path(graph_dir) if graph_dir else None

    @property
    def graph_dir(self) -> Path:
        return self._graph_dir_override or settings.graph_dir

    @property
    def edges_path(self) -> Path:
        return self.graph_dir / "edges.parquet"

    @property
    def counterparties_path(self) -> Path:
        return self.graph_dir / "counterparties.parquet"

    def is_index_available(self) -> bool:
        return self.edges_path.exists() and self.counterparties_path.exists()

    def _lookup_account_risk(self, account_id: str) -> Tuple[Optional[float], Optional[str]]:
        if not account_store.is_loaded or not account_store.has_account(account_id):
            return None, None
        row = account_store.get_account_record(account_id)
        score = row.get("model_score")
        tier = row.get("risk_tier")
        return (round(float(score), 6) if score is not None else None), (str(tier) if tier is not None else None)

    def _extract_khop_edges(
        self,
        *,
        seed_account_id: str,
        hops: int,
        max_nodes: int,
        start_ts: Optional[str],
        end_ts: Optional[str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Extract bounded k-hop neighborhood edges using DuckDB BFS expansion."""
        con = duckdb.connect(database=":memory:")
        try:
            where_ts = []
            params_ts: List[Any] = []
            if start_ts:
                where_ts.append("last_ts >= ?")
                params_ts.append(start_ts)
            if end_ts:
                where_ts.append("first_ts <= ?")
                params_ts.append(end_ts)
            ts_clause = (" AND " + " AND ".join(where_ts)) if where_ts else ""

            frontier: Set[str] = {seed_account_id}
            seen_nodes: Set[str] = {seed_account_id}
            collected: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

            for _hop in range(hops):
                if not frontier or len(seen_nodes) >= max_nodes:
                    break
                placeholders = ",".join("?" for _ in frontier)
                f_list = sorted(frontier)
                sql = f"""
                    SELECT
                        src_id, dst_id, account_id, counterparty_id, txn_type,
                        resolution_status, gross_txn_count, gross_amount,
                        negative_txn_count, negative_amount_sum,
                        first_ts, last_ts, first_txn_id, last_txn_id,
                        primary_channel, distinct_channels
                    FROM read_parquet('{self.edges_path.as_posix()}')
                    WHERE (src_id IN ({placeholders}) OR dst_id IN ({placeholders}))
                    {ts_clause}
                    ORDER BY gross_amount DESC, gross_txn_count DESC
                    LIMIT ?
                """
                rows = con.execute(sql, f_list + f_list + params_ts + [max_nodes * 4]).fetchall()
                next_frontier: Set[str] = set()
                for r in rows:
                    rec = {
                        "src_id": str(r[0]),
                        "dst_id": str(r[1]),
                        "account_id": str(r[2]),
                        "counterparty_id": str(r[3]),
                        "txn_type": str(r[4]),
                        "resolution_status": str(r[5]),
                        "gross_txn_count": int(r[6]),
                        "gross_amount": float(r[7]),
                        "negative_txn_count": int(r[8]),
                        "negative_amount_sum": float(r[9]),
                        "first_ts": str(r[10]),
                        "last_ts": str(r[11]),
                        "first_txn_id": str(r[12]),
                        "last_txn_id": str(r[13]),
                        "primary_channel": str(r[14]) if r[14] is not None else None,
                        "distinct_channels": int(r[15]),
                    }
                    src, dst = rec["src_id"], rec["dst_id"]
                    for cand in (src, dst):
                        if cand not in seen_nodes:
                            if len(seen_nodes) >= max_nodes:
                                continue
                            seen_nodes.add(cand)
                            next_frontier.add(cand)
                    if src in seen_nodes and dst in seen_nodes:
                        key = (src, dst, rec["txn_type"])
                        collected[key] = rec
                        if len(collected) >= settings.max_graph_v3_edges:
                            break
                frontier = next_frontier

            # Lookup cross-account counts for counterparties present in subgraph
            cp_ids = sorted({e["counterparty_id"] for e in collected.values()})
            cp_counts: Dict[str, int] = {}
            if cp_ids:
                ph = ",".join("?" for _ in cp_ids)
                c_rows = con.execute(
                    f"""
                    SELECT counterparty_id, linked_account_count
                    FROM read_parquet('{self.counterparties_path.as_posix()}')
                    WHERE counterparty_id IN ({ph})
                    """,
                    cp_ids,
                ).fetchall()
                cp_counts = {str(r[0]): int(r[1]) for r in c_rows}

            return list(collected.values()), cp_counts
        finally:
            con.close()

    def get_shared_counterparty_links(
        self,
        seed_account_id: str,
        seed_edges: List[Dict[str, Any]],
        cp_counts: Dict[str, int],
        limit: int = 15,
    ) -> List[SharedCounterpartyLink]:
        shared_cps = [
            e for e in seed_edges
            if e["account_id"] == seed_account_id and cp_counts.get(e["counterparty_id"], 1) >= 2
        ]
        if not shared_cps:
            return []
        by_cp: Dict[str, Dict[str, Any]] = {}
        for e in shared_cps:
            cp = e["counterparty_id"]
            cur = by_cp.setdefault(
                cp,
                {
                    "counterparty_id": cp,
                    "resolution_status": e["resolution_status"],
                    "seed_gross_amount": 0.0,
                    "seed_txn_count": 0,
                },
            )
            cur["seed_gross_amount"] += float(e["gross_amount"])
            cur["seed_txn_count"] += int(e["gross_txn_count"])

        top_cps = sorted(by_cp.values(), key=lambda x: (-cp_counts.get(x["counterparty_id"], 1), -x["seed_gross_amount"]))[:limit]
        cp_ids = [x["counterparty_id"] for x in top_cps]
        con = duckdb.connect(database=":memory:")
        try:
            ph = ",".join("?" for _ in cp_ids)
            rows = con.execute(
                f"""
                SELECT counterparty_id, account_id, SUM(gross_amount) AS vol
                FROM read_parquet('{self.edges_path.as_posix()}')
                WHERE counterparty_id IN ({ph}) AND account_id <> ?
                GROUP BY counterparty_id, account_id
                ORDER BY vol DESC
                """,
                cp_ids + [seed_account_id],
            ).fetchall()
        finally:
            con.close()

        peers_map: Dict[str, List[str]] = defaultdict(list)
        for cp, acct, _vol in rows:
            if len(peers_map[str(cp)]) < 10:
                peers_map[str(cp)].append(str(acct))

        out: List[SharedCounterpartyLink] = []
        for item in top_cps:
            cp = item["counterparty_id"]
            peers = peers_map.get(cp, [])
            high_risk_cnt = 0
            for p in peers:
                _s, tier = self._lookup_account_risk(p)
                if tier in {"CRITICAL", "HIGH"}:
                    high_risk_cnt += 1
            out.append(
                SharedCounterpartyLink(
                    counterparty_id=cp,
                    resolution_status=item["resolution_status"],
                    total_linked_accounts=cp_counts.get(cp, 1),
                    seed_gross_amount=round(item["seed_gross_amount"], 2),
                    seed_txn_count=item["seed_txn_count"],
                    linked_sample_accounts=peers,
                    linked_high_risk_count=high_risk_cnt,
                )
            )
        return out

    def analyze_account_graph(
        self,
        account_id: str,
        *,
        hops: int = 2,
        max_nodes: int = 80,
        start_ts: Optional[str] = None,
        end_ts: Optional[str] = None,
        validate_account_exists: bool = True,
    ) -> GraphIntelligenceResponse:
        if validate_account_exists and account_store.is_loaded and not account_store.has_account(account_id):
            raise AccountNotFoundError(f"Account ID '{account_id}' was not found.")

        hops = max(1, min(3, int(hops)))
        max_nodes = max(10, min(settings.max_graph_v3_nodes, int(max_nodes)))

        if not self.is_index_available():
            return GraphIntelligenceResponse(
                seed_account_id=account_id,
                hops_requested=hops,
                max_nodes=max_nodes,
                start_ts=start_ts,
                end_ts=end_ts,
                index_available=False,
                node_count=1,
                edge_count=0,
                nodes=[
                    GraphNodeDetail(
                        id=account_id,
                        label=account_id,
                        node_type="ACCOUNT",
                        resolution_status="VERIFIED_INTERNAL_ACCOUNT",
                        is_seed_account=True,
                    )
                ],
                edges=[],
                analytics=GraphAnalyticsSummary(),
                visibility_caveats=[
                    "Pre-aggregated graph index (data/graph_v1/) has not been built yet; run scripts/build_phase3_graph_index.py."
                ],
            )

        raw_edges, cp_counts = self._extract_khop_edges(
            seed_account_id=account_id,
            hops=hops,
            max_nodes=max_nodes,
            start_ts=start_ts,
            end_ts=end_ts,
        )

        G = nx.DiGraph()
        G.add_node(account_id, resolution_status="VERIFIED_INTERNAL_ACCOUNT")
        edge_models: List[GraphEdgeDetail] = []
        inflows_map: Dict[str, float] = defaultdict(float)
        outflows_map: Dict[str, float] = defaultdict(float)

        for idx, rec in enumerate(raw_edges):
            src, dst = rec["src_id"], rec["dst_id"]
            weight = max(float(rec["gross_amount"]), 1.0)
            for n_id in (src, dst):
                if n_id not in G:
                    res = (
                        "VERIFIED_INTERNAL_ACCOUNT"
                        if n_id == rec["account_id"]
                        else rec["resolution_status"]
                    )
                    G.add_node(n_id, resolution_status=res)
            G.add_edge(src, dst, weight=weight)
            inflows_map[dst] += float(rec["gross_amount"])
            outflows_map[src] += float(rec["gross_amount"])
            edge_models.append(
                GraphEdgeDetail(
                    id=f"G3E-{idx:04d}-{src}-{dst}",
                    source=src,
                    target=dst,
                    account_id=rec["account_id"],
                    counterparty_id=rec["counterparty_id"],
                    txn_type=rec["txn_type"],
                    resolution_status=rec["resolution_status"],
                    gross_txn_count=rec["gross_txn_count"],
                    gross_amount=round(rec["gross_amount"], 2),
                    negative_txn_count=rec["negative_txn_count"],
                    negative_amount_sum=round(rec["negative_amount_sum"], 2),
                    first_ts=rec["first_ts"],
                    last_ts=rec["last_ts"],
                    first_txn_id=rec["first_txn_id"],
                    last_txn_id=rec["last_txn_id"],
                    primary_channel=rec["primary_channel"],
                    distinct_channels=rec["distinct_channels"],
                )
            )

        # NetworkX analytics on bounded subgraph
        pagerank = nx.pagerank(G, weight="weight") if G.number_of_edges() > 0 else {n: 1.0 / max(G.number_of_nodes(), 1) for n in G.nodes}
        betweenness = nx.betweenness_centrality(G, normalized=True) if G.number_of_nodes() > 2 else {n: 0.0 for n in G.nodes}
        deg_cent = nx.degree_centrality(G) if G.number_of_nodes() > 1 else {n: 0.0 for n in G.nodes}

        ug = G.to_undirected()
        wcc_count = nx.number_weakly_connected_components(G) if G.number_of_nodes() > 0 else 0
        community_map: Dict[str, int] = {}
        communities_summary: List[GraphCommunitySummary] = []
        if ug.number_of_edges() > 0:
            raw_comms = nx.community.louvain_communities(ug, weight="weight", seed=42)
            sorted_comms = sorted(raw_comms, key=lambda s: (-len(s), sorted(s)[0]))
            for cid, members in enumerate(sorted_comms):
                internal_cnt = 0
                hr_cnt = 0
                for m in members:
                    community_map[m] = cid
                    if G.nodes[m].get("resolution_status") == "VERIFIED_INTERNAL_ACCOUNT":
                        internal_cnt += 1
                        _, tier = self._lookup_account_risk(m)
                        if tier in {"CRITICAL", "HIGH"}:
                            hr_cnt += 1
                communities_summary.append(
                    GraphCommunitySummary(
                        community_id=cid,
                        size=len(members),
                        internal_accounts_count=internal_cnt,
                        high_risk_accounts_count=hr_cnt,
                        sample_nodes=sorted(members)[:8],
                    )
                )
        else:
            community_map[account_id] = 0
            communities_summary.append(GraphCommunitySummary(community_id=0, size=1, internal_accounts_count=1, high_risk_accounts_count=0, sample_nodes=[account_id]))

        # Bounded directed cycle detection (length 2..5)
        cycles: List[GraphCyclePattern] = []
        if G.number_of_edges() > 0 and G.number_of_nodes() <= 150:
            try:
                for cyc in nx.simple_cycles(G, length_bound=5):
                    if 2 <= len(cyc) <= 5:
                        weights = [G[cyc[i]][cyc[(i + 1) % len(cyc)]]["weight"] for i in range(len(cyc))]
                        cycles.append(GraphCyclePattern(length=len(cyc), nodes=list(cyc), min_edge_amount=round(min(weights), 2)))
                        if len(cycles) >= 10:
                            break
            except TypeError:
                pass

        seed_in_vals = [e.gross_amount for e in edge_models if e.target == account_id]
        seed_out_vals = [e.gross_amount for e in edge_models if e.source == account_id]
        fan_in = len({e.source for e in edge_models if e.target == account_id})
        fan_out = len({e.target for e in edge_models if e.source == account_id})

        node_models: List[GraphNodeDetail] = []
        for n_id in sorted(G.nodes, key=lambda n: (n != account_id, -pagerank.get(n, 0.0), n)):
            res_status = str(G.nodes[n_id].get("resolution_status", "UNKNOWN_ENDPOINT"))
            is_internal = res_status == "VERIFIED_INTERNAL_ACCOUNT"
            risk_score, risk_tier = self._lookup_account_risk(n_id) if is_internal else (None, None)
            node_type = (
                "ACCOUNT"
                if is_internal
                else (
                    "UNRESOLVED_ACCOUNT_ENDPOINT"
                    if res_status == "UNRESOLVED_INTERNAL_LOOKING"
                    else ("FOREIGN_COUNTERPARTY" if res_status == "FOREIGN_COUNTERPARTY" else "EXTERNAL_COUNTERPARTY")
                )
            )
            node_models.append(
                GraphNodeDetail(
                    id=n_id,
                    label=n_id,
                    node_type=node_type,
                    resolution_status=res_status,
                    is_seed_account=(n_id == account_id),
                    risk_score=risk_score,
                    risk_tier=risk_tier,
                    degree=int(G.degree(n_id)),
                    in_degree=int(G.in_degree(n_id)),
                    out_degree=int(G.out_degree(n_id)),
                    total_inflow=round(inflows_map.get(n_id, 0.0), 2),
                    total_outflow=round(outflows_map.get(n_id, 0.0), 2),
                    pagerank=round(float(pagerank.get(n_id, 0.0)), 6),
                    betweenness_centrality=round(float(betweenness.get(n_id, 0.0)), 6),
                    community_id=community_map.get(n_id),
                    linked_account_count=cp_counts.get(n_id) if not is_internal else None,
                )
            )

        shared_links = self.get_shared_counterparty_links(account_id, raw_edges, cp_counts)

        caveats = [
            "Negative postings (amount < 0) are isolated from gross transaction counts and flows; never aggregated via abs().",
            "External endpoints (CP_*) and unresolved internal-looking IDs lack downstream ledger legs outside this institution.",
            f"Subgraph metrics (PageRank, Betweenness, Louvain) are computed on the bounded {hops}-hop neighborhood (<= {max_nodes} nodes).",
        ]

        return GraphIntelligenceResponse(
            seed_account_id=account_id,
            hops_requested=hops,
            max_nodes=max_nodes,
            start_ts=start_ts,
            end_ts=end_ts,
            index_available=True,
            index_version="graph_v1.0",
            node_count=len(node_models),
            edge_count=len(edge_models),
            nodes=node_models,
            edges=edge_models,
            analytics=GraphAnalyticsSummary(
                seed_pagerank=round(float(pagerank.get(account_id, 0.0)), 6),
                seed_betweenness=round(float(betweenness.get(account_id, 0.0)), 6),
                seed_degree_centrality=round(float(deg_cent.get(account_id, 0.0)), 6),
                seed_inflow_hhi=_compute_hhi(seed_in_vals),
                seed_outflow_hhi=_compute_hhi(seed_out_vals),
                fan_in_count=fan_in,
                fan_out_count=fan_out,
                fan_out_in_ratio=round(fan_out / max(fan_in, 1), 3),
                weakly_connected_components=wcc_count,
                community_count=len(communities_summary),
                communities=communities_summary,
                detected_cycles=cycles,
                shared_counterparties=shared_links,
            ),
            visibility_caveats=caveats,
        )


graph_intelligence_service = GraphIntelligenceService()
