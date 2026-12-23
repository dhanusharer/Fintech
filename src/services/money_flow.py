"""
src/services/money_flow.py
Workstream 2 — Chronological multi-hop Money Flow Tracing Engine.
Uses pre-aggregated DuckDB edges (`data/graph_v1/edges.parquet`) plus bounded raw
transaction timeline verification to preserve causal ordering and fungibility honesty.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import duckdb

from src.core.config import settings
from src.core.exceptions import AccountNotFoundError
from src.data.store import account_store
from src.schemas.money_flow import (
    FlowReconciliationSummary,
    MoneyFlowHop,
    MoneyFlowTraceResponse,
    TracedMoneyFlowPath,
)


def _parse_iso(ts: str) -> datetime:
    s = str(ts).replace("Z", "+00:00")
    return datetime.fromisoformat(s)


def _hours_between(t1: str, t2: str) -> float:
    try:
        dt = (_parse_iso(t2) - _parse_iso(t1)).total_seconds() / 3600.0
        return round(max(0.0, dt), 2)
    except Exception:
        return 0.0


class MoneyFlowService:
    """Reconstructs chronological money movement paths with fungibility attribution rules."""

    def __init__(self, graph_dir: Optional[Path] = None):
        self._graph_dir_override = Path(graph_dir) if graph_dir else None

    @property
    def graph_dir(self) -> Path:
        return self._graph_dir_override or settings.graph_dir

    @property
    def edges_path(self) -> Path:
        return self.graph_dir / "edges.parquet"

    def trace_account_flows(
        self,
        account_id: str,
        *,
        direction: str = "both",
        max_hops: int = 3,
        window_hours: int = 72,
        min_amount: float = 1000.0,
        max_paths: int = 40,
        validate_account_exists: bool = True,
    ) -> MoneyFlowTraceResponse:
        if validate_account_exists and account_store.is_loaded and not account_store.has_account(account_id):
            raise AccountNotFoundError(f"Account ID '{account_id}' was not found.")

        max_hops = max(1, min(3, int(max_hops)))
        window_hours = max(1, min(720, int(window_hours)))
        min_amount = max(0.0, float(min_amount))

        if not self.edges_path.exists():
            return MoneyFlowTraceResponse(
                seed_account_id=account_id,
                direction=direction,
                max_hops=max_hops,
                window_hours=window_hours,
                min_amount=min_amount,
                index_available=False,
                reconciliation=FlowReconciliationSummary(
                    window_hours=window_hours,
                    min_amount_filter=min_amount,
                    total_gross_inflow=0.0,
                    total_gross_outflow=0.0,
                    net_flow=0.0,
                    negative_postings_isolated_count=0,
                    traced_outbound_volume=0.0,
                    observed_internal_volume=0.0,
                    external_or_unresolved_terminal_volume=0.0,
                    reconciliation_ratio=0.0,
                ),
                paths=[],
            )

        con = duckdb.connect(database=":memory:")
        try:
            # 1-hop reconciliation totals on seed account
            rec_row = con.execute(
                f"""
                SELECT
                    COALESCE(SUM(gross_amount) FILTER (WHERE dst_id = ?), 0.0) AS gross_in,
                    COALESCE(SUM(gross_amount) FILTER (WHERE src_id = ?), 0.0) AS gross_out,
                    COALESCE(SUM(negative_txn_count) FILTER (WHERE account_id = ?), 0) AS neg_cnt
                FROM read_parquet('{self.edges_path.as_posix()}')
                WHERE src_id = ? OR dst_id = ?
                """,
                [account_id, account_id, account_id, account_id, account_id],
            ).fetchone()
            total_in = float(rec_row[0] or 0.0)
            total_out = float(rec_row[1] or 0.0)
            neg_cnt = int(rec_row[2] or 0)

            def _fetch_out_edges(src_ids: List[str], limit_rows: int = 80) -> List[Dict[str, Any]]:
                if not src_ids:
                    return []
                ph = ",".join("?" for _ in src_ids)
                rows = con.execute(
                    f"""
                    SELECT
                        src_id, dst_id, account_id, counterparty_id, txn_type,
                        resolution_status, gross_txn_count, gross_amount,
                        negative_txn_count, first_ts, last_ts,
                        first_txn_id, last_txn_id, primary_channel
                    FROM read_parquet('{self.edges_path.as_posix()}')
                    WHERE src_id IN ({ph}) AND gross_amount >= ?
                    ORDER BY gross_amount DESC
                    LIMIT ?
                    """,
                    src_ids + [min_amount, limit_rows],
                ).fetchall()
                return [
                    {
                        "src_id": str(r[0]),
                        "dst_id": str(r[1]),
                        "account_id": str(r[2]),
                        "counterparty_id": str(r[3]),
                        "txn_type": str(r[4]),
                        "resolution_status": str(r[5]),
                        "gross_txn_count": int(r[6]),
                        "gross_amount": float(r[7]),
                        "negative_txn_count": int(r[8]),
                        "first_ts": str(r[9]),
                        "last_ts": str(r[10]),
                        "first_txn_id": str(r[11]),
                        "last_txn_id": str(r[12]),
                        "primary_channel": str(r[13]) if r[13] is not None else None,
                    }
                    for r in rows
                ]

            def _fetch_in_edges(dst_ids: List[str], limit_rows: int = 80) -> List[Dict[str, Any]]:
                if not dst_ids:
                    return []
                ph = ",".join("?" for _ in dst_ids)
                rows = con.execute(
                    f"""
                    SELECT
                        src_id, dst_id, account_id, counterparty_id, txn_type,
                        resolution_status, gross_txn_count, gross_amount,
                        negative_txn_count, first_ts, last_ts,
                        first_txn_id, last_txn_id, primary_channel
                    FROM read_parquet('{self.edges_path.as_posix()}')
                    WHERE dst_id IN ({ph}) AND gross_amount >= ?
                    ORDER BY gross_amount DESC
                    LIMIT ?
                    """,
                    dst_ids + [min_amount, limit_rows],
                ).fetchall()
                return [
                    {
                        "src_id": str(r[0]),
                        "dst_id": str(r[1]),
                        "account_id": str(r[2]),
                        "counterparty_id": str(r[3]),
                        "txn_type": str(r[4]),
                        "resolution_status": str(r[5]),
                        "gross_txn_count": int(r[6]),
                        "gross_amount": float(r[7]),
                        "negative_txn_count": int(r[8]),
                        "first_ts": str(r[9]),
                        "last_ts": str(r[10]),
                        "first_txn_id": str(r[11]),
                        "last_txn_id": str(r[12]),
                        "primary_channel": str(r[13]) if r[13] is not None else None,
                    }
                    for r in rows
                ]

            def _to_hop(idx: int, e: Dict[str, Any], src_cls: str, dst_cls: str) -> MoneyFlowHop:
                obs = dst_cls == "VERIFIED_INTERNAL_ACCOUNT" and src_cls == "VERIFIED_INTERNAL_ACCOUNT"
                return MoneyFlowHop(
                    hop_index=idx,
                    source_id=e["src_id"],
                    target_id=e["dst_id"],
                    source_classification=src_cls,
                    target_classification=dst_cls,
                    txn_count=e["gross_txn_count"],
                    gross_amount=round(e["gross_amount"], 2),
                    negative_postings_count=e["negative_txn_count"],
                    first_ts=e["first_ts"],
                    last_ts=e["last_ts"],
                    supporting_txn_ids=sorted({e["first_txn_id"], e["last_txn_id"]}),
                    channel=e["primary_channel"],
                    downstream_observable=obs,
                )

            traced_paths: List[TracedMoneyFlowPath] = []
            seen_node_tuples = set()

            # Outbound chronological DFS up to max_hops
            if direction in {"both", "outbound"}:
                h1_edges = _fetch_out_edges([account_id], limit_rows=25)
                frontier_chains: List[List[MoneyFlowHop]] = []
                for e1 in h1_edges:
                    hop1 = _to_hop(1, e1, "VERIFIED_INTERNAL_ACCOUNT", e1["resolution_status"])
                    frontier_chains.append([hop1])

                all_outbound_chains = list(frontier_chains)
                cur_chains = [c for c in frontier_chains if c[-1].target_classification == "VERIFIED_INTERNAL_ACCOUNT"]
                for hop_num in range(2, max_hops + 1):
                    if not cur_chains:
                        break
                    next_srcs = sorted({c[-1].target_id for c in cur_chains})
                    next_edges = _fetch_out_edges(next_srcs, limit_rows=80)
                    by_src: Dict[str, List[Dict[str, Any]]] = {}
                    for ne in next_edges:
                        by_src.setdefault(ne["src_id"], []).append(ne)
                    new_chains: List[List[MoneyFlowHop]] = []
                    for ch in cur_chains:
                        tail = ch[-1]
                        for ne in by_src.get(tail.target_id, [])[:6]:
                            if ne["dst_id"] in {h.source_id for h in ch}:
                                continue
                            # Causal chronological check: next hop must have activity at or after prior hop first_ts within window_hours
                            dt_h = _hours_between(tail.first_ts, ne["last_ts"])
                            if ne["last_ts"] >= tail.first_ts and dt_h <= float(window_hours * hop_num):
                                nxt = _to_hop(hop_num, ne, "VERIFIED_INTERNAL_ACCOUNT", ne["resolution_status"])
                                new_ch = ch + [nxt]
                                new_chains.append(new_ch)
                                all_outbound_chains.append(new_ch)
                    cur_chains = [c for c in new_chains if c[-1].target_classification == "VERIFIED_INTERNAL_ACCOUNT"]

                for idx, ch in enumerate(all_outbound_chains):
                    nodes = [ch[0].source_id] + [h.target_id for h in ch]
                    if tuple(nodes) in seen_node_tuples:
                        continue
                    seen_node_tuples.add(tuple(nodes))
                    min_amt = min(h.gross_amount for h in ch)
                    terminal_cls = ch[-1].target_classification
                    span_h = _hours_between(ch[0].first_ts, ch[-1].last_ts)

                    if terminal_cls != "VERIFIED_INTERNAL_ACCOUNT":
                        attr = "AMBIGUOUS_FLOW"
                        gap = f"Path terminates at {terminal_cls} ({ch[-1].target_id}); onward hops unobservable."
                        f_note = "Terminal external/unresolved endpoint limits downstream provenance."
                        share = None
                    elif len(ch) == 1:
                        attr = "OBSERVED_PATH"
                        gap = None
                        f_note = "Direct internal transfer observed between verified internal accounts."
                        share = round(min(100.0, (min_amt / max(total_in, total_out, 1.0)) * 100.0), 2)
                    else:
                        ratio = min_amt / max(total_in, 1.0)
                        if total_in > 0 and 0.25 <= ratio <= 1.15:
                            attr = "AMOUNT_COMPATIBLE_PATH"
                            f_note = "Multi-hop chronological chain is amount-compatible with prior inflows; money remains fungible inside pools."
                        else:
                            attr = "ESTIMATED_FLOW"
                            f_note = "Multi-hop flow estimated across commingled account pools; proportionality inferred, not exact rupee tracking."
                        gap = None
                        share = round(min(100.0, (min_amt / max(total_out, 1.0)) * 100.0), 2)

                    traced_paths.append(
                        TracedMoneyFlowPath(
                            path_id=f"FLOW-OUT-{idx+1:03d}",
                            direction="outbound",
                            attribution_status=attr,
                            hop_count=len(ch),
                            path_nodes=nodes,
                            hops=ch,
                            path_min_amount=round(min_amt, 2),
                            estimated_flow_share_pct=share,
                            time_span_hours=span_h,
                            fungibility_note=f_note,
                            terminal_visibility_gap=gap,
                        )
                    )

            # Inbound 1-hop sources for context
            if direction in {"both", "inbound"}:
                in_edges = _fetch_in_edges([account_id], limit_rows=20)
                for idx, e_in in enumerate(in_edges):
                    src_cls = "VERIFIED_INTERNAL_ACCOUNT" if e_in["src_id"] == e_in["account_id"] or e_in["resolution_status"] == "VERIFIED_INTERNAL_ACCOUNT" else e_in["resolution_status"]
                    hop = _to_hop(1, e_in, src_cls, "VERIFIED_INTERNAL_ACCOUNT")
                    nodes = [hop.source_id, hop.target_id]
                    if tuple(("IN", *nodes)) in seen_node_tuples:
                        continue
                    seen_node_tuples.add(tuple(("IN", *nodes)))
                    is_internal = src_cls == "VERIFIED_INTERNAL_ACCOUNT"
                    traced_paths.append(
                        TracedMoneyFlowPath(
                            path_id=f"FLOW-IN-{idx+1:03d}",
                            direction="inbound",
                            attribution_status="OBSERVED_PATH" if is_internal else "AMBIGUOUS_FLOW",
                            hop_count=1,
                            path_nodes=nodes,
                            hops=[hop],
                            path_min_amount=round(hop.gross_amount, 2),
                            estimated_flow_share_pct=round(min(100.0, (hop.gross_amount / max(total_in, 1.0)) * 100.0), 2),
                            time_span_hours=_hours_between(hop.first_ts, hop.last_ts),
                            fungibility_note=(
                                "Direct internal inflow between verified accounts."
                                if is_internal
                                else f"Inbound origin is {src_cls}; upstream funding legs are outside bank visibility."
                            ),
                            terminal_visibility_gap=None if is_internal else f"Origin {hop.source_id} ({src_cls}) upstream path unobservable.",
                        )
                    )
        finally:
            con.close()

        # Sort preferentially by hop_count DESC, path_min_amount DESC so multi-hop internal paths surface cleanly
        traced_paths.sort(key=lambda p: (-p.hop_count, p.attribution_status == "AMBIGUOUS_FLOW", -p.path_min_amount))
        traced_paths = traced_paths[:max_paths]

        attr_counts: Dict[str, int] = {}
        observed_int_vol = 0.0
        ext_term_vol = 0.0
        traced_out_vol = 0.0
        for p in traced_paths:
            attr_counts[p.attribution_status] = attr_counts.get(p.attribution_status, 0) + 1
            if p.direction == "outbound" and p.hop_count == 1:
                traced_out_vol += p.path_min_amount
                if p.attribution_status == "AMBIGUOUS_FLOW":
                    ext_term_vol += p.path_min_amount
                else:
                    observed_int_vol += p.path_min_amount

        return MoneyFlowTraceResponse(
            seed_account_id=account_id,
            direction=direction,
            max_hops=max_hops,
            window_hours=window_hours,
            min_amount=min_amount,
            index_available=True,
            reconciliation=FlowReconciliationSummary(
                window_hours=window_hours,
                min_amount_filter=min_amount,
                total_gross_inflow=round(total_in, 2),
                total_gross_outflow=round(total_out, 2),
                net_flow=round(total_in - total_out, 2),
                negative_postings_isolated_count=neg_cnt,
                traced_outbound_volume=round(traced_out_vol, 2),
                observed_internal_volume=round(observed_int_vol, 2),
                external_or_unresolved_terminal_volume=round(ext_term_vol, 2),
                reconciliation_ratio=round(traced_out_vol / max(total_out, 1.0), 4),
            ),
            attribution_counts=attr_counts,
            paths=traced_paths,
        )


money_flow_service = MoneyFlowService()
