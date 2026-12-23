"""
tests/test_phase3_money_flow.py
Tests Stage 3C Money Flow Tracing Engine (multi-hop causal paths, fungibility tiers,
external visibility termination, and negative-posting isolation).
"""
import pandas as pd
import pytest

from src.ml.graph.edge_index_builder import build_graph_index
from src.services.money_flow import MoneyFlowService


@pytest.fixture
def flow_graph_dir(tmp_path):
    # A receives 500k -> transfers 200k to B, 150k to C; B transfers 180k to D; C transfers 140k to CP_EXT_9
    txns = pd.DataFrame(
        [
            {"transaction_id": "F0", "account_id": "ACCT_100001", "counterparty_id": "ACCT_100000", "txn_type": "C", "amount": 500000.0, "transaction_timestamp": "2025-05-01T08:00:00Z", "channel": "NEFT", "mcc_code": 4829},
            {"transaction_id": "F1", "account_id": "ACCT_100001", "counterparty_id": "ACCT_100002", "txn_type": "D", "amount": 200000.0, "transaction_timestamp": "2025-05-01T10:00:00Z", "channel": "IMPS", "mcc_code": 4829},
            {"transaction_id": "F2", "account_id": "ACCT_100001", "counterparty_id": "ACCT_100003", "txn_type": "D", "amount": 150000.0, "transaction_timestamp": "2025-05-01T11:00:00Z", "channel": "IMPS", "mcc_code": 4829},
            {"transaction_id": "F3", "account_id": "ACCT_100002", "counterparty_id": "ACCT_100004", "txn_type": "D", "amount": 180000.0, "transaction_timestamp": "2025-05-01T14:00:00Z", "channel": "RTGS", "mcc_code": 4829},
            {"transaction_id": "F4", "account_id": "ACCT_100003", "counterparty_id": "CP_999999", "txn_type": "D", "amount": 140000.0, "transaction_timestamp": "2025-05-01T16:00:00Z", "channel": "UPI", "mcc_code": 5999},
            {"transaction_id": "F5_NEG", "account_id": "ACCT_100001", "counterparty_id": "ACCT_100002", "txn_type": "D", "amount": -10000.0, "transaction_timestamp": "2025-05-01T17:00:00Z", "channel": "IMPS", "mcc_code": 4829},
        ]
    )
    txn_p = tmp_path / "flow_txns.parquet"
    txns.to_parquet(txn_p, index=False)
    accts = pd.DataFrame([{"account_id": f"ACCT_10000{i}"} for i in range(5)])
    acct_p = tmp_path / "accts.parquet"
    accts.to_parquet(acct_p, index=False)

    gdir = tmp_path / "graph_v1"
    build_graph_index(
        transactions_glob=str(txn_p.as_posix()),
        account_dimension_path=acct_p,
        output_dir=gdir,
        duckdb_memory_limit="256MB",
        duckdb_threads=1,
    )
    return gdir


def test_money_flow_multihop_fungibility_and_reconciliation(flow_graph_dir):
    svc = MoneyFlowService(graph_dir=flow_graph_dir)
    out = svc.trace_account_flows("ACCT_100001", direction="both", max_hops=3, window_hours=72, min_amount=1000.0, validate_account_exists=False)
    assert out.index_available is True
    assert out.reconciliation.total_gross_inflow == 500000.0
    assert out.reconciliation.total_gross_outflow == 350000.0
    assert out.reconciliation.negative_postings_isolated_count == 1

    # Check multi-hop internal chain ACCT_100001 -> ACCT_100002 -> ACCT_100004
    two_hop_internal = [p for p in out.paths if p.path_nodes == ["ACCT_100001", "ACCT_100002", "ACCT_100004"]]
    assert len(two_hop_internal) == 1
    assert two_hop_internal[0].attribution_status == "AMOUNT_COMPATIBLE_PATH"
    assert two_hop_internal[0].path_min_amount == 180000.0

    # Check chain ending at external CP_999999 is labeled AMBIGUOUS_FLOW with visibility gap
    ext_chain = [p for p in out.paths if p.path_nodes[-1] == "CP_999999"]
    assert len(ext_chain) == 1
    assert ext_chain[0].attribution_status == "AMBIGUOUS_FLOW"
    assert ext_chain[0].terminal_visibility_gap is not None
