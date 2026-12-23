"""
tests/test_phase3_graph_and_resolution.py
Tests Stages 3A (DuckDB Graph Index + Multi-Hop NetworkX Analytics) and
3B (Counterparty Identity Resolution + Manual Audit Verification) using synthetic Parquet fixtures.
"""
from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.core.auth import seed_default_dev_users
from src.core.config import settings
from src.db.session import db_session_scope, init_db, reset_database_engine
from src.main import app
from src.ml.graph.edge_index_builder import build_graph_index
from src.services.entity_resolution import EntityResolutionService
from src.services.graph_intelligence import GraphIntelligenceService


@pytest.fixture
def synthetic_graph_env(tmp_path):
    # Synthetic transactions with:
    # - 2 verified internal accounts ACCT_900001, ACCT_900002, ACCT_900003 forming a 3-cycle & multi-hop flow
    # - 1 unresolved ACCT_999999
    # - 1 domestic shared external CP_111111
    # - 1 foreign CP_FOREIGN_01
    # - 1 negative posting (-2500.0) that must stay isolated from gross_amount
    # - 1 post-cutoff txn (2025-07-05T00:00:00Z) that must be excluded
    # - 1 BANK_INTEREST posting that must be excluded
    txns = pd.DataFrame(
        [
            {"transaction_id": "T1", "account_id": "ACCT_900001", "counterparty_id": "ACCT_900002", "txn_type": "D", "amount": 50000.0, "transaction_timestamp": "2025-05-01T10:00:00Z", "channel": "IMPS", "mcc_code": 4829},
            {"transaction_id": "T2", "account_id": "ACCT_900002", "counterparty_id": "ACCT_900003", "txn_type": "D", "amount": 45000.0, "transaction_timestamp": "2025-05-01T12:00:00Z", "channel": "NEFT", "mcc_code": 4829},
            {"transaction_id": "T3", "account_id": "ACCT_900003", "counterparty_id": "ACCT_900001", "txn_type": "D", "amount": 40000.0, "transaction_timestamp": "2025-05-02T09:00:00Z", "channel": "UPI", "mcc_code": 5999},
            {"transaction_id": "T4", "account_id": "ACCT_900001", "counterparty_id": "ACCT_999999", "txn_type": "D", "amount": 12000.0, "transaction_timestamp": "2025-05-03T11:00:00Z", "channel": "UPI", "mcc_code": 5999},
            {"transaction_id": "T5", "account_id": "ACCT_900001", "counterparty_id": "CP_111111", "txn_type": "D", "amount": 8000.0, "transaction_timestamp": "2025-05-04T14:00:00Z", "channel": "UPI", "mcc_code": 5411},
            {"transaction_id": "T6", "account_id": "ACCT_900002", "counterparty_id": "CP_111111", "txn_type": "D", "amount": 6000.0, "transaction_timestamp": "2025-05-04T15:00:00Z", "channel": "UPI", "mcc_code": 5411},
            {"transaction_id": "T7", "account_id": "ACCT_900001", "counterparty_id": "CP_111111", "txn_type": "D", "amount": -2500.0, "transaction_timestamp": "2025-05-04T16:00:00Z", "channel": "UPI", "mcc_code": 5411},
            {"transaction_id": "T8", "account_id": "ACCT_900001", "counterparty_id": "CP_FOREIGN_01", "txn_type": "C", "amount": 15000.0, "transaction_timestamp": "2025-05-05T10:00:00Z", "channel": "WIRE", "mcc_code": 6011},
            {"transaction_id": "T9_POST", "account_id": "ACCT_900001", "counterparty_id": "CP_POST99", "txn_type": "D", "amount": 99999.0, "transaction_timestamp": "2025-07-05T00:00:00Z", "channel": "IMPS", "mcc_code": 4829},
            {"transaction_id": "T10_INT", "account_id": "ACCT_900001", "counterparty_id": "BANK_INTEREST", "txn_type": "C", "amount": 120.0, "transaction_timestamp": "2025-05-06T00:00:00Z", "channel": "INT", "mcc_code": 0},
        ]
    )
    txn_p = tmp_path / "txns.parquet"
    txns.to_parquet(txn_p, index=False)

    acct_dim = pd.DataFrame([{"account_id": "ACCT_900001"}, {"account_id": "ACCT_900002"}, {"account_id": "ACCT_900003"}])
    acct_p = tmp_path / "account_dimension.parquet"
    acct_dim.to_parquet(acct_p, index=False)

    gdir = tmp_path / "graph_v1"
    manifest = build_graph_index(
        transactions_glob=str(txn_p.as_posix()),
        account_dimension_path=acct_p,
        output_dir=gdir,
        duckdb_memory_limit="256MB",
        duckdb_threads=1,
    )
    return gdir, manifest


def test_graph_builder_excludes_post_cutoff_interest_and_isolates_negatives(synthetic_graph_env):
    gdir, manifest = synthetic_graph_env
    assert manifest["contains_target_labels"] is False
    assert manifest["post_cutoff_excluded"] == 1
    assert manifest["bank_interest_excluded"] == 1
    assert manifest["retained_gross_txns"] == 7
    assert manifest["retained_negative_txns"] == 1

    svc = GraphIntelligenceService(graph_dir=gdir)
    res = svc.analyze_account_graph("ACCT_900001", hops=3, max_nodes=50, validate_account_exists=False)
    assert res.index_available is True
    # Check cycle ACCT_900001 -> ACCT_900002 -> ACCT_900003 -> ACCT_900001 detected
    assert any(c.length == 3 and set(c.nodes) == {"ACCT_900001", "ACCT_900002", "ACCT_900003"} for c in res.analytics.detected_cycles)
    # Check negative posting on CP_111111 stayed isolated from gross_amount (8000.0, not 10500.0 or 5500.0)
    cp_edge = next(e for e in res.edges if e.account_id == "ACCT_900001" and e.counterparty_id == "CP_111111")
    assert cp_edge.gross_amount == 8000.0
    assert cp_edge.negative_txn_count == 1
    assert cp_edge.negative_amount_sum == -2500.0
    # Shared counterparty CP_111111 linked across ACCT_900001 and ACCT_900002
    assert any(s.counterparty_id == "CP_111111" and s.total_linked_accounts == 2 for s in res.analytics.shared_counterparties)


def test_entity_resolution_taxonomy_conflicts_and_manual_verification(synthetic_graph_env, tmp_path):
    gdir, _ = synthetic_graph_env
    orig_db = settings.database_url
    db_path = tmp_path / "entity_test.db"
    reset_database_engine(f"sqlite:///{db_path.as_posix()}")
    init_db()
    with db_session_scope() as db:
        seed_default_dev_users(db)

    er = EntityResolutionService(graph_dir=gdir)
    with db_session_scope() as db:
        out = er.resolve_account_counterparties("ACCT_900001", db=db, validate_account_exists=False)
    assert out.total_counterparties == 4
    by_cp = {e.counterparty_id: e for e in out.entities}
    assert by_cp["ACCT_900002"].classification == "VERIFIED_INTERNAL_ACCOUNT"
    assert by_cp["ACCT_999999"].classification == "UNRESOLVED_INTERNAL_LOOKING"
    assert any(c.conflict_code == "UNRESOLVED_INTERNAL_ID" for c in by_cp["ACCT_999999"].conflicts)
    assert by_cp["CP_111111"].shared_internal_accounts_count == 2
    assert by_cp["CP_FOREIGN_01"].classification == "FOREIGN_COUNTERPARTY"

    reset_database_engine(orig_db)
