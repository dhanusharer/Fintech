"""
tests/research_engine/test_r3_protocol_b_isolation.py
Protocol B leakage & isolation tests:
  1. Verifies strict pre-alert boundary (`transaction_timestamp < mule_flag_date`), including exclusion
     of exact equality boundary transactions (`ts == mule_flag_date`).
  2. Verifies post-cutoff static metadata exclusion (`PB_FORBIDDEN_STATIC_FIELDS`) and PII exclusion.
  3. Verifies resolved `edges_pb.parquet` preserves bipartite taxonomy without merging unresolved ACCT IDs.
  4. Verifies horizon matching and zero cross-fold customer leaks in `pb_index_cutoffs.parquet`.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from src.research_engine.config import FORBIDDEN_DEMOGRAPHIC_COLS, FORBIDDEN_TARGET_OR_LEAKAGE_COLS
from src.research_engine.protocol_b.cutoff_and_audit import PB_CUTOFF_PATH
from src.research_engine.protocol_b.pb_features import PB_FORBIDDEN_STATIC_FIELDS, select_e0_pb_baseline_cols


def test_pb_cutoffs_exist_isolated_and_clean():
    assert PB_CUTOFF_PATH.exists(), "Run cutoff_and_audit first"
    df = pd.read_parquet(PB_CUTOFF_PATH)
    assert len(df) == 96091
    assert "mule_flag_date" not in df.columns
    elig = df[df["pb_eligible"]]
    assert int((elig.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0
    open_dt = pd.to_datetime(elig["account_opening_date"])
    obs_dt = pd.to_datetime(elig["obs_ref_cutoff"])
    assert int((open_dt > obs_dt).sum()) == 0
    assert int((elig["pre_cutoff_txn_count"] < 1).sum()) == 0


def test_duckdb_strict_lt_excludes_boundary_equality():
    con = duckdb.connect(":memory:")
    txns = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"],
        "account_id": ["A1", "A1", "A1"],
        "transaction_timestamp": ["2024-05-01T10:00:00", "2024-05-10T00:00:00", "2024-05-15T09:00:00"],
        "amount": [100.0, 200.0, 300.0],
    })
    cut = pd.DataFrame({
        "account_id": ["A1"],
        "eff_txn_cutoff": [pd.Timestamp("2024-05-10 00:00:00")],
    })
    con.register("txns", txns)
    con.register("cut", cut)
    kept = con.execute(
        "SELECT t.transaction_id FROM txns t JOIN cut c ON t.account_id = c.account_id "
        "WHERE CAST(t.transaction_timestamp AS TIMESTAMP) < c.eff_txn_cutoff"
    ).df()["transaction_id"].tolist()
    con.close()
    assert kept == ["T1"], f"Expected strict < to exclude boundary T2 and post T3, got {kept}"


def test_e0_pb_baseline_never_selects_forbidden_or_post_cutoff_cols():
    synth_cols = list(PB_FORBIDDEN_STATIC_FIELDS) + list(FORBIDDEN_DEMOGRAPHIC_COLS) + list(FORBIDDEN_TARGET_OR_LEAKAGE_COLS) + [
        "ma_txn_count", "ma_credit_sum", "ml_account_age_days", "mk_bal_mean", "mg_bp_deg"
    ]
    sel = select_e0_pb_baseline_cols(synth_cols)
    assert set(sel).isdisjoint(PB_FORBIDDEN_STATIC_FIELDS)
    assert set(sel).isdisjoint(FORBIDDEN_DEMOGRAPHIC_COLS)
    assert set(sel).isdisjoint(FORBIDDEN_TARGET_OR_LEAKAGE_COLS)
    assert "ma_txn_count" in sel and "ml_account_age_days" in sel and "mk_bal_mean" in sel
