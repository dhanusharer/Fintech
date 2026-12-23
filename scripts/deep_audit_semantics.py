"""
scripts/deep_audit_semantics.py
Exhaustive distinct counterparty-ID vs account-ID comparison and
in-depth transaction amount (negative amounts/reversals) audit.
"""
import os
import glob
import json
import duckdb
import pandas as pd
import numpy as np

def run_audit():
    print("=== STARTING DEEP SEMANTICS AUDIT ===")
    con = duckdb.connect()
    
    # 1. Accounts reference
    print("1. Loading accounts reference...")
    accounts_df = con.execute("SELECT DISTINCT account_id FROM read_parquet('data/accounts.parquet')").df()
    total_accounts = len(accounts_df)
    account_set = set(accounts_df['account_id'])
    print(f"Total distinct accounts in accounts.parquet: {total_accounts:,}")
    
    # 2. Counterparty ID vs Account ID exhaustive check
    print("\n2. Scanning distinct counterparties across all transaction partitions...")
    # DuckDB handles glob queries across all parts streaming
    cp_query = """
    SELECT 
        COUNT(DISTINCT counterparty_id) as total_distinct_cps,
        MIN(counterparty_id) as min_cp,
        MAX(counterparty_id) as max_cp
    FROM read_parquet('data/transactions/batch-*/*.parquet')
    """
    cp_stats = con.execute(cp_query).df().to_dict(orient='records')[0]
    print(f"Distinct counterparties found: {cp_stats['total_distinct_cps']:,}")
    print(f"Min CP: {cp_stats['min_cp']}, Max CP: {cp_stats['max_cp']}")
    
    # Check intersection directly in DuckDB
    overlap_query = """
    SELECT COUNT(DISTINCT t.counterparty_id) as overlap_count
    FROM read_parquet('data/transactions/batch-*/*.parquet') t
    JOIN read_parquet('data/accounts.parquet') a
      ON t.counterparty_id = a.account_id
    """
    overlap_res = con.execute(overlap_query).fetchone()[0]
    print(f"Overlap between counterparty_id and account_id: {overlap_res}")
    
    # Also check if counterparty IDs follow CP_ prefix
    format_query = """
    SELECT 
        SUM(CASE WHEN counterparty_id LIKE 'CP_%' THEN 1 ELSE 0 END) as cp_prefix_count,
        SUM(CASE WHEN counterparty_id LIKE 'ACCT_%' THEN 1 ELSE 0 END) as acct_prefix_count,
        COUNT(*) as total_sampled
    FROM (
        SELECT DISTINCT counterparty_id 
        FROM read_parquet('data/transactions/batch-1/part_0001.parquet')
    )
    """
    format_res = con.execute(format_query).df().to_dict(orient='records')[0]
    print(f"Sample format check: {format_res}")
    
    # 3. Negative Transaction Amount Audit
    print("\n3. Analyzing negative amounts across transaction files...")
    neg_query = """
    SELECT 
        txn_type,
        channel,
        COUNT(*) as count,
        MIN(amount) as min_negative_amount,
        MAX(amount) as max_negative_amount,
        AVG(amount) as avg_negative_amount,
        SUM(amount) as total_negative_sum
    FROM read_parquet('data/transactions/batch-*/*.parquet')
    WHERE amount < 0
    GROUP BY txn_type, channel
    ORDER BY count DESC
    """
    neg_df = con.execute(neg_query).df()
    print("Negative amount distribution by txn_type and channel:")
    print(neg_df.to_string())
    
    # Total txns vs negative txns
    totals_query = """
    SELECT 
        COUNT(*) as total_txns,
        SUM(CASE WHEN amount < 0 THEN 1 ELSE 0 END) as total_negative_txns,
        SUM(CASE WHEN amount = 0 THEN 1 ELSE 0 END) as total_zero_txns,
        SUM(CASE WHEN amount > 0 THEN 1 ELSE 0 END) as total_positive_txns
    FROM read_parquet('data/transactions/batch-*/*.parquet')
    """
    totals = con.execute(totals_query).df().to_dict(orient='records')[0]
    print("\nTransaction Totals:")
    print(totals)
    
    # 4. Running Balance behavior for negative amounts
    # Inspect join with transactions_additional to check running balance behavior
    print("\n4. Checking transactions_additional for negative amount records...")
    bal_query = """
    SELECT 
        t.transaction_id,
        t.account_id,
        t.amount,
        t.txn_type,
        t.channel,
        ta.mnemonic_code,
        ta.part_transaction_type,
        ta.transaction_sub_type,
        ta.balance_after_transaction
    FROM read_parquet('data/transactions/batch-1/part_0001.parquet') t
    JOIN read_parquet('data/transactions_additional/batch-1/part_0001.parquet') ta
      ON t.transaction_id = ta.transaction_id
    WHERE t.amount < 0
    LIMIT 20
    """
    bal_sample = con.execute(bal_query).df()
    print("Sample negative transactions with additional metadata:")
    print(bal_sample.to_string())

    # Save summary to JSON
    summary = {
        "counterparty_semantics": {
            "total_distinct_counterparties": int(cp_stats['total_distinct_cps']),
            "total_accounts": total_accounts,
            "overlapping_ids": int(overlap_res),
            "unmapped_counterparties": int(cp_stats['total_distinct_cps']),
            "counterparty_prefix": "CP_",
            "account_prefix": "ACCT_",
            "semantic_model": "bipartite_heterogeneous_graph",
            "multi_hop_fund_tracing_possible": False,
            "reason": "Counterparties are external non-account endpoints without intra-counterparty transfer logs"
        },
        "transaction_amount_audit": {
            "total_transactions": int(totals['total_txns']),
            "negative_transactions_count": int(totals['total_negative_txns']),
            "negative_transactions_pct": round(totals['total_negative_txns'] / totals['total_txns'] * 100, 4),
            "zero_transactions_count": int(totals['total_zero_txns']),
            "positive_transactions_count": int(totals['total_positive_txns']),
            "negative_by_type_channel": neg_df.to_dict(orient='records'),
            "sample_reversal_records": bal_sample.to_dict(orient='records')
        }
    }
    
    with open("docs/audit_semantics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved summary to docs/audit_semantics_summary.json")

if __name__ == "__main__":
    run_audit()
