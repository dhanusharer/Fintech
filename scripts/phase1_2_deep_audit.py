"""
scripts/phase1_2_deep_audit.py
Phase 1.2 Deep Semantics Audit:
1. Deep dive into unmatched ACCT_ counterparty IDs (6,827 IDs).
2. Deep dive into negative transaction semantics and balance mechanics.
"""
import json
import duckdb
import pandas as pd
import numpy as np

def run_deep_audit():
    print("=== STARTING PHASE 1.2 DEEP AUDIT ===")
    con = duckdb.connect()
    
    # -------------------------------------------------------------
    # PART 1: UNMATCHED ACCT_ COUNTERPARTIES
    # -------------------------------------------------------------
    print("\n--- PART 1: UNMATCHED ACCT_ COUNTERPARTIES ---")
    
    # Check max and min IDs in accounts.parquet
    acct_bounds = con.execute("""
        SELECT 
            COUNT(DISTINCT account_id) as total_accounts,
            MIN(account_id) as min_acct,
            MAX(account_id) as max_acct
        FROM read_parquet('data/accounts.parquet')
    """).df().to_dict(orient='records')[0]
    print(f"Accounts in master ledger: {acct_bounds}")

    # Distinct ACCT_ counterparties
    print("Querying distinct ACCT_ counterparties across transactions...")
    query_cps = """
    CREATE OR REPLACE TEMP TABLE acct_cps AS
    SELECT 
        counterparty_id,
        COUNT(*) as txn_count,
        SUM(CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END) as c_count,
        SUM(CASE WHEN txn_type = 'D' THEN 1 ELSE 0 END) as d_count,
        SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END) as pos_vol,
        SUM(CASE WHEN amount < 0 THEN amount ELSE 0 END) as neg_vol,
        SUM(amount) as net_vol,
        COUNT(DISTINCT account_id) as interacting_accounts,
        COUNT(DISTINCT channel) as distinct_channels
    FROM read_parquet('data/transactions/batch-*/*.parquet')
    WHERE counterparty_id LIKE 'ACCT_%'
    GROUP BY counterparty_id;
    """
    con.execute(query_cps)
    
    total_acct_cps = con.execute("SELECT COUNT(*) FROM acct_cps").fetchone()[0]
    print(f"Total distinct ACCT_ counterparties: {total_acct_cps}")
    
    # Join with master accounts
    match_query = """
    SELECT 
        a.account_id IS NOT NULL as is_matched,
        COUNT(*) as cp_count,
        SUM(c.txn_count) as total_txns,
        SUM(c.c_count) as total_credits,
        SUM(c.d_count) as total_debits,
        MIN(c.counterparty_id) as min_id,
        MAX(c.counterparty_id) as max_id
    FROM acct_cps c
    LEFT JOIN read_parquet('data/accounts.parquet') a
        ON c.counterparty_id = a.account_id
    GROUP BY a.account_id IS NOT NULL
    """
    match_df = con.execute(match_query).df()
    print("Matched vs Unmatched Summary:")
    print(match_df)
    
    # Detailed analysis of unmatched ACCT_ IDs
    print("\nAnalyzing unmatched ACCT_ IDs...")
    unmatched_query = """
    CREATE OR REPLACE TEMP TABLE unmatched_accts AS
    SELECT c.*
    FROM acct_cps c
    LEFT JOIN read_parquet('data/accounts.parquet') a
        ON c.counterparty_id = a.account_id
    WHERE a.account_id IS NULL;
    """
    con.execute(unmatched_query)
    
    unmatched_stats = con.execute("""
        SELECT 
            COUNT(*) as count,
            MIN(counterparty_id) as min_id,
            MAX(counterparty_id) as max_id,
            AVG(txn_count) as avg_txns_per_id,
            MAX(txn_count) as max_txns_per_id,
            SUM(txn_count) as total_txns,
            SUM(c_count) as total_c,
            SUM(d_count) as total_d,
            SUM(interacting_accounts) as sum_interacting_accts,
            AVG(interacting_accounts) as avg_interacting_accts
        FROM unmatched_accts
    """).df().to_dict(orient='records')[0]
    print("Unmatched stats:", json.dumps(unmatched_stats, indent=2))
    
    # Channel distribution for unmatched ACCT_
    channel_query = """
    SELECT 
        t.channel,
        t.txn_type,
        COUNT(*) as txn_count,
        SUM(ABS(t.amount)) as total_volume
    FROM read_parquet('data/transactions/batch-*/*.parquet') t
    JOIN unmatched_accts u ON t.counterparty_id = u.counterparty_id
    GROUP BY t.channel, t.txn_type
    ORDER BY txn_count DESC
    LIMIT 20
    """
    channel_df = con.execute(channel_query).df()
    print("\nTop channels & txn_types for unmatched ACCT_ counterparties:")
    print(channel_df.to_string())

    # ID numbering pattern for unmatched ACCT_
    sample_ids = con.execute("""
        SELECT 
            counterparty_id,
            TRY_CAST(SUBSTRING(counterparty_id, 6) AS INTEGER) as numeric_id,
            txn_count,
            interacting_accounts
        FROM unmatched_accts
        ORDER BY numeric_id ASC
        LIMIT 20
    """).df()
    print("\nLowest numeric IDs among unmatched ACCT_:")
    print(sample_ids)
    
    highest_ids = con.execute("""
        SELECT 
            counterparty_id,
            TRY_CAST(SUBSTRING(counterparty_id, 6) AS INTEGER) as numeric_id,
            txn_count,
            interacting_accounts
        FROM unmatched_accts
        ORDER BY numeric_id DESC
        LIMIT 20
    """).df()
    print("\nHighest numeric IDs among unmatched ACCT_:")
    print(highest_ids)
    
    # Compare with master account ID range
    master_range = con.execute("""
        SELECT 
            MIN(TRY_CAST(SUBSTRING(account_id, 6) AS INTEGER)) as min_master_id,
            MAX(TRY_CAST(SUBSTRING(account_id, 6) AS INTEGER)) as max_master_id
        FROM read_parquet('data/accounts.parquet')
    """).df().to_dict(orient='records')[0]
    print(f"\nMaster accounts numeric ID range: {master_range}")
    
    # Check if unmatched numeric IDs fall within master range (gaps) or beyond
    range_check = con.execute(f"""
        SELECT 
            SUM(CASE WHEN TRY_CAST(SUBSTRING(counterparty_id, 6) AS INTEGER) <= {master_range['max_master_id']} THEN 1 ELSE 0 END) as within_master_range,
            SUM(CASE WHEN TRY_CAST(SUBSTRING(counterparty_id, 6) AS INTEGER) > {master_range['max_master_id']} THEN 1 ELSE 0 END) as beyond_master_range
        FROM unmatched_accts
    """).df().to_dict(orient='records')[0]
    print(f"Unmatched ID position relative to master range: {range_check}")
    
    # -------------------------------------------------------------
    # PART 2: NEGATIVE TRANSACTION AMOUNT AUDIT & BALANCE BEHAVIOR
    # -------------------------------------------------------------
    print("\n--- PART 2: NEGATIVE TRANSACTION AMOUNT AUDIT ---")
    
    # Sample negative transactions joined with transactions_additional to inspect balance mechanics
    sample_bal_query = """
    SELECT 
        t.transaction_id,
        t.account_id,
        t.transaction_timestamp,
        t.amount,
        t.txn_type,
        t.channel,
        ta.mnemonic_code,
        ta.part_transaction_type,
        ta.transaction_sub_type,
        ta.balance_after_transaction
    FROM read_parquet('data/transactions/batch-1/part_0001.parquet') t
    LEFT JOIN read_parquet('data/transactions_additional/batch-1/part_0001.parquet') ta
        ON t.transaction_id = ta.transaction_id
    WHERE t.amount < 0
    ORDER BY t.account_id, t.transaction_timestamp
    LIMIT 30
    """
    bal_df = con.execute(sample_bal_query).df()
    print("Sample negative transactions with additional details:")
    print(bal_df[['transaction_id', 'amount', 'txn_type', 'channel', 'mnemonic_code', 'part_transaction_type', 'transaction_sub_type', 'balance_after_transaction']].head(15))
    
    # Check distinct values of mnemonic_code, part_transaction_type, transaction_sub_type across negative transactions
    print("\nChecking metadata indicators for negative transactions...")
    meta_neg_query = """
    SELECT 
        ta.mnemonic_code,
        ta.part_transaction_type,
        ta.transaction_sub_type,
        t.txn_type,
        COUNT(*) as cnt,
        AVG(t.amount) as avg_amt
    FROM read_parquet('data/transactions/batch-1/*.parquet') t
    LEFT JOIN read_parquet('data/transactions_additional/batch-1/*.parquet') ta
        ON t.transaction_id = ta.transaction_id
    WHERE t.amount < 0
    GROUP BY ta.mnemonic_code, ta.part_transaction_type, ta.transaction_sub_type, t.txn_type
    ORDER BY cnt DESC
    LIMIT 25
    """
    meta_df = con.execute(meta_neg_query).df()
    print("Metadata distributions on negative transactions (Batch 1 sample):")
    print(meta_df.to_string())

    # Check consecutive transactions on an account to verify balance delta formula:
    print("\nTesting balance change formula on consecutive transactions...")
    delta_query = """
    WITH ordered_txns AS (
        SELECT 
            t.transaction_id,
            t.account_id,
            t.transaction_timestamp,
            t.amount,
            t.txn_type,
            ta.balance_after_transaction,
            LAG(ta.balance_after_transaction) OVER (PARTITION BY t.account_id ORDER BY t.transaction_timestamp, t.transaction_id) as prev_balance
        FROM read_parquet('data/transactions/batch-1/part_0001.parquet') t
        LEFT JOIN read_parquet('data/transactions_additional/batch-1/part_0001.parquet') ta
            ON t.transaction_id = ta.transaction_id
    )
    SELECT 
        account_id,
        amount,
        txn_type,
        prev_balance,
        balance_after_transaction,
        ROUND(balance_after_transaction - prev_balance, 2) as actual_delta,
        ROUND(CASE 
            WHEN txn_type = 'C' THEN amount 
            WHEN txn_type = 'D' THEN -amount 
        END, 2) as signed_by_type_delta,
        ROUND(CASE 
            WHEN txn_type = 'C' THEN ABS(amount) 
            WHEN txn_type = 'D' THEN -ABS(amount) 
        END, 2) as abs_by_type_delta
    FROM ordered_txns
    WHERE prev_balance IS NOT NULL AND amount < 0
    LIMIT 25
    """
    delta_df = con.execute(delta_query).df()
    print("Consecutive negative transaction balance deltas:")
    print(delta_df.to_string())

    # Output structured findings
    findings = {
        "unmatched_acct_counterparties": {
            "total_acct_counterparties": int(total_acct_cps),
            "matched_to_master": int(match_df[match_df['is_matched'] == True]['cp_count'].values[0]),
            "unmatched_to_master": int(match_df[match_df['is_matched'] == False]['cp_count'].values[0]),
            "mapping_coverage_pct": round(float(match_df[match_df['is_matched'] == True]['cp_count'].values[0]) / total_acct_cps * 100, 2),
            "unmatched_stats": {k: (int(v) if isinstance(v, (np.integer, int)) else (round(float(v), 2) if isinstance(v, (np.floating, float)) else str(v))) for k, v in unmatched_stats.items()},
            "range_check": {k: int(v) for k, v in range_check.items()},
            "channel_distribution": channel_df.to_dict(orient='records'),
            "min_unmatched_id": sample_ids.iloc[0]['counterparty_id'],
            "max_unmatched_id": highest_ids.iloc[0]['counterparty_id'],
        },
        "balance_delta_sample": delta_df.to_dict(orient='records'),
        "metadata_sample": meta_df.to_dict(orient='records')
    }
    
    with open("docs/phase1_2_deep_audit_results.json", "w") as f:
        json.dump(findings, f, indent=2)
    print("\nSaved deep audit results to docs/phase1_2_deep_audit_results.json")

if __name__ == "__main__":
    run_deep_audit()
