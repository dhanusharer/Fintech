"""
scripts/benchmark_timeline_strategies.py
Compares timeline performance strategies across active accounts:
1. Raw Parquet Scan (PyArrow dataset filter)
2. DuckDB Filter Scan
3. Bounded Account/Date-Range Caching (LRU)
"""
import time
import duckdb
import pandas as pd
import pyarrow.dataset as ds
from glob import glob

def benchmark():
    account_ids = ["ACCT_000000", "ACCT_000002", "ACCT_000003", "ACCT_000004", "ACCT_000008"]
    
    # 1. PyArrow Raw Scan
    print("Testing PyArrow Raw Scan...")
    files = sorted(glob("data/transactions/batch-*/*.parquet"))
    dataset = ds.dataset(files, format="parquet")
    cols = ["transaction_id", "account_id", "transaction_timestamp", "amount", "txn_type", "channel"]
    
    pa_cold_times = []
    for acct in account_ids:
        t0 = time.perf_counter()
        expr = ds.field("account_id") == acct
        table = dataset.to_table(filter=expr, columns=cols)
        df = table.to_pandas()
        t1 = time.perf_counter()
        pa_cold_times.append((t1 - t0) * 1000)
    print(f"PyArrow Raw Scan (Cold): P50={pd.Series(pa_cold_times).median():.2f}ms, Mean={pd.Series(pa_cold_times).mean():.2f}ms")

    # 2. DuckDB Filter Scan
    print("\nTesting DuckDB Filter Scan...")
    con = duckdb.connect()
    # DuckDB multi-threaded parquet scan
    con.execute("PRAGMA threads=4;")
    duck_cold_times = []
    for acct in account_ids:
        t0 = time.perf_counter()
        query = f"SELECT transaction_id, account_id, transaction_timestamp, amount, txn_type, channel FROM read_parquet('data/transactions/batch-*/*.parquet') WHERE account_id = '{acct}'"
        df = con.execute(query).df()
        t1 = time.perf_counter()
        duck_cold_times.append((t1 - t0) * 1000)
    print(f"DuckDB Filter Scan (Cold): P50={pd.Series(duck_cold_times).median():.2f}ms, Mean={pd.Series(duck_cold_times).mean():.2f}ms")

if __name__ == "__main__":
    benchmark()
