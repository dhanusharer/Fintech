"""
audit_dataset.py
Complete data audit script for MULE-X Phase 1 inspection.
"""
import os
import glob
import json
import joblib
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

DATA_DIR = "data"
MODELS_DIR = "models"
OUTPUT_DIR = "output"

report = {}

def audit_tables():
    tables = [
        ("accounts.parquet", "account_id"),
        ("customers.parquet", "customer_id"),
        ("customer_account_linkage.parquet", ["customer_id", "account_id"]),
        ("demographics.parquet", "customer_id"),
        ("accounts-additional.parquet", "account_id"),
        ("branch.parquet", "branch_code"),
        ("product_details.parquet", "customer_id"),
        ("train_labels.parquet", "account_id"),
        ("test_accounts.parquet", "account_id"),
    ]
    results = {}
    dfs = {}
    for filename, key in tables:
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path):
            results[filename] = {"error": "File not found"}
            continue
        size_bytes = os.path.getsize(path)
        df = pd.read_parquet(path)
        dfs[filename] = df
        res = {
            "path": path,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "rows": len(df),
            "cols": len(df.columns),
            "columns": list(df.columns),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "null_rates": {c: round(float(df[c].isnull().mean()), 4) for c in df.columns if df[c].isnull().sum() > 0},
        }
        if isinstance(key, str):
            res["unique_key_count"] = int(df[key].nunique())
            res["duplicate_key_count"] = int(len(df) - df[key].nunique())
        elif isinstance(key, list):
            res["composite_unique_count"] = int(len(df.drop_duplicates(subset=key)))
            res["duplicate_composite_count"] = int(len(df) - len(df.drop_duplicates(subset=key)))
        results[filename] = res
    
    # Check Joins & Referential Integrity
    joins = {}
    acc = dfs.get("accounts.parquet")
    cust = dfs.get("customers.parquet")
    link = dfs.get("customer_account_linkage.parquet")
    demo = dfs.get("demographics.parquet")
    prod = dfs.get("product_details.parquet")
    acc_add = dfs.get("accounts-additional.parquet")
    branch = dfs.get("branch.parquet")
    train = dfs.get("train_labels.parquet")
    test = dfs.get("test_accounts.parquet")
    
    if acc is not None and link is not None:
        acc_ids = set(acc["account_id"])
        link_acc_ids = set(link["account_id"])
        joins["accounts_in_linkage_coverage"] = {
            "accounts_total": len(acc_ids),
            "in_linkage": len(acc_ids.intersection(link_acc_ids)),
            "missing_in_linkage": len(acc_ids - link_acc_ids),
            "unmatched_linkage_accounts": len(link_acc_ids - acc_ids),
        }
    if cust is not None and link is not None:
        cust_ids = set(cust["customer_id"])
        link_cust_ids = set(link["customer_id"])
        joins["customers_in_linkage_coverage"] = {
            "customers_total": len(cust_ids),
            "in_linkage": len(cust_ids.intersection(link_cust_ids)),
            "missing_in_linkage": len(cust_ids - link_cust_ids),
            "unmatched_linkage_customers": len(link_cust_ids - cust_ids),
        }
    if acc is not None and acc_add is not None:
        joins["accounts_to_acc_additional"] = {
            "overlap": len(set(acc["account_id"]).intersection(set(acc_add["account_id"]))),
            "missing_in_acc_add": len(set(acc["account_id"]) - set(acc_add["account_id"])),
        }
    if acc is not None and branch is not None:
        acc_branches = set(acc["branch_code"])
        known_branches = set(branch["branch_code"])
        joins["branch_code_coverage"] = {
            "unique_branches_in_accounts": len(acc_branches),
            "in_branch_table": len(acc_branches.intersection(known_branches)),
            "unmatched_branches": len(acc_branches - known_branches),
        }
    if train is not None and test is not None and acc is not None:
        train_ids = set(train["account_id"])
        test_ids = set(test["account_id"])
        all_acc_ids = set(acc["account_id"])
        joins["train_test_split"] = {
            "train_accounts": len(train_ids),
            "test_accounts": len(test_ids),
            "overlap_train_test": len(train_ids.intersection(test_ids)),
            "sum_train_plus_test": len(train_ids) + len(test_ids),
            "total_accounts": len(all_acc_ids),
            "unaccounted_accounts": len(all_acc_ids - (train_ids | test_ids)),
        }
        joins["train_label_distribution"] = {
            "total_train": len(train),
            "mules": int((train["is_mule"] == 1).sum()),
            "non_mules": int((train["is_mule"] == 0).sum()),
            "mule_rate": round(float((train["is_mule"] == 1).mean()), 5),
            "mules_with_flag_date": int(train[train["is_mule"] == 1]["mule_flag_date"].notnull().sum()),
            "non_mules_with_flag_date": int(train[train["is_mule"] == 0]["mule_flag_date"].notnull().sum()),
            "unique_alert_reasons": train["alert_reason"].dropna().unique().tolist(),
            "alert_reasons_distribution": train["alert_reason"].value_counts().to_dict(),
        }

    return results, joins

def audit_transactions():
    txn_files = sorted(glob.glob(os.path.join(DATA_DIR, "transactions", "batch-*", "*.parquet")))
    txn_add_files = sorted(glob.glob(os.path.join(DATA_DIR, "transactions_additional", "batch-*", "*.parquet")))
    
    res = {
        "txn_files_count": len(txn_files),
        "txn_add_files_count": len(txn_add_files),
    }
    
    # Sample first, middle, and last transaction parts to inspect ranges and distributions
    sample_files = [txn_files[0], txn_files[len(txn_files)//2], txn_files[-1]] if txn_files else []
    sample_stats = []
    
    min_ts = None
    max_ts = None
    channels = set()
    sample_counterparties = set()
    sample_accounts = set()
    negative_amounts = 0
    zero_amounts = 0
    total_sampled_rows = 0
    
    for f in sample_files:
        df = pd.read_parquet(f)
        total_sampled_rows += len(df)
        df["ts"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
        f_min = df["ts"].min()
        f_max = df["ts"].max()
        if min_ts is None or f_min < min_ts: min_ts = f_min
        if max_ts is None or f_max > max_ts: max_ts = f_max
        channels.update(df["channel"].dropna().unique().tolist())
        sample_counterparties.update(df["counterparty_id"].dropna().unique().tolist()[:5000])
        sample_accounts.update(df["account_id"].dropna().unique().tolist())
        negative_amounts += int((df["amount"] < 0).sum())
        zero_amounts += int((df["amount"] == 0).sum())
        sample_stats.append({
            "file": os.path.basename(f),
            "rows": len(df),
            "min_ts": str(f_min),
            "max_ts": str(f_max),
            "min_amount": float(df["amount"].min()),
            "max_amount": float(df["amount"].max()),
            "median_amount": float(df["amount"].median()),
        })
        
    res["sample_files_inspected"] = sample_stats
    res["approx_min_timestamp"] = str(min_ts)
    res["approx_max_timestamp"] = str(max_ts)
    res["channels_found_sample"] = sorted(list(channels))
    res["sample_negative_amounts_pct"] = round(negative_amounts / max(1, total_sampled_rows) * 100, 3)
    res["sample_zero_amounts_pct"] = round(zero_amounts / max(1, total_sampled_rows) * 100, 3)
    
    # Check counterparty vs account overlap!
    acc_path = os.path.join(DATA_DIR, "accounts.parquet")
    if os.path.exists(acc_path):
        acc_df = pd.read_parquet(acc_path, columns=["account_id"])
        known_account_ids = set(acc_df["account_id"])
        res["sample_counterparty_in_accounts_overlap"] = len(sample_counterparties.intersection(known_account_ids))
        res["sample_counterparties_total_tested"] = len(sample_counterparties)
        res["counterparty_id_sample"] = list(sample_counterparties)[:10]
        res["account_id_sample"] = list(known_account_ids)[:10]
        
    return res

def audit_models():
    model_files = glob.glob(os.path.join(MODELS_DIR, "*"))
    res = {}
    for mf in sorted(model_files):
        fname = os.path.basename(mf)
        size_kb = round(os.path.getsize(mf) / 1024, 2)
        item_info = {"size_kb": size_kb}
        try:
            obj = joblib.load(mf)
            item_info["type"] = type(obj).__name__
            if isinstance(obj, list):
                item_info["length"] = len(obj)
                if len(obj) > 0:
                    item_info["element_type"] = type(obj[0]).__name__
                    if hasattr(obj[0], "n_features_"):
                        item_info["n_features"] = obj[0].n_features_
                    elif hasattr(obj[0], "n_features_in_"):
                        item_info["n_features"] = obj[0].n_features_in_
            elif isinstance(obj, dict):
                item_info["keys"] = list(obj.keys())
            elif isinstance(obj, (int, float, str)):
                item_info["value"] = obj
            elif hasattr(obj, "shape"):
                item_info["shape"] = obj.shape
        except Exception as e:
            item_info["load_error"] = str(e)
        res[fname] = item_info
    return res

if __name__ == "__main__":
    t_res, joins = audit_tables()
    txn_res = audit_transactions()
    models_res = audit_models()
    
    full_audit = {
        "tables": t_res,
        "joins": joins,
        "transactions": txn_res,
        "models": models_res,
    }
    
    os.makedirs("docs", exist_ok=True)
    with open("docs/audit_raw_summary.json", "w") as f:
        json.dump(full_audit, f, indent=2)
    print("AUDIT_COMPLETED_SUCCESSFULLY")
