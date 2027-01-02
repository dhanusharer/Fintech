"""
src/data/transactions.py
Streaming PyArrow transaction reader with partition projection, filter pushdown,
and bounded in-memory LRU caching for individual account investigations.
Preserves original signed amounts while computing explicit debit/credit flows.
"""
from collections import OrderedDict
from glob import glob
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
import pyarrow.dataset as ds
import pandas as pd
import numpy as np

from src.core.config import settings
from src.core.exceptions import TransactionQueryError
from src.core.logging import logger


def classify_negative_transaction(txn_type: str, channel: str, mnemonic_code: Optional[str] = None) -> str:
    """
    Classify negative transaction amounts based on empirical banking semantics:
    1. CONFIRMED_REVERSAL_REFUND: Reversals via payment switches (UPI, IMPS, POS, ATM).
    2. CONFIRMED_ADJUSTMENT_CLAWBACK: Administrative clawbacks, charges, branch adjustments.
    3. NEGATIVE_POSTING_UNCERTAIN_SEMANTICS: Generic signed postings adjusting balance algebraically.
    """
    reversal_channels = {"UPC", "UPD", "IPM", "END", "RCD", "ATW", "NWD"}
    adjustment_channels = {"CHQ", "NTD", "FTD", "STD", "MAC", "MCR", "CSD", "PCA", "IFC", "IFD"}

    if channel in reversal_channels or (mnemonic_code and "REV" in mnemonic_code):
        return "CONFIRMED_REVERSAL_REFUND"
    elif channel in adjustment_channels or (mnemonic_code and "ADJ" in mnemonic_code):
        return "CONFIRMED_ADJUSTMENT_CLAWBACK"
    return "NEGATIVE_POSTING_UNCERTAIN_SEMANTICS"


class TransactionReader:
    """Streams and extracts transaction slices with bounded LRU caching."""

    def __init__(self, max_cache_size: int = 256):
        self._dataset: Optional[ds.Dataset] = None
        self._initialized: bool = False
        self._lock: threading.RLock = threading.RLock()
        # LRU cache: (account_id, limit, start_date, end_date) -> pd.DataFrame
        self._cache: OrderedDict = OrderedDict()
        self._max_cache_size = max_cache_size

    def _ensure_dataset(self) -> ds.Dataset:
        """Lazily initialize PyArrow multi-file dataset with thread-safe double-checked locking."""
        if self._dataset is None:
            with self._lock:
                if self._dataset is None:
                    txn_pattern = str(settings.data_dir / "transactions" / "batch-*" / "*.parquet")
                    files = sorted(glob(txn_pattern))
                    if not files:
                        raise TransactionQueryError(f"No transaction partition files found matching {txn_pattern}")

                    logger.info(f"Initializing PyArrow transaction dataset across {len(files)} partitions...")
                    self._dataset = ds.dataset(files, format="parquet")
                    self._initialized = True
        return self._dataset

    def get_account_transactions(
        self,
        account_id: str,
        limit: int = 1000,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Extract bounded transaction sequence for a target account.
        Uses PyArrow filter pushdown (account_id == target) and checks LRU cache.
        Preserves original signed amounts (negative values indicate reversals/adjustments).
        """
        cache_key = (account_id, limit, start_date, end_date)
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key].copy()

        try:
            dataset = self._ensure_dataset()

            # Build pushdown filter expression
            expr = ds.field("account_id") == account_id
            if start_date:
                expr = expr & (ds.field("transaction_timestamp") >= start_date)
            if end_date:
                expr = expr & (ds.field("transaction_timestamp") <= end_date)

            # Project only necessary columns
            columns = [
                "transaction_id", "account_id", "transaction_timestamp",
                "mcc_code", "channel", "amount", "txn_type", "counterparty_id"
            ]

            # Execute filtered scan
            table = dataset.to_table(filter=expr, columns=columns)
            df = table.to_pandas()

            if df.empty:
                return df

            # Parse and sort chronologically
            df["ts"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
            df = df.sort_values(by="ts", ascending=True)

            if len(df) > limit:
                df = df.iloc[-limit:]  # retain most recent transactions up to limit

            # Update bounded LRU cache
            with self._lock:
                if len(self._cache) >= self._max_cache_size:
                    self._cache.popitem(last=False)
                self._cache[cache_key] = df.copy()

            return df

        except Exception as e:
            logger.error(f"Failed to query transactions for {account_id}: {e}")
            raise TransactionQueryError(f"Transaction retrieval failed for account {account_id}: {e}")

    def get_account_counterparties(
        self,
        account_id: str,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Summarize interactions between the target account and its counterparties.
        Returns aggregated degree, volumes, and direction.
        """
        df = self.get_account_transactions(account_id, limit=settings.max_transactions_limit)
        if df.empty:
            return []

        # Group by counterparty_id and txn_type
        cp_records = []
        for cp_id, group in df.groupby("counterparty_id"):
            # Gross and signed volumes
            # Credits: inflows; Debits: outflows
            credits = group[group["txn_type"] == "C"]["amount"].abs().sum()
            debits = group[group["txn_type"] == "D"]["amount"].abs().sum()
            txn_count = len(group)
            top_channel = group["channel"].mode()[0] if not group["channel"].empty else "UPI"

            cp_records.append({
                "counterparty_id": str(cp_id),
                "transaction_count": int(txn_count),
                "inflow_amount": round(float(credits), 2),
                "outflow_amount": round(float(debits), 2),
                "net_amount": round(float(credits - debits), 2),
                "total_volume": round(float(credits + debits), 2),
                "primary_channel": str(top_channel),
                "first_seen": str(group["ts"].min()),
                "last_seen": str(group["ts"].max()),
            })

        # Sort by total volume descending
        cp_records.sort(key=lambda x: x["total_volume"], reverse=True)
        return cp_records[:limit]


transaction_reader = TransactionReader()
