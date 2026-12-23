"""
src/data/store.py
Optimized in-memory analytical account store with pre-sorted indices
and vectorized page retrieval for sub-5ms triage queries.
"""
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from src.core.config import settings
from src.core.exceptions import AccountNotFoundError, DatasetUnavailableError
from src.core.logging import logger
from src.schemas.account import AccountDossier, AccountSummary, BranchInfo, CustomerProfile


class AccountStore:
    """Fast indexed in-memory store for account dimensions and risk scores."""

    def __init__(self):
        self._dim_df: Optional[pd.DataFrame] = None
        self._pred_df: Optional[pd.DataFrame] = None
        self._joined_df: Optional[pd.DataFrame] = None
        self._id_index: Dict[str, int] = {}
        self._loaded: bool = False
        # Fast query cache: (query, risk_tier, status, split, page, page_size, sort_by, sort_desc) -> (items, total)
        self._query_cache: OrderedDict = OrderedDict()
        self._max_cache_size: int = 128

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def total_accounts(self) -> int:
        return len(self._joined_df) if self._joined_df is not None else 0

    def load(self) -> None:
        """Load serving parquets into indexed, pre-sorted memory."""
        dim_path = settings.serving_dir / "account_dimension.parquet"
        pred_path = settings.serving_dir / "account_predictions.parquet"

        if not dim_path.exists() or not pred_path.exists():
            raise DatasetUnavailableError(
                f"Serving data parquets not found in {settings.serving_dir}. "
                "Run `python pipelines/build_serving_data.py` first."
            )

        logger.info(f"Loading analytical account store from {settings.serving_dir}...")
        dim = pd.read_parquet(dim_path)
        pred = pd.read_parquet(pred_path)

        # Merge dimension and prediction records
        joined = dim.merge(
            pred[["account_id", "model_score", "calibrated_probability", "risk_tier", "top_indicator", "model_version", "policy_version", "scored_at"]],
            on="account_id",
            how="left"
        )

        # Pre-sort by model_score descending by default for instant top-risk triage
        joined = joined.sort_values(by="model_score", ascending=False).reset_index(drop=True)

        self._joined_df = joined
        self._id_index = {acct_id: idx for idx, acct_id in enumerate(joined["account_id"].values)}
        self._query_cache.clear()
        self._loaded = True
        logger.info(f"AccountStore ready with {len(self._joined_df):,} accounts indexed and pre-sorted.")

    def has_account(self, account_id: str) -> bool:
        """Check in O(1) time whether an account exists in the master serving index."""
        if not self._loaded:
            self.load()
        return account_id in self._id_index

    def get_account_record(self, account_id: str) -> Dict[str, Any]:
        """Fetch raw dictionary record for an account ID in < 1ms."""
        if not self._loaded:
            self.load()

        idx = self._id_index.get(account_id)
        if idx is None:
            raise AccountNotFoundError(f"Account ID '{account_id}' was not found in serving data.")

        return self._joined_df.iloc[idx].to_dict()

    def get_account_dossier(self, account_id: str) -> AccountDossier:
        """Assemble structured AccountDossier with PII masking."""
        rec = self.get_account_record(account_id)

        customer = CustomerProfile(
            customer_id=str(rec.get("customer_id", "")),
            customer_age=float(rec.get("customer_age", 0.0)) if pd.notnull(rec.get("customer_age")) else None,
            relationship_years=float(rec.get("relationship_years", 0.0)) if pd.notnull(rec.get("relationship_years")) else None,
            masked_name=str(rec.get("masked_name", "Unknown")),
            gender=str(rec.get("gender", "")) if pd.notnull(rec.get("gender")) else None,
            masked_phone=str(rec.get("masked_phone", "")),
            masked_address=str(rec.get("masked_address", "")),
            pan_available=bool(rec.get("pan_available_bool", False)),
            aadhaar_available=bool(rec.get("aadhaar_available_bool", False)),
            digital_footprint_score=int(rec.get("digital_footprint_score", 0)),
        )

        branch = BranchInfo(
            branch_code=int(rec.get("branch_code", 0)),
            branch_city=str(rec.get("branch_city", "")) if pd.notnull(rec.get("branch_city")) else None,
            branch_state=str(rec.get("branch_state", "")) if pd.notnull(rec.get("branch_state")) else None,
            branch_type=str(rec.get("branch_type", "")) if pd.notnull(rec.get("branch_type")) else None,
            branch_turnover=float(rec.get("branch_turnover", 0.0)) if pd.notnull(rec.get("branch_turnover")) else None,
        )

        return AccountDossier(
            account_id=str(rec.get("account_id")),
            account_status=str(rec.get("account_status", "active")),
            product_family=str(rec.get("product_family", "S")),
            product_code=int(rec.get("product_code", 0)),
            scheme_code=str(rec.get("scheme_code", "")) if pd.notnull(rec.get("scheme_code")) else None,
            account_opening_date=str(rec.get("account_opening_date", "")) if pd.notnull(rec.get("account_opening_date")) else None,
            account_age_days=int(rec.get("account_age_days", 0)) if pd.notnull(rec.get("account_age_days")) else None,
            kyc_compliant=bool(rec.get("kyc_compliant_bool", True)),
            last_kyc_date=str(rec.get("last_kyc_date", "")) if pd.notnull(rec.get("last_kyc_date")) else None,
            last_mobile_update_date=str(rec.get("last_mobile_update_date", "")) if pd.notnull(rec.get("last_mobile_update_date")) else None,
            days_since_mobile_update=int(rec.get("days_since_mobile_update", 9999)) if pd.notnull(rec.get("days_since_mobile_update")) else None,
            freeze_date=str(rec.get("freeze_date", "")) if pd.notnull(rec.get("freeze_date")) else None,
            unfreeze_date=str(rec.get("unfreeze_date", "")) if pd.notnull(rec.get("unfreeze_date")) else None,
            avg_balance=float(rec.get("avg_balance", 0.0)) if pd.notnull(rec.get("avg_balance")) else 0.0,
            monthly_avg_balance=float(rec.get("monthly_avg_balance", 0.0)) if pd.notnull(rec.get("monthly_avg_balance")) else None,
            customer=customer,
            branch=branch
        )

    def search_accounts(
        self,
        query: Optional[str] = None,
        risk_tier: Optional[str] = None,
        account_status: Optional[str] = None,
        split: Optional[str] = None,
        page: int = 1,
        page_size: int = 25,
        sort_by: str = "risk_score",
        sort_desc: bool = True
    ) -> Tuple[List[AccountSummary], int]:
        """Query and paginate accounts with sorting and vectorized record conversion."""
        if not self._loaded:
            self.load()

        cache_key = (query, risk_tier, account_status, split, page, page_size, sort_by, sort_desc)
        if cache_key in self._query_cache:
            # Move to end (LRU)
            self._query_cache.move_to_end(cache_key)
            return self._query_cache[cache_key]

        df = self._joined_df

        # Filter: query (account_id prefix/match)
        if query:
            q_clean = query.strip().upper()
            df = df[df["account_id"].str.contains(q_clean, na=False)]

        # Filter: risk tier
        if risk_tier:
            df = df[df["risk_tier"] == risk_tier.upper()]

        # Filter: account status
        if account_status:
            df = df[df["account_status"] == account_status.lower()]

        # Filter: split
        if split:
            df = df[df["split"] == split.lower()]

        total_matching = len(df)

        # Sort only if not default pre-sorted configuration
        is_default_sort = (sort_by in ("risk_score", "score", "model_score") and sort_desc is True)
        if not is_default_sort:
            col = "model_score" if sort_by in ("risk_score", "score") else sort_by
            if col in df.columns:
                df = df.sort_values(by=col, ascending=not sort_desc)

        # Paginate
        start = (page - 1) * page_size
        end = start + page_size
        page_df = df.iloc[start:end]

        # Vectorized dict conversion (significantly faster than iterrows)
        raw_records = page_df.to_dict(orient="records")
        items = [
            AccountSummary(
                account_id=str(r["account_id"]),
                account_status=str(r["account_status"]),
                product_family=str(r["product_family"]),
                scheme_code=str(r["scheme_code"]) if pd.notnull(r["scheme_code"]) else None,
                avg_balance=float(r["avg_balance"]) if pd.notnull(r["avg_balance"]) else 0.0,
                risk_score=float(r["model_score"]),
                risk_tier=str(r["risk_tier"]),
                top_indicator=str(r["top_indicator"]) if pd.notnull(r["top_indicator"]) else None,
                opening_date=str(r["account_opening_date"]) if pd.notnull(r["account_opening_date"]) else None,
            )
            for r in raw_records
        ]

        # Store in LRU cache
        if len(self._query_cache) >= self._max_cache_size:
            self._query_cache.popitem(last=False)
        self._query_cache[cache_key] = (items, total_matching)

        return items, total_matching


# Singleton instance
account_store = AccountStore()
