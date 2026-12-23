"""
src/research_engine/feature_engineering/mod_l_account_customer.py
Module L (~35 features): Account, Product & JPMorgan-Inspired Relationship Confidence Features.
Strictly omits post-outcome freeze fields and demographic PII (gender, name, dob, phone, address, nri_flag).
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from src.research_engine.config import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    CUSTOMERS_PATH,
    LINKAGE_PATH,
    OBSERVATION_CUTOFF_ISO,
    PRODUCT_DETAILS_PATH,
)
from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_l(cutoff_df: pd.DataFrame, account_filter_ids: Optional[set] = None) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    accts = pd.read_parquet(ACCOUNTS_PATH)
    accts_add = pd.read_parquet(ACCOUNTS_ADD_PATH)
    linkage = pd.read_parquet(LINKAGE_PATH)
    cust = pd.read_parquet(CUSTOMERS_PATH)
    prod = pd.read_parquet(PRODUCT_DETAILS_PATH)

    df = accts.merge(accts_add, on="account_id", how="left")
    df = df.merge(linkage, on="account_id", how="left")
    df = df.merge(cust, on="customer_id", how="left")
    df = df.merge(prod, on="customer_id", how="left")
    df = df.merge(cutoff_df[["account_id", "protocol_a_cutoff", "protocol_b_cutoff"]], on="account_id", how="left")

    # Compute account age relative to cutoff date (strictly valid without freeze leakage)
    cut_dt = pd.to_datetime(df["protocol_a_cutoff"].fillna(OBSERVATION_CUTOFF_ISO).str.replace("Z", "", regex=False), errors="coerce")
    open_dt = pd.to_datetime(df["account_opening_date"], errors="coerce")
    rel_dt = pd.to_datetime(df["relationship_start_date"], errors="coerce")
    kyc_dt = pd.to_datetime(df["last_kyc_date"], errors="coerce")
    mob_dt = pd.to_datetime(df["last_mobile_update_date"], errors="coerce")

    out = pd.DataFrame({"account_id": df["account_id"]})
    out["ml_account_age_days"] = ((cut_dt - open_dt).dt.total_seconds() / 86400.0).clip(lower=0.0).fillna(0.0)
    out["ml_cust_rel_days"] = ((cut_dt - rel_dt).dt.total_seconds() / 86400.0).clip(lower=0.0).fillna(0.0)
    out["ml_kyc_age_days"] = ((cut_dt - kyc_dt).dt.total_seconds() / 86400.0).clip(lower=0.0).fillna(9999.0)
    out["ml_mobile_upd_age_days"] = ((cut_dt - mob_dt).dt.total_seconds() / 86400.0).clip(lower=0.0).fillna(9999.0)
    out["ml_acct_to_cust_age_ratio"] = out["ml_account_age_days"] / np.maximum(out["ml_cust_rel_days"], 1.0)
    out["ml_is_new_acct_180d"] = (out["ml_account_age_days"] <= 180.0).astype(np.float32)
    out["ml_is_new_acct_365d"] = (out["ml_account_age_days"] <= 365.0).astype(np.float32)
    out["ml_recent_mobile_upd_90d"] = (out["ml_mobile_upd_age_days"] <= 90.0).astype(np.float32)
    out["ml_stale_kyc_730d"] = (out["ml_kyc_age_days"] > 730.0).astype(np.float32)

    out["ml_avg_balance"] = pd.to_numeric(df["avg_balance"], errors="coerce").fillna(0.0)
    out["ml_monthly_avg_bal"] = pd.to_numeric(df["monthly_avg_balance"], errors="coerce").fillna(0.0)
    out["ml_quarterly_avg_bal"] = pd.to_numeric(df["quarterly_avg_balance"], errors="coerce").fillna(0.0)
    out["ml_daily_avg_bal"] = pd.to_numeric(df["daily_avg_balance"], errors="coerce").fillna(0.0)
    out["ml_bal_month_to_quarter_ratio"] = out["ml_monthly_avg_bal"] / np.maximum(np.abs(out["ml_quarterly_avg_bal"]) + 1.0, 1.0)
    out["ml_bal_daily_to_avg_ratio"] = out["ml_daily_avg_bal"] / np.maximum(np.abs(out["ml_avg_balance"]) + 1.0, 1.0)

    def _yn(s: pd.Series) -> np.ndarray:
        return s.astype(str).str.upper().isin(["Y", "YES", "1", "TRUE"]).astype(np.float32).to_numpy()

    out["ml_kyc_compliant_flag"] = _yn(df["kyc_compliant"])
    out["ml_nomination_flag"] = _yn(df["nomination_flag"])
    out["ml_cheque_allowed_flag"] = _yn(df["cheque_allowed"])
    out["ml_cheque_availed_flag"] = _yn(df["cheque_availed"])
    out["ml_num_chequebooks"] = pd.to_numeric(df["num_chequebooks"], errors="coerce").fillna(0.0)
    out["ml_rural_branch_flag"] = _yn(df["rural_branch"])

    # KYC docs & digital channel confidence indicators
    doc_sum = _yn(df["pan_available"]) + _yn(df["aadhaar_available"]) + _yn(df["passport_available"])
    dig_sum = (
        _yn(df["mobile_banking_flag"])
        + _yn(df["internet_banking_flag"])
        + _yn(df["atm_card_flag"])
        + _yn(df["demat_flag"])
        + _yn(df["credit_card_flag"])
        + _yn(df["fastag_flag"])
    )
    out["ml_jpm_doc_completeness_cnt"] = doc_sum
    out["ml_jpm_digital_product_cnt"] = dig_sum
    out["ml_mobile_banking_flag"] = _yn(df["mobile_banking_flag"])
    out["ml_internet_banking_flag"] = _yn(df["internet_banking_flag"])

    # PIN geographic consistency
    out["ml_pin_branch_vs_cust_mismatch"] = (
        df["branch_pin"].astype(str).fillna("") != df["customer_pin"].astype(str).fillna("")
    ).astype(np.float32)
    out["ml_pin_cust_vs_perm_mismatch"] = (
        df["customer_pin"].astype(str).fillna("") != df["permanent_pin"].astype(str).fillna("")
    ).astype(np.float32)

    # Product holdings & customer multi-account stats
    for c in ["loan_sum", "loan_count", "cc_sum", "od_sum", "ka_sum", "sa_sum", "sa_count"]:
        out[f"ml_prod_{c}"] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    cust_acct_cnt = df.groupby("customer_id")["account_id"].transform("count").fillna(1.0).astype(np.float32)
    cust_bal_mean = df.groupby("customer_id")["avg_balance"].transform("mean").fillna(0.0).astype(np.float32)
    out["ml_cust_account_count"] = cust_acct_cnt
    out["ml_bal_dev_from_cust_mean"] = (out["ml_avg_balance"] - cust_bal_mean).astype(np.float32)

    if account_filter_ids is not None:
        out = out[out["account_id"].isin(account_filter_ids)].reset_index(drop=True)

    specs = [
        FeatureSpec(
            feature_name=c,
            module="L_Account_Customer_Confidence",
            formula=f"Account/customer profile or confidence feature ({c})",
            description=f"Account age, KYC staleness, product holdings, or JPM confidence axis: {c}",
            input_columns="accounts,customers,product_details,customer_account_linkage",
            source_table="data/accounts+customers+product_details",
            behavioural_pattern="new_account_kyc_mobile_change_confidence",
        )
        for c in out.columns
        if c != "account_id"
    ]
    return out, specs
