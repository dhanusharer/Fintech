"""
src/schemas/account.py
Pydantic contracts for Account and Customer entities with PII masking.
"""
from typing import Optional
from pydantic import BaseModel, Field


class CustomerProfile(BaseModel):
    """Customer profile details with compliance masking."""
    customer_id: str = Field(description="Unique customer identifier")
    customer_age: Optional[float] = Field(default=None, description="Derived customer age in years")
    relationship_years: Optional[float] = Field(default=None, description="Years since banking relationship started")
    masked_name: str = Field(description="Privacy-masked customer name")
    gender: Optional[str] = Field(default=None, description="Customer gender (M/F)")
    masked_phone: str = Field(description="Masked contact phone number")
    masked_address: str = Field(description="Masked residential location")
    pan_available: bool = Field(default=False, description="PAN document on file")
    aadhaar_available: bool = Field(default=False, description="Aadhaar document on file")
    digital_footprint_score: int = Field(default=0, description="Count of digital channels registered")


class BranchInfo(BaseModel):
    """Branch details associated with the account."""
    branch_code: int = Field(description="Branch identifier code")
    branch_city: Optional[str] = Field(default=None, description="Branch city")
    branch_state: Optional[str] = Field(default=None, description="Branch state")
    branch_type: Optional[str] = Field(default=None, description="urban, semi-urban, rural")
    branch_turnover: Optional[float] = Field(default=None, description="Annual branch turnover metric")


class AccountSummary(BaseModel):
    """Compact summary of an account for triage queue listings."""
    account_id: str = Field(description="Unique account identifier (ACCT_######)")
    account_status: str = Field(description="Account status (active, frozen)")
    product_family: str = Field(description="Product family (S=Savings, K, O=Overdraft)")
    scheme_code: Optional[str] = Field(default=None, description="Government or retail scheme (PMJDY, REGULAR)")
    avg_balance: float = Field(description="Reported average ledger balance")
    risk_score: float = Field(description="Model predicted mule score (0.0 to 1.0)")
    risk_tier: str = Field(description="Assigned risk tier (CRITICAL, HIGH, MEDIUM, LOW)")
    top_indicator: Optional[str] = Field(default=None, description="Primary investigative indicator tag")
    opening_date: Optional[str] = Field(default=None, description="ISO account opening date")


class AccountDossier(BaseModel):
    """Full 360-degree account and customer dossier for case review."""
    account_id: str = Field(description="Unique account identifier")
    account_status: str = Field(description="active or frozen")
    product_family: str = Field(description="S, K, O")
    product_code: int = Field(description="Product classification code")
    scheme_code: Optional[str] = Field(default=None, description="Scheme code (PMJDY, APY, REGULAR)")
    account_opening_date: Optional[str] = Field(default=None, description="Opening date")
    account_age_days: Optional[int] = Field(default=None, description="Age of account in days")
    kyc_compliant: bool = Field(description="Whether account is KYC compliant")
    last_kyc_date: Optional[str] = Field(default=None, description="Date of last KYC review")
    last_mobile_update_date: Optional[str] = Field(default=None, description="Date of last mobile update")
    days_since_mobile_update: Optional[int] = Field(default=None, description="Days since contact number changed")
    freeze_date: Optional[str] = Field(default=None, description="Date frozen (if applicable)")
    unfreeze_date: Optional[str] = Field(default=None, description="Date unfrozen (if applicable)")
    avg_balance: float = Field(description="Average balance")
    monthly_avg_balance: Optional[float] = Field(default=None, description="Monthly average balance")
    customer: CustomerProfile = Field(description="Linked customer profile with masked PII")
    branch: BranchInfo = Field(description="Servicing branch metadata")
