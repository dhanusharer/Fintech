"""
src/schemas/evidence.py
Pydantic contracts for Investigative Indicators and Evidence Reports.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class InvestigativeIndicator(BaseModel):
    """A structured, verifiable investigative AML indicator."""
    indicator_id: str = Field(description="Unique rule code (e.g. STRUCT-01)")
    name: str = Field(description="Human-readable rule name")
    typology: str = Field(description="AML Typology: Structuring, Pass-Through, Dormancy, Network")
    severity: str = Field(description="HIGH, MEDIUM, LOW, INFO")
    observed_value: Any = Field(description="Observed empirical metric in account history")
    threshold_value: Any = Field(description="Threshold or comparison baseline configured in policy")
    aggregation_window: str = Field(description="Time window used for calculation")
    rule_version: str = Field(description="Version of the indicator rule")
    provenance: str = Field(description="Source tables and fields used in computation")
    limitations: str = Field(description="Known limitations or caveats for this indicator")


class EvidenceReport(BaseModel):
    """Complete evidence package for an account case review."""
    account_id: str = Field(description="Unique account identifier")
    total_indicators_flagged: int = Field(description="Count of triggered investigative indicators")
    primary_typology: Optional[str] = Field(default=None, description="Dominant AML pattern observed")
    indicators: List[InvestigativeIndicator] = Field(
        default_factory=list,
        description="Detailed list of triggered investigative indicators"
    )
    is_model_explanation_only: bool = Field(
        default=False,
        description="Always false; indicators represent observed evidence, not model attribution"
    )
