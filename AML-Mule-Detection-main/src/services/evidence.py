"""
src/services/evidence.py
Evidence generation engine translating empirical transactions into structured AML indicators.
"""
from typing import List, Optional
import pandas as pd
import numpy as np

from src.core.config import settings
from src.core.risk_policy import risk_policy
from src.data.store import account_store
from src.data.transactions import transaction_reader
from src.schemas.evidence import EvidenceReport, InvestigativeIndicator


class EvidenceService:
    """Translates empirical behavioral records into verifiable AML indicators."""

    def generate_evidence_report(self, account_id: str) -> EvidenceReport:
        """Generate structured evidence report with rule provenance and limitations."""
        rec = account_store.get_account_record(account_id)
        txns = transaction_reader.get_account_transactions(account_id, limit=settings.max_transactions_limit)

        indicators: List[InvestigativeIndicator] = []
        rules = risk_policy.rules

        # Rule 1: Structuring Indicator
        struct_cfg = rules.get("structuring", {})
        if struct_cfg.get("enabled", True) and not txns.empty:
            min_amt = float(struct_cfg.get("min_amount", 45000.0))
            max_amt = float(struct_cfg.get("max_amount", 50000.0))
            ratio_th = float(struct_cfg.get("ratio_threshold", 0.20))

            amounts = txns["amount"].abs().values
            in_band = (amounts >= min_amt) & (amounts <= max_amt)
            struct_count = int(in_band.sum())
            struct_ratio = float(struct_count / len(amounts)) if len(amounts) > 0 else 0.0

            if struct_ratio >= ratio_th or struct_count >= 3:
                indicators.append(InvestigativeIndicator(
                    indicator_id="STRUCT-01",
                    name="structuring_like_pattern",
                    typology="Structuring",
                    severity="HIGH" if struct_ratio > 0.4 else "MEDIUM",
                    observed_value={"count": struct_count, "ratio": round(struct_ratio, 3)},
                    threshold_value={"min_amount": min_amt, "max_amount": max_amt, "threshold_ratio": ratio_th},
                    aggregation_window="Account Transaction History",
                    rule_version="1.0.0",
                    provenance="transactions.amount (count of transactions in [45k, 50k] band)",
                    limitations="Represents behavioral clustering below reporting ceilings; does not prove criminal intent."
                ))

        # Rule 2: Rapid Pass-Through Indicator
        rpt_cfg = rules.get("rapid_pass_through", {})
        if rpt_cfg.get("enabled", True) and not txns.empty and len(txns) >= 4:
            total_credits = float(txns[txns["txn_type"] == "C"]["amount"].sum())
            total_debits = float(txns[txns["txn_type"] == "D"]["amount"].sum())
            drain_ratio = float(abs(total_debits) / total_credits) if total_credits > 0 else 0.0
            avg_bal = float(rec.get("avg_balance", 0.0)) if rec.get("avg_balance") is not None else 0.0

            if drain_ratio >= 0.75 and avg_bal < 1000:
                indicators.append(InvestigativeIndicator(
                    indicator_id="PASSTHRU-02",
                    name="rapid_pass_through_indicator",
                    typology="Pass-Through",
                    severity="HIGH",
                    observed_value={"credit_volume": round(total_credits, 2), "debit_volume": round(total_debits, 2), "drain_ratio": round(drain_ratio, 3)},
                    threshold_value={"drain_ratio_min": 0.75, "residual_balance_max": 1000.0},
                    aggregation_window="All Observable Transactions",
                    rule_version="1.0.0",
                    provenance="transactions.amount (credit vs debit balance drain)",
                    limitations="High transit volume with minimal balance retention may also occur in small merchant accounts."
                ))

        # Rule 3: Dormancy Burst Indicator
        burst_cfg = rules.get("dormancy_burst", {})
        if burst_cfg.get("enabled", True) and not txns.empty and len(txns) >= 2:
            txns_sorted = txns.sort_values(by="ts")
            ts = txns_sorted["ts"]
            gaps = (ts.diff().dt.days).dropna()
            max_inactivity_days = int(gaps.max()) if not gaps.empty else 0

            if max_inactivity_days >= 90:
                indicators.append(InvestigativeIndicator(
                    indicator_id="BURST-03",
                    name="dormancy_burst_indicator",
                    typology="Dormant Burst",
                    severity="HIGH" if max_inactivity_days > 180 else "MEDIUM",
                    observed_value={"max_inactivity_gap_days": max_inactivity_days, "post_dormancy_txns": len(txns)},
                    threshold_value={"dormancy_days_threshold": 90},
                    aggregation_window="Transaction Inter-arrival Times",
                    rule_version="1.0.0",
                    provenance="transactions.transaction_timestamp (inter-arrival date diff)",
                    limitations="Inactivity followed by transactions can reflect seasonal work or dormant reactivation."
                ))

        # Rule 4: Profile Scheme Risk
        if rec.get("scheme_code") == "PMJDY" and float(rec.get("avg_balance", 0.0)) < 500:
            indicators.append(InvestigativeIndicator(
                indicator_id="PROFILE-04",
                name="pmjdy_low_balance_transit",
                typology="Vulnerable Account Transit",
                severity="MEDIUM",
                observed_value={"scheme": "PMJDY", "avg_balance": round(float(rec.get("avg_balance", 0.0)), 2)},
                threshold_value={"scheme": "PMJDY", "balance_ceiling": 500.0},
                aggregation_window="Account Baseline Profile",
                rule_version="1.0.0",
                provenance="accounts-additional.scheme_code, accounts.avg_balance",
                limitations="Low average balances are expected in PMJDY accounts; indicator only flags transit vulnerability."
            ))

        # Primary Typology Summary
        primary_typology = indicators[0].typology if indicators else "No Elevated Risk Indicators"

        return EvidenceReport(
            account_id=account_id,
            total_indicators_flagged=len(indicators),
            primary_typology=primary_typology,
            indicators=indicators,
            is_model_explanation_only=False
        )


evidence_service = EvidenceService()
