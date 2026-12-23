"""
src/services/triage.py
Triage service for ranking, filtering, and managing investigator risk queues.
"""
from typing import Any, Dict, List, Optional, Tuple
from src.core.config import settings
from src.core.exceptions import AccountNotFoundError
from src.core.risk_policy import risk_policy
from src.data.store import account_store
from src.schemas.account import AccountDossier, AccountSummary
from src.schemas.common import PaginatedResponse
from src.schemas.risk import ExplanatoryFactor, RiskAssessment


class TriageService:
    """Business logic for investigator risk queue management."""

    def get_triage_queue(
        self,
        query: Optional[str] = None,
        risk_tier: Optional[str] = None,
        account_status: Optional[str] = None,
        split: Optional[str] = None,
        page: int = 1,
        page_size: int = 25,
        sort_by: str = "risk_score",
        sort_desc: bool = True
    ) -> PaginatedResponse[AccountSummary]:
        """Fetch paginated, filtered account triage summaries."""
        page_size = min(max(1, page_size), settings.max_page_size)
        items, total = account_store.search_accounts(
            query=query,
            risk_tier=risk_tier,
            account_status=account_status,
            split=split,
            page=page,
            page_size=page_size,
            sort_by=sort_by,
            sort_desc=sort_desc
        )
        total_pages = max(1, (total + page_size - 1) // page_size)

        return PaginatedResponse[AccountSummary](
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages
        )

    def get_account_dossier(self, account_id: str) -> AccountDossier:
        """Fetch full account dossier."""
        return account_store.get_account_dossier(account_id)

    def get_risk_assessment(self, account_id: str) -> RiskAssessment:
        """Fetch detailed risk assessment and explanatory factors."""
        rec = account_store.get_account_record(account_id)
        score = float(rec.get("model_score", 0.0))
        tier = risk_policy.evaluate_tier(score)

        factors = []
        # Check behavioral factors
        scheme = str(rec.get("scheme_code", ""))
        avg_bal = float(rec.get("avg_balance", 0.0)) if rec.get("avg_balance") is not None else 0.0
        days_mobile = int(rec.get("days_since_mobile_update", 9999))
        days_kyc = int(rec.get("days_since_kyc", 9999))
        status = str(rec.get("account_status", "active"))

        if scheme == "PMJDY":
            factors.append(ExplanatoryFactor(
                factor_name="scheme_pmjdy",
                category="Profile Vulnerability",
                observed_value=1.0,
                impact_direction="ELEVATED",
                summary="Account opened under PMJDY (Jan Dhan) financial inclusion scheme"
            ))

        if abs(avg_bal) < 500:
            factors.append(ExplanatoryFactor(
                factor_name="near_zero_balance_float",
                category="Cash Float Pattern",
                observed_value=round(avg_bal, 2),
                impact_direction="HIGH_RISK" if score > 0.6 else "ELEVATED",
                summary="Account maintains minimal residual balance (< INR 500) between activity bursts"
            ))

        if days_mobile < 30:
            factors.append(ExplanatoryFactor(
                factor_name="recent_mobile_number_change",
                category="KYC & Contact",
                observed_value=float(days_mobile),
                impact_direction="HIGH_RISK",
                summary=f"Mobile contact number updated {days_mobile} days prior to observation cutoff"
            ))

        # Check digital footprint score (sparse history indicator)
        dig_score = rec.get("digital_footprint_score")
        if dig_score is not None and float(dig_score) == 0.0:
            factors.append(ExplanatoryFactor(
                factor_name="sparse_digital_footprint",
                category="Profile Vulnerability",
                observed_value=0.0,
                impact_direction="ELEVATED",
                summary="Customer has sparse digital banking footprint (minimal authenticated channel history)"
            ))

        # Check algorithmic top indicator (pre-cutoff behavioral pattern)
        top_ind = rec.get("top_indicator")
        if top_ind and isinstance(top_ind, str) and top_ind.strip():
            if "mobile" not in top_ind.lower() or days_mobile >= 30:
                factors.append(ExplanatoryFactor(
                    factor_name="behavioral_anomaly_indicator",
                    category="Behavioral Typology",
                    observed_value=1.0,
                    impact_direction="HIGH_RISK",
                    summary=f"Algorithmic typology flagged: {top_ind.strip()}"
                ))

        if days_kyc > 365:
            factors.append(ExplanatoryFactor(
                factor_name="kyc_verification_staleness",
                category="Compliance",
                observed_value=float(days_kyc),
                impact_direction="ELEVATED",
                summary=f"KYC document verification is {days_kyc} days stale"
            ))

        return RiskAssessment(
            account_id=account_id,
            model_score=score,
            calibrated_probability=None,
            risk_tier=tier,
            model_version=str(rec.get("model_version", settings.model_version)),
            policy_version=risk_policy.version,
            scored_at=str(rec.get("scored_at", "")),
            top_factors=factors
        )


triage_service = TriageService()
