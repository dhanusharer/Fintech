"""
src/services/verification.py
Deterministic rule engine mapping identifiable data gaps and unobservable attributes
to concrete, traceable verification actions.
"""
from typing import List, Dict, Any, Set
from src.core.exceptions import AccountNotFoundError
from src.data.store import account_store
from src.data.transactions import transaction_reader
from src.schemas.verification import (
    VerificationAction,
    VerificationActionType,
    VerificationPriority,
    VerificationRecommendationResponse,
)


class VerificationService:
    """Evaluates data gaps and generates deterministic, rule-based verification recommendations."""

    def get_verification_recommendations(self, account_id: str) -> VerificationRecommendationResponse:
        rec = account_store.get_account_record(account_id)
        if rec is None:
            raise AccountNotFoundError(f"Account '{account_id}' was not found in serving records.")

        cp_records = transaction_reader.get_account_counterparties(account_id, limit=50)

        raw_actions: List[VerificationAction] = []

        # -------------------------------------------------------------
        # Rule 1: Unresolved Account Endpoints Gap (ACT-UNRESOLVED-01)
        # -------------------------------------------------------------
        unresolved_cps = [
            c["counterparty_id"] for c in cp_records
            if c["counterparty_id"].startswith("ACCT_") and not account_store.has_account(c["counterparty_id"])
        ]
        if unresolved_cps:
            raw_actions.append(VerificationAction(
                action_id="ACT-UNRESOLVED-01",
                recommendation_title="Query Core Banking System (CBS) Master Ledger for Unresolved Account Endpoints",
                action_type=VerificationActionType.CORE_BANKING_LOOKUP,
                priority=VerificationPriority.HIGH,
                priority_rationale="Unmapped internal account-formatted endpoints prevent establishing whether funds remained within the bank.",
                trigger_gap=f"Account interacts with {len(unresolved_cps)} account-formatted (ACCT_*) counterparties absent from the serving accounts table.",
                triggering_evidence_ids=["GAP_UNRESOLVED_ACCOUNT_ENDPOINTS"],
                missing_information="Counterparty account master status (closed, dormant, external-branch, or typo).",
                required_source="CBS Master Account Ledger / Clearing Operations System",
                owner_role="Core Banking Operations Officer",
                required_permissions="Level-1 CBS Customer Read Permission",
                expected_verification_outcome="Resolution of counterparty as valid internal account or classification as invalid.",
                supporting_ids=unresolved_cps[:5],
                rationale="Resolves whether the counterparty is an internal account opened outside the extraction window, an off-us inter-bank account, or an invalid format.",
                limitations="Suggested manual lookup only; does NOT imply active live CBS API link or automatic freezing.",
                rule_version="1.0.0",
            ))

        # -------------------------------------------------------------
        # Rule 2: External Counterparty Downstream Unobservability (ACT-EXTERNAL-02)
        # -------------------------------------------------------------
        external_cps = [c["counterparty_id"] for c in cp_records if not c["counterparty_id"].startswith("ACCT_")]
        external_vol = sum(c["total_volume"] for c in cp_records if not c["counterparty_id"].startswith("ACCT_"))
        total_vol = sum(c["total_volume"] for c in cp_records)
        ext_share = (external_vol / total_vol * 100.0) if total_vol > 0 else 0.0

        if len(external_cps) >= 3 or ext_share > 30.0:
            raw_actions.append(VerificationAction(
                action_id="ACT-EXTERNAL-02",
                recommendation_title="Acknowledge Downstream Boundary & Check National Cybercrime 1930 / I4C Portal",
                action_type=VerificationActionType.INTER_BANK_COORDINATION,
                priority=VerificationPriority.MEDIUM,
                priority_rationale="Significant fund flow to external entities terminates visibility at the bank boundary.",
                trigger_gap=f"{ext_share:.1f}% of observed volume flows to/from domestic external endpoints (CP_*) lacking downstream ledger visibility.",
                triggering_evidence_ids=["UNKNOWN_EXTERNAL_DOWNSTREAM_FLOWS"],
                missing_information="Beneficiary identity and downstream hops at destination external bank.",
                required_source="National Cybercrime Reporting Portal (1930) / Indian Cybercrime Coordination Centre (I4C)",
                owner_role="Nodal Compliance Officer / Fraud Analyst",
                required_permissions="Authorized Law Enforcement / Nodal Officer Portal Credentials",
                expected_verification_outcome="Confirmation if external counterparty VPA/account has prior registered cybercrime liens.",
                supporting_ids=external_cps[:5],
                rationale="Cross-references external merchant and beneficiary identifiers against reported cybercrime mule beneficiary registries.",
                limitations="Discretionary investigative check; MULE-X cannot automatically access external bank records.",
                rule_version="1.0.0",
            ))

        # -------------------------------------------------------------
        # Rule 3: Recent Mobile Number Modification (ACT-MOBILE-03)
        # -------------------------------------------------------------
        days_mobile = rec.get("days_since_mobile_update")
        if days_mobile is not None and days_mobile <= 30:
            raw_actions.append(VerificationAction(
                action_id="ACT-MOBILE-03",
                recommendation_title="Audit Mobile Modification Channel & Biometric Authentication Log",
                action_type=VerificationActionType.CHANNEL_LOG_AUDIT,
                priority=VerificationPriority.HIGH,
                priority_rationale="Recent contact detail change immediately preceding transactional bursts is a primary indicator of mule recruitment or SIM takeover.",
                trigger_gap=f"Registered mobile phone number was updated {days_mobile} days prior to observation cutoff.",
                triggering_evidence_ids=["FACT_MOBILE_UPDATE_RECENCY"],
                missing_information="Channel of modification (branch biometric vs netbanking OTP) and device IP/IMEI telemetry.",
                required_source="Channel Delivery Server / Branch Biometric KYC Modification Log",
                owner_role="Branch Customer Service Manager",
                required_permissions="Branch Compliance and Audit Trail Access",
                expected_verification_outcome="Verification of customer-present physical biometric authorization or unverified remote modification.",
                supporting_ids=[account_id],
                rationale="Verifies whether contact modification was authenticated via physical branch visit or unverified remote request (SIM-swap mule indicator).",
                limitations="Suggested manual audit step; does NOT prove unauthorized account takeover or criminal intent; legitimate customers also update contact details during phone replacement.",
                rule_version="1.0.0",
            ))

        # -------------------------------------------------------------
        # Rule 4: Candidate Anomaly Burst Interval Review (ACT-BURST-04)
        # -------------------------------------------------------------
        from src.services.timeline import timeline_service
        timeline = timeline_service.get_account_timeline(account_id, frequency="daily")
        if timeline.candidate_window:
            w = timeline.candidate_window
            raw_actions.append(VerificationAction(
                action_id="ACT-BURST-04",
                recommendation_title="Conduct Transaction Narrative & Switch Remark Audit Across Candidate Burst Interval",
                action_type=VerificationActionType.TRANSACTION_JOURNAL_REVIEW,
                priority=VerificationPriority.MEDIUM,
                priority_rationale="Algorithmic burst detection highlights dense transit periods but cannot infer intent without transaction remarks.",
                trigger_gap=f"Algorithmically detected candidate transaction density burst window ({w.start_date.split('T')[0]} to {w.end_date.split('T')[0]}).",
                triggering_evidence_ids=["DERIVED_DORMANCY_BURST", "DERIVED_STRUCTURING_CLUSTER"],
                missing_information="Full transaction narration, UPI transaction note, and merchant category code (MCC) descriptions.",
                required_source="Core Banking Transaction Narrative Journal / UPI Switch Remarks",
                owner_role="L2 AML Senior Investigator",
                required_permissions="Detailed Payment Switch Log Inspection Authority",
                expected_verification_outcome="Clarification of commercial or personal remittance narratives during burst velocity.",
                supporting_ids=[f"window:{w.start_date.split('T')[0]}..{w.end_date.split('T')[0]}"],
                rationale="Reviews payment descriptions, merchant category codes (MCC), and customer remarks during burst turnover.",
                limitations="Inspection of transaction remarks is a diagnostic check; does NOT prove money laundering by itself.",
                rule_version="1.0.0",
            ))

        # -------------------------------------------------------------
        # Rule 5: KYC Remediation & Staleness Check (ACT-KYC-05)
        # -------------------------------------------------------------
        pan_avail = rec.get("pan_available_bool", False)
        aadhaar_avail = rec.get("aadhaar_available_bool", False)
        days_kyc = rec.get("days_since_kyc")

        if not pan_avail or not aadhaar_avail or (days_kyc is not None and days_kyc > 730):
            gap_desc = []
            if not pan_avail: gap_desc.append("PAN document unverified")
            if not aadhaar_avail: gap_desc.append("Aadhaar document unverified")
            if days_kyc and days_kyc > 730: gap_desc.append(f"KYC stale ({days_kyc} days since update)")

            raw_actions.append(VerificationAction(
                action_id="ACT-KYC-05",
                recommendation_title="Initiate Customer Re-KYC Verification & Central KYC (C-KYC) Registry Pull",
                action_type=VerificationActionType.KYC_RE_VERIFICATION,
                priority=VerificationPriority.LOW,
                priority_rationale="Documentation staleness is a regulatory compliance deficiency that increases operational vulnerability.",
                trigger_gap="; ".join(gap_desc),
                triggering_evidence_ids=["FACT_ACCOUNT_OPENING_SCHEME"],
                missing_information="Verified C-KYC Record ID and updated PAN/Aadhaar document verification proof.",
                required_source="Central KYC Records Registry (C-KYC) / National e-Governance Services Limited (NeSL)",
                owner_role="KYC Remediation & Operations Unit",
                required_permissions="C-KYC Search & Download Authorization",
                expected_verification_outcome="Remediation of missing KYC identity proof or initiation of regular re-KYC cycle.",
                supporting_ids=[account_id],
                rationale="Remediates missing identity documentation and determines whether customer identity matches reported account demographics.",
                limitations="Documentation non-compliance does NOT equate to money laundering participation.",
                rule_version="1.0.0",
            ))

        # -------------------------------------------------------------
        # Conflict Handling & Rule Precedence Sorting
        # -------------------------------------------------------------
        # 1. Deduplicate by action_id
        seen_action_ids: Set[str] = set()
        deduped_actions: List[VerificationAction] = []
        for a in raw_actions:
            if a.action_id not in seen_action_ids:
                seen_action_ids.add(a.action_id)
                deduped_actions.append(a)

        # 2. Rule Precedence: Sort HIGH priority first, then MEDIUM, then LOW
        priority_order = {
            VerificationPriority.HIGH: 0,
            VerificationPriority.MEDIUM: 1,
            VerificationPriority.LOW: 2,
        }
        sorted_actions = sorted(deduped_actions, key=lambda x: priority_order.get(x.priority, 99))

        return VerificationRecommendationResponse(
            account_id=account_id,
            total_recommended_actions=len(sorted_actions),
            actions=sorted_actions,
        )


verification_service = VerificationService()
