"""
src/services/evidence_ledger.py
Service compiling structured, typed evidence assertions for an account.
Separates observed facts, derived indicators, model inferences, unknowns, and data gaps with source trails.
"""
from datetime import datetime, timezone
import json
from typing import List, Dict, Any

from src.core.config import settings
from src.data.store import account_store
from src.data.transactions import transaction_reader
from src.services.motif_service import motif_service
from src.services.observability import compute_counterparty_resolution
from src.schemas.motifs import CLAIM_BOUNDARY_DISCLAIMER
from src.schemas.evidence_ledger import (
    AssertionType,
    EvidenceAssertion,
    EvidenceManifestResponse,
    EvidenceQualityProfile,
    IdentityResolutionStatus,
)


def _get_registered_feature_version() -> str:
    """Resolve active feature version from frozen model registry."""
    registry_path = settings.models_dir / "model_registry.json"
    if registry_path.exists():
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                reg = json.load(f)
            fv = reg.get("feature_version")
            if isinstance(fv, str) and fv.strip():
                return fv.strip()
        except Exception:
            pass
    return "v4_128_leakage_free"


class EvidenceLedgerService:
    """Builds the evidence assertion ledger with source references and transformation lineage."""

    def get_evidence_manifest(self, account_id: str) -> EvidenceManifestResponse:
        rec = account_store.get_account_record(account_id)
        txns = transaction_reader.get_account_transactions(account_id, limit=500)
        now_iso = datetime.now(timezone.utc).isoformat()
        cutoff_iso = "2025-06-30T23:59:59Z"

        assertions: List[EvidenceAssertion] = []
        counter = 1

        def next_id() -> str:
            nonlocal counter
            cid = f"ASSERT-{account_id}-{counter:02d}"
            counter += 1
            return cid

        # -------------------------------------------------------------
        # 1. OBSERVED FACTS (Direct from accounts / ledger records)
        # -------------------------------------------------------------
        scheme = rec.get("scheme_code", "REGULAR")
        opening_date = rec.get("account_opening_date", "Unrecorded")
        assertions.append(EvidenceAssertion(
            assertion_id=next_id(),
            account_id=account_id,
            assertion_type=AssertionType.OBSERVED_FACT,
            claim_code="FACT_ACCOUNT_OPENING_SCHEME",
            title="Account Opening Date & Scheme Classification",
            description=f"Account opened on {opening_date} under banking scheme '{scheme}'.",
            value={"scheme_code": scheme, "opening_date": opening_date, "age_days": rec.get("account_age_days")},
            unit="calendar_date",
            observation_window=f"{opening_date} to 2025-06-30",
            observation_cutoff=cutoff_iso,
            source_dataset="RBIH_NFPC_Phase2_Frozen",
            source_table="accounts.parquet",
            source_record_id=f"account_id={account_id}",
            source_refs=[f"accounts.parquet:account_id={account_id}"],
            transformation_id="core_banking_account_dimension_v1.0",
            rule_version="1.0.0",
            identity_resolution_status=IdentityResolutionStatus.VERIFIED_INTERNAL,
            limitations="Scheme classification indicates regulatory product tier; does not indicate illicit purpose by itself.",
            created_at=now_iso,
            snapshot_id="RBIH_NFPC_PHASE2_20250630",
        ))

        freeze_date = rec.get("freeze_date")
        if freeze_date:
            assertions.append(EvidenceAssertion(
                assertion_id=next_id(),
                account_id=account_id,
                assertion_type=AssertionType.OBSERVED_FACT,
                claim_code="FACT_ADMINISTRATIVE_FREEZE",
                title="Historical Administrative Debit Freeze",
                description=f"Account was placed under administrative debit freeze on {freeze_date}.",
                value={"freeze_date": freeze_date, "unfreeze_date": rec.get("unfreeze_date"), "status": rec.get("account_status")},
                unit="action_record",
                observation_window=f"{freeze_date} to 2025-06-30",
                observation_cutoff=cutoff_iso,
                source_dataset="RBIH_NFPC_Phase2_Frozen",
                source_table="accounts.parquet",
                source_record_id=f"account_id={account_id}",
                source_refs=[f"accounts.parquet:account_id={account_id}"],
                transformation_id="administrative_action_log_v1.0",
                rule_version="1.0.0",
                identity_resolution_status=IdentityResolutionStatus.VERIFIED_INTERNAL,
                limitations="Freeze actions reflect compliance or police directives; underlying investigative case details remain external.",
                created_at=now_iso,
                snapshot_id="RBIH_NFPC_PHASE2_20250630",
            ))

        days_mobile = rec.get("days_since_mobile_update")
        if days_mobile is not None and days_mobile < 9000:
            assertions.append(EvidenceAssertion(
                assertion_id=next_id(),
                account_id=account_id,
                assertion_type=AssertionType.OBSERVED_FACT,
                claim_code="FACT_MOBILE_UPDATE_RECENCY",
                title="Registered Mobile Contact Update",
                description=f"Registered customer mobile number was modified {days_mobile} days prior to observation cutoff.",
                value={"days_since_mobile_update": days_mobile, "last_update_date": rec.get("last_mobile_update_date")},
                unit="days_before_cutoff",
                observation_window=f"Pre-cutoff window: {rec.get('last_mobile_update_date')}",
                observation_cutoff=cutoff_iso,
                source_dataset="RBIH_NFPC_Phase2_Frozen",
                source_table="accounts.parquet",
                source_record_id=f"account_id={account_id}",
                source_refs=[f"accounts.parquet:account_id={account_id}"],
                transformation_id="customer_kyc_modification_log_v1.0",
                rule_version="1.0.0",
                identity_resolution_status=IdentityResolutionStatus.VERIFIED_INTERNAL,
                limitations="Mobile updates occur legitimately due to phone changes, carrier porting, or lost SIMs.",
                created_at=now_iso,
                snapshot_id="RBIH_NFPC_PHASE2_20250630",
            ))

        # -------------------------------------------------------------
        # 2. DERIVED INDICATORS (Calculated from transactions)
        # -------------------------------------------------------------
        if not txns.empty:
            amounts = txns["amount"].abs().values
            in_band = (amounts >= 45000.0) & (amounts <= 50000.0)
            struct_count = int(in_band.sum())

            if struct_count >= 2:
                sample_txns = txns.loc[in_band, "transaction_id"].head(5).tolist()
                assertions.append(EvidenceAssertion(
                    assertion_id=next_id(),
                    account_id=account_id,
                    assertion_type=AssertionType.DERIVED_INDICATOR,
                    claim_code="DERIVED_STRUCTURING_CLUSTER",
                    title="Transaction Clustering Below ₹50,000 Reporting Ceiling",
                    description=f"{struct_count} transactions observed in the ₹45,000 to ₹50,000 reporting avoidance band.",
                    value={"count": struct_count, "ratio": round(struct_count / len(amounts), 3)},
                    unit="transaction_count",
                    observation_window="Account Transaction History",
                    observation_cutoff=cutoff_iso,
                    source_dataset="RBIH_NFPC_Phase2_Frozen",
                    source_table="transactions",
                    source_record_id=str(sample_txns[0]) if sample_txns else f"account_id={account_id}",
                    source_refs=[f"transactions:transaction_id={tid}" for tid in sample_txns],
                    transformation_id="rule_structuring_v1.0.0",
                    rule_version="1.0.0",
                    identity_resolution_status=IdentityResolutionStatus.NOT_APPLICABLE,
                    limitations="Represents behavioral clustering below reporting thresholds; does not establish criminal intent.",
                    created_at=now_iso,
                    snapshot_id="RBIH_NFPC_PHASE2_20250630",
                ))

            # Dormancy burst with bracketed transaction IDs
            if len(txns) >= 2 and "ts" in txns.columns:
                sorted_txns = txns.sort_values(by="ts")
                gaps = sorted_txns["ts"].diff().dt.days
                max_gap_idx = gaps.idxmax() if not gaps.dropna().empty else None
                if max_gap_idx is not None and gaps.loc[max_gap_idx] >= 90:
                    max_gap = int(gaps.loc[max_gap_idx])
                    prior_idx = sorted_txns.index.get_loc(max_gap_idx) - 1
                    prior_tid = sorted_txns.iloc[prior_idx]["transaction_id"]
                    curr_tid = sorted_txns.loc[max_gap_idx]["transaction_id"]

                    assertions.append(EvidenceAssertion(
                        assertion_id=next_id(),
                        account_id=account_id,
                        assertion_type=AssertionType.DERIVED_INDICATOR,
                        claim_code="DERIVED_DORMANCY_BURST",
                        title="Extended Dormancy Followed by Transaction Burst",
                        description=f"Inactivity gap of {max_gap} days followed by transaction activity across {len(txns)} postings.",
                        value={"max_inactivity_days": max_gap, "post_dormancy_txns": len(txns)},
                        unit="days",
                        observation_window="Transaction Inter-arrival Times",
                        observation_cutoff=cutoff_iso,
                        source_dataset="RBIH_NFPC_Phase2_Frozen",
                        source_table="transactions",
                        source_record_id=f"gap_boundary={prior_tid}..{curr_tid}",
                        source_refs=[
                            f"accounts.parquet:account_id={account_id}",
                            f"transactions:transaction_id={prior_tid}",
                            f"transactions:transaction_id={curr_tid}",
                        ],
                        transformation_id="rule_dormancy_burst_v1.0.0",
                        rule_version="1.0.0",
                        identity_resolution_status=IdentityResolutionStatus.NOT_APPLICABLE,
                        limitations="Account dormancy reactivation can occur legitimately in seasonal agricultural or student accounts.",
                        created_at=now_iso,
                        snapshot_id="RBIH_NFPC_PHASE2_20250630",
                    ))

        # -------------------------------------------------------------
        # 2b. DERIVED TEMPORAL MOTIF INDICATORS — Lossless per-episode traceability
        #
        # Emits ONE assertion PER EPISODE (Motif Instance → Episode → Assertion → Transaction IDs).
        # Orphan motifs (not part of any episode) get one assertion each.
        # -------------------------------------------------------------
        motif_analysis = motif_service.get_full_account_motifs(account_id)
        if motif_analysis.motifs or motif_analysis.episodes:
            # Index episodes by type, and collect all motif_ids claimed by any episode
            episodes_by_type: Dict[str, List[Any]] = {}
            episode_claimed_motif_ids: set = set()
            for ep in motif_analysis.episodes:
                episodes_by_type.setdefault(ep.motif_type.value, []).append(ep)
                episode_claimed_motif_ids.update(ep.supporting_motif_ids)

            # Index motifs by type
            motifs_by_type: Dict[str, List[Any]] = {}
            for m in motif_analysis.motifs:
                motifs_by_type.setdefault(m.motif_type.value, []).append(m)

            # Build motif lookup by ID for lossless per-instance & per-episode reconstruction
            motif_by_id: Dict[str, Any] = {m.motif_id: m for m in motif_analysis.motifs}

            for motif_type_key in sorted(set(motifs_by_type.keys()) | set(episodes_by_type.keys())):
                type_motifs = motifs_by_type.get(motif_type_key, [])
                type_episodes = episodes_by_type.get(motif_type_key, [])

                # --- A. One assertion per episode ---
                sorted_episodes = sorted(
                    type_episodes,
                    key=lambda ep: (ep.first_observed_at, ep.episode_id),
                )

                for ep in sorted_episodes:
                    ep_motifs = sorted(
                        [motif_by_id[mid] for mid in ep.supporting_motif_ids if mid in motif_by_id],
                        key=lambda m: (m.window_start, m.motif_id),
                    )
                    if ep_motifs:
                        rep_motif = sorted(
                            ep_motifs,
                            key=lambda m: (-m.transaction_count, m.window_start, m.motif_id),
                        )[0]
                        rule_id = rep_motif.rule_id
                        rule_version = rep_motif.rule_version
                        rule_status_val = rep_motif.rule_status.value
                        rule_limitations = rep_motif.limitations
                        rep_motif_id = rep_motif.motif_id
                        rep_window_start = rep_motif.window_start
                        rep_window_end = rep_motif.window_end
                        rep_tx_count = rep_motif.transaction_count
                    else:
                        rule_id = ep.rule_id
                        rule_version = ep.rule_version
                        rule_status_val = ep.rule_status.value
                        rule_limitations = ep.limitations
                        rep_motif_id = ep.supporting_motif_ids[0] if ep.supporting_motif_ids else None
                        rep_window_start = ep.first_observed_at
                        rep_window_end = ep.last_observed_at
                        rep_tx_count = ep.unique_transaction_count

                    ordered_tids = sorted(
                        set(ep.supporting_transaction_ids).union(
                            *(m.supporting_transaction_ids for m in ep_motifs)
                        )
                    )
                    any_motif_truncated = any(m.supporting_ids_truncated for m in ep_motifs)
                    tids_truncated = any_motif_truncated or (len(ordered_tids) < ep.unique_transaction_count)
                    total_tx_count = max(ep.unique_transaction_count, len(ordered_tids))

                    source_refs = (
                        [f"transactions:transaction_id={tid}" for tid in ordered_tids]
                        if ordered_tids
                        else [f"accounts.parquet:account_id={account_id}"]
                    )

                    motif_instances_payload = [
                        {
                            "motif_id": m.motif_id,
                            "window_start": m.window_start,
                            "window_end": m.window_end,
                            "transaction_count": m.transaction_count,
                            "supporting_transaction_ids": list(m.supporting_transaction_ids),
                            "total_supporting_events": m.total_supporting_events,
                            "supporting_ids_truncated": m.supporting_ids_truncated,
                        }
                        for m in ep_motifs
                    ]

                    assertions.append(EvidenceAssertion(
                        assertion_id=next_id(),
                        account_id=account_id,
                        assertion_type=AssertionType.DERIVED_INDICATOR,
                        claim_code=f"MOTIF_INDICATOR_{motif_type_key}_EP_{ep.episode_id}",
                        title=f"Temporal Motif Indicator: {motif_type_key.replace('_', ' ').title()} (Episode {ep.episode_id})",
                        description=(
                            f"Episode {ep.episode_id}: {ep.window_count} window(s), "
                            f"{ep.unique_transaction_count} unique txn(s) matched rule "
                            f"{rule_id} v{rule_version} "
                            f"[{rule_status_val}]; "
                            f"coverage={motif_analysis.coverage_status.value}."
                        ),
                        value={
                            "motif_type": motif_type_key,
                            "episode_id": ep.episode_id,
                            "window_count": ep.window_count,
                            "unique_transaction_count": ep.unique_transaction_count,
                            "supporting_motif_ids": list(ep.supporting_motif_ids),
                            "motif_instances": motif_instances_payload,
                            "supporting_transaction_ids": ordered_tids,
                            "supporting_transaction_ids_truncated": tids_truncated,
                            "total_supporting_transaction_count": total_tx_count,
                            "instance_count": len(ep_motifs),
                            "first_observed_at": ep.first_observed_at,
                            "last_observed_at": ep.last_observed_at,
                            "rule_id": rule_id,
                            "rule_version": rule_version,
                            "rule_status": rule_status_val,
                            "coverage_status": motif_analysis.coverage_status.value,
                            "representative_motif_id": rep_motif_id,
                            "representative_window_start": rep_window_start,
                            "representative_window_end": rep_window_end,
                            "representative_transaction_count": rep_tx_count,
                            "claim_boundary_disclaimer": CLAIM_BOUNDARY_DISCLAIMER,
                        },
                        unit="motif_episode",
                        observation_window=f"{ep.first_observed_at} to {ep.last_observed_at}",
                        observation_cutoff=motif_analysis.observation_cutoff,
                        source_dataset="RBIH_NFPC_Phase2_Frozen",
                        source_table="transactions",
                        source_record_id=f"episode_id={ep.episode_id}",
                        source_refs=source_refs,
                        transformation_id=f"{rule_id}:{rule_version}",
                        rule_version=rule_version,
                        identity_resolution_status=IdentityResolutionStatus.NOT_APPLICABLE,
                        limitations=(
                            f"Derived behavioral indicator, not proof of crime. "
                            f"Rule status: {rule_status_val}. {rule_limitations} {CLAIM_BOUNDARY_DISCLAIMER}"
                        ),
                        created_at=now_iso,
                        snapshot_id="RBIH_NFPC_PHASE2_20250630",
                    ))

                # --- B. One assertion per orphan motif (not in any episode) ---
                orphan_motifs = [m for m in type_motifs if m.motif_id not in episode_claimed_motif_ids]
                for om in sorted(orphan_motifs, key=lambda m: (m.window_start, m.motif_id)):
                    ordered_tids = sorted(set(om.supporting_transaction_ids))
                    tids_truncated = bool(om.supporting_ids_truncated) or (len(ordered_tids) < om.transaction_count)
                    total_tx_count = max(om.total_supporting_events or om.transaction_count, len(ordered_tids))

                    source_refs = (
                        [f"transactions:transaction_id={tid}" for tid in ordered_tids]
                        if ordered_tids
                        else [f"accounts.parquet:account_id={account_id}"]
                    )

                    assertions.append(EvidenceAssertion(
                        assertion_id=next_id(),
                        account_id=account_id,
                        assertion_type=AssertionType.DERIVED_INDICATOR,
                        claim_code=f"MOTIF_INDICATOR_{motif_type_key}_MOTIF_{om.motif_id}",
                        title=f"Temporal Motif Indicator: {motif_type_key.replace('_', ' ').title()} (Orphan {om.motif_id})",
                        description=(
                            f"Orphan motif {om.motif_id}: {om.transaction_count} txn(s) in "
                            f"[{om.window_start} .. {om.window_end}] matched rule "
                            f"{om.rule_id} v{om.rule_version} [{om.rule_status.value}]; "
                            f"coverage={motif_analysis.coverage_status.value}."
                        ),
                        value={
                            "motif_type": motif_type_key,
                            "episode_id": None,
                            "window_count": 1,
                            "unique_transaction_count": om.transaction_count,
                            "supporting_motif_ids": [om.motif_id],
                            "motif_instances": [
                                {
                                    "motif_id": om.motif_id,
                                    "window_start": om.window_start,
                                    "window_end": om.window_end,
                                    "transaction_count": om.transaction_count,
                                    "supporting_transaction_ids": list(om.supporting_transaction_ids),
                                    "total_supporting_events": om.total_supporting_events,
                                    "supporting_ids_truncated": om.supporting_ids_truncated,
                                }
                            ],
                            "supporting_transaction_ids": ordered_tids,
                            "supporting_transaction_ids_truncated": tids_truncated,
                            "total_supporting_transaction_count": total_tx_count,
                            "instance_count": 1,
                            "first_observed_at": om.window_start,
                            "last_observed_at": om.window_end,
                            "rule_id": om.rule_id,
                            "rule_version": om.rule_version,
                            "rule_status": om.rule_status.value,
                            "coverage_status": motif_analysis.coverage_status.value,
                            "representative_motif_id": om.motif_id,
                            "representative_window_start": om.window_start,
                            "representative_window_end": om.window_end,
                            "representative_transaction_count": om.transaction_count,
                            "claim_boundary_disclaimer": CLAIM_BOUNDARY_DISCLAIMER,
                        },
                        unit="motif_orphan_instance",
                        observation_window=f"{om.window_start} to {om.window_end}",
                        observation_cutoff=motif_analysis.observation_cutoff,
                        source_dataset="RBIH_NFPC_Phase2_Frozen",
                        source_table="transactions",
                        source_record_id=f"motif_id={om.motif_id}",
                        source_refs=source_refs,
                        transformation_id=f"{om.rule_id}:{om.rule_version}",
                        rule_version=om.rule_version,
                        identity_resolution_status=IdentityResolutionStatus.NOT_APPLICABLE,
                        limitations=(
                            f"Derived behavioral indicator, not proof of crime. "
                            f"Rule status: {om.rule_status.value}. {om.limitations} {CLAIM_BOUNDARY_DISCLAIMER}"
                        ),
                        created_at=now_iso,
                        snapshot_id="RBIH_NFPC_PHASE2_20250630",
                    ))

        # -------------------------------------------------------------
        # 3. MODEL INFERENCE (Statistical ranking, not factual proof)
        # -------------------------------------------------------------
        score = float(rec.get("model_score", 0.0))
        tier = str(rec.get("risk_tier", "LOW"))
        feature_version = _get_registered_feature_version()
        assertions.append(EvidenceAssertion(
            assertion_id=next_id(),
            account_id=account_id,
            assertion_type=AssertionType.MODEL_INFERENCE,
            claim_code="INFERENCE_GBDT_RISK_SCORE",
            title="GBDT Ensemble Empirical Risk Score",
            description=f"Model assigned risk score of {score:.4f} placing account in tier '{tier}'.",
            value={"model_score": round(score, 4), "risk_tier": tier, "is_calibrated": False},
            unit="empirical_score",
            observation_window="Point-in-time cutoff 2025-06-30",
            observation_cutoff=cutoff_iso,
            source_dataset="RBIH_NFPC_Phase2_Frozen",
            source_table="models/ensemble_weights.pkl",
            source_record_id="model_version=v7_GBDT_Ensemble",
            source_refs=[
                "models/cb_models.pkl",
                "models/lgb_models.pkl",
                "models/xgb_models.pkl",
                "models/ensemble_weights.pkl",
                "configs/risk_policy.yaml",
            ],
            transformation_id=f"v7_GBDT_Ensemble:{feature_version}",
            rule_version="1.0.0",
            identity_resolution_status=IdentityResolutionStatus.NOT_APPLICABLE,
            limitations="Model scores are empirical prioritization signals and must never be cited as direct factual evidence of guilt.",
            created_at=now_iso,
            snapshot_id="RBIH_NFPC_PHASE2_20250630",
        ))

        # -------------------------------------------------------------
        # 4. UNKNOWNS & DATA GAPS (Explicit observability boundaries)
        # -------------------------------------------------------------
        cp_records = transaction_reader.get_account_counterparties(account_id, limit=200)
        cp_resolution = compute_counterparty_resolution(cp_records)
        unresolved_cps = [c["counterparty_id"] for c in cp_records if c["counterparty_id"].startswith("ACCT_") and not account_store.has_account(c["counterparty_id"])]
        external_cps = [c["counterparty_id"] for c in cp_records if not c["counterparty_id"].startswith("ACCT_")]

        if unresolved_cps:
            matching_txns = []
            if not txns.empty and "counterparty_id" in txns.columns:
                matching_txns = txns[txns["counterparty_id"].isin(unresolved_cps)]["transaction_id"].head(3).tolist()

            assertions.append(EvidenceAssertion(
                assertion_id=next_id(),
                account_id=account_id,
                assertion_type=AssertionType.DATA_GAP,
                claim_code="GAP_UNRESOLVED_ACCOUNT_ENDPOINTS",
                title="Unresolved Account-Formatted Counterparty Identifiers",
                description=f"{len(unresolved_cps)} counterparty identifiers match 'ACCT_*' syntax but are absent from accounts dimension.",
                value={"unresolved_count": len(unresolved_cps), "sample_ids": unresolved_cps[:5]},
                unit="identifier_count",
                observation_window="Dataset Extraction Extract",
                observation_cutoff=cutoff_iso,
                source_dataset="RBIH_NFPC_Phase2_Frozen",
                source_table="transactions",
                source_record_id=f"counterparty_id={unresolved_cps[0]}",
                source_refs=[f"transactions:transaction_id={tid}" for tid in matching_txns] if matching_txns else [f"counterparty_id:{cid}" for cid in unresolved_cps[:3]],
                transformation_id="identity_resolution_service_v1.0",
                rule_version="1.0.0",
                identity_resolution_status=IdentityResolutionStatus.UNRESOLVED,
                limitations="Reason for absence (e.g. newly created account, off-us bank branch, or extract boundary) is unobservable in this dataset.",
                created_at=now_iso,
                snapshot_id="RBIH_NFPC_PHASE2_20250630",
            ))

        if external_cps:
            ext_matching_txns = []
            if not txns.empty and "counterparty_id" in txns.columns:
                ext_matching_txns = txns[txns["counterparty_id"].isin(external_cps)]["transaction_id"].head(3).tolist()

            assertions.append(EvidenceAssertion(
                assertion_id=next_id(),
                account_id=account_id,
                assertion_type=AssertionType.UNKNOWN,
                claim_code="UNKNOWN_EXTERNAL_DOWNSTREAM_FLOWS",
                title="Downstream Visibility Limitation on External Endpoints",
                description=f"Transfers to {len(external_cps)} domestic external endpoints (CP_*) lack downstream transaction visibility.",
                value={"external_endpoints_count": len(external_cps)},
                unit="endpoint_count",
                observation_window="Single-Institution Banking Boundary",
                observation_cutoff=cutoff_iso,
                source_dataset="RBIH_NFPC_Phase2_Frozen",
                source_table="transactions",
                source_record_id=f"counterparty_id={external_cps[0]}",
                source_refs=[f"transactions:transaction_id={tid}" for tid in ext_matching_txns] if ext_matching_txns else [f"counterparty_id:{cid}" for cid in external_cps[:3]],
                transformation_id="boundary_sentinel_v1.0",
                rule_version="1.0.0",
                identity_resolution_status=IdentityResolutionStatus.EXTERNAL,
                limitations="Single-institution ledger visibility terminates at domestic payment gateway / external clearing switches.",
                created_at=now_iso,
                snapshot_id="RBIH_NFPC_PHASE2_20250630",
            ))

        # -------------------------------------------------------------
        # 5. EVIDENCE QUALITY PROFILE (Separate dimensions)
        # -------------------------------------------------------------
        total_assertions = len(assertions)
        traceable_count = sum(1 for a in assertions if a.source_refs)
        traceability_rate = round((traceable_count / max(total_assertions, 1)) * 100, 2)

        span_days = 0
        if not txns.empty and "ts" in txns.columns:
            ts_series = txns["ts"].dropna()
            if not ts_series.empty:
                span_days = int((ts_series.max() - ts_series.min()).days)

        # Field availability: KYC, Mobile update, PAN, Aadhaar, Branch
        key_fields = ["pan_available_bool", "aadhaar_available_bool", "last_kyc_date", "last_mobile_update_date", "branch_code"]
        populated_count = sum(1 for k in key_fields if rec.get(k) is not None)
        field_avail_pct = round((populated_count / len(key_fields)) * 100, 2)

        quality_profile = EvidenceQualityProfile(
            source_traceability_rate=traceability_rate,
            identifier_resolution_rate=cp_resolution.account_formatted_match_rate,
            temporal_coverage_span_days=span_days,
            required_fields_availability_pct=field_avail_pct,
            transformation_reproducible=True,
        )

        return EvidenceManifestResponse(
            account_id=account_id,
            total_assertions=total_assertions,
            observed_facts_count=sum(1 for a in assertions if a.assertion_type == AssertionType.OBSERVED_FACT),
            derived_indicators_count=sum(1 for a in assertions if a.assertion_type == AssertionType.DERIVED_INDICATOR),
            model_inferences_count=sum(1 for a in assertions if a.assertion_type == AssertionType.MODEL_INFERENCE),
            unknowns_count=sum(1 for a in assertions if a.assertion_type == AssertionType.UNKNOWN),
            data_gaps_count=sum(1 for a in assertions if a.assertion_type == AssertionType.DATA_GAP),
            assertions=assertions,
            quality_profile=quality_profile,
        )


evidence_ledger_service = EvidenceLedgerService()
