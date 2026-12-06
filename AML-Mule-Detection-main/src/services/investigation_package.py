"""
src/services/investigation_package.py
Workstream 5 — Evidence-to-Decision Investigation Package Assembler.
Integrates GBDT + Temporal Transformer + Evidence Ledger + Motifs + Graph + Entity Resolution + Money Flow
with explicit cross-component Evidence Conflicts & DB-linked Verification Actions.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from sqlalchemy.orm import Session

from src.core.exceptions import AccountNotFoundError
from src.core.risk_policy import risk_policy
from src.data.store import account_store
from src.db.models import CaseRecord, CaseVerificationTaskRecord
from src.schemas.evidence_ledger import AssertionType
from src.schemas.investigation import EvidenceConflictItem, InvestigationPackageResponse
from src.services.entity_resolution import entity_resolution_service
from src.services.evidence_ledger import evidence_ledger_service
from src.services.graph_intelligence import graph_intelligence_service
from src.services.money_flow import money_flow_service
from src.services.motif_service import motif_service
from src.services.prioritization import prioritization_service
from src.services.verification import verification_service


class InvestigationPackageService:
    """Compiles complete structured investigation packages for accounts."""

    def build_package(self, account_id: str, *, db: Optional[Session] = None) -> InvestigationPackageResponse:
        if not account_store.has_account(account_id):
            raise AccountNotFoundError(f"Account ID '{account_id}' was not found in serving records.")
        rec = account_store.get_account_record(account_id)
        gbdt_score = float(rec.get("model_score") or 0.0)
        gbdt_tier = str(rec.get("risk_tier") or risk_policy.evaluate_tier(gbdt_score))

        evidence_manifest = evidence_ledger_service.get_evidence_manifest(account_id)
        motif_summary = motif_service.get_account_motif_summary(account_id)
        graph_res = graph_intelligence_service.analyze_account_graph(account_id, hops=2, max_nodes=60)
        entity_res = entity_resolution_service.resolve_account_counterparties(account_id, db=db, limit=40)
        flow_res = money_flow_service.trace_account_flows(account_id, direction="both", max_hops=2, window_hours=72, min_amount=1000.0)
        verif_recs = verification_service.get_verification_recommendations(account_id)

        tr_score = prioritization_service.get_transformer_research_score(account_id)

        # Build explicit Evidence Conflicts instead of forcing false certainty
        conflicts: List[EvidenceConflictItem] = []
        if gbdt_score >= 0.68 and entity_res.unresolved_ratio >= 0.25:
            conflicts.append(
                EvidenceConflictItem(
                    conflict_id=f"CONF-{account_id}-VISGAP",
                    component_a="GBDT Ensemble / Predictive Risk",
                    component_b="Counterparty Identity Resolution",
                    conflict_type="HIGH_RISK_LOW_VISIBILITY",
                    severity="HIGH",
                    summary=(
                        f"GBDT risk score is {gbdt_score:.4f} ({gbdt_tier}), but {entity_res.unresolved_ratio:.1%} "
                        f"of counterparties remain unresolved/unknown."
                    ),
                    recommended_action_id="ACT-UNRESOLVED-01",
                )
            )
        if tr_score is not None and abs(gbdt_score - tr_score) >= 0.35:
            conflicts.append(
                EvidenceConflictItem(
                    conflict_id=f"CONF-{account_id}-MODDIV",
                    component_a="Frozen Tabular GBDT",
                    component_b="Temporal Sequence Transformer (Phase 2D2)",
                    conflict_type="MODEL_SCORE_DIVERGENCE",
                    severity="MEDIUM",
                    summary=(
                        f"Tabular GBDT scores {gbdt_score:.4f} while raw sequence Transformer scores {tr_score:.4f} "
                        "(note: Transformer output is an uncalibrated rank signal)."
                    ),
                    recommended_action_id="ACT-BURST-04",
                )
            )
        ext_vol = flow_res.reconciliation.external_or_unresolved_terminal_volume
        tot_out = max(flow_res.reconciliation.total_gross_outflow, 1.0)
        if flow_res.index_available and ext_vol / tot_out >= 0.60 and gbdt_score >= 0.68:
            conflicts.append(
                EvidenceConflictItem(
                    conflict_id=f"CONF-{account_id}-EXTFLOW",
                    component_a="High Mule Risk Signal",
                    component_b="Money Flow Tracing Completeness",
                    conflict_type="EXTERNAL_BOUNDARY_AMBIGUITY",
                    severity="MEDIUM",
                    summary=(
                        f"{(ext_vol / tot_out):.1%} of traced outbound volume ends at external/unresolved endpoints; "
                        "downstream beneficiary path is unobservable."
                    ),
                    recommended_action_id="ACT-EXTERNAL-02",
                )
            )

        observed_cnt = sum(1 for a in evidence_manifest.assertions if a.assertion_type == AssertionType.OBSERVED_FACT)
        derived_cnt = sum(1 for a in evidence_manifest.assertions if a.assertion_type == AssertionType.DERIVED_INDICATOR)
        policy_motifs = sum(
            int(v)
            for k, v in motif_summary.motifs_by_type.items()
            if k in {"RAPID_INFLOW_OUTFLOW", "BURST_ACTIVITY", "DORMANT_TO_ACTIVE"}
        )
        shared_hr = sum(s.linked_high_risk_count for s in graph_res.analytics.shared_counterparties)
        exposure = flow_res.reconciliation.total_gross_inflow + flow_res.reconciliation.total_gross_outflow
        txn_velocity = sum(e.gross_txn_count for e in graph_res.edges if e.account_id == account_id)

        priority_assessment = prioritization_service.assess_priority(
            account_id=account_id,
            gbdt_risk_score=gbdt_score,
            risk_tier=gbdt_tier,
            observed_fact_count=observed_cnt,
            derived_indicator_count=derived_cnt,
            policy_aligned_motif_count=policy_motifs,
            network_pagerank=graph_res.analytics.seed_pagerank,
            shared_high_risk_peers=shared_hr,
            detected_cycles_count=len(graph_res.analytics.detected_cycles),
            financial_exposure_inr=exposure,
            transaction_velocity_count=txn_velocity,
            unresolved_ratio=entity_res.unresolved_ratio,
            conflict_count=len(conflicts),
        )

        active_case_id: Optional[str] = None
        active_case_status: Optional[str] = None
        if db is not None:
            case_row = (
                db.query(CaseRecord)
                .filter(CaseRecord.account_id == account_id)
                .order_by(CaseRecord.updated_at.desc())
                .first()
            )
            if case_row is not None:
                active_case_id = case_row.case_id
                active_case_status = case_row.case_status
                # Merge persisted verification completion states if case tasks exist
                task_rows = (
                    db.query(CaseVerificationTaskRecord)
                    .filter(CaseVerificationTaskRecord.case_id == case_row.case_id)
                    .all()
                )
                task_status_map: Dict[str, str] = {t.action_id: t.status for t in task_rows}
                for act in verif_recs.actions:
                    if act.action_id in task_status_map:
                        act.completion_status = task_status_map[act.action_id]

        limitations = [
            "Internal customer-grouped CV models; no untouched labelled holdout split exists.",
            "External counterparties (CP_*) and unmapped ACCT_* IDs cannot be traced past bank boundary.",
        ]
        if not graph_res.index_available:
            limitations.append("Graph index (data/graph_v1/) unavailable; graph highlights and flow reconciliation are empty.")

        return InvestigationPackageResponse(
            account_id=account_id,
            account_status=str(rec.get("account_status", "UNKNOWN")),
            split=str(rec.get("split", "")),
            gbdt_risk_score=round(gbdt_score, 6),
            gbdt_risk_tier=gbdt_tier,
            transformer_research_score=tr_score,
            prioritization=priority_assessment,
            evidence_manifest=evidence_manifest,
            motif_summary=motif_summary,
            graph_highlights={
                "index_available": graph_res.index_available,
                "node_count": graph_res.node_count,
                "edge_count": graph_res.edge_count,
                "seed_pagerank": graph_res.analytics.seed_pagerank,
                "seed_betweenness": graph_res.analytics.seed_betweenness,
                "community_count": graph_res.analytics.community_count,
                "detected_cycles_count": len(graph_res.analytics.detected_cycles),
                "shared_counterparties_count": len(graph_res.analytics.shared_counterparties),
                "shared_high_risk_peers": shared_hr,
            },
            counterparty_summary={
                "total_counterparties": entity_res.total_counterparties,
                "classification_counts": entity_res.classification_counts,
                "mean_confidence": entity_res.mean_confidence,
                "unresolved_ratio": entity_res.unresolved_ratio,
            },
            flow_reconciliation=flow_res.reconciliation.model_dump(),
            evidence_conflicts=conflicts,
            verification_recommendations=verif_recs,
            active_case_id=active_case_id,
            active_case_status=active_case_status,
            investigation_limitations=limitations,
        )


investigation_package_service = InvestigationPackageService()
