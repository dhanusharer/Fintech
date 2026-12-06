"""
src/services/prioritization.py
Workstream 7 — Transparent, deterministic multi-dimensional Investigation Prioritization Engine.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import yaml

from src.core.config import settings
from src.core.risk_policy import risk_policy
from src.data.store import account_store
from src.db.models import CaseRecord
from src.schemas.investigation import (
    InvestigationPriorityAssessment,
    PrioritizationDimensions,
    PrioritizedQueueItem,
    PrioritizedQueueResponse,
)


class PrioritizationService:
    """Evaluates transparent triage priority keeping risk, evidence, velocity, network, and uncertainty distinct."""

    def __init__(self, policy_path: Optional[Path] = None):
        self.policy_path = Path(policy_path) if policy_path else settings.prioritization_policy_path
        self._policy_cache: Optional[Dict[str, Any]] = None
        self._transformer_scores: Optional[Dict[str, float]] = None

    def load_policy(self) -> Dict[str, Any]:
        if self._policy_cache is not None:
            return self._policy_cache
        if self.policy_path.exists():
            with self.policy_path.open("r", encoding="utf-8") as f:
                self._policy_cache = yaml.safe_load(f) or {}
        else:
            self._policy_cache = {"version": "1.0.0-fallback", "priority_tiers": {}}
        return self._policy_cache

    def get_transformer_research_score(self, account_id: str) -> Optional[float]:
        if self._transformer_scores is None:
            oof_p = settings.temporal_oof_dir / "oof_predictions.parquet"
            if oof_p.exists():
                try:
                    df = pd.read_parquet(oof_p, columns=["account_id", "temporal_transformer_score"])
                    self._transformer_scores = dict(
                        zip(df["account_id"].astype(str), df["temporal_transformer_score"].astype(float))
                    )
                except Exception:
                    self._transformer_scores = {}
            else:
                self._transformer_scores = {}
        val = self._transformer_scores.get(account_id)
        return round(float(val), 6) if val is not None else None

    def assess_priority(
        self,
        *,
        account_id: str,
        gbdt_risk_score: float,
        risk_tier: str,
        observed_fact_count: int,
        derived_indicator_count: int,
        policy_aligned_motif_count: int,
        network_pagerank: float,
        shared_high_risk_peers: int,
        detected_cycles_count: int,
        financial_exposure_inr: float,
        transaction_velocity_count: int,
        unresolved_ratio: float,
        conflict_count: int,
    ) -> InvestigationPriorityAssessment:
        policy = self.load_policy()
        policy_ver = str(policy.get("version", "1.0.0"))
        tr_score = self.get_transformer_research_score(account_id)

        if observed_fact_count >= 2 and (derived_indicator_count >= 2 or policy_aligned_motif_count >= 1):
            ev_strength = "STRONG"
        elif observed_fact_count >= 1 or derived_indicator_count >= 1:
            ev_strength = "MODERATE"
        else:
            ev_strength = "LIMITED"

        uncertainty_reasons: List[str] = []
        if unresolved_ratio >= 0.25:
            uncertainty_reasons.append(f"Unresolved or unknown endpoint ratio is elevated ({unresolved_ratio:.1%}).")
        if conflict_count > 0:
            uncertainty_reasons.append(f"{conflict_count} inter-component analytical conflict(s) flagged.")
        if tr_score is not None and abs(gbdt_risk_score - tr_score) >= 0.35:
            uncertainty_reasons.append(
                f"Model divergence between GBDT ({gbdt_risk_score:.3f}) and Temporal Transformer ({tr_score:.3f})."
            )

        if len(uncertainty_reasons) >= 2 or unresolved_ratio >= 0.45:
            uncertainty_level = "HIGH"
        elif len(uncertainty_reasons) == 1 or unresolved_ratio >= 0.15:
            uncertainty_level = "MODERATE"
        else:
            uncertainty_level = "LOW"

        data_completeness = round(max(0.0, min(1.0, 1.0 - unresolved_ratio)), 4)
        triggered: List[str] = []

        if gbdt_risk_score >= 0.85 and (
            ev_strength in {"STRONG", "MODERATE"} or detected_cycles_count >= 1 or shared_high_risk_peers >= 1
        ):
            tier = "P1_IMMEDIATE"
            triggered.append("P1_CRITICAL_MODEL_CORROBORATED")
            if detected_cycles_count >= 1:
                triggered.append("P1_GRAPH_CYCLE_PRESENT")
            if shared_high_risk_peers >= 1:
                triggered.append("P1_SHARED_HIGH_RISK_CLUSTER")
            explanation = (
                f"Critical GBDT score ({gbdt_risk_score:.4f}) corroborated by {ev_strength} evidence"
                + (f", {detected_cycles_count} cycle(s)" if detected_cycles_count else "")
                + (f", {shared_high_risk_peers} shared high-risk peer(s)" if shared_high_risk_peers else "")
                + "."
            )
            next_action = "Initiate formal case review and execute high-priority CBS/I4C verification checks."
        elif gbdt_risk_score >= 0.68 or (gbdt_risk_score >= 0.45 and policy_aligned_motif_count >= 2):
            tier = "P2_HIGH"
            if gbdt_risk_score >= 0.68:
                triggered.append("P2_HIGH_MODEL_RISK")
            if policy_aligned_motif_count >= 2:
                triggered.append("P2_MULTI_MOTIF_BEHAVIOR")
            explanation = (
                f"High investigative priority driven by GBDT score ({gbdt_risk_score:.4f}) and "
                f"{policy_aligned_motif_count} policy-aligned temporal motif(s)."
            )
            next_action = "Review temporal motif episodes, trace outbound internal hops, and resolve top counterparty gaps."
        elif gbdt_risk_score >= 0.40 or unresolved_ratio >= 0.30 or (tr_score is not None and tr_score >= 0.70):
            tier = "P3_ELEVATED"
            if gbdt_risk_score >= 0.40:
                triggered.append("P3_MODERATE_MODEL_RISK")
            if unresolved_ratio >= 0.30:
                triggered.append("P3_HIGH_UNRESOLVED_VISIBILITY_GAP")
            if tr_score is not None and tr_score >= 0.70:
                triggered.append("P3_TRANSFORMER_SEQUENCE_SIGNAL")
            explanation = (
                f"Elevated priority due to moderate risk ({gbdt_risk_score:.4f}), endpoint uncertainty "
                f"({unresolved_ratio:.1%}), or sequence anomaly signal."
            )
            next_action = "Inspect counterparty identity gaps and verify whether sequence signal reflects benign burst or pass-through."
        else:
            tier = "P4_ROUTINE"
            triggered.append("P4_ROUTINE_BASELINE")
            explanation = f"Routine baseline account (GBDT={gbdt_risk_score:.4f}, evidence={ev_strength}, uncertainty={uncertainty_level})."
            next_action = "No immediate escalation triggered; monitor under standard batch cadence."

        return InvestigationPriorityAssessment(
            account_id=account_id,
            priority_tier=tier,
            policy_version=policy_ver,
            triggered_rules=triggered,
            explanation=explanation,
            dimensions=PrioritizationDimensions(
                model_risk_score=round(gbdt_risk_score, 6),
                risk_tier=risk_tier,
                transformer_research_score=tr_score,
                evidence_strength=ev_strength,
                observed_fact_count=observed_fact_count,
                derived_indicator_count=derived_indicator_count,
                policy_aligned_motif_count=policy_aligned_motif_count,
                network_pagerank=round(network_pagerank, 6),
                shared_high_risk_peers=shared_high_risk_peers,
                detected_cycles_count=detected_cycles_count,
                financial_exposure_inr=round(financial_exposure_inr, 2),
                transaction_velocity_count=transaction_velocity_count,
                data_completeness=data_completeness,
                uncertainty_level=uncertainty_level,
            ),
            uncertainty_reasons=uncertainty_reasons,
            recommended_next_action=next_action,
        )

    def get_prioritized_queue(
        self,
        *,
        db=None,
        priority_tier: Optional[str] = None,
        risk_tier: Optional[str] = None,
        split: Optional[str] = None,
        search: Optional[str] = None,
        page: int = 1,
        page_size: int = 25,
    ) -> PrioritizedQueueResponse:
        if not account_store.is_loaded:
            account_store.load()
        df = account_store._joined_df
        mask = pd.Series(True, index=df.index)
        if risk_tier and risk_tier != "ALL":
            mask &= df["risk_tier"] == risk_tier
        if split and split != "ALL":
            mask &= df["split"] == split
        if search:
            q = search.strip()
            mask &= df["account_id"].str.contains(q, case=False, na=False)
        if priority_tier and priority_tier != "ALL":
            if priority_tier == "P1_IMMEDIATE":
                mask &= df["model_score"] >= 0.85
            elif priority_tier == "P2_HIGH":
                mask &= (df["model_score"] >= 0.68) & (df["model_score"] < 0.85)
            elif priority_tier == "P3_ELEVATED":
                mask &= (df["model_score"] >= 0.40) & (df["model_score"] < 0.68)
            elif priority_tier == "P4_ROUTINE":
                mask &= df["model_score"] < 0.40

        filtered = df[mask]
        total = int(len(filtered))
        total_pages = max(1, math.ceil(total / page_size))
        start = (page - 1) * page_size
        slice_df = filtered.iloc[start : start + page_size]

        accts = slice_df["account_id"].astype(str).tolist()
        case_map: Dict[str, tuple[str, str]] = {}
        if db is not None and accts:
            rows = (
                db.query(CaseRecord)
                .filter(CaseRecord.account_id.in_(accts))
                .order_by(CaseRecord.updated_at.desc())
                .all()
            )
            for c in rows:
                if c.account_id not in case_map:
                    case_map[c.account_id] = (c.case_id, c.case_status)

        items: List[PrioritizedQueueItem] = []
        for _, row in slice_df.iterrows():
            aid = str(row["account_id"])
            score = float(row["model_score"]) if pd.notnull(row["model_score"]) else 0.0
            rt = str(row["risk_tier"] or risk_policy.evaluate_tier(score))
            tr = self.get_transformer_research_score(aid)
            if score >= 0.85:
                pt, rule = "P1_IMMEDIATE", "P1_CRITICAL_MODEL_SCORE"
            elif score >= 0.68:
                pt, rule = "P2_HIGH", "P2_HIGH_MODEL_RISK"
            elif score >= 0.40 or (tr is not None and tr >= 0.70):
                pt, rule = "P3_ELEVATED", "P3_MODERATE_OR_SEQUENCE_SIGNAL"
            else:
                pt, rule = "P4_ROUTINE", "P4_ROUTINE_BASELINE"

            unc = "MODERATE" if (tr is not None and abs(score - tr) >= 0.35) else "LOW"
            active = case_map.get(aid)
            items.append(
                PrioritizedQueueItem(
                    account_id=aid,
                    split=str(row.get("split", "")),
                    account_status=str(row.get("account_status", "")),
                    priority_tier=pt,
                    gbdt_risk_score=round(score, 6),
                    risk_tier=rt,
                    transformer_research_score=tr,
                    top_indicator=str(row["top_indicator"]) if pd.notnull(row.get("top_indicator")) else None,
                    uncertainty_level=unc,
                    triggered_rule=rule,
                    active_case_id=active[0] if active else None,
                    active_case_status=active[1] if active else None,
                )
            )

        return PrioritizedQueueResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            policy_version=str(self.load_policy().get("version", "1.0.0")),
        )


prioritization_service = PrioritizationService()
