"""
src/services/entity_resolution.py
Workstream 3 — Counterparty Identity Resolution Engine.
Combines pre-aggregated graph stats (`data/graph_v1/`), account dimension KYC presence,
masked transaction enrichment signals, and DB-backed human verifications.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
import duckdb
from sqlalchemy.orm import Session

from src.core.audit import record_audit_event
from src.core.config import settings
from src.core.exceptions import AccountNotFoundError
from src.data.store import account_store
from src.db.models import EntityVerificationLinkRecord
from src.schemas.entity_resolution import (
    AccountEntityResolutionResponse,
    CounterpartyEntityProfile,
    EntityConflict,
    EntityVerificationRequest,
    ManualEntityVerification,
)

_BASE_CONFIDENCE = {
    "VERIFIED_INTERNAL_ACCOUNT": (0.98, "Exact match in verified internal account_dimension registry"),
    "DOMESTIC_EXTERNAL_COUNTERPARTY": (0.78, "Valid domestic CP_****** taxonomy format; external KYC unobservable"),
    "FOREIGN_COUNTERPARTY": (0.74, "Valid CP_FOREIGN_**** taxonomy format; cross-border KYC unobservable"),
    "UNRESOLVED_INTERNAL_LOOKING": (0.35, "Matches ACCT_* identifier pattern but absent from verified internal registry"),
    "UNKNOWN_ENDPOINT": (0.15, "Missing or malformed endpoint identifier"),
}


class EntityResolutionService:
    """Resolve and classify counterparties while explicitly preserving identity uncertainty."""

    def __init__(self, graph_dir: Optional[Path] = None):
        self._graph_dir_override = Path(graph_dir) if graph_dir else None

    @property
    def graph_dir(self) -> Path:
        return self._graph_dir_override or settings.graph_dir

    def resolve_account_counterparties(
        self,
        account_id: str,
        *,
        db: Optional[Session] = None,
        limit: int = 50,
        validate_account_exists: bool = True,
    ) -> AccountEntityResolutionResponse:
        if validate_account_exists and account_store.is_loaded and not account_store.has_account(account_id):
            raise AccountNotFoundError(f"Account ID '{account_id}' was not found.")

        edges_p = self.graph_dir / "edges.parquet"
        cps_p = self.graph_dir / "counterparties.parquet"
        if not edges_p.exists() or not cps_p.exists():
            return AccountEntityResolutionResponse(
                account_id=account_id,
                total_counterparties=0,
                entities=[],
            )

        con = duckdb.connect(database=":memory:")
        try:
            rows = con.execute(
                f"""
                SELECT
                    e.counterparty_id,
                    MAX(e.resolution_status) AS classification,
                    SUM(e.gross_txn_count) AS gross_txn_count,
                    SUM(e.gross_amount) AS gross_amount,
                    SUM(e.negative_txn_count) AS neg_txn_count,
                    MIN(e.first_ts) AS first_ts,
                    MAX(e.last_ts) AS last_ts,
                    MIN(e.first_txn_id) AS first_txn_id,
                    MAX(e.last_txn_id) AS last_txn_id,
                    COALESCE(MAX(c.linked_account_count), 1) AS linked_account_count
                FROM read_parquet('{edges_p.as_posix()}') e
                LEFT JOIN read_parquet('{cps_p.as_posix()}') c
                  ON e.counterparty_id = c.counterparty_id
                WHERE e.account_id = ?
                GROUP BY e.counterparty_id
                ORDER BY gross_amount DESC, gross_txn_count DESC
                """,
                [account_id],
            ).fetchall()

            top_rows = rows[: max(1, min(limit, 200))]
            cp_ids = [str(r[0]) for r in top_rows]
            peers_map: Dict[str, List[str]] = defaultdict(list)
            shared_cp_ids = [str(r[0]) for r in top_rows if int(r[9]) >= 2]
            if shared_cp_ids:
                ph = ",".join("?" for _ in shared_cp_ids)
                p_rows = con.execute(
                    f"""
                    SELECT counterparty_id, account_id, SUM(gross_amount) AS vol
                    FROM read_parquet('{edges_p.as_posix()}')
                    WHERE counterparty_id IN ({ph}) AND account_id <> ?
                    GROUP BY counterparty_id, account_id
                    ORDER BY vol DESC
                    """,
                    shared_cp_ids + [account_id],
                ).fetchall()
                for cp, acct, _ in p_rows:
                    if len(peers_map[str(cp)]) < 8:
                        peers_map[str(cp)].append(str(acct))
        finally:
            con.close()

        manual_map: Dict[str, ManualEntityVerification] = {}
        if db is not None and cp_ids:
            verifs = (
                db.query(EntityVerificationLinkRecord)
                .filter(
                    EntityVerificationLinkRecord.account_id == account_id,
                    EntityVerificationLinkRecord.counterparty_id.in_(cp_ids),
                )
                .order_by(EntityVerificationLinkRecord.created_at.desc())
                .all()
            )
            for v in verifs:
                if v.counterparty_id not in manual_map:
                    manual_map[v.counterparty_id] = ManualEntityVerification(
                        link_id=v.link_id,
                        resolved_classification=v.resolved_classification,
                        verification_status=v.verification_status,
                        justification=v.justification,
                        verified_by=v.verified_by,
                        created_at=v.created_at,
                    )

        class_counts: Dict[str, int] = defaultdict(int)
        for r in rows:
            class_counts[str(r[1])] += 1

        entities: List[CounterpartyEntityProfile] = []
        conf_sum = 0.0
        for r in top_rows:
            cp_id = str(r[0])
            norm_id = cp_id.strip().upper()
            cls = str(r[1])
            base_conf, basis = _BASE_CONFIDENCE.get(cls, (0.25, "Unclassified endpoint"))
            linked_cnt = int(r[9])
            refs = sorted({str(r[7]), str(r[8])})

            signals: List[str] = []
            conflicts: List[EntityConflict] = []
            if linked_cnt >= 2:
                signals.append(f"Repeated endpoint shared across {linked_cnt} accounts (co-occurrence signal only)")
            if int(r[4]) > 0:
                signals.append(f"{int(r[4])} negative posting(s) isolated from gross flow")
            if cls == "UNRESOLVED_INTERNAL_LOOKING":
                conflicts.append(
                    EntityConflict(
                        conflict_code="UNRESOLVED_INTERNAL_ID",
                        severity="HIGH",
                        description=f"Identifier {cp_id} matches internal ACCT_ pattern but is absent from account_dimension.parquet.",
                        evidence_refs=refs,
                    )
                )
            elif cls == "FOREIGN_COUNTERPARTY" and linked_cnt >= 3:
                conflicts.append(
                    EntityConflict(
                        conflict_code="SHARED_FOREIGN_ENDPOINT",
                        severity="MEDIUM",
                        description=f"Foreign endpoint {cp_id} appears across {linked_cnt} distinct internal accounts.",
                        evidence_refs=refs,
                    )
                )

            manual = manual_map.get(cp_id)
            eff_conf = base_conf
            if manual and manual.verification_status == "VERIFIED":
                eff_conf = max(eff_conf, 0.99)
                basis = f"{basis}; manually verified ({manual.link_id})"

            conf_sum += eff_conf
            entities.append(
                CounterpartyEntityProfile(
                    counterparty_id=cp_id,
                    normalized_id=norm_id,
                    classification=cls,
                    confidence=round(eff_conf, 3),
                    confidence_basis=basis,
                    gross_txn_count=int(r[2]),
                    gross_amount=round(float(r[3]), 2),
                    negative_txn_count=int(r[4]),
                    first_ts=str(r[5]),
                    last_ts=str(r[6]),
                    source_txn_refs=refs,
                    shared_internal_accounts_count=linked_cnt,
                    shared_sample_accounts=peers_map.get(cp_id, []),
                    candidate_attribute_signals=signals,
                    conflicts=conflicts,
                    manual_verification=manual,
                )
            )

        total_cps = len(rows)
        unresolved_cnt = class_counts.get("UNRESOLVED_INTERNAL_LOOKING", 0) + class_counts.get("UNKNOWN_ENDPOINT", 0)
        return AccountEntityResolutionResponse(
            account_id=account_id,
            total_counterparties=total_cps,
            classification_counts=dict(class_counts),
            mean_confidence=round(conf_sum / max(len(entities), 1), 3),
            unresolved_ratio=round(unresolved_cnt / max(total_cps, 1), 4),
            entities=entities,
        )

    def record_manual_verification(
        self,
        db: Session,
        *,
        counterparty_id: str,
        payload: EntityVerificationRequest,
        actor_id: str,
        actor_role: str,
    ) -> ManualEntityVerification:
        row = EntityVerificationLinkRecord(
            link_id=f"EVL-{uuid.uuid4().hex[:10].upper()}",
            account_id=payload.account_id,
            counterparty_id=counterparty_id,
            resolved_classification=payload.resolved_classification,
            verification_status=payload.verification_status,
            justification=payload.justification,
            verified_by=actor_id,
        )
        db.add(row)
        record_audit_event(
            db,
            actor_id=actor_id,
            actor_role=actor_role,
            action="ENTITY_VERIFICATION_RECORDED",
            resource_type="counterparty_entity",
            resource_id=f"{payload.account_id}:{counterparty_id}",
            new_state={
                "link_id": row.link_id,
                "classification": payload.resolved_classification,
                "status": payload.verification_status,
            },
        )
        db.commit()
        db.refresh(row)
        return ManualEntityVerification(
            link_id=row.link_id,
            resolved_classification=row.resolved_classification,
            verification_status=row.verification_status,
            justification=row.justification,
            verified_by=row.verified_by,
            created_at=row.created_at,
        )


entity_resolution_service = EntityResolutionService()
