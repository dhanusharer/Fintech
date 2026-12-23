"""
src/api/v1/accounts.py
FastAPI router for account listing, triage search, and dossier retrieval.
"""
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.core.config import settings
from src.db.session import get_db
from src.core.exceptions import AccountNotFoundError
from src.ml.motifs.contracts import MotifType
from src.schemas.account import AccountDossier, AccountSummary
from src.schemas.common import PaginatedResponse
from src.schemas.evidence_ledger import EvidenceManifestResponse
from src.schemas.motifs import AccountMotifAnalysisResponse, AccountMotifSummaryResponse
from src.schemas.observability import AccountObservabilityProfile
from src.schemas.verification import VerificationRecommendationResponse
from src.schemas.sensitivity import SensitivityRunRequest, SensitivityRunResponse
from src.schemas.replay import ReplayManifestResponse
from src.services.evidence_ledger import evidence_ledger_service
from src.services.motif_service import motif_service
from src.services.observability import observability_service
from src.services.triage import triage_service
from src.services.verification import verification_service
from src.services.sensitivity import sensitivity_service
from src.services.replay import replay_service

router = APIRouter(prefix="/accounts", tags=["Accounts & Triage"])


@router.get(
    "",
    response_model=PaginatedResponse[AccountSummary],
    summary="Get Paginated Account Triage Queue",
    description="List and filter accounts by risk tier, status, split, or search query with sorting."
)
def list_accounts(
    query: Optional[str] = Query(default=None, description="Search account ID prefix or substring"),
    search: Optional[str] = Query(default=None, description="Alias for query"),
    risk_tier: Optional[str] = Query(default=None, description="Filter by risk tier: CRITICAL, HIGH, MEDIUM, LOW"),
    account_status: Optional[str] = Query(default=None, description="Filter by status: active, frozen"),
    split: Optional[str] = Query(default=None, description="Filter by partition: test, train"),
    page: int = Query(default=1, ge=1, description="Page index (1-based)"),
    page_size: int = Query(default=25, ge=1, le=100, description="Items per page (max 100)"),
    sort_by: str = Query(default="risk_score", description="Sort field: risk_score, avg_balance, account_age_days"),
    sort_desc: bool = Query(default=True, description="Sort descending if true")
) -> PaginatedResponse[AccountSummary]:
    effective_query = query if query is not None else search
    return triage_service.get_triage_queue(
        query=effective_query,
        risk_tier=risk_tier,
        account_status=account_status,
        split=split,
        page=page,
        page_size=page_size,
        sort_by=sort_by,
        sort_desc=sort_desc
    )


@router.get(
    "/{account_id}",
    response_model=AccountDossier,
    summary="Get 360-Degree Account Dossier",
    description="Retrieve full account and customer profile with centralized PII masking."
)
def get_account_dossier(account_id: str) -> AccountDossier:
    return triage_service.get_account_dossier(account_id)


@router.get(
    "/{account_id}/observability",
    response_model=AccountObservabilityProfile,
    summary="Get Relationship & Field Observability Profile",
    description="Quantify dataset-observed counterparty resolution, transaction endpoint mix, and field coverage with explicit denominators."
)
def get_account_observability(account_id: str) -> AccountObservabilityProfile:
    return observability_service.get_observability_profile(account_id)


@router.get(
    "/{account_id}/evidence-manifest",
    response_model=EvidenceManifestResponse,
    summary="Get Structured Evidence Assertion Manifest",
    description="Retrieve typed evidence assertions separating observed facts, derived indicators, model inferences, and data gaps."
)
def get_account_evidence_manifest(account_id: str) -> EvidenceManifestResponse:
    return evidence_ledger_service.get_evidence_manifest(account_id)


@router.get(
    "/{account_id}/verification-actions",
    response_model=VerificationRecommendationResponse,
    summary="Get Deterministic Next Verification Actions",
    description="Retrieve deterministic verification steps mapped directly from identified data gaps and unobservable attributes."
)
def get_account_verification_actions(account_id: str) -> VerificationRecommendationResponse:
    return verification_service.get_verification_recommendations(account_id)


@router.post(
    "/{account_id}/sensitivity-runs",
    response_model=SensitivityRunResponse,
    summary="Execute Controlled Missingness Sensitivity Run",
    description="Run controlled random and degree-biased edge masking scenarios to evaluate rank and recommendation stability under simulated missingness."
)
def run_account_sensitivity(
    account_id: str,
    request: Optional[SensitivityRunRequest] = None,
    db: Session = Depends(get_db),
) -> SensitivityRunResponse:
    return sensitivity_service.run_sensitivity_analysis(account_id, request, db=db)


@router.get(
    "/{account_id}/sensitivity-runs",
    response_model=SensitivityRunResponse,
    summary="Get Default Controlled Sensitivity Profile",
    description="Retrieve default controlled edge masking scenarios (5%, 10%, 20%, 40%) under fixed seeds."
)
def get_account_sensitivity(account_id: str, db: Session = Depends(get_db)) -> SensitivityRunResponse:
    return sensitivity_service.run_sensitivity_analysis(account_id, db=db)


@router.get(
    "/{account_id}/sensitivity-runs/{run_id}",
    response_model=SensitivityRunResponse,
    summary="Get Specific Cached Sensitivity Run",
    description="Retrieve the exact results and statistical summary of a previously executed sensitivity run by run_id."
)
def get_cached_sensitivity_run(account_id: str, run_id: str, db: Session = Depends(get_db)) -> SensitivityRunResponse:
    cached = sensitivity_service.get_cached_run(run_id, db=db)
    if not cached or cached.account_id != account_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sensitivity run '{run_id}' for account '{account_id}' was not found in cache."
        )
    return cached


@router.get(
    "/{account_id}/replay-manifest",
    response_model=ReplayManifestResponse,
    summary="Get Decision Replay Manifest",
    description="Retrieve immutable dataset snapshot, model, feature, and policy versions with input/output SHA-256 hashes for point-in-time assessment replay."
)
def get_account_replay_manifest(account_id: str) -> ReplayManifestResponse:
    return replay_service.get_replay_manifest(account_id)


@router.get(
    "/{account_id}/motifs",
    response_model=AccountMotifAnalysisResponse,
    summary="Get Account Temporal Motif Analysis",
    description=(
        "Retrieve deterministic temporal motif instances, grouped episodes, rule evaluation statuses, "
        "and partition/history coverage with bounded offset/limit pagination."
    ),
)
def get_account_motifs(
    account_id: str,
    max_events: Optional[int] = Query(
        default=None,
        ge=1,
        le=500000,
        description="Optional cap on scanned transaction events; sets coverage_status=PARTIAL if truncation occurs."
    ),
    motifs_offset: int = Query(
        default=0,
        ge=0,
        description="Zero-based offset into deterministically sorted motif instances.",
    ),
    motifs_limit: int = Query(
        default=settings.default_page_size,
        ge=1,
        le=settings.max_page_size,
        description="Maximum motif instances returned per page (1..100).",
    ),
    episodes_offset: int = Query(
        default=0,
        ge=0,
        description="Zero-based offset into deterministically sorted grouped episodes.",
    ),
    episodes_limit: int = Query(
        default=settings.default_page_size,
        ge=1,
        le=settings.max_page_size,
        description="Maximum grouped episodes returned per page (1..100).",
    ),
    motif_type: Optional[MotifType] = Query(
        default=None,
        description="Optional MotifType filter applied to returned motifs and episodes.",
    ),
    deduplicate_transaction_refs: bool = Query(
        default=False,
        description=(
            "When true, removes duplicate transaction IDs and omits episode supporting_transaction_ids "
            "already present in linked motifs of the same response slice."
        ),
    ),
) -> AccountMotifAnalysisResponse:
    return motif_service.get_account_motifs(
        account_id,
        max_events=max_events,
        motifs_offset=motifs_offset,
        motifs_limit=motifs_limit,
        episodes_offset=episodes_offset,
        episodes_limit=episodes_limit,
        motif_type=motif_type,
        deduplicate_transaction_refs=deduplicate_transaction_refs,
    )


@router.get(
    "/{account_id}/motif-summary",
    response_model=AccountMotifSummaryResponse,
    summary="Get Account Temporal Motif Summary",
    description="Retrieve lightweight counts, rule statuses, and history coverage for temporal motifs on an account."
)
def get_account_motif_summary(
    account_id: str,
    max_events: Optional[int] = Query(
        default=None,
        ge=1,
        le=500000,
        description="Optional cap on scanned transaction events; sets coverage_status=PARTIAL if truncation occurs."
    ),
) -> AccountMotifSummaryResponse:
    return motif_service.get_account_motif_summary(account_id, max_events=max_events)




