"""
src/services/motif_service.py
Service layer wrapping TemporalMotifDetector with account validation,
bounded LRU response caching (without PII or raw transaction dumps), and summary projection.
"""
from collections import Counter, OrderedDict
import threading
from typing import Dict, List, Optional, Tuple

from src.core.config import settings
from src.core.exceptions import InvalidQueryError
from src.data.store import account_store
from src.ml.motifs.contracts import AccountMotifAnalysisResult, CoverageStatus, MotifType
from src.ml.motifs.motif_detector import TemporalMotifDetector, _parse_iso_utc_ns, motif_detector
from src.schemas.common import OffsetPaginationMeta
from src.schemas.motifs import (
    CLAIM_BOUNDARY_DISCLAIMER,
    AccountMotifAnalysisResponse,
    AccountMotifSummaryResponse,
    MotifInstanceResponse,
)


def _build_limitations(result: AccountMotifAnalysisResult) -> List[str]:
    """Compile explicit, non-redundant analytical and coverage limitations."""
    hc = result.history_coverage
    notes: List[str] = [
        "Single-institution transaction view: off-us counterparty flows and end-to-end funds tracing are unobservable.",
    ]
    if hc.left_censored and hc.left_censoring_note:
        notes.append(hc.left_censoring_note)
    if hc.additional_enrichment_note:
        notes.append(hc.additional_enrichment_note)
    if hc.history_truncated:
        notes.append(
            f"History truncated at {hc.truncation_limit} events; coverage_status is PARTIAL and patterns may be incomplete."
        )
    if hc.failed_partitions:
        notes.append(
            f"Failed to read {len(hc.failed_partitions)} partition(s): {', '.join(hc.failed_partitions)}."
        )
    if not result.direction_semantics_verified:
        notes.append(
            "Transaction direction semantics could not be verified; direction-dependent rules are marked UNSUPPORTED."
        )
    for note in hc.coverage_notes:
        if note not in notes:
            notes.append(note)
    return notes


def _to_analysis_response(result: AccountMotifAnalysisResult) -> AccountMotifAnalysisResponse:
    """Map internal detector result to the public FastAPI response contract."""
    hc = result.history_coverage
    motifs_by_type: Dict[str, int] = dict(sorted(Counter(m.motif_type.value for m in result.motifs).items()))
    episodes_by_type: Dict[str, int] = dict(sorted(Counter(e.motif_type.value for e in result.episodes).items()))

    motif_items = [
        MotifInstanceResponse(
            motif_id=m.motif_id,
            account_id=m.account_id,
            motif_type=m.motif_type,
            rule_id=m.rule_id,
            rule_version=m.rule_version,
            rule_status=m.rule_status,
            window_start=m.window_start,
            window_end=m.window_end,
            transaction_count=m.transaction_count,
            counterparty_count=m.counterparty_count,
            total_inflow=m.total_inflow,
            total_outflow=m.total_outflow,
            supporting_transaction_ids=list(m.supporting_transaction_ids),
            total_supporting_events=m.total_supporting_events,
            supporting_ids_truncated=m.supporting_ids_truncated,
            observation_cutoff=m.observation_cutoff,
            detection_status=m.detection_status,
            limitations=m.limitations,
            evidence_metadata=dict(m.evidence_metadata),
            generated_at=m.generated_at,
        )
        for m in result.motifs
    ]

    total_motifs = len(motif_items)
    total_episodes = len(result.episodes)

    return AccountMotifAnalysisResponse(
        account_id=result.account_id,
        rule_catalogue_version=result.catalogue_version,
        episode_grouping_rule_version=result.episode_grouping_rule_version,
        observation_cutoff=result.observation_cutoff,
        direction_semantics_verified=result.direction_semantics_verified,
        coverage_status=result.coverage_status,
        partitions_examined=list(result.partitions_examined),
        raw_events_scanned=hc.raw_events_scanned,
        valid_events_retained=hc.valid_events_retained,
        excluded_events=hc.excluded_events_total,
        negative_postings_isolated=hc.negative_postings_isolated,
        duplicate_ids_removed=hc.duplicate_ids_removed,
        history_truncated=hc.history_truncated,
        history_coverage=hc.model_copy(deep=True),
        total_motifs=total_motifs,
        total_episodes=total_episodes,
        motif_type_filter=None,
        filtered_total_motifs=total_motifs,
        filtered_total_episodes=total_episodes,
        motifs_pagination=OffsetPaginationMeta(
            offset=0,
            limit=max(1, total_motifs),
            total=total_motifs,
            returned=total_motifs,
            has_more=False,
            next_offset=None,
        ),
        episodes_pagination=OffsetPaginationMeta(
            offset=0,
            limit=max(1, total_episodes),
            total=total_episodes,
            returned=total_episodes,
            has_more=False,
            next_offset=None,
        ),
        transaction_refs_deduplicated=False,
        transaction_refs=None,
        motifs_by_type=motifs_by_type,
        episodes_by_type=episodes_by_type,
        motifs=motif_items,
        episodes=[e.model_copy(deep=True) for e in result.episodes],
        rule_statuses=[ev.model_copy(deep=True) for ev in result.rule_evaluations],
        limitations=_build_limitations(result),
        disclaimer=CLAIM_BOUNDARY_DISCLAIMER,
        generated_at=result.generated_at,
    )


class MotifService:
    """Deterministic motif analysis service with thread-safe bounded per-account LRU caching."""

    def __init__(
        self,
        max_cache_size: int = 256,
        detector: Optional[TemporalMotifDetector] = None,
    ):
        self._max_cache_size: int = max(1, int(max_cache_size))
        self._detector: TemporalMotifDetector = detector or motif_detector
        self._lock: threading.RLock = threading.RLock()
        self._cache: OrderedDict[Tuple[str, Optional[int]], AccountMotifAnalysisResponse] = OrderedDict()

    def clear_cache(self) -> None:
        """Clear all cached motif analysis responses."""
        with self._lock:
            self._cache.clear()

    def _get_cached_ref(self, cache_key: Tuple[str, Optional[int]]) -> Optional[AccountMotifAnalysisResponse]:
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is None:
                return None
            self._cache.move_to_end(cache_key)
            return cached

    def _get_cached(self, cache_key: Tuple[str, Optional[int]]) -> Optional[AccountMotifAnalysisResponse]:
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is None:
                return None
            self._cache.move_to_end(cache_key)
            return cached.model_copy(deep=True)

    def _put_cached(
        self, cache_key: Tuple[str, Optional[int]], response: AccountMotifAnalysisResponse
    ) -> AccountMotifAnalysisResponse:
        stored = response.model_copy(deep=True)
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
            elif len(self._cache) >= self._max_cache_size:
                self._cache.popitem(last=False)
            self._cache[cache_key] = stored
        return stored

    def _get_full_cached_entry(
        self,
        account_id: str,
        max_events: Optional[int] = None,
    ) -> AccountMotifAnalysisResponse:
        """Return immutable-by-convention cached full response without holding lock across DuckDB I/O."""
        rec = account_store.get_account_record(account_id)
        cache_key = (account_id, max_events)
        cached = self._get_cached_ref(cache_key)
        if cached is not None:
            return cached

        opening_date = rec.get("account_opening_date")
        result = self._detector.detect_for_account(
            account_id=account_id,
            max_events=max_events,
            account_opening_date=str(opening_date) if opening_date else None,
        )
        response = _to_analysis_response(result)
        self._put_cached(cache_key, response)
        return response

    def get_full_account_motifs(
        self,
        account_id: str,
        max_events: Optional[int] = None,
    ) -> AccountMotifAnalysisResponse:
        """Return deep-copied full unpaginated temporal motif analysis (for internal consumers like EvidenceLedgerService)."""
        full = self._get_full_cached_entry(account_id=account_id, max_events=max_events)
        return full.model_copy(deep=True)

    def get_account_motifs(
        self,
        account_id: str,
        max_events: Optional[int] = None,
        motifs_offset: Optional[int] = None,
        motifs_limit: Optional[int] = None,
        episodes_offset: Optional[int] = None,
        episodes_limit: Optional[int] = None,
        motif_type: Optional[MotifType] = None,
        deduplicate_transaction_refs: bool = False,
    ) -> AccountMotifAnalysisResponse:
        """Validate account_id and return full or deterministically paginated/filtered temporal motif analysis."""
        is_unpaginated_legacy_call = (
            motifs_offset is None
            and motifs_limit is None
            and episodes_offset is None
            and episodes_limit is None
            and motif_type is None
            and not deduplicate_transaction_refs
        )
        if is_unpaginated_legacy_call:
            return self.get_full_account_motifs(account_id=account_id, max_events=max_events)

        eff_motifs_offset = 0 if motifs_offset is None else int(motifs_offset)
        eff_motifs_limit = settings.default_page_size if motifs_limit is None else int(motifs_limit)
        eff_episodes_offset = 0 if episodes_offset is None else int(episodes_offset)
        eff_episodes_limit = settings.default_page_size if episodes_limit is None else int(episodes_limit)

        if eff_motifs_offset < 0 or eff_episodes_offset < 0:
            raise InvalidQueryError(
                "Pagination offsets must be >= 0.",
                details={"motifs_offset": eff_motifs_offset, "episodes_offset": eff_episodes_offset},
            )
        if (
            eff_motifs_limit < 1
            or eff_motifs_limit > settings.max_page_size
            or eff_episodes_limit < 1
            or eff_episodes_limit > settings.max_page_size
        ):
            raise InvalidQueryError(
                f"Pagination limits must be between 1 and {settings.max_page_size}.",
                details={"motifs_limit": eff_motifs_limit, "episodes_limit": eff_episodes_limit},
            )

        resolved_motif_type: Optional[MotifType] = None
        if motif_type is not None:
            if isinstance(motif_type, MotifType):
                resolved_motif_type = motif_type
            else:
                try:
                    resolved_motif_type = MotifType(str(motif_type))
                except ValueError as exc:
                    raise InvalidQueryError(
                        f"Unsupported motif_type filter: {motif_type}",
                        details={"motif_type": str(motif_type)},
                    ) from exc

        full = self._get_full_cached_entry(account_id=account_id, max_events=max_events)

        if resolved_motif_type is not None:
            filtered_motifs = [m for m in full.motifs if m.motif_type == resolved_motif_type]
            filtered_episodes = [ep for ep in full.episodes if ep.motif_type == resolved_motif_type]
        else:
            filtered_motifs = list(full.motifs)
            filtered_episodes = list(full.episodes)

        sorted_motifs = sorted(filtered_motifs, key=lambda m: (m.window_start, m.rule_id, m.motif_id))
        sorted_episodes = sorted(
            filtered_episodes,
            key=lambda ep: (_parse_iso_utc_ns(ep.first_observed_at), ep.motif_type.value, ep.episode_id),
        )

        m_total = len(sorted_motifs)
        e_total = len(sorted_episodes)

        paged_motifs = [
            m.model_copy(deep=True)
            for m in sorted_motifs[eff_motifs_offset : eff_motifs_offset + eff_motifs_limit]
        ]
        paged_episodes = [
            ep.model_copy(deep=True)
            for ep in sorted_episodes[eff_episodes_offset : eff_episodes_offset + eff_episodes_limit]
        ]

        m_returned = len(paged_motifs)
        e_returned = len(paged_episodes)
        m_has_more = (eff_motifs_offset + m_returned) < m_total
        e_has_more = (eff_episodes_offset + e_returned) < e_total

        tx_refs: Optional[List[str]] = None
        if deduplicate_transaction_refs:
            for m in paged_motifs:
                m.supporting_transaction_ids = list(dict.fromkeys(m.supporting_transaction_ids))
            paged_motif_by_id = {m.motif_id: m for m in paged_motifs}
            for ep in paged_episodes:
                paged_motif_tids_for_ep = {
                    tid
                    for mid in ep.supporting_motif_ids
                    if mid in paged_motif_by_id
                    for tid in paged_motif_by_id[mid].supporting_transaction_ids
                }
                ep.supporting_transaction_ids = list(
                    dict.fromkeys(
                        tid
                        for tid in ep.supporting_transaction_ids
                        if tid not in paged_motif_tids_for_ep
                    )
                )

        return AccountMotifAnalysisResponse(
            account_id=full.account_id,
            rule_catalogue_version=full.rule_catalogue_version,
            episode_grouping_rule_version=full.episode_grouping_rule_version,
            observation_cutoff=full.observation_cutoff,
            direction_semantics_verified=full.direction_semantics_verified,
            coverage_status=full.coverage_status,
            partitions_examined=list(full.partitions_examined),
            raw_events_scanned=full.raw_events_scanned,
            valid_events_retained=full.valid_events_retained,
            excluded_events=full.excluded_events,
            negative_postings_isolated=full.negative_postings_isolated,
            duplicate_ids_removed=full.duplicate_ids_removed,
            history_truncated=full.history_truncated,
            history_coverage=full.history_coverage.model_copy(deep=True),
            total_motifs=full.total_motifs,
            total_episodes=full.total_episodes,
            motif_type_filter=resolved_motif_type,
            filtered_total_motifs=m_total,
            filtered_total_episodes=e_total,
            motifs_pagination=OffsetPaginationMeta(
                offset=eff_motifs_offset,
                limit=eff_motifs_limit,
                total=m_total,
                returned=m_returned,
                has_more=m_has_more,
                next_offset=(eff_motifs_offset + m_returned) if m_has_more else None,
            ),
            episodes_pagination=OffsetPaginationMeta(
                offset=eff_episodes_offset,
                limit=eff_episodes_limit,
                total=e_total,
                returned=e_returned,
                has_more=e_has_more,
                next_offset=(eff_episodes_offset + e_returned) if e_has_more else None,
            ),
            transaction_refs_deduplicated=bool(deduplicate_transaction_refs),
            transaction_refs=tx_refs,
            motifs_by_type=dict(full.motifs_by_type),
            episodes_by_type=dict(full.episodes_by_type),
            motifs=paged_motifs,
            episodes=paged_episodes,
            rule_statuses=[ev.model_copy(deep=True) for ev in full.rule_statuses],
            limitations=list(full.limitations),
            disclaimer=full.disclaimer,
            generated_at=full.generated_at,
        )

    def get_account_motif_summary(
        self,
        account_id: str,
        max_events: Optional[int] = None,
    ) -> AccountMotifSummaryResponse:
        """Return lightweight motif counts, rule statuses, and coverage summary without deep-copying motifs/episodes."""
        full = self._get_full_cached_entry(account_id=account_id, max_events=max_events)
        hc = full.history_coverage
        return AccountMotifSummaryResponse(
            account_id=full.account_id,
            rule_catalogue_version=full.rule_catalogue_version,
            episode_grouping_rule_version=full.episode_grouping_rule_version,
            observation_cutoff=full.observation_cutoff,
            direction_semantics_verified=full.direction_semantics_verified,
            coverage_status=full.coverage_status,
            partitions_examined_count=len(full.partitions_examined),
            partitions_examined=list(full.partitions_examined),
            raw_events_scanned=full.raw_events_scanned,
            valid_events_retained=full.valid_events_retained,
            excluded_events=full.excluded_events,
            negative_postings_isolated=full.negative_postings_isolated,
            duplicate_ids_removed=full.duplicate_ids_removed,
            history_truncated=full.history_truncated,
            observed_span_days=hc.observed_span_days,
            earliest_observed_ts=hc.earliest_observed_ts,
            latest_observed_ts=hc.latest_observed_ts,
            left_censored=hc.left_censored,
            total_motifs=full.total_motifs,
            total_episodes=full.total_episodes,
            motifs_by_type=dict(full.motifs_by_type),
            episodes_by_type=dict(full.episodes_by_type),
            rule_statuses=[ev.model_copy(deep=True) for ev in full.rule_statuses],
            limitations=list(full.limitations),
            disclaimer=full.disclaimer,
            generated_at=full.generated_at,
        )


motif_service = MotifService()
