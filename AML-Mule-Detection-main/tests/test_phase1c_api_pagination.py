"""
tests/test_phase1c_api_pagination.py
Phase 1C (R3 & R6) backend verification tests for bounded motif/episode pagination,
exact totals, deterministic ordering, motif_type filtering, lossless transaction-ref
deduplication, lightweight /motif-summary, thread-safe OrderedDict LRU cache,
EvidenceLedgerService backwards compatibility, and zero PII/label exposure.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import pytest
from fastapi.testclient import TestClient

from src.core.exceptions import InvalidQueryError
from src.data.store import account_store
from src.main import app
from src.ml.motifs.contracts import (
    AccountMotifAnalysisResult,
    CoverageStatus,
    DetectionStatus,
    HistoryCoverageReport,
    MotifEpisode,
    MotifInstance,
    MotifRuleEvaluation,
    MotifType,
    RuleStatus,
)
from src.ml.motifs.motif_detector import _parse_iso_utc_ns
from src.schemas.evidence_ledger import AssertionType
from src.services.evidence_ledger import evidence_ledger_service
from src.services.motif_service import MotifService, motif_service

client = TestClient(app)

HIGH_MOTIF_ACCOUNT = "ACCT_119961"   # 280 motifs, 51 episodes
HIGH_EPISODE_ACCOUNT = "ACCT_000002" # 134 motifs, 126 episodes
SMALL_ACCOUNT = "ACCT_156301"        # 13 motifs, 13 episodes
EMPTY_ACCOUNT = "ACCT_097111"        # 0 motifs, 0 episodes

FORBIDDEN_PII_AND_LABEL_KEYS = (
    "masked_name",
    "masked_phone",
    "masked_address",
    "customer_name",
    "phone_number",
    "pan_number",
    "aadhaar",
    "email",
    "is_mule",
    "mule_label",
)


@pytest.fixture(scope="module", autouse=True)
def ensure_store():
    if not account_store.is_loaded:
        account_store.load()


def test_pagination_union_matches_full_unpaginated_set():
    """Iterating paginated /motifs pages must reconstruct the exact full motif and episode sets with zero duplicates."""
    motif_service.clear_cache()
    full = motif_service.get_full_account_motifs(HIGH_MOTIF_ACCOUNT)
    expected_motif_ids = [m.motif_id for m in full.motifs]
    expected_episode_ids = [ep.episode_id for ep in full.episodes]

    collected_motif_ids = []
    m_offset = 0
    while True:
        res = client.get(
            f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
            params={"motifs_offset": m_offset, "motifs_limit": 50, "episodes_limit": 1},
        )
        assert res.status_code == 200, res.text
        payload = res.json()
        page_ids = [m["motif_id"] for m in payload["motifs"]]
        collected_motif_ids.extend(page_ids)
        meta = payload["motifs_pagination"]
        assert meta["offset"] == m_offset
        assert meta["limit"] == 50
        assert meta["returned"] == len(page_ids)
        assert meta["total"] == len(expected_motif_ids)
        if not meta["has_more"]:
            assert meta["next_offset"] is None
            break
        assert meta["next_offset"] == m_offset + meta["returned"]
        m_offset = meta["next_offset"]

    collected_episode_ids = []
    e_offset = 0
    while True:
        res = client.get(
            f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
            params={"motifs_limit": 1, "episodes_offset": e_offset, "episodes_limit": 20},
        )
        assert res.status_code == 200, res.text
        payload = res.json()
        page_ids = [ep["episode_id"] for ep in payload["episodes"]]
        collected_episode_ids.extend(page_ids)
        meta = payload["episodes_pagination"]
        assert meta["offset"] == e_offset
        assert meta["limit"] == 20
        assert meta["returned"] == len(page_ids)
        assert meta["total"] == len(expected_episode_ids)
        if not meta["has_more"]:
            assert meta["next_offset"] is None
            break
        assert meta["next_offset"] == e_offset + meta["returned"]
        e_offset = meta["next_offset"]

    assert len(collected_motif_ids) == len(set(collected_motif_ids)) == len(expected_motif_ids) == 280
    assert set(collected_motif_ids) == set(expected_motif_ids)
    assert len(collected_episode_ids) == len(set(collected_episode_ids)) == len(expected_episode_ids) == 51
    assert set(collected_episode_ids) == set(expected_episode_ids)


def test_exact_totals_and_pagination_metadata_invariants():
    """Verify exact totals, returned counts, has_more, and next_offset across first, middle, and final pages."""
    # ACCT_000002 has 134 motifs and 126 episodes
    for offset, limit, exp_returned, exp_more, exp_next in [
        (0, 50, 50, True, 50),
        (50, 50, 50, True, 100),
        (100, 50, 34, False, None),
    ]:
        res = client.get(
            f"/api/v1/accounts/{HIGH_EPISODE_ACCOUNT}/motifs",
            params={"motifs_offset": offset, "motifs_limit": limit, "episodes_offset": offset, "episodes_limit": limit},
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["total_motifs"] == 134
        assert data["total_episodes"] == 126
        assert data["filtered_total_motifs"] == 134
        assert data["filtered_total_episodes"] == 126

        m_meta = data["motifs_pagination"]
        assert m_meta == {
            "offset": offset,
            "limit": limit,
            "total": 134,
            "returned": exp_returned,
            "has_more": exp_more,
            "next_offset": exp_next,
        }
        assert len(data["motifs"]) == exp_returned

    # Final page check for 126 episodes at offset=100, limit=50
    ep_meta = res.json()["episodes_pagination"]
    assert ep_meta == {
        "offset": 100,
        "limit": 50,
        "total": 126,
        "returned": 26,
        "has_more": False,
        "next_offset": None,
    }


def test_out_of_range_offsets_and_empty_account_boundaries():
    """Out-of-range offsets and zero-motif accounts must return empty slices with exact totals and has_more=False."""
    res = client.get(
        f"/api/v1/accounts/{SMALL_ACCOUNT}/motifs",
        params={"motifs_offset": 9999, "motifs_limit": 25, "episodes_offset": 9999, "episodes_limit": 25},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["total_motifs"] == 13
    assert data["total_episodes"] == 13
    assert data["filtered_total_motifs"] == 13
    assert data["filtered_total_episodes"] == 13
    assert data["motifs"] == []
    assert data["episodes"] == []
    assert data["motifs_pagination"] == {
        "offset": 9999,
        "limit": 25,
        "total": 13,
        "returned": 0,
        "has_more": False,
        "next_offset": None,
    }
    assert data["episodes_pagination"] == {
        "offset": 9999,
        "limit": 25,
        "total": 13,
        "returned": 0,
        "has_more": False,
        "next_offset": None,
    }

    empty_res = client.get(f"/api/v1/accounts/{EMPTY_ACCOUNT}/motifs")
    assert empty_res.status_code == 200, empty_res.text
    empty_data = empty_res.json()
    assert empty_data["total_motifs"] == 0
    assert empty_data["total_episodes"] == 0
    assert empty_data["motifs"] == []
    assert empty_data["episodes"] == []
    assert empty_data["motifs_pagination"]["has_more"] is False
    assert empty_data["motifs_pagination"]["next_offset"] is None
    assert empty_data["episodes_pagination"]["has_more"] is False
    assert empty_data["episodes_pagination"]["next_offset"] is None


@pytest.mark.parametrize(
    "params",
    [
        {"motifs_limit": 0},
        {"motifs_limit": -5},
        {"motifs_limit": 101},
        {"episodes_limit": 0},
        {"episodes_limit": 101},
        {"motifs_offset": -1},
        {"episodes_offset": -1},
        {"motif_type": "NOT_A_REAL_MOTIF"},
    ],
)
def test_invalid_and_overbound_pagination_params_rejected_422(params):
    """FastAPI must reject out-of-bounds pagination parameters and invalid motif_type with HTTP 422."""
    res = client.get(f"/api/v1/accounts/{SMALL_ACCOUNT}/motifs", params=params)
    assert res.status_code == 422


def test_service_layer_rejects_invalid_bounds_and_motif_type():
    """Direct MotifService calls must enforce bounds and valid MotifType via InvalidQueryError."""
    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(SMALL_ACCOUNT, motifs_limit=101)
    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(SMALL_ACCOUNT, motifs_limit=0)
    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(SMALL_ACCOUNT, episodes_limit=101)
    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(SMALL_ACCOUNT, motifs_offset=-1)
    with pytest.raises(InvalidQueryError):
        motif_service.get_account_motifs(SMALL_ACCOUNT, motif_type="INVALID_MOTIF_TYPE")  # type: ignore[arg-type]


def test_motif_type_filtering_preserves_totals_and_filtered_totals():
    """Filtering by motif_type updates filtered_total_* while preserving full account total_* and distributions."""
    full = motif_service.get_full_account_motifs(HIGH_MOTIF_ACCOUNT)

    # Small filtered subset: REPEATED_AMOUNT_PATTERN (5 motifs)
    res_rep = client.get(
        f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
        params={"motif_type": "REPEATED_AMOUNT_PATTERN", "motifs_limit": 25, "episodes_limit": 25},
    )
    assert res_rep.status_code == 200, res_rep.text
    rep_data = res_rep.json()
    assert rep_data["motif_type_filter"] == "REPEATED_AMOUNT_PATTERN"
    assert rep_data["total_motifs"] == full.total_motifs == 280
    assert rep_data["total_episodes"] == full.total_episodes == 51
    assert rep_data["motifs_by_type"] == full.motifs_by_type
    assert rep_data["episodes_by_type"] == full.episodes_by_type
    assert rep_data["filtered_total_motifs"] == 5
    assert rep_data["motifs_pagination"]["total"] == 5
    assert len(rep_data["motifs"]) == 5
    assert all(m["motif_type"] == "REPEATED_AMOUNT_PATTERN" for m in rep_data["motifs"])
    assert all(ep["motif_type"] == "REPEATED_AMOUNT_PATTERN" for ep in rep_data["episodes"])

    # Multi-page filtered subset: FAN_OUT (135 motifs)
    fan_out_ids = []
    offset = 0
    while True:
        res_fo = client.get(
            f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
            params={"motif_type": "FAN_OUT", "motifs_offset": offset, "motifs_limit": 50},
        )
        assert res_fo.status_code == 200, res_fo.text
        fo_data = res_fo.json()
        assert fo_data["filtered_total_motifs"] == 135
        assert fo_data["total_motifs"] == 280
        fan_out_ids.extend(m["motif_id"] for m in fo_data["motifs"])
        assert all(m["motif_type"] == "FAN_OUT" for m in fo_data["motifs"])
        if not fo_data["motifs_pagination"]["has_more"]:
            break
        offset = fo_data["motifs_pagination"]["next_offset"]
    assert len(fan_out_ids) == len(set(fan_out_ids)) == 135

    # Empty filter match: DORMANT_TO_ACTIVE on ACCT_119961
    res_empty = client.get(
        f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
        params={"motif_type": "DORMANT_TO_ACTIVE"},
    )
    assert res_empty.status_code == 200
    e_data = res_empty.json()
    assert e_data["filtered_total_motifs"] == 0
    assert e_data["filtered_total_episodes"] == 0
    assert e_data["total_motifs"] == 280
    assert e_data["motifs"] == []
    assert e_data["episodes"] == []


def test_deterministic_stable_ordering():
    """Repeated paginated requests must preserve exact deterministic motif and episode sort order."""
    full = motif_service.get_full_account_motifs(HIGH_MOTIF_ACCOUNT)
    expected_motifs = sorted(full.motifs, key=lambda m: (m.window_start, m.rule_id, m.motif_id))
    expected_episodes = sorted(
        full.episodes,
        key=lambda ep: (_parse_iso_utc_ns(ep.first_observed_at), ep.motif_type.value, ep.episode_id),
    )

    for _ in range(2):
        r1 = client.get(
            f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
            params={"motifs_offset": 0, "motifs_limit": 30, "episodes_offset": 0, "episodes_limit": 30},
        ).json()
        r2 = client.get(
            f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
            params={"motifs_offset": 30, "motifs_limit": 30, "episodes_offset": 30, "episodes_limit": 30},
        ).json()
        combined_m_ids = [m["motif_id"] for m in r1["motifs"]] + [m["motif_id"] for m in r2["motifs"]]
        combined_ep_ids = [ep["episode_id"] for ep in r1["episodes"]] + [ep["episode_id"] for ep in r2["episodes"]]
        assert combined_m_ids == [m.motif_id for m in expected_motifs[:60]]
        assert combined_ep_ids == [ep.episode_id for ep in expected_episodes]


@pytest.mark.parametrize(
    "account_id,limit",
    [
        (SMALL_ACCOUNT, 25),
        (HIGH_EPISODE_ACCOUNT, 10),
        (HIGH_EPISODE_ACCOUNT, 25),
        (HIGH_MOTIF_ACCOUNT, 10),
        (HIGH_MOTIF_ACCOUNT, 25),
        (HIGH_MOTIF_ACCOUNT, 100),
    ],
)
def test_deduplicate_transaction_refs_lossless_and_never_inflates(account_id, limit):
    """deduplicate_transaction_refs=True must strictly reduce or preserve JSON bytes and keep episode refs 100% recoverable."""
    raw_res = client.get(
        f"/api/v1/accounts/{account_id}/motifs",
        params={"motifs_limit": limit, "episodes_limit": limit, "deduplicate_transaction_refs": False},
    )
    dedup_res = client.get(
        f"/api/v1/accounts/{account_id}/motifs",
        params={"motifs_limit": limit, "episodes_limit": limit, "deduplicate_transaction_refs": True},
    )
    assert raw_res.status_code == 200
    assert dedup_res.status_code == 200
    assert len(dedup_res.content) <= len(raw_res.content)

    raw_data = raw_res.json()
    dedup_data = dedup_res.json()
    assert raw_data["transaction_refs_deduplicated"] is False
    assert dedup_data["transaction_refs_deduplicated"] is True
    assert dedup_data["transaction_refs"] is None

    # Motifs retain supporting_transaction_ids intact
    assert [m["supporting_transaction_ids"] for m in dedup_data["motifs"]] == [
        list(dict.fromkeys(m["supporting_transaction_ids"])) for m in raw_data["motifs"]
    ]

    # Episodes omit ONLY tids present in linked motifs of the same slice, remaining 100% lossless
    dedup_motif_by_id = {m["motif_id"]: m for m in dedup_data["motifs"]}
    for raw_ep, dedup_ep in zip(raw_data["episodes"], dedup_data["episodes"]):
        assert raw_ep["episode_id"] == dedup_ep["episode_id"]
        linked_motif_tids = {
            tid
            for mid in dedup_ep["supporting_motif_ids"]
            if mid in dedup_motif_by_id
            for tid in dedup_motif_by_id[mid]["supporting_transaction_ids"]
        }
        assert set(dedup_ep["supporting_transaction_ids"]).isdisjoint(linked_motif_tids)
        assert set(dedup_ep["supporting_transaction_ids"]) == (
            set(raw_ep["supporting_transaction_ids"]) - linked_motif_tids
        )
        reconstructed = set(dedup_ep["supporting_transaction_ids"]) | linked_motif_tids
        assert set(raw_ep["supporting_transaction_ids"]).issubset(reconstructed)
        if not raw_ep["supporting_ids_truncated"]:
            assert reconstructed == set(raw_ep["supporting_transaction_ids"])


def test_motif_summary_lightweight_contract_and_consistency():
    """/motif-summary must stay lightweight (<16 KB), exclude arrays/pagination fields, and match /motifs totals."""
    for acct in (HIGH_MOTIF_ACCOUNT, HIGH_EPISODE_ACCOUNT, EMPTY_ACCOUNT):
        sum_res = client.get(f"/api/v1/accounts/{acct}/motif-summary")
        assert sum_res.status_code == 200, sum_res.text
        assert len(sum_res.content) < 16384
        sum_data = sum_res.json()

        for forbidden_key in (
            "motifs",
            "episodes",
            "history_coverage",
            "motif_type_filter",
            "filtered_total_motifs",
            "filtered_total_episodes",
            "motifs_pagination",
            "episodes_pagination",
            "transaction_refs_deduplicated",
            "transaction_refs",
        ):
            assert forbidden_key not in sum_data

        motifs_data = client.get(
            f"/api/v1/accounts/{acct}/motifs",
            params={"motifs_limit": 5, "episodes_limit": 5},
        ).json()
        assert sum_data["account_id"] == acct
        assert sum_data["total_motifs"] == motifs_data["total_motifs"]
        assert sum_data["total_episodes"] == motifs_data["total_episodes"]
        assert sum_data["motifs_by_type"] == motifs_data["motifs_by_type"]
        assert sum_data["episodes_by_type"] == motifs_data["episodes_by_type"]
        assert sum_data["partitions_examined_count"] == len(motifs_data["partitions_examined"])


def _build_synthetic_result(account_id: str) -> AccountMotifAnalysisResult:
    hc = HistoryCoverageReport(
        observation_cutoff="2025-06-30T23:59:59Z",
        coverage_status=CoverageStatus.COMPLETE,
        total_source_partitions=1,
        candidate_partitions_matched=1,
        partitions_examined=["batch-1/part_0001.parquet"],
        partitions_with_rows=["batch-1/part_0001.parquet"],
        raw_events_scanned=10,
        valid_events_retained=10,
        excluded_events_total=0,
    )
    m = MotifInstance(
        motif_id=f"MOTIF-{account_id}-1",
        account_id=account_id,
        motif_type=MotifType.BURST_ACTIVITY,
        rule_id="RULE_BURST_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.POLICY_ALIGNED,
        window_start="2025-06-01T00:00:00Z",
        window_end="2025-06-02T00:00:00Z",
        transaction_count=3,
        supporting_transaction_ids=["TXN_1", "TXN_2", "TXN_3"],
        total_supporting_events=3,
        observation_cutoff="2025-06-30T23:59:59Z",
        detection_status=DetectionStatus.DETECTED,
        limitations="Synthetic test motif.",
        history_coverage=hc,
        generated_at="2026-11-27T00:00:00Z",
    )
    ep = MotifEpisode(
        episode_id=f"EP-{account_id}-1",
        account_id=account_id,
        motif_type=MotifType.BURST_ACTIVITY,
        rule_id="RULE_BURST_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.POLICY_ALIGNED,
        first_observed_at="2025-06-01T00:00:00Z",
        last_observed_at="2025-06-02T00:00:00Z",
        window_count=1,
        unique_transaction_count=3,
        supporting_motif_ids=[m.motif_id],
        supporting_transaction_ids=["TXN_1", "TXN_2", "TXN_3"],
        max_gap_hours_applied=72,
        limitations="Synthetic test episode.",
    )
    rule_eval = MotifRuleEvaluation(
        rule_id="RULE_BURST_V1",
        rule_version="1.0.0",
        motif_type=MotifType.BURST_ACTIVITY,
        rule_status=RuleStatus.POLICY_ALIGNED,
        detection_status=DetectionStatus.DETECTED,
        candidate_count=1,
        reason="Synthetic detection.",
        limitations="Synthetic test rule.",
    )
    return AccountMotifAnalysisResult(
        account_id=account_id,
        catalogue_version="motif_rules_v1.0",
        observation_cutoff="2025-06-30T23:59:59Z",
        direction_semantics_verified=True,
        coverage_status=CoverageStatus.COMPLETE,
        partitions_examined=["batch-1/part_0001.parquet"],
        history_coverage=hc,
        total_motifs=1,
        total_episodes=1,
        motifs=[m],
        episodes=[ep],
        rule_evaluations=[rule_eval],
        generated_at="2026-11-27T00:00:00Z",
    )


def test_lru_cache_eviction_deepcopy_isolation_and_multithreaded_safety():
    """Bounded OrderedDict LRU cache must evict properly, isolate caller mutations, and stay thread-safe."""
    call_lock = threading.Lock()
    call_counts = {}

    class StubDetector:
        def detect_for_account(self, account_id: str, max_events=None, account_opening_date=None):
            with call_lock:
                call_counts[account_id] = call_counts.get(account_id, 0) + 1
            return _build_synthetic_result(account_id)

    svc = MotifService(max_cache_size=2, detector=StubDetector())  # type: ignore[arg-type]

    # Deep-copy isolation: mutating returned objects must not corrupt cached state
    first = svc.get_account_motifs(SMALL_ACCOUNT, motifs_limit=10, episodes_limit=10)
    first.motifs[0].supporting_transaction_ids.append("MUTATED_TXN")
    first.episodes[0].supporting_transaction_ids.clear()
    second = svc.get_account_motifs(SMALL_ACCOUNT, motifs_limit=10, episodes_limit=10)
    assert second.motifs[0].supporting_transaction_ids == ["TXN_1", "TXN_2", "TXN_3"]
    assert second.episodes[0].supporting_transaction_ids == ["TXN_1", "TXN_2", "TXN_3"]
    assert call_counts[SMALL_ACCOUNT] == 1

    # Concurrent multi-threaded reads across 4 real accounts with max_cache_size=2
    accounts = [SMALL_ACCOUNT, HIGH_MOTIF_ACCOUNT, HIGH_EPISODE_ACCOUNT, EMPTY_ACCOUNT]

    def worker(idx: int):
        acct = accounts[idx % len(accounts)]
        mode = idx % 3
        if mode == 0:
            r = svc.get_account_motifs(acct, motifs_offset=0, motifs_limit=10, deduplicate_transaction_refs=True)
            assert r.account_id == acct
            assert r.motifs[0].motif_id == f"MOTIF-{acct}-1"
            assert r.episodes[0].supporting_transaction_ids == []
        elif mode == 1:
            s = svc.get_account_motif_summary(acct)
            assert s.account_id == acct
            assert s.total_motifs == 1
        else:
            f = svc.get_full_account_motifs(acct)
            assert f.account_id == acct
            assert len(f.motifs) == 1
            assert f.episodes[0].supporting_transaction_ids == ["TXN_1", "TXN_2", "TXN_3"]
        return acct

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(32)))

    assert len(results) == 32
    assert len(svc._cache) <= 2


def test_get_full_account_motifs_and_evidence_ledger_backwards_compat():
    """Unpaginated motif_service.get_account_motifs and EvidenceLedgerService must preserve full coverage."""
    legacy_res = motif_service.get_account_motifs(HIGH_MOTIF_ACCOUNT)
    full_res = motif_service.get_full_account_motifs(HIGH_MOTIF_ACCOUNT)
    assert len(legacy_res.motifs) == len(full_res.motifs) == 280
    assert len(legacy_res.episodes) == len(full_res.episodes) == 51
    assert legacy_res.motifs_pagination is not None
    assert legacy_res.motifs_pagination.has_more is False

    manifest = evidence_ledger_service.get_evidence_manifest(SMALL_ACCOUNT)
    motif_assertions = [
        a
        for a in manifest.assertions
        if a.assertion_type == AssertionType.DERIVED_INDICATOR
        and a.claim_code.startswith("MOTIF_INDICATOR_")
    ]
    assert len(motif_assertions) >= 1


def test_zero_pii_and_no_label_exposure_across_paginated_and_summary():
    """Paginated /motifs, filtered/deduplicated /motifs, and /motif-summary must never leak PII or labels."""
    responses = [
        client.get(
            f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
            params={"motifs_limit": 25, "episodes_limit": 25},
        ),
        client.get(
            f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motifs",
            params={
                "motif_type": "FAN_OUT",
                "motifs_limit": 25,
                "episodes_limit": 25,
                "deduplicate_transaction_refs": True,
            },
        ),
        client.get(f"/api/v1/accounts/{HIGH_MOTIF_ACCOUNT}/motif-summary"),
        client.get(f"/api/v1/accounts/{EMPTY_ACCOUNT}/motif-summary"),
    ]
    for res in responses:
        assert res.status_code == 200
        body = json.dumps(res.json()).lower()
        for token in FORBIDDEN_PII_AND_LABEL_KEYS:
            assert token not in body, f"Forbidden token '{token}' leaked in API response"
