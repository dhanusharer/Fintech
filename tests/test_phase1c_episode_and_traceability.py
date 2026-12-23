"""
tests/test_phase1c_episode_and_traceability.py
Phase 1C Milestone M2 verification suite covering:
- Part 1 (8 tests): 6-motif episode_v1.0 grouping boundaries (72h / 168h exact +/- 1s),
  overlap/zero-gap/nested window high-water mark, _select_non_overlapping point-touching rejection,
  transitive chaining, cross-type isolation, REPEATED_AMOUNT_PATTERN cross-bucket merges & overlap
  suppression, DORMANT_TO_ACTIVE 90d non-merge invariant, orphan/singleton preservation & full ID
  count fidelity, and sanitized real-account smoke check.
- Part 2 (4 tests): End-to-end lossless traceability (Motif Instance -> Episode -> Evidence Ledger
  Assertion -> Supporting Transaction IDs) on real accounts (including >25 txn episodes up to 943),
  synthetic orphan/empty-ep_motifs/upstream-truncation edge cases, cache/full-motifs isolation from
  paginated calls, CLAIM_BOUNDARY_DISCLAIMER, and zero PII/label exposure.
"""
from datetime import datetime, timedelta, timezone
import json
from typing import Dict, List
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.core.config import settings
from src.data.store import account_store
from src.ml.motifs.contracts import (
    CoverageStatus,
    DetectionStatus,
    HistoryCoverageReport,
    MotifEpisode,
    MotifInstance,
    MotifType,
    RuleStatus,
)
from src.ml.motifs.motif_detector import (
    TemporalMotifDetector,
    _select_non_overlapping,
    group_motifs_into_episodes,
)
from src.schemas.evidence_ledger import AssertionType
from src.schemas.motifs import (
    AccountMotifAnalysisResponse,
    CLAIM_BOUNDARY_DISCLAIMER,
    MotifInstanceResponse,
)
from src.services.evidence_ledger import evidence_ledger_service
from src.services.motif_service import motif_service


FIXED_TS = "2026-11-27T00:00:00Z"
CUTOFF_TS = "2025-06-30T23:59:59Z"

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def ensure_store():
    if not account_store.is_loaded:
        account_store.load()


def _tx(
    tid: str,
    ts: str,
    amt: float,
    txn_type: str = "C",
    cp: str = "CP_001",
    channel: str = "UPC",
    account_id: str = "ACCT_SYN_M2",
    mcc: int = 5411,
) -> Dict[str, object]:
    return {
        "transaction_id": tid,
        "account_id": account_id,
        "transaction_timestamp": ts,
        "mcc_code": mcc,
        "channel": channel,
        "amount": amt,
        "txn_type": txn_type,
        "counterparty_id": cp,
    }


def _make_motif(
    motif_id: str,
    motif_type: MotifType,
    window_start: str,
    window_end: str,
    tx_ids: List[str],
    account_id: str = "ACCT_SYN_M2",
    rule_id: str = "MOTIF_RULE_V1",
    rule_status: RuleStatus = RuleStatus.EXPERIMENTAL,
    total_supporting_events: int = None,
    supporting_ids_truncated: bool = False,
) -> MotifInstance:
    total_events = total_supporting_events if total_supporting_events is not None else len(tx_ids)
    return MotifInstance(
        motif_id=motif_id,
        account_id=account_id,
        motif_type=motif_type,
        rule_id=rule_id,
        rule_version="1.0.0",
        rule_status=rule_status,
        window_start=window_start,
        window_end=window_end,
        transaction_count=len(tx_ids),
        counterparty_count=len(tx_ids),
        total_inflow=15000.0,
        total_outflow=0.0,
        supporting_transaction_ids=list(tx_ids),
        total_supporting_events=total_events,
        supporting_ids_truncated=supporting_ids_truncated,
        observation_cutoff=CUTOFF_TS,
        history_coverage=HistoryCoverageReport(),
        detection_status=DetectionStatus.DETECTED,
        limitations="Derived behavioral indicator, not proof of crime.",
        evidence_metadata={},
        generated_at=FIXED_TS,
    )


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# PART 1: Episode Grouping Quality & Boundary Tests (8 tests)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "motif_type",
    [
        MotifType.FAN_IN,
        MotifType.FAN_OUT,
        MotifType.RAPID_INFLOW_OUTFLOW,
        MotifType.BURST_ACTIVITY,
    ],
)
def test_episode_exact_72h_boundaries_all_72h_motif_types(motif_type: MotifType):
    """Verify exact 72h - 1s / 72h merge and 72h + 1s split across all four 72h motif types."""
    gap_map = {
        "FAN_IN": 72,
        "FAN_OUT": 72,
        "RAPID_INFLOW_OUTFLOW": 72,
        "BURST_ACTIVITY": 72,
    }
    base_start = datetime(2025, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    base_end = base_start + timedelta(hours=12)

    for delta_s, expected_eps in [(72 * 3600 - 1, 1), (72 * 3600, 1), (72 * 3600 + 1, 2)]:
        m1 = _make_motif(
            f"MOTIF-A-{delta_s}",
            motif_type,
            _iso(base_start),
            _iso(base_end),
            ["TX_A1", "TX_A2"],
        )
        m2_start = base_end + timedelta(seconds=delta_s)
        m2_end = m2_start + timedelta(hours=6)
        m2 = _make_motif(
            f"MOTIF-B-{delta_s}",
            motif_type,
            _iso(m2_start),
            _iso(m2_end),
            ["TX_B1", "TX_B2"],
        )

        episodes = group_motifs_into_episodes(
            account_id="ACCT_SYN_M2",
            motifs=[m1, m2],
            max_gap_hours_by_motif=gap_map,
            default_max_gap_hours=72,
        )
        assert len(episodes) == expected_eps
        assert all(ep.max_gap_hours_applied == 72 for ep in episodes)
        if expected_eps == 1:
            assert episodes[0].window_count == 2
            assert episodes[0].supporting_motif_ids == [m1.motif_id, m2.motif_id]
        else:
            assert [ep.window_count for ep in episodes] == [1, 1]


@pytest.mark.parametrize(
    "motif_type",
    [MotifType.DORMANT_TO_ACTIVE, MotifType.REPEATED_AMOUNT_PATTERN],
)
def test_episode_exact_168h_boundaries_168h_motif_types(motif_type: MotifType):
    """Verify exact 168h - 1s / 168h merge and 168h + 1s split across both 168h motif types."""
    gap_map = {
        "DORMANT_TO_ACTIVE": 168,
        "REPEATED_AMOUNT_PATTERN": 168,
    }
    base_start = datetime(2025, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    base_end = base_start + timedelta(hours=24)

    for delta_s, expected_eps in [(168 * 3600 - 1, 1), (168 * 3600, 1), (168 * 3600 + 1, 2)]:
        m1 = _make_motif(
            f"MOTIF-A-{delta_s}",
            motif_type,
            _iso(base_start),
            _iso(base_end),
            ["TX_A1", "TX_A2"],
        )
        m2_start = base_end + timedelta(seconds=delta_s)
        m2_end = m2_start + timedelta(hours=12)
        m2 = _make_motif(
            f"MOTIF-B-{delta_s}",
            motif_type,
            _iso(m2_start),
            _iso(m2_end),
            ["TX_B1", "TX_B2"],
        )

        episodes = group_motifs_into_episodes(
            account_id="ACCT_SYN_M2",
            motifs=[m1, m2],
            max_gap_hours_by_motif=gap_map,
            default_max_gap_hours=72,
        )
        assert len(episodes) == expected_eps
        assert all(ep.max_gap_hours_applied == 168 for ep in episodes)
        if expected_eps == 1:
            assert episodes[0].window_count == 2
        else:
            assert [ep.window_count for ep in episodes] == [1, 1]


def test_episode_overlap_zero_gap_and_nested_windows():
    """Verify zero-gap, partial overlap, nested window high-water mark preservation, and _select_non_overlapping."""
    t0 = datetime(2025, 4, 1, 0, 0, 0, tzinfo=timezone.utc)

    # (a) Exact zero-gap
    m_z1 = _make_motif("MOTIF-Z1", MotifType.FAN_IN, _iso(t0), _iso(t0 + timedelta(hours=10)), ["T1"])
    m_z2 = _make_motif(
        "MOTIF-Z2",
        MotifType.FAN_IN,
        _iso(t0 + timedelta(hours=10)),
        _iso(t0 + timedelta(hours=20)),
        ["T2"],
    )
    eps_zero = group_motifs_into_episodes("ACCT_SYN_M2", [m_z1, m_z2], {"FAN_IN": 72})
    assert len(eps_zero) == 1
    assert eps_zero[0].window_count == 2

    # (b) Partial overlap
    m_p1 = _make_motif("MOTIF-P1", MotifType.FAN_OUT, _iso(t0), _iso(t0 + timedelta(hours=12)), ["T1"])
    m_p2 = _make_motif(
        "MOTIF-P2",
        MotifType.FAN_OUT,
        _iso(t0 + timedelta(hours=6)),
        _iso(t0 + timedelta(hours=18)),
        ["T2"],
    )
    eps_partial = group_motifs_into_episodes("ACCT_SYN_M2", [m_p1, m_p2], {"FAN_OUT": 72})
    assert len(eps_partial) == 1
    assert eps_partial[0].last_observed_at == _iso(t0 + timedelta(hours=18))

    # (c) Strictly nested shorter window: B inside A, plus C within 72h of A.end (>72h of B.end)
    a_start, a_end = t0, t0 + timedelta(hours=100)
    b_start, b_end = t0 + timedelta(hours=5), t0 + timedelta(hours=10)
    # C starts 160h from t0: 60h after A_end (<= 72h), but 150h after B_end (> 72h)
    c_start, c_end = t0 + timedelta(hours=160), t0 + timedelta(hours=162)

    m_a = _make_motif("MOTIF-NEST-A", MotifType.FAN_IN, _iso(a_start), _iso(a_end), ["TA"])
    m_b = _make_motif("MOTIF-NEST-B", MotifType.FAN_IN, _iso(b_start), _iso(b_end), ["TB"])
    # Nested-only check first: last_observed_at must stay A.window_end (no regression)
    eps_nested_only = group_motifs_into_episodes("ACCT_SYN_M2", [m_b, m_a], {"FAN_IN": 72})
    assert len(eps_nested_only) == 1
    assert eps_nested_only[0].last_observed_at == _iso(a_end)

    # Nested + C within 72h of A.end: C must merge because high-water mark stayed at A.end
    m_c = _make_motif("MOTIF-NEST-C", MotifType.FAN_IN, _iso(c_start), _iso(c_end), ["TC"])
    eps_nested_c = group_motifs_into_episodes("ACCT_SYN_M2", [m_a, m_b, m_c], {"FAN_IN": 72})
    assert len(eps_nested_c) == 1
    assert eps_nested_c[0].window_count == 3
    assert eps_nested_c[0].last_observed_at == _iso(c_end)

    # (d) _select_non_overlapping rejects point-touching candidates (start_ns == end_ns)
    ns0 = int(pd.Timestamp("2025-04-01T00:00:00Z").value)
    ns1 = int(pd.Timestamp("2025-04-01T10:00:00Z").value)
    ns2 = int(pd.Timestamp("2025-04-01T20:00:00Z").value)
    selected = _select_non_overlapping(
        [
            {"start_ns": ns0, "end_ns": ns1, "score_rank": 100, "supporting_ids": ["T1"]},
            {"start_ns": ns1, "end_ns": ns2, "score_rank": 90, "supporting_ids": ["T2"]},
        ]
    )
    assert len(selected) == 1
    assert selected[0]["supporting_ids"] == ["T1"]


def test_episode_transitive_chaining_and_cross_type_isolation():
    """Verify multi-hop transitive chaining within type and strict isolation across motif types."""
    t0 = datetime(2025, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
    # A: 0h..10h, B: 82h..92h (gap=72h), C: 164h..174h (gap=72h); C.start - A.end = 154h > 72h
    m_a = _make_motif("MOTIF-CH-A", MotifType.FAN_IN, _iso(t0), _iso(t0 + timedelta(hours=10)), ["T1"])
    m_b = _make_motif(
        "MOTIF-CH-B",
        MotifType.FAN_IN,
        _iso(t0 + timedelta(hours=82)),
        _iso(t0 + timedelta(hours=92)),
        ["T2"],
    )
    m_c = _make_motif(
        "MOTIF-CH-C",
        MotifType.FAN_IN,
        _iso(t0 + timedelta(hours=164)),
        _iso(t0 + timedelta(hours=174)),
        ["T3"],
    )

    # Interleaved FAN_OUT at identical timestamps must stay isolated
    m_out_a = _make_motif("MOTIF-OUT-A", MotifType.FAN_OUT, _iso(t0), _iso(t0 + timedelta(hours=10)), ["TO1"])
    m_out_b = _make_motif(
        "MOTIF-OUT-B",
        MotifType.FAN_OUT,
        _iso(t0 + timedelta(hours=82)),
        _iso(t0 + timedelta(hours=92)),
        ["TO2"],
    )

    episodes = group_motifs_into_episodes(
        "ACCT_SYN_M2",
        [m_c, m_out_b, m_a, m_out_a, m_b],
        {"FAN_IN": 72, "FAN_OUT": 72},
    )
    assert len(episodes) == 2
    by_type = {ep.motif_type: ep for ep in episodes}
    assert by_type[MotifType.FAN_IN].window_count == 3
    assert by_type[MotifType.FAN_IN].supporting_motif_ids == ["MOTIF-CH-A", "MOTIF-CH-B", "MOTIF-CH-C"]
    assert by_type[MotifType.FAN_OUT].window_count == 2
    assert by_type[MotifType.FAN_OUT].supporting_motif_ids == ["MOTIF-OUT-A", "MOTIF-OUT-B"]


def test_repeated_amount_cross_bucket_merge_and_overlap_suppression():
    """Verify REPEATED_AMOUNT_PATTERN cross-bucket merge (<=168h) and global overlap suppression."""
    detector = TemporalMotifDetector()

    # (a) Disjoint clusters of 5000 INR and 1000 INR separated by 132h (<= 168h)
    acct_rep1 = "ACCT_SYN_REP_1"
    rows_disjoint = [
        _tx("T_BASE_OLD", "2025-02-01T09:00:00Z", 100.0, "C", "CP_BASE", account_id=acct_rep1),
    ]
    # Cluster 1: 5000 INR on 2025-03-01 (5 txns within 4h)
    for i in range(5):
        rows_disjoint.append(
            _tx(f"T_5K_{i}", f"2025-03-01T1{i}:00:00Z", 5000.0, "D", f"CP_5K_{i}", account_id=acct_rep1)
        )
    # Cluster 2: 1000 INR starting 132h after Cluster 1 end (2025-03-07T02:00:00Z)
    for i in range(5):
        ts = datetime(2025, 3, 7, 2 + i, 0, 0, tzinfo=timezone.utc)
        rows_disjoint.append(
            _tx(f"T_1K_{i}", _iso(ts), 1000.0, "D", f"CP_1K_{i}", account_id=acct_rep1)
        )

    res_disjoint = detector.detect_from_dataframe(
        acct_rep1,
        pd.DataFrame(rows_disjoint),
        generated_at=FIXED_TS,
    )
    rep_motifs = [m for m in res_disjoint.motifs if m.motif_type == MotifType.REPEATED_AMOUNT_PATTERN]
    rep_episodes = [ep for ep in res_disjoint.episodes if ep.motif_type == MotifType.REPEATED_AMOUNT_PATTERN]
    assert len(rep_motifs) == 2
    assert {m.evidence_metadata["repeated_amount_inr"] for m in rep_motifs} == {5000.0, 1000.0}
    assert len(rep_episodes) == 1
    assert rep_episodes[0].window_count == 2
    assert set(rep_episodes[0].supporting_motif_ids) == {m.motif_id for m in rep_motifs}

    # (b) Overlapping 5000 INR and 1000 INR clusters -> _select_non_overlapping retains higher-ranked only
    acct_rep2 = "ACCT_SYN_REP_2"
    rows_overlap = [
        _tx("T_BASE_OLD", "2025-02-01T09:00:00Z", 100.0, "C", "CP_BASE", account_id=acct_rep2),
    ]
    for i in range(6):
        rows_overlap.append(
            _tx(f"T_OV5K_{i}", f"2025-03-10T1{i}:00:00Z", 5000.0, "D", f"CP_5K_{i}", account_id=acct_rep2)
        )
    for i in range(5):
        rows_overlap.append(
            _tx(f"T_OV1K_{i}", f"2025-03-10T1{i}:30:00Z", 1000.0, "D", f"CP_1K_{i}", account_id=acct_rep2)
        )
    res_overlap = detector.detect_from_dataframe(
        acct_rep2,
        pd.DataFrame(rows_overlap),
        generated_at=FIXED_TS,
    )
    rep_ov_motifs = [m for m in res_overlap.motifs if m.motif_type == MotifType.REPEATED_AMOUNT_PATTERN]
    assert len(rep_ov_motifs) == 1
    assert rep_ov_motifs[0].evidence_metadata["repeated_amount_inr"] == 5000.0


def test_dormant_to_active_90d_non_merge_invariant():
    """Verify two 90+ day dormancy reactivations separated by 95d remain 2 singleton episodes (1.0x)."""
    detector = TemporalMotifDetector()
    acct_dorm = "ACCT_SYN_DORM"
    rows = [
        # Initial anchor well before first dormancy (> 120 days total span)
        _tx("T_INIT", "2024-06-01T10:00:00Z", 500.0, "C", "CP_INIT", account_id=acct_dorm),
        # Reactivation 1 after ~110 days of dormancy
        _tx("T_R1_A", "2024-09-20T10:00:00Z", 2000.0, "C", "CP_R1_A", account_id=acct_dorm),
        _tx("T_R1_B", "2024-09-20T12:00:00Z", 1500.0, "D", "CP_R1_B", account_id=acct_dorm),
        # Reactivation 2 after 95 days of dormancy
        _tx("T_R2_A", "2024-12-25T10:00:00Z", 3000.0, "C", "CP_R2_A", account_id=acct_dorm),
        _tx("T_R2_B", "2024-12-25T14:00:00Z", 2500.0, "D", "CP_R2_B", account_id=acct_dorm),
    ]
    res = detector.detect_from_dataframe(
        acct_dorm,
        pd.DataFrame(rows),
        generated_at=FIXED_TS,
    )
    dorm_motifs = [m for m in res.motifs if m.motif_type == MotifType.DORMANT_TO_ACTIVE]
    dorm_episodes = [ep for ep in res.episodes if ep.motif_type == MotifType.DORMANT_TO_ACTIVE]
    assert len(dorm_motifs) == 2
    assert len(dorm_episodes) == 2
    assert all(ep.window_count == 1 for ep in dorm_episodes)
    assert len(dorm_motifs) / len(dorm_episodes) == 1.0


def test_orphan_singleton_preservation_and_full_id_count_fidelity():
    """Verify >25 txn windows and >50 txn chained episodes preserve exact unique_transaction_count and 1:1 motif coverage."""
    detector = TemporalMotifDetector()
    acct_fid = "ACCT_SYN_FIDELITY"
    rows = [
        _tx("T_HIST_OLD", "2025-01-01T09:00:00Z", 500.0, "C", "CP_BASE", account_id=acct_fid),
    ]
    # Window 1: 30 FAN_IN txns within 6h on 2025-03-01 (> 25 motif cap!)
    for i in range(30):
        rows.append(
            _tx(
                f"T_W1_{i:02d}",
                f"2025-03-01T10:{i:02d}:00Z",
                1000.0,
                "C",
                f"CP_W1_{i:02d}",
                account_id=acct_fid,
            )
        )
    # Window 2: 28 FAN_IN txns 40h later on 2025-03-03 (<= 72h gap -> chains into 1 episode with 58 > 50 unique txns!)
    for i in range(28):
        rows.append(
            _tx(
                f"T_W2_{i:02d}",
                f"2025-03-03T04:{i:02d}:00Z",
                1000.0,
                "C",
                f"CP_W2_{i:02d}",
                account_id=acct_fid,
            )
        )
    # Isolated Window 3: 6 FAN_IN txns 200h later on 2025-03-12 (> 72h -> singleton episode)
    for i in range(6):
        rows.append(
            _tx(
                f"T_W3_{i:02d}",
                f"2025-03-12T10:{i:02d}:00Z",
                3000.0,
                "C",
                f"CP_W3_{i:02d}",
                account_id=acct_fid,
            )
        )

    res = detector.detect_from_dataframe(
        acct_fid,
        pd.DataFrame(rows),
        generated_at=FIXED_TS,
    )
    assert len(res.motifs) == sum(ep.window_count for ep in res.episodes)

    claimed_ids = [mid for ep in res.episodes for mid in ep.supporting_motif_ids]
    assert len(claimed_ids) == len(res.motifs)
    assert set(claimed_ids) == {m.motif_id for m in res.motifs}

    fan_in_motifs = [m for m in res.motifs if m.motif_type == MotifType.FAN_IN]
    fan_in_eps = [ep for ep in res.episodes if ep.motif_type == MotifType.FAN_IN]
    assert len(fan_in_motifs) == 3
    assert len(fan_in_eps) == 2

    # First two windows (>25 txns each) are truncated at 25 on MotifInstance
    large_motifs = [m for m in fan_in_motifs if m.transaction_count > 25]
    assert len(large_motifs) == 2
    for lm in large_motifs:
        assert lm.supporting_ids_truncated is True
        assert len(lm.supporting_transaction_ids) == 25
        assert lm.total_supporting_events == lm.transaction_count

    chained_ep = max(fan_in_eps, key=lambda ep: ep.window_count)
    singleton_ep = min(fan_in_eps, key=lambda ep: ep.window_count)
    assert chained_ep.window_count == 2
    assert chained_ep.unique_transaction_count == 58
    assert chained_ep.supporting_ids_truncated is True
    assert len(chained_ep.supporting_transaction_ids) == 50

    assert singleton_ep.window_count == 1
    assert singleton_ep.unique_transaction_count == 6
    assert singleton_ep.supporting_ids_truncated is False


def test_episode_real_account_smoke_sanitized():
    """Read-only smoke check on real accounts verifying 1:1 motif-episode coverage and zero PII."""
    if not (settings.data_dir / "transactions" / "batch-1").exists():
        pytest.skip("Real transaction partitions unavailable in test environment")

    forbidden_tokens = [
        "masked_name",
        "masked_phone",
        "masked_address",
        "customer_name",
        "phone_number",
        "pan_number",
        "aadhaar",
        "is_mule",
        "mule_label",
    ]
    for aid in ("ACCT_156301", "ACCT_119961", "ACCT_051185"):
        res = motif_service.get_full_account_motifs(aid)
        assert res.total_motifs >= res.total_episodes
        assert res.episode_grouping_rule_version == "episode_v1.0"
        assert res.total_motifs == sum(ep.window_count for ep in res.episodes)

        ep_motif_ids = [mid for ep in res.episodes for mid in ep.supporting_motif_ids]
        assert len(ep_motif_ids) == len(res.motifs)
        assert set(ep_motif_ids) == {m.motif_id for m in res.motifs}

        payload = res.model_dump_json().lower()
        for tok in forbidden_tokens:
            assert tok not in payload


# ---------------------------------------------------------------------------
# PART 2: Evidence Traceability, Edge Cases, Cache & Claim-Boundary Tests (4 tests)
# ---------------------------------------------------------------------------

def test_end_to_end_lossless_evidence_traceability_real_accounts():
    """
    Verify Motif Instance -> Episode -> Evidence Ledger Assertion -> Supporting Transaction IDs
    is 100% lossless across ACCT_156301, ACCT_119961 (max 364 txns), ACCT_000494 (max 943 txns),
    ACCT_000002, and ACCT_097111 (0 motifs).
    """
    if not (settings.data_dir / "transactions" / "batch-1").exists():
        pytest.skip("Real transaction partitions unavailable in test environment")

    for aid in ("ACCT_156301", "ACCT_119961", "ACCT_000494", "ACCT_000002", "ACCT_097111"):
        analysis = motif_service.get_full_account_motifs(aid)
        manifest = evidence_ledger_service.get_evidence_manifest(aid)

        motif_assertions = [
            a for a in manifest.assertions if a.claim_code.startswith("MOTIF_INDICATOR_")
        ]
        if aid == "ACCT_097111":
            assert analysis.total_motifs == 0
            assert len(motif_assertions) == 0
            continue

        assert len(motif_assertions) == len(analysis.episodes) > 0
        assert_by_ep = {a.value["episode_id"]: a for a in motif_assertions}
        assert len(assert_by_ep) == len(analysis.episodes)
        motif_by_id = {m.motif_id: m for m in analysis.motifs}

        for ep in analysis.episodes:
            assertion = assert_by_ep[ep.episode_id]
            val = assertion.value
            assert assertion.assertion_type == AssertionType.DERIVED_INDICATOR
            assert val["supporting_motif_ids"] == list(ep.supporting_motif_ids)

            asserted_tids = set(val["supporting_transaction_ids"])
            assert set(ep.supporting_transaction_ids).issubset(asserted_tids)

            ep_motifs = [motif_by_id[mid] for mid in ep.supporting_motif_ids]
            any_motif_truncated = any(m.supporting_ids_truncated for m in ep_motifs)
            for m in ep_motifs:
                assert set(m.supporting_transaction_ids).issubset(asserted_tids)

            if not any_motif_truncated:
                assert len(val["supporting_transaction_ids"]) == ep.unique_transaction_count
                assert val["total_supporting_transaction_count"] == ep.unique_transaction_count
                assert val["supporting_transaction_ids_truncated"] is False
                assert len(assertion.source_refs) == ep.unique_transaction_count

            assert assertion.source_refs == [
                f"transactions:transaction_id={tid}" for tid in val["supporting_transaction_ids"]
            ]

    # Specifically verify high-volume >25-txn episodes on ACCT_119961 (max 364) and ACCT_000494 (max 943)
    m_119961 = evidence_ledger_service.get_evidence_manifest("ACCT_119961")
    max_tx_119961 = max(
        a.value["total_supporting_transaction_count"]
        for a in m_119961.assertions
        if a.claim_code.startswith("MOTIF_INDICATOR_")
    )
    assert max_tx_119961 == 364

    m_000494 = evidence_ledger_service.get_evidence_manifest("ACCT_000494")
    max_tx_000494 = max(
        a.value["total_supporting_transaction_count"]
        for a in m_000494.assertions
        if a.claim_code.startswith("MOTIF_INDICATOR_")
    )
    assert max_tx_000494 == 943


def test_evidence_ledger_orphan_empty_ep_motifs_and_upstream_truncation_edge_cases(monkeypatch):
    """
    Verify synthetic edge cases:
    1) Orphan motif not in any episode emits MOTIF_INDICATOR_<TYPE>_MOTIF_<ID> with episode_id=None.
    2) Episode whose supporting_motif_ids are missing/empty does not crash or borrow type_motifs.
    3) Upstream supporting_ids_truncated=True propagates honestly to supporting_transaction_ids_truncated.
    """
    import src.services.evidence_ledger as el_mod

    m_orphan = MotifInstanceResponse(
        motif_id="MOTIF-ORPHAN-01",
        account_id="ACCT_156301",
        motif_type=MotifType.FAN_IN,
        rule_id="MOTIF_FAN_IN_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.EXPERIMENTAL,
        window_start="2025-05-01T00:00:00Z",
        window_end="2025-05-01T12:00:00Z",
        transaction_count=30,
        supporting_transaction_ids=[f"TX_ORP_{i:02d}" for i in range(25)],
        total_supporting_events=30,
        supporting_ids_truncated=True,
        observation_cutoff=CUTOFF_TS,
        limitations="Orphan limitation.",
        generated_at=FIXED_TS,
    )
    m_unrelated_same_type = MotifInstanceResponse(
        motif_id="MOTIF-OTHER-99",
        account_id="ACCT_156301",
        motif_type=MotifType.FAN_OUT,
        rule_id="MOTIF_FAN_OUT_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.EXPERIMENTAL,
        window_start="2025-05-02T00:00:00Z",
        window_end="2025-05-02T08:00:00Z",
        transaction_count=5,
        supporting_transaction_ids=[f"TX_OTH_{i}" for i in range(5)],
        total_supporting_events=5,
        supporting_ids_truncated=False,
        observation_cutoff=CUTOFF_TS,
        limitations="Other limitation.",
        generated_at=FIXED_TS,
    )
    ep_other = MotifEpisode(
        episode_id="EP-OTHER-99",
        account_id="ACCT_156301",
        motif_type=MotifType.FAN_OUT,
        rule_id="MOTIF_FAN_OUT_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.EXPERIMENTAL,
        first_observed_at="2025-05-02T00:00:00Z",
        last_observed_at="2025-05-02T08:00:00Z",
        window_count=1,
        unique_transaction_count=5,
        supporting_motif_ids=["MOTIF-OTHER-99"],
        supporting_transaction_ids=[f"TX_OTH_{i}" for i in range(5)],
        supporting_ids_truncated=False,
        max_gap_hours_applied=72,
        limitations="Other limitation.",
    )
    # Episode with empty ep_motifs match (missing motif ID) AND upstream truncation (>50)
    ep_missing_motifs = MotifEpisode(
        episode_id="EP-EMPTY-MOTIFS",
        account_id="ACCT_156301",
        motif_type=MotifType.FAN_OUT,
        rule_id="MOTIF_FAN_OUT_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.EXPERIMENTAL,
        first_observed_at="2025-05-10T00:00:00Z",
        last_observed_at="2025-05-11T00:00:00Z",
        window_count=2,
        unique_transaction_count=60,
        supporting_motif_ids=["MOTIF-MISSING-01"],
        supporting_transaction_ids=[f"TX_MISS_{i:02d}" for i in range(50)],
        supporting_ids_truncated=True,
        max_gap_hours_applied=72,
        limitations="Episode-only limitation.",
    )
    # Episode referencing a motif whose own supporting_ids_truncated=True
    m_trunc_member = MotifInstanceResponse(
        motif_id="MOTIF-TRUNC-MEM",
        account_id="ACCT_156301",
        motif_type=MotifType.BURST_ACTIVITY,
        rule_id="MOTIF_BURST_ACTIVITY_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.POLICY_ALIGNED,
        window_start="2025-05-15T00:00:00Z",
        window_end="2025-05-15T06:00:00Z",
        transaction_count=28,
        supporting_transaction_ids=[f"TX_TM_{i:02d}" for i in range(25)],
        total_supporting_events=28,
        supporting_ids_truncated=True,
        observation_cutoff=CUTOFF_TS,
        limitations="Burst limitation.",
        generated_at=FIXED_TS,
    )
    ep_trunc_member = MotifEpisode(
        episode_id="EP-TRUNC-MEM",
        account_id="ACCT_156301",
        motif_type=MotifType.BURST_ACTIVITY,
        rule_id="MOTIF_BURST_ACTIVITY_V1",
        rule_version="1.0.0",
        rule_status=RuleStatus.POLICY_ALIGNED,
        first_observed_at="2025-05-15T00:00:00Z",
        last_observed_at="2025-05-15T06:00:00Z",
        window_count=1,
        unique_transaction_count=28,
        supporting_motif_ids=["MOTIF-TRUNC-MEM"],
        supporting_transaction_ids=[f"TX_TM_{i:02d}" for i in range(25)],
        supporting_ids_truncated=True,
        max_gap_hours_applied=72,
        limitations="Burst limitation.",
    )

    stub_response = AccountMotifAnalysisResponse(
        account_id="ACCT_156301",
        rule_catalogue_version="1.0.0",
        observation_cutoff=CUTOFF_TS,
        direction_semantics_verified=True,
        coverage_status=CoverageStatus.COMPLETE,
        history_coverage=HistoryCoverageReport(),
        total_motifs=3,
        total_episodes=3,
        motifs=[m_orphan, m_unrelated_same_type, m_trunc_member],
        episodes=[ep_other, ep_missing_motifs, ep_trunc_member],
        generated_at=FIXED_TS,
    )

    class _StubMotifService:
        def get_full_account_motifs(self, account_id: str, max_events=None):
            return stub_response

        def get_account_motifs(self, *args, **kwargs):
            raise AssertionError("EvidenceLedgerService must call get_full_account_motifs, not get_account_motifs")

    monkeypatch.setattr(el_mod, "motif_service", _StubMotifService())
    manifest = evidence_ledger_service.get_evidence_manifest("ACCT_156301")

    motif_assertions = [a for a in manifest.assertions if a.claim_code.startswith("MOTIF_INDICATOR_")]
    assert len(motif_assertions) == 4
    by_code = {a.claim_code: a for a in motif_assertions}

    # 1) Orphan motif check
    a_orphan = by_code["MOTIF_INDICATOR_FAN_IN_MOTIF_MOTIF-ORPHAN-01"]
    assert a_orphan.value["episode_id"] is None
    assert a_orphan.unit == "motif_orphan_instance"
    assert a_orphan.value["supporting_transaction_ids_truncated"] is True
    assert a_orphan.value["total_supporting_transaction_count"] == 30
    assert len(a_orphan.value["supporting_transaction_ids"]) == 25
    assert CLAIM_BOUNDARY_DISCLAIMER in a_orphan.limitations

    # 2) Missing ep_motifs check: must NOT borrow MOTIF-OTHER-99!
    a_empty = by_code["MOTIF_INDICATOR_FAN_OUT_EP_EP-EMPTY-MOTIFS"]
    assert a_empty.value["representative_motif_id"] == "MOTIF-MISSING-01"
    assert a_empty.value["motif_instances"] == []
    assert a_empty.value["instance_count"] == 0
    assert a_empty.value["supporting_transaction_ids_truncated"] is True
    assert a_empty.value["total_supporting_transaction_count"] == 60
    assert len(a_empty.value["supporting_transaction_ids"]) == 50
    assert "TX_OTH_0" not in a_empty.value["supporting_transaction_ids"]

    # 3) Upstream truncated member inside episode
    a_tm = by_code["MOTIF_INDICATOR_BURST_ACTIVITY_EP_EP-TRUNC-MEM"]
    assert a_tm.value["supporting_transaction_ids_truncated"] is True
    assert a_tm.value["total_supporting_transaction_count"] == 28
    assert len(a_tm.value["supporting_transaction_ids"]) == 25


def test_evidence_ledger_cache_and_full_motifs_isolation_from_paginated_calls():
    """Calling paginated /motifs?motifs_limit=2&episodes_limit=2 must never cause paginated assertions in Evidence Ledger."""
    if not (settings.data_dir / "transactions" / "batch-1").exists():
        pytest.skip("Real transaction partitions unavailable in test environment")

    motif_service.clear_cache()
    paged = client.get("/api/v1/accounts/ACCT_156301/motifs?motifs_limit=2&episodes_limit=2")
    assert paged.status_code == 200
    paged_json = paged.json()
    assert len(paged_json["episodes"]) == 2
    assert paged_json["total_episodes"] == 13

    manifest = evidence_ledger_service.get_evidence_manifest("ACCT_156301")
    motif_assertions = [a for a in manifest.assertions if a.claim_code.startswith("MOTIF_INDICATOR_")]
    assert len(motif_assertions) == 13


def test_evidence_ledger_claim_boundary_and_no_pii_exposure():
    """Verify CLAIM_BOUNDARY_DISCLAIMER, AssertionType.DERIVED_INDICATOR, and zero PII/label exposure."""
    if not (settings.data_dir / "transactions" / "batch-1").exists():
        pytest.skip("Real transaction partitions unavailable in test environment")

    manifest = evidence_ledger_service.get_evidence_manifest("ACCT_156301")
    motif_assertions = [a for a in manifest.assertions if a.claim_code.startswith("MOTIF_INDICATOR_")]
    assert len(motif_assertions) > 0
    for a in motif_assertions:
        assert a.assertion_type == AssertionType.DERIVED_INDICATOR
        assert a.value["claim_boundary_disclaimer"] == CLAIM_BOUNDARY_DISCLAIMER
        assert CLAIM_BOUNDARY_DISCLAIMER in a.limitations

    forbidden_tokens = [
        "masked_name",
        "masked_phone",
        "masked_address",
        "customer_name",
        "phone_number",
        "pan_number",
        "aadhaar",
        "is_mule",
        "mule_label",
    ]
    payload_str = manifest.model_dump_json().lower()
    for tok in forbidden_tokens:
        assert tok not in payload_str, f"Forbidden token '{tok}' exposed in EvidenceManifestResponse"
