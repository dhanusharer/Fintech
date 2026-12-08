"""
tests/test_motif_api_and_ledger.py
Phase 1B Task H backend tests for Temporal Motif FastAPI endpoints,
MotifService bounded LRU caching, Evidence Ledger DERIVED_INDICATOR integration,
partition coverage, cutoff enforcement, rule statuses, determinism, and zero-PII guarantees.
"""
import json
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.data.store import account_store
from src.ml.motifs.contracts import CoverageStatus, DetectionStatus, RuleStatus
from src.ml.motifs.motif_detector import TemporalMotifDetector
from src.schemas.evidence_ledger import AssertionType
from src.schemas.motifs import CLAIM_BOUNDARY_DISCLAIMER
from src.services.evidence_ledger import evidence_ledger_service
from src.services.motif_service import MotifService, motif_service

client = TestClient(app)

TEST_ACCOUNT = "ACCT_156301"
MULTI_PART_CUTOFF_ACCOUNT = "ACCT_119961"
INVALID_ACCOUNT = "ACCT_DOES_NOT_EXIST_999999"


@pytest.fixture(scope="module", autouse=True)
def ensure_store():
    if not account_store.is_loaded:
        account_store.load()


def test_get_motifs_and_summary_valid_account():
    """Verify GET /motifs and /motif-summary return 200 with full contracts and complete partition discovery."""
    motif_service.clear_cache()

    res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/motifs")
    assert res.status_code == 200, res.text
    data = res.json()

    required_keys = {
        "account_id",
        "rule_catalogue_version",
        "episode_grouping_rule_version",
        "observation_cutoff",
        "direction_semantics_verified",
        "coverage_status",
        "partitions_examined",
        "raw_events_scanned",
        "valid_events_retained",
        "excluded_events",
        "negative_postings_isolated",
        "duplicate_ids_removed",
        "history_truncated",
        "history_coverage",
        "total_motifs",
        "total_episodes",
        "motifs_by_type",
        "episodes_by_type",
        "motifs",
        "episodes",
        "rule_statuses",
        "limitations",
        "disclaimer",
        "generated_at",
    }
    assert required_keys.issubset(data.keys())
    assert data["account_id"] == TEST_ACCOUNT
    assert data["coverage_status"] == CoverageStatus.COMPLETE.value
    assert data["history_truncated"] is False
    assert len(data["partitions_examined"]) >= 2
    assert "batch-4/part_0308.parquet" in data["partitions_examined"]
    assert "batch-4/part_0396.parquet" in data["partitions_examined"]
    assert data["raw_events_scanned"] == 532
    assert data["valid_events_retained"] == 532
    assert data["negative_postings_isolated"] == 4
    assert data["total_motifs"] == len(data["motifs"]) == 13
    assert data["total_episodes"] == len(data["episodes"]) == 13
    assert data["disclaimer"] == CLAIM_BOUNDARY_DISCLAIMER

    # Verify episodes link cleanly to supporting motif instances
    motif_ids = {m["motif_id"] for m in data["motifs"]}
    for ep in data["episodes"]:
        assert ep["episode_id"].startswith("EP-")
        assert ep["window_count"] >= 1
        assert len(ep["supporting_motif_ids"]) == ep["window_count"]
        assert set(ep["supporting_motif_ids"]).issubset(motif_ids)
        assert len(ep["supporting_transaction_ids"]) > 0

    # Verify /motif-summary lightweight projection matches /motifs
    sum_res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/motif-summary")
    assert sum_res.status_code == 200, sum_res.text
    sum_data = sum_res.json()
    assert sum_data["account_id"] == TEST_ACCOUNT
    assert sum_data["coverage_status"] == CoverageStatus.COMPLETE.value
    assert sum_data["partitions_examined_count"] == len(data["partitions_examined"])
    assert sum_data["total_motifs"] == data["total_motifs"]
    assert sum_data["total_episodes"] == data["total_episodes"]
    assert sum_data["motifs_by_type"] == data["motifs_by_type"]
    assert sum_data["episodes_by_type"] == data["episodes_by_type"]
    assert "motifs" not in sum_data
    assert "episodes" not in sum_data
    assert sum_data["disclaimer"] == CLAIM_BOUNDARY_DISCLAIMER


def test_unknown_account_returns_404():
    """Both /motifs and /motif-summary return 404 for nonexistent account IDs."""
    for suffix in ("motifs", "motif-summary"):
        res = client.get(f"/api/v1/accounts/{INVALID_ACCOUNT}/{suffix}")
        assert res.status_code == 404


def test_partial_coverage_when_max_events_cap_triggers():
    """Applying a max_events cap must report PARTIAL coverage and explicit truncation limitations (no silent truncation)."""
    res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/motifs?max_events=25")
    assert res.status_code == 200, res.text
    data = res.json()

    assert data["coverage_status"] == CoverageStatus.PARTIAL.value
    assert data["history_truncated"] is True
    assert data["history_coverage"]["truncation_limit"] == 25
    assert data["raw_events_scanned"] == 532
    assert data["valid_events_retained"] <= 25
    assert any("truncat" in note.lower() or "partial" in note.lower() for note in data["limitations"])

    # Full request remains unaffected in cache (cache key isolates max_events)
    full_res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/motifs")
    assert full_res.status_code == 200
    full_data = full_res.json()
    assert full_data["coverage_status"] == CoverageStatus.COMPLETE.value
    assert full_data["history_truncated"] is False
    assert full_data["raw_events_scanned"] == 532


def test_cutoff_enforcement_and_multi_partition_discovery():
    """Verify post-cutoff events are excluded and no motif window exceeds observation_cutoff."""
    res = client.get(f"/api/v1/accounts/{MULTI_PART_CUTOFF_ACCOUNT}/motifs")
    assert res.status_code == 200, res.text
    data = res.json()

    assert data["observation_cutoff"] == "2025-06-30T23:59:59Z"
    assert data["coverage_status"] == CoverageStatus.COMPLETE.value
    assert "batch-3/part_0236.parquet" in data["partitions_examined"]
    assert "batch-4/part_0396.parquet" in data["partitions_examined"]
    assert data["history_coverage"]["post_cutoff_excluded"] > 0
    assert data["excluded_events"] >= data["history_coverage"]["post_cutoff_excluded"]

    for m in data["motifs"]:
        assert m["window_end"] <= data["observation_cutoff"]
    for ep in data["episodes"]:
        assert ep["last_observed_at"] <= data["observation_cutoff"]


def test_rule_version_and_rule_status_reporting():
    """Verify rule_statuses accurately expose EXPERIMENTAL vs POLICY_ALIGNED and rule versions."""
    res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/motifs")
    assert res.status_code == 200
    statuses = {r["motif_type"]: r for r in res.json()["rule_statuses"]}

    assert statuses["FAN_IN"]["rule_status"] == RuleStatus.EXPERIMENTAL.value
    assert statuses["FAN_OUT"]["rule_status"] == RuleStatus.EXPERIMENTAL.value
    assert statuses["REPEATED_AMOUNT_PATTERN"]["rule_status"] == RuleStatus.EXPERIMENTAL.value

    assert statuses["RAPID_INFLOW_OUTFLOW"]["rule_status"] == RuleStatus.POLICY_ALIGNED.value
    assert statuses["BURST_ACTIVITY"]["rule_status"] == RuleStatus.POLICY_ALIGNED.value
    assert statuses["DORMANT_TO_ACTIVE"]["rule_status"] == RuleStatus.POLICY_ALIGNED.value

    for r in statuses.values():
        assert r["rule_id"]
        assert r["rule_version"]
        assert r["limitations"]


def test_motif_to_evidence_ledger_derived_indicator_mapping():
    """Verify Evidence Ledger maps motif_service detections to lossless per-episode/orphan DERIVED_INDICATOR assertions."""
    motif_analysis = motif_service.get_full_account_motifs(TEST_ACCOUNT)
    manifest = evidence_ledger_service.get_evidence_manifest(TEST_ACCOUNT)

    motif_assertions = [
        a for a in manifest.assertions if a.claim_code.startswith("MOTIF_INDICATOR_")
    ]
    episode_claimed_ids = {mid for ep in motif_analysis.episodes for mid in ep.supporting_motif_ids}
    orphan_motifs = [m for m in motif_analysis.motifs if m.motif_id not in episode_claimed_ids]
    assert len(motif_assertions) == len(motif_analysis.episodes) + len(orphan_motifs) > 0

    motif_by_id = {m.motif_id: m for m in motif_analysis.motifs}
    ep_by_id = {ep.episode_id: ep for ep in motif_analysis.episodes}

    for a in motif_assertions:
        assert a.assertion_type == AssertionType.DERIVED_INDICATOR
        mtype = a.value["motif_type"]
        ep_id = a.value["episode_id"]
        if ep_id is not None:
            assert ep_id.startswith("EP-")
            ep = ep_by_id[ep_id]
            assert a.claim_code == f"MOTIF_INDICATOR_{mtype}_EP_{ep_id}"
            assert a.source_record_id == f"episode_id={ep_id}"
            assert a.unit == "motif_episode"
            assert a.value["representative_motif_id"].startswith("MOTIF-")
            assert a.value["supporting_motif_ids"] == list(ep.supporting_motif_ids)

            expected_ep_motifs = sorted(
                [motif_by_id[mid] for mid in ep.supporting_motif_ids if mid in motif_by_id],
                key=lambda m: (m.window_start, m.motif_id),
            )
            assert [mi["motif_id"] for mi in a.value["motif_instances"]] == [
                m.motif_id for m in expected_ep_motifs
            ]
            expected_tids = sorted(
                set(ep.supporting_transaction_ids).union(
                    *(m.supporting_transaction_ids for m in expected_ep_motifs)
                )
            )
            assert a.value["supporting_transaction_ids"] == expected_tids
            assert a.value["total_supporting_transaction_count"] == max(
                ep.unique_transaction_count, len(expected_tids)
            )
        else:
            rep_id = a.value["representative_motif_id"]
            assert rep_id.startswith("MOTIF-")
            assert a.claim_code == f"MOTIF_INDICATOR_{mtype}_MOTIF_{rep_id}"
            assert a.source_record_id == f"motif_id={rep_id}"
            assert a.unit == "motif_orphan_instance"

        assert a.value["rule_id"]
        assert a.value["rule_version"] == a.rule_version
        assert a.value["rule_status"] in {RuleStatus.EXPERIMENTAL.value, RuleStatus.POLICY_ALIGNED.value}
        assert a.value["coverage_status"] in {CoverageStatus.COMPLETE.value, CoverageStatus.PARTIAL.value}
        assert a.value["claim_boundary_disclaimer"] == CLAIM_BOUNDARY_DISCLAIMER
        assert a.observation_cutoff == motif_analysis.observation_cutoff
        assert " to " in a.observation_window
        assert "derived behavioral indicator, not proof of crime" in a.limitations.lower()
        assert CLAIM_BOUNDARY_DISCLAIMER in a.limitations
        assert a.source_refs == [
            f"transactions:transaction_id={tid}" for tid in a.value["supporting_transaction_ids"]
        ]
        assert any(ref.startswith("transactions:transaction_id=") for ref in a.source_refs)

    # Preserve epistemic separation between observed facts, derived indicators, and model inferences
    assert manifest.observed_facts_count > 0
    assert manifest.derived_indicators_count >= len(motif_assertions)
    assert manifest.model_inferences_count > 0


def test_episode_and_motif_determinism_and_lru_cache():
    """Verify deterministic IDs/episodes across fresh runs and bounded LRU cache isolation."""
    svc_a = MotifService(max_cache_size=2)
    svc_b = MotifService(max_cache_size=2)

    r_a = svc_a.get_account_motifs(TEST_ACCOUNT)
    r_b = svc_b.get_account_motifs(TEST_ACCOUNT)

    assert [m.motif_id for m in r_a.motifs] == [m.motif_id for m in r_b.motifs]
    assert [e.episode_id for e in r_a.episodes] == [e.episode_id for e in r_b.episodes]
    assert r_a.episodes == r_b.episodes

    # Verify deep-copy isolation on cached reads
    mutated = svc_a.get_account_motifs(TEST_ACCOUNT)
    mutated.motifs.clear()
    clean_again = svc_a.get_account_motifs(TEST_ACCOUNT)
    assert len(clean_again.motifs) == len(r_a.motifs)

    # Verify bounded LRU eviction (max_cache_size=2)
    svc_a.get_account_motifs(MULTI_PART_CUTOFF_ACCOUNT)
    svc_a.get_account_motifs(TEST_ACCOUNT, max_events=25)
    assert len(svc_a._cache) == 2
    assert (TEST_ACCOUNT, None) not in svc_a._cache


def test_empty_and_insufficient_history_handling():
    """Verify empty and short-history transaction slices report INSUFFICIENT_HISTORY cleanly without crashing."""
    detector = TemporalMotifDetector()

    class _EmptyDetector(TemporalMotifDetector):
        def detect_for_account(self, account_id: str, **kwargs):
            empty_df = pd.DataFrame(
                columns=[
                    "transaction_id",
                    "account_id",
                    "transaction_timestamp",
                    "mcc_code",
                    "channel",
                    "amount",
                    "txn_type",
                    "counterparty_id",
                ]
            )
            return detector.detect_from_dataframe(
                account_id=account_id,
                raw_df=empty_df,
                generated_at="2026-11-25T00:00:00Z",
            )

    svc = MotifService(detector=_EmptyDetector())
    res = svc.get_account_motifs(TEST_ACCOUNT)
    assert res.raw_events_scanned == 0
    assert res.valid_events_retained == 0
    assert res.total_motifs == 0
    assert res.total_episodes == 0
    assert all(ev.detection_status == DetectionStatus.INSUFFICIENT_HISTORY for ev in res.rule_statuses)


def test_no_pii_or_label_exposure_in_motif_endpoints():
    """Ensure /motifs and /motif-summary never expose customer PII, labels, or raw transaction dumps."""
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
        "mcc_code",
    ]
    for suffix in ("motifs", "motif-summary"):
        res = client.get(f"/api/v1/accounts/{TEST_ACCOUNT}/{suffix}")
        assert res.status_code == 200
        payload_str = json.dumps(res.json()).lower()
        for tok in forbidden_tokens:
            assert tok not in payload_str, f"Forbidden field/token '{tok}' found in /{suffix} response"
