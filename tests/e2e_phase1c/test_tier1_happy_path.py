"""
tests/e2e_phase1c/test_tier1_happy_path.py
Tier 1 Opaque-Box E2E Tests: Happy-path equivalence-class coverage (>= 5 cases per Feature F1-F12).
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import phase1c_eval_diagnostics as diag
from src.core.config import ROOT_DIR
from src.ml.motifs import (
    CoverageStatus,
    DetectionStatus,
    MotifType,
    NegativePostingClass,
    RuleStatus,
    TemporalMotifDetector,
    extract_motif_summary_features,
)
from src.ml.motifs.batch_runner import (
    BatchConfig,
    MOTIF_FEATURES_ARROW_SCHEMA,
    build_or_load_footer_catalog,
    run_batch,
)
from src.ml.motifs.motif_detector import _parse_iso_utc_ns, group_motifs_into_episodes
from src.ml.motifs.transaction_semantics import (
    _check_additional_enrichment,
    clear_footer_stats_cache,
    find_candidate_partitions_by_footer,
    load_account_transactions_with_coverage,
    normalize_and_classify_transactions,
)
from src.schemas.evidence_ledger import AssertionType
from src.schemas.motifs import CLAIM_BOUNDARY_DISCLAIMER
from src.schemas.sensitivity import RecommendationStability
from src.services.motif_service import motif_service

from tests.e2e_phase1c.conftest import (
    ACCT_BOUNDARY,
    ACCT_GAP168,
    ACCT_GAP72,
    ACCT_HIGH_LAYER,
    ACCT_LEFT_CENSOR,
    ACCT_LOW_ZERO,
    ACCT_NEG_AMBIG,
    ACCT_REP_CLUSTER,
    ACCT_RG1,
    ACCT_RG2,
    ACCT_SHORT_HIST,
    ACCT_SIX_MOTIFS,
    ACCT_TAIL_ONLY,
    ALL_SYNTHETIC_ACCOUNTS,
    E2EWorkspace,
    assert_no_pii_or_labels,
    copy_workspace_to_dir,
    duckdb_full_scan_account,
    load_model_registry,
    load_yaml_catalog,
    make_tx,
    verify_all_11_protected_artifacts_sha256,
)

pytestmark = [pytest.mark.tier1]


def _ts_multiset(df: pd.DataFrame) -> Counter:
    return Counter(
        zip(df["transaction_id"].tolist(), df["ts_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist())
    )


# ---------------------------------------------------------------------------
# F1: Partition Coverage & Full-Scan Equivalence (R1)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m1
def test_t1_f01_01_single_regular_partition_full_scan_equivalence(e2e_workspace: E2EWorkspace) -> None:
    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_LEFT_CENSOR, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
    )
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, ACCT_LEFT_CENSOR, load_metadata=meta)

    ddb_raw = duckdb_full_scan_account(e2e_workspace.txn_files, ACCT_LEFT_CENSOR)
    clean_ddb, _, _ = normalize_and_classify_transactions(ddb_raw, ACCT_LEFT_CENSOR)

    assert cov.coverage_status == CoverageStatus.COMPLETE
    assert meta.partitions_with_rows == ["batch-1/part_0001.parquet"]
    assert _ts_multiset(clean_df) == _ts_multiset(clean_ddb)
    assert len(clean_df) == 6


@pytest.mark.phase1c_m1
def test_t1_f01_02_adjacent_sequential_partition_boundary(e2e_workspace: E2EWorkspace) -> None:
    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_BOUNDARY, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
    )
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, ACCT_BOUNDARY, load_metadata=meta)

    ddb_raw = duckdb_full_scan_account(e2e_workspace.txn_files, ACCT_BOUNDARY)
    clean_ddb, _, _ = normalize_and_classify_transactions(ddb_raw, ACCT_BOUNDARY)

    assert meta.partitions_examined == [
        "batch-1/part_0001.parquet",
        "batch-1/part_0002.parquet",
        "batch-4/part_0396.parquet",
    ]
    assert meta.partitions_with_rows == ["batch-1/part_0001.parquet", "batch-1/part_0002.parquet"]
    assert cov.duplicate_ids_removed == 1
    assert _ts_multiset(clean_df) == _ts_multiset(clean_ddb)


@pytest.mark.phase1c_m1
def test_t1_f01_03_two_row_group_internal_boundary(e2e_workspace: E2EWorkspace) -> None:
    for acct, expected_count in [(ACCT_RG1, 7), (ACCT_RG2, 4)]:
        raw_df, meta = load_account_transactions_with_coverage(
            acct, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
        )
        clean_df, cov, _ = normalize_and_classify_transactions(raw_df, acct, load_metadata=meta)
        ddb_raw = duckdb_full_scan_account(e2e_workspace.txn_files, acct)
        clean_ddb, _, _ = normalize_and_classify_transactions(ddb_raw, acct)

        assert cov.coverage_status == CoverageStatus.COMPLETE
        assert "batch-2/part_0003.parquet" in meta.partitions_with_rows
        assert _ts_multiset(clean_df) == _ts_multiset(clean_ddb)
        assert len(clean_df) == expected_count


@pytest.mark.phase1c_m1
def test_t1_f01_04_multi_partition_tail_spillover_and_cutoff(e2e_workspace: E2EWorkspace) -> None:
    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_HIGH_LAYER, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
    )
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, ACCT_HIGH_LAYER, load_metadata=meta)
    ddb_raw = duckdb_full_scan_account(e2e_workspace.txn_files, ACCT_HIGH_LAYER)
    clean_ddb, _, _ = normalize_and_classify_transactions(ddb_raw, ACCT_HIGH_LAYER)

    assert "TX_HL_FO_4" in set(clean_df["transaction_id"])
    assert cov.post_cutoff_excluded == 3
    assert cov.additional_enrichment_available is False
    assert _ts_multiset(clean_df) == _ts_multiset(clean_ddb)


@pytest.mark.phase1c_m1
def test_t1_f01_05_tail_only_low_activity_account(e2e_workspace: E2EWorkspace) -> None:
    cands, with_stats, fb = find_candidate_partitions_by_footer(ACCT_TAIL_ONLY, e2e_workspace.txn_files)
    assert with_stats == 4 and fb == 0
    assert len(cands) == 1 and cands[0].endswith("part_0396.parquet")

    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_TAIL_ONLY, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
    )
    clean_df, cov, _ = normalize_and_classify_transactions(raw_df, ACCT_TAIL_ONLY, load_metadata=meta)
    ddb_raw = duckdb_full_scan_account(e2e_workspace.txn_files, ACCT_TAIL_ONLY)
    clean_ddb, _, _ = normalize_and_classify_transactions(ddb_raw, ACCT_TAIL_ONLY)

    assert cov.coverage_status == CoverageStatus.COMPLETE
    assert cov.post_cutoff_excluded == 1
    assert _ts_multiset(clean_df) == _ts_multiset(clean_ddb)


# ---------------------------------------------------------------------------
# F2: Corrupt / Missing Metadata & Fallback Hardening (R1)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m1
def test_t1_f02_01_unindexed_partition_write_statistics_false(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    clear_footer_stats_cache()
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    unidx_path = dest_data / "transactions" / "batch-3" / "part_unindexed.parquet"
    unidx_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [make_tx("TX_UNIDX_1", "2025-05-01T10:00:00Z", 1234.0, account_id="ACCT_UNIDX_ONLY")]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), unidx_path, write_statistics=False)

    all_files = e2e_workspace.txn_files + [str(unidx_path)]
    raw_df, meta = load_account_transactions_with_coverage(
        "ACCT_UNIDX_ONLY", txn_files=all_files, use_footer_pruning=True
    )
    assert meta.fallback_unindexed_partitions >= 1
    assert raw_df["transaction_id"].tolist() == ["TX_UNIDX_1"]
    _, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_UNIDX_ONLY", load_metadata=meta)
    assert cov.coverage_status == CoverageStatus.COMPLETE


@pytest.mark.phase1c_m1
def test_t1_f02_02_multi_rg_partial_statistics(tmp_path: Path) -> None:
    clear_footer_stats_cache()
    p_partial = tmp_path / "partial_rg.parquet"
    rg0 = pa.Table.from_pandas(
        pd.DataFrame([make_tx("TX_PRG_0", "2025-05-01T10:00:00Z", 100.0, account_id="ACCT_OTHER")]),
        preserve_index=False,
    )
    rg1_df = pd.DataFrame([make_tx("TX_PRG_1", "2025-05-02T10:00:00Z", 200.0, account_id="ACCT_TARGET")])
    rg1_df["account_id"] = pd.Series([None], dtype="object")
    rg1 = pa.Table.from_pandas(rg1_df, schema=rg0.schema, preserve_index=False)
    with pq.ParquetWriter(p_partial, rg0.schema, write_statistics=True) as writer:
        writer.write_table(rg0)
        writer.write_table(rg1)

    cands, with_stats, fb = find_candidate_partitions_by_footer("ACCT_OTHER", [str(p_partial)])
    assert fb == 1 and with_stats == 0
    assert cands == [str(p_partial)]

    raw_df, meta = load_account_transactions_with_coverage(
        "ACCT_OTHER", txn_files=[str(p_partial)], use_footer_pruning=True
    )
    assert raw_df["transaction_id"].tolist() == ["TX_PRG_0"]
    _, cov, _ = normalize_and_classify_transactions(raw_df, "ACCT_OTHER", load_metadata=meta)
    assert cov.coverage_status == CoverageStatus.COMPLETE


@pytest.mark.phase1c_m1
def test_t1_f02_03_mixed_healthy_and_corrupt_parquet_isolation(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    clear_footer_stats_cache()
    corrupt_file = tmp_path / "batch-9" / "part_corrupt.parquet"
    corrupt_file.parent.mkdir(parents=True, exist_ok=True)
    corrupt_file.write_bytes(b"CORRUPT_PARQUET_HEADER_AND_FOOTER")

    files = e2e_workspace.txn_files + [str(corrupt_file)]
    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_RG1, txn_files=files, use_footer_pruning=True
    )
    _, cov, _ = normalize_and_classify_transactions(raw_df, ACCT_RG1, load_metadata=meta)

    assert len(raw_df) == 7
    assert any("part_corrupt.parquet" in p for p in meta.failed_partitions)
    assert cov.coverage_status == CoverageStatus.PARTIAL


@pytest.mark.phase1c_m1
def test_t1_f02_04_split_transactions_additional_part_0310ab(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    p310 = dest_data / "transactions" / "batch-4" / "part_0310.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([make_tx("TX_310_1", "2025-05-01T10:00:00Z", 500.0, account_id="ACCT_310")]),
            preserve_index=False,
        ),
        p310,
    )
    monkeypatch.setattr("src.core.config.settings.data_dir", dest_data)
    avail, note = _check_additional_enrichment(["batch-4/part_0310.parquet"])
    assert avail is True
    assert "Matching transactions_additional" in str(note)


@pytest.mark.phase1c_m1
def test_t1_f02_05_negative_reversal_and_system_counterparty_hygiene(e2e_workspace: E2EWorkspace) -> None:
    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_NEG_AMBIG, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
    )
    clean_df, cov, dir_ok = normalize_and_classify_transactions(raw_df, ACCT_NEG_AMBIG, load_metadata=meta)

    assert cov.negative_postings_isolated == 2
    assert cov.system_counterparty_count == 1
    assert dir_ok is False
    neg_classes = clean_df[clean_df["amount"] < 0]["flow_class"].unique().tolist()
    assert neg_classes == [NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value]
    assert clean_df[clean_df["counterparty_id"] == "BANK_INTEREST"]["is_system_counterparty"].all()


# ---------------------------------------------------------------------------
# F3: Episode Grouping Quality Analysis (R2)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m2
def test_t1_f03_01_72h_merge_across_72h_motif_types(e2e_workspace: E2EWorkspace) -> None:
    detector = TemporalMotifDetector()
    res = detector.detect_for_account(ACCT_GAP72, txn_files=e2e_workspace.txn_files)
    burst_eps = [ep for ep in res.episodes if ep.motif_type == MotifType.BURST_ACTIVITY]
    assert len(burst_eps) == 2
    assert sorted(ep.window_count for ep in burst_eps) == [1, 2]
    assert all(ep.max_gap_hours_applied == 72 for ep in burst_eps)
    assert sum(ep.window_count for ep in burst_eps) == sum(
        1 for m in res.motifs if m.motif_type == MotifType.BURST_ACTIVITY
    )


@pytest.mark.phase1c_m2
def test_t1_f03_02_168h_merge_for_repeated_amount_and_dormant(e2e_workspace: E2EWorkspace) -> None:
    detector = TemporalMotifDetector()
    res = detector.detect_for_account(ACCT_GAP168, txn_files=e2e_workspace.txn_files)
    rep_eps = [ep for ep in res.episodes if ep.motif_type == MotifType.REPEATED_AMOUNT_PATTERN]
    assert len(rep_eps) == 2
    assert sorted(ep.window_count for ep in rep_eps) == [1, 2]
    assert all(ep.max_gap_hours_applied == 168 for ep in rep_eps)


@pytest.mark.phase1c_m2
def test_t1_f03_03_multi_hop_transitive_chaining() -> None:
    from src.ml.motifs.contracts import HistoryCoverageReport, MotifInstance

    base = datetime(2025, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    motifs = []
    for idx in range(3):
        w_start = base + timedelta(hours=idx * 60)
        w_end = w_start + timedelta(hours=2)
        motifs.append(
            MotifInstance(
                motif_id=f"MOTIF-CHAIN-{idx}",
                account_id="ACCT_CHAIN",
                motif_type=MotifType.FAN_IN,
                rule_id="MOTIF_FAN_IN_V1",
                rule_version="1.0.0",
                rule_status=RuleStatus.EXPERIMENTAL,
                window_start=w_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                window_end=w_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                transaction_count=5,
                counterparty_count=5,
                total_inflow=15000.0,
                total_outflow=0.0,
                supporting_transaction_ids=[f"TX_C_{idx}_{k}" for k in range(5)],
                total_supporting_events=5,
                supporting_ids_truncated=False,
                observation_cutoff="2025-06-30T23:59:59Z",
                history_coverage=HistoryCoverageReport(),
                detection_status=DetectionStatus.DETECTED,
                limitations="Derived indicator.",
                evidence_metadata={},
                generated_at="2026-11-27T00:00:00Z",
            )
        )
    eps = group_motifs_into_episodes("ACCT_CHAIN", motifs)
    assert len(eps) == 1
    assert eps[0].window_count == 3
    assert eps[0].unique_transaction_count == 15
    assert eps[0].first_observed_at == motifs[0].window_start
    assert eps[0].last_observed_at == motifs[-1].window_end


@pytest.mark.phase1c_m2
def test_t1_f03_04_all_six_motif_types_without_cross_type_merge(e2e_workspace: E2EWorkspace) -> None:
    detector = TemporalMotifDetector()
    res = detector.detect_for_account(ACCT_SIX_MOTIFS, txn_files=e2e_workspace.txn_files)
    detected_types = {m.motif_type for m in res.motifs}
    assert detected_types == set(MotifType)

    status_by_type = {ev.motif_type: ev.rule_status for ev in res.rule_evaluations}
    for mt in (MotifType.FAN_IN, MotifType.FAN_OUT, MotifType.REPEATED_AMOUNT_PATTERN):
        assert status_by_type[mt] == RuleStatus.EXPERIMENTAL
    for mt in (MotifType.RAPID_INFLOW_OUTFLOW, MotifType.BURST_ACTIVITY, MotifType.DORMANT_TO_ACTIVE):
        assert status_by_type[mt] == RuleStatus.POLICY_ALIGNED

    assert sum(ep.window_count for ep in res.episodes) == len(res.motifs)
    motif_types_by_id = {m.motif_id: m.motif_type for m in res.motifs}
    for ep in res.episodes:
        assert all(motif_types_by_id[mid] == ep.motif_type for mid in ep.supporting_motif_ids)


@pytest.mark.phase1c_m2
def test_t1_f03_05_deterministic_ids_under_row_shuffle(e2e_workspace: E2EWorkspace) -> None:
    raw_df, meta = load_account_transactions_with_coverage(
        ACCT_SIX_MOTIFS, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
    )
    detector = TemporalMotifDetector()
    baseline = detector.detect_from_dataframe(
        ACCT_SIX_MOTIFS, raw_df, load_metadata=meta, generated_at="2026-11-27T00:00:00Z"
    )
    shuffled = raw_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    recomputed = detector.detect_from_dataframe(
        ACCT_SIX_MOTIFS, shuffled, load_metadata=meta, generated_at="2026-11-27T00:00:00Z"
    )

    assert [m.motif_id for m in baseline.motifs] == [m.motif_id for m in recomputed.motifs]
    assert [ep.episode_id for ep in baseline.episodes] == [ep.episode_id for ep in recomputed.episodes]


# ---------------------------------------------------------------------------
# F4: Lossless Evidence Ledger Traceability (R2)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m2
def test_t1_f04_01_one_to_one_episode_to_evidence_assertion(e2e_workspace: E2EWorkspace) -> None:
    for aid in (ACCT_SIX_MOTIFS, ACCT_HIGH_LAYER):
        motifs_resp = e2e_workspace.client.get(
            f"/api/v1/accounts/{aid}/motifs", params={"motifs_limit": 100, "episodes_limit": 100}
        ).json()
        manifest = e2e_workspace.client.get(f"/api/v1/accounts/{aid}/evidence-manifest").json()
        ep_assertions = [
            a
            for a in manifest["assertions"]
            if a["claim_code"].startswith("MOTIF_INDICATOR_") and "_EP_" in a["claim_code"]
        ]
        assert len(ep_assertions) == motifs_resp["total_episodes"]


@pytest.mark.phase1c_m2
def test_t1_f04_02_bidirectional_lineage_walk(e2e_workspace: E2EWorkspace) -> None:
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest").json()
    full_motifs = motif_service.get_full_account_motifs(ACCT_SIX_MOTIFS)

    ep_by_id = {ep.episode_id: ep for ep in full_motifs.episodes}
    motif_by_id = {m.motif_id: m for m in full_motifs.motifs}

    ep_assertions = [a for a in manifest["assertions"] if a["unit"] == "motif_episode"]
    covered_motif_ids = set()
    for a in ep_assertions:
        val = a["value"]
        ep = ep_by_id[val["episode_id"]]
        assert set(val["supporting_motif_ids"]) == set(ep.supporting_motif_ids)
        assert {inst["motif_id"] for inst in val["motif_instances"]} == set(ep.supporting_motif_ids)
        covered_motif_ids.update(val["supporting_motif_ids"])
        expected_refs = {f"transactions:transaction_id={tid}" for tid in val["supporting_transaction_ids"]}
        assert set(a["source_refs"]) == expected_refs

    assert covered_motif_ids == set(motif_by_id.keys())


@pytest.mark.phase1c_m2
def test_t1_f04_03_lossless_over_50_txn_episode_union_recovery(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Part A: >50 txn episode built from 3 x 20-txn motifs (<=25 each -> 100% uncapped recovery = 60/60)
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    p3 = dest_data / "transactions" / "batch-2" / "part_0003.parquet"
    extra_rows: List[Dict[str, Any]] = []
    for w in range(3):
        base = datetime(2025, 2, 1 + w * 2, 0, 0, 0, tzinfo=timezone.utc)
        for k in range(20):
            extra_rows.append(
                make_tx(
                    f"TX_60_{w}_{k:02d}",
                    (base + timedelta(minutes=k * 20)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    1000.0,
                    "C",
                    f"CP_60_{w}_{k:02d}",
                    account_id=ACCT_RG1,
                )
            )
    existing_p3 = pq.read_table(p3).to_pandas()
    combined_p3 = pd.concat([existing_p3, pd.DataFrame(extra_rows)], ignore_index=True)
    pq.write_table(pa.Table.from_pandas(combined_p3, preserve_index=False), p3, write_statistics=True)

    # Point workspace to copied data_dir for Part A
    monkeypatch.setattr("src.core.config.settings.data_dir", dest_data)
    motif_service.clear_cache()
    clear_footer_stats_cache()
    manifest_a = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_RG1}/evidence-manifest").json()
    fi_assertions = [
        a for a in manifest_a["assertions"] if a.get("value", {}).get("motif_type") == "FAN_IN"
    ]
    assert len(fi_assertions) == 1
    assert fi_assertions[0]["value"]["total_supporting_transaction_count"] == 60
    assert len(fi_assertions[0]["value"]["supporting_transaction_ids"]) == 60
    assert fi_assertions[0]["value"]["supporting_transaction_ids_truncated"] is False


@pytest.mark.phase1c_m2
def test_t1_f04_04_pagination_isolation_of_evidence_ledger(e2e_workspace: E2EWorkspace) -> None:
    paged = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_limit": 1, "episodes_limit": 1},
    )
    assert paged.status_code == 200
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/evidence-manifest").json()
    ep_assertions = [a for a in manifest["assertions"] if a["unit"] == "motif_episode"]
    assert len(ep_assertions) == 27
    total_instances = sum(a["value"]["instance_count"] for a in ep_assertions)
    assert total_instances == 113


@pytest.mark.phase1c_m2
def test_t1_f04_05_claim_boundary_and_epistemic_typing_in_ledger(e2e_workspace: E2EWorkspace) -> None:
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest").json()
    motif_assertions = [
        a for a in manifest["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")
    ]
    assert len(motif_assertions) > 0
    for a in motif_assertions:
        assert a["assertion_type"] == AssertionType.DERIVED_INDICATOR.value
        assert a["value"]["claim_boundary_disclaimer"] == CLAIM_BOUNDARY_DISCLAIMER
        assert CLAIM_BOUNDARY_DISCLAIMER in a["limitations"]
        assert a["snapshot_id"] == "RBIH_NFPC_PHASE2_20250630"


# ---------------------------------------------------------------------------
# F5: Bounded API Pagination, Ref Dedup & Cache Safety (R3)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m3
def test_t1_f05_01_default_bounded_motifs_pagination(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs")
    assert res.status_code == 200
    data = res.json()
    assert len(data["motifs"]) == 25
    assert len(data["episodes"]) == 25
    assert data["total_motifs"] == 113
    assert data["total_episodes"] == 27
    assert data["motifs_pagination"] == {
        "offset": 0,
        "limit": 25,
        "total": 113,
        "returned": 25,
        "has_more": True,
        "next_offset": 25,
    }


@pytest.mark.phase1c_m3
def test_t1_f05_02_full_multipage_traversal_and_stable_sort(e2e_workspace: E2EWorkspace) -> None:
    motifs_collected = []
    offset = 0
    while True:
        page = e2e_workspace.client.get(
            f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
            params={"motifs_offset": offset, "motifs_limit": 30, "episodes_limit": 25},
        ).json()
        motifs_collected.extend(page["motifs"])
        meta = page["motifs_pagination"]
        if not meta["has_more"]:
            assert meta["next_offset"] is None
            break
        offset = meta["next_offset"]

    assert len(motifs_collected) == 113
    assert len({m["motif_id"] for m in motifs_collected}) == 113
    motif_sort_keys = [(m["window_start"], m["rule_id"], m["motif_id"]) for m in motifs_collected]
    assert motif_sort_keys == sorted(motif_sort_keys)

    episodes = page["episodes"]
    assert len(episodes) == 25
    ep_sort_keys = [(_parse_iso_utc_ns(ep["first_observed_at"]), ep["motif_type"], ep["episode_id"]) for ep in episodes]
    assert ep_sort_keys == sorted(ep_sort_keys)


@pytest.mark.phase1c_m3
def test_t1_f05_03_server_side_motif_type_filter(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motif_type": "RAPID_INFLOW_OUTFLOW", "motifs_limit": 10},
    ).json()
    assert res["motif_type_filter"] == "RAPID_INFLOW_OUTFLOW"
    assert res["total_motifs"] == 113
    assert res["filtered_total_motifs"] == 105
    assert res["filtered_total_episodes"] == 21
    assert len(res["motifs"]) == 10
    assert all(m["motif_type"] == "RAPID_INFLOW_OUTFLOW" for m in res["motifs"])


@pytest.mark.phase1c_m3
def test_t1_f05_04_lossless_deduplicate_transaction_refs(e2e_workspace: E2EWorkspace) -> None:
    params_base = {"motifs_limit": 100, "episodes_limit": 100}
    raw_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs", params=params_base)
    dedup_res = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs",
        params={**params_base, "deduplicate_transaction_refs": True},
    )
    raw_data = raw_res.json()
    dedup_data = dedup_res.json()

    assert dedup_data["transaction_refs_deduplicated"] is True
    assert dedup_data["transaction_refs"] is None
    assert len(dedup_res.content) <= len(raw_res.content)

    motif_map = {m["motif_id"]: set(m["supporting_transaction_ids"]) for m in dedup_data["motifs"]}
    raw_ep_map = {ep["episode_id"]: set(ep["supporting_transaction_ids"]) for ep in raw_data["episodes"]}
    for ep in dedup_data["episodes"]:
        reconstructed = set(ep["supporting_transaction_ids"])
        for mid in ep["supporting_motif_ids"]:
            reconstructed |= motif_map.get(mid, set())
        assert raw_ep_map[ep["episode_id"]].issubset(reconstructed)


@pytest.mark.phase1c_m3
def test_t1_f05_05_lightweight_motif_summary_and_lru_cache_thread_safety(
    e2e_workspace: E2EWorkspace,
) -> None:
    summary_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motif-summary")
    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert "motifs" not in summary
    assert "episodes" not in summary
    assert "history_coverage" not in summary
    assert "motifs_pagination" not in summary
    assert len(summary_res.content) < 10_000
    assert summary["total_motifs"] == 113
    assert summary["total_episodes"] == 27

    def _fetch(aid: str) -> Dict[str, Any]:
        r = e2e_workspace.client.get(f"/api/v1/accounts/{aid}/motifs", params={"motifs_limit": 10})
        assert r.status_code == 200
        return r.json()

    targets = [ACCT_HIGH_LAYER, ACCT_SIX_MOTIFS, ACCT_BOUNDARY, ACCT_REP_CLUSTER] * 4
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_fetch, targets))
    assert len(results) == 16
    for aid, payload in zip(targets, results):
        assert payload["account_id"] == aid


# ---------------------------------------------------------------------------
# F6: Lightweight /motif-summary & Frontend Progressive Loading (R3)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m3
def test_t1_f06_01_summary_before_deferred_motifs_contract(e2e_workspace: E2EWorkspace) -> None:
    summary = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motif-summary").json()
    motifs_p1 = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_limit": 25, "episodes_limit": 25, "deduplicate_transaction_refs": True},
    ).json()
    assert summary["total_motifs"] == motifs_p1["total_motifs"] == 113
    assert summary["total_episodes"] == motifs_p1["total_episodes"] == 27
    assert summary["motifs_by_type"] == motifs_p1["motifs_by_type"]

    dossier_src = (ROOT_DIR / "frontend" / "src" / "pages" / "AccountDossierPage.tsx").read_text(encoding="utf-8")
    assert "getAccountMotifSummary" in dossier_src
    assert "getAccountMotifs" in dossier_src


@pytest.mark.phase1c_m3
def test_t1_f06_02_independent_load_more_motifs_and_episodes_contract(e2e_workspace: E2EWorkspace) -> None:
    p1 = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 0, "motifs_limit": 25, "episodes_offset": 0, "episodes_limit": 10},
    ).json()
    p2_motifs = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 25, "motifs_limit": 25, "episodes_offset": 0, "episodes_limit": 10},
    ).json()
    p2_eps = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 0, "motifs_limit": 25, "episodes_offset": 10, "episodes_limit": 10},
    ).json()

    accum_motifs = {m["motif_id"] for m in p1["motifs"]} | {m["motif_id"] for m in p2_motifs["motifs"]}
    accum_eps = {ep["episode_id"] for ep in p1["episodes"]} | {ep["episode_id"] for ep in p2_eps["episodes"]}
    assert len(accum_motifs) == 50
    assert len(accum_eps) == 20
    assert p2_motifs["episodes_pagination"]["offset"] == 0
    assert p2_eps["motifs_pagination"]["offset"] == 0


@pytest.mark.phase1c_m3
def test_t1_f06_03_filter_chip_resets_offsets_contract(e2e_workspace: E2EWorkspace) -> None:
    filtered = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 0, "episodes_offset": 0, "motif_type": "FAN_IN", "motifs_limit": 25},
    ).json()
    assert filtered["filtered_total_motifs"] == 3
    assert filtered["motifs_pagination"]["offset"] == 0
    assert filtered["episodes_pagination"]["offset"] == 0
    assert all(m["motif_type"] == "FAN_IN" for m in filtered["motifs"])


@pytest.mark.phase1c_m3
def test_t1_f06_04_episode_transaction_ref_resolution_and_timeline_focus(e2e_workspace: E2EWorkspace) -> None:
    p1 = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs",
        params={"motifs_limit": 100, "episodes_limit": 100, "deduplicate_transaction_refs": True},
    ).json()
    motif_by_id = {m["motif_id"]: m for m in p1["motifs"]}
    for ep in p1["episodes"]:
        resolved = set(ep["supporting_transaction_ids"])
        for mid in ep["supporting_motif_ids"]:
            if mid in motif_by_id:
                resolved.update(motif_by_id[mid]["supporting_transaction_ids"])
        assert len(resolved) >= ep["unique_transaction_count"]
        assert ep["first_observed_at"] <= ep["last_observed_at"]


@pytest.mark.phase1c_m3
def test_t1_f06_05_evidence_ledger_source_refs_count_parity(e2e_workspace: E2EWorkspace) -> None:
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_REP_CLUSTER}/evidence-manifest").json()
    large_assertions = [a for a in manifest["assertions"] if len(a.get("source_refs", [])) > 12]
    assert len(large_assertions) >= 1
    assert any(len(a["source_refs"]) == 50 for a in large_assertions)


# ---------------------------------------------------------------------------
# F7: Out-of-Core Batch Scoring Engine (R4)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m4
def test_t1_f07_01_reusable_footer_catalog_incremental_cache(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    cat_path = tmp_path / "footer_catalog.json"
    cold = build_or_load_footer_catalog(
        catalog_path=cat_path,
        transactions_dir=e2e_workspace.txn_dir,
        additional_dir=e2e_workspace.data_dir / "transactions_additional",
    )
    warm = build_or_load_footer_catalog(
        catalog_path=cat_path,
        transactions_dir=e2e_workspace.txn_dir,
        additional_dir=e2e_workspace.data_dir / "transactions_additional",
    )
    assert cold.cache_recomputed == 4 and cold.cache_hits == 0
    assert warm.cache_hits == 4 and warm.cache_recomputed == 0
    roles = {e.label: e.partition_role for e in warm.entries}
    assert roles["batch-4/part_0396.parquet"] == "overlapping"
    assert roles["batch-1/part_0001.parquet"] == "sequential"


@pytest.mark.phase1c_m4
def test_t1_f07_02_stage1_spillover_pre_sharding_part_0396(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    out_dir = tmp_path / "batch_spill"
    manifest = run_batch(
        BatchConfig(
            output_dir=out_dir,
            transactions_dir=e2e_workspace.txn_dir,
            additional_dir=e2e_workspace.data_dir / "transactions_additional",
            account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
            account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
            target_accounts=[ACCT_HIGH_LAYER, ACCT_TAIL_ONLY],
            chunk_size_partitions=1,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc="2026-11-27T00:00:00Z",
            run_id="spill_run",
        )
    )
    plan = json.loads((out_dir / "runs" / "spill_run" / "plan.json").read_text(encoding="utf-8"))
    assert any(c.get("spillover_parquet_path") and c.get("spillover_sha256") for c in plan["chunks"])
    rows = {r["account_id"]: r for r in pq.read_table(manifest["output_parquet_path"]).to_pylist()}
    assert rows[ACCT_TAIL_ONLY]["m_total_detected_motifs"] >= 1
    assert rows[ACCT_HIGH_LAYER]["m_total_detected_motifs"] == 113


@pytest.mark.phase1c_m4
def test_t1_f07_03_chunk_boundary_carryover(e2e_workspace: E2EWorkspace, tmp_path: Path) -> None:
    common = dict(
        transactions_dir=e2e_workspace.txn_dir,
        additional_dir=e2e_workspace.data_dir / "transactions_additional",
        account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
        account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
        target_accounts=[ACCT_BOUNDARY],
        max_workers=1,
        execution_mode="sequential",
        generated_at_utc="2026-11-27T00:00:00Z",
    )
    m_inter = run_batch(BatchConfig(output_dir=tmp_path / "inter", chunk_size_partitions=1, **common))
    m_intra = run_batch(BatchConfig(output_dir=tmp_path / "intra", chunk_size_partitions=2, **common))
    assert m_inter["canonical_rows_sha256"] == m_intra["canonical_rows_sha256"]


@pytest.mark.phase1c_m4
def test_t1_f07_04_bounded_worker_parity_seq_thread_process(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    targets = [ACCT_BOUNDARY, ACCT_SIX_MOTIFS, ACCT_HIGH_LAYER, ACCT_TAIL_ONLY]
    hashes = []
    for mode, workers in [("sequential", 1), ("thread", 2), ("process", 2)]:
        out_dir = tmp_path / f"out_{mode}"
        manifest = run_batch(
            BatchConfig(
                output_dir=out_dir,
                transactions_dir=e2e_workspace.txn_dir,
                additional_dir=e2e_workspace.data_dir / "transactions_additional",
                account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
                account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
                catalog_path=out_dir / "footer_catalog.json",
                target_accounts=targets,
                chunk_size_partitions=1,
                max_workers=workers,
                execution_mode=mode,
                generated_at_utc="2026-11-27T00:00:00Z",
            )
        )
        hashes.append(manifest["canonical_rows_sha256"])
        tbl = pq.read_table(manifest["output_parquet_path"])
        assert tbl.schema == MOTIF_FEATURES_ARROW_SCHEMA
        aids = tbl.column("account_id").to_pylist()
        assert aids == sorted(targets)
        assert all(s == "OK" for s in tbl.column("processing_status").to_pylist())

    assert len(set(hashes)) == 1


@pytest.mark.phase1c_m4
def test_t1_f07_05_exact_parity_with_extract_motif_summary_features(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "parity",
            transactions_dir=e2e_workspace.txn_dir,
            additional_dir=e2e_workspace.data_dir / "transactions_additional",
            account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
            account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
            target_accounts=ALL_SYNTHETIC_ACCOUNTS,
            chunk_size_partitions=2,
            max_workers=1,
            execution_mode="sequential",
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    batch_rows = {r["account_id"]: r for r in pq.read_table(manifest["output_parquet_path"]).to_pylist()}
    dim_df = pd.read_parquet(e2e_workspace.serving_dir / "account_dimension.parquet")
    opening_map = dict(zip(dim_df["account_id"], dim_df["account_opening_date"]))

    detector = TemporalMotifDetector()
    for aid in ALL_SYNTHETIC_ACCOUNTS:
        res = detector.detect_for_account(
            aid, txn_files=e2e_workspace.txn_files, account_opening_date=opening_map.get(aid)
        )
        expected = extract_motif_summary_features(res)
        actual = batch_rows[aid]
        assert actual["observation_cutoff"] == expected["observation_cutoff"]
        for k, v in expected.items():
            if k.startswith("m_"):
                assert actual[k] == v, f"Mismatch for {aid}.{k}: {actual[k]} != {v}"


# ---------------------------------------------------------------------------
# F8: Controlled Dry-Run CLI & Checkpoint Recovery (R4)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m4
def test_t1_f08_01_controlled_dry_run_cli_happy_path(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry_cli_happy"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "run_motif_batch_dry_run.py"),
            "--output-dir",
            str(out_dir),
            "--account-limit",
            "2",
            "--chunk-size-partitions",
            "200",
            "--max-workers",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    bench = json.loads((out_dir / "dry_run_benchmark.json").read_text(encoding="utf-8"))
    assert bench["determinism_verified"] is True
    assert bench["resume_verified"] is True
    assert bench["pii_audit"]["passed"] is True


@pytest.mark.phase1c_m4
def test_t1_f08_02_explicit_accounts_subset_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry_cli_explicit"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "run_motif_batch_dry_run.py"),
            "--output-dir",
            str(out_dir),
            "--accounts",
            "ACCT_156301,ACCT_000002",
            "--chunk-size-partitions",
            "200",
            "--skip-determinism-check",
            "--skip-resume-check",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    bench = json.loads((out_dir / "dry_run_benchmark.json").read_text(encoding="utf-8"))
    tbl = pq.read_table(bench["sequential_run"]["output_parquet_path"])
    assert tbl.column("account_id").to_pylist() == ["ACCT_000002", "ACCT_156301"]


@pytest.mark.phase1c_m4
def test_t1_f08_03_checkpoint_interruption_and_resume_recovery(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    out_dir = tmp_path / "ckpt_resume"
    common = dict(
        output_dir=out_dir,
        transactions_dir=e2e_workspace.txn_dir,
        additional_dir=e2e_workspace.data_dir / "transactions_additional",
        account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
        account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
        target_accounts=[ACCT_BOUNDARY, ACCT_HIGH_LAYER, ACCT_TAIL_ONLY],
        chunk_size_partitions=1,
        max_workers=1,
        execution_mode="sequential",
        generated_at_utc="2026-11-27T00:00:00Z",
        run_id="resume_test",
    )

    class _AbortAfterFirst(RuntimeError):
        pass

    def _abort(chunk_id: int, _ckpt: Dict[str, Any]) -> None:
        if chunk_id == 0:
            raise _AbortAfterFirst("abort after chunk 0")

    with pytest.raises(_AbortAfterFirst):
        run_batch(BatchConfig(on_chunk_complete=_abort, force_restart=True, **common))

    resumed = run_batch(BatchConfig(resume=True, **common))
    assert 0 in resumed["chunks_skipped_from_checkpoint"]
    assert len(resumed["chunks_executed"]) >= 1

    fresh = run_batch(BatchConfig(force_restart=True, **{**common, "output_dir": tmp_path / "ckpt_fresh"}))
    assert resumed["canonical_rows_sha256"] == fresh["canonical_rows_sha256"]


@pytest.mark.phase1c_m4
def test_t1_f08_04_idempotent_rerun_and_zero_tmp_leftovers(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    out_dir = tmp_path / "idempotent"
    cfg = BatchConfig(
        output_dir=out_dir,
        transactions_dir=e2e_workspace.txn_dir,
        additional_dir=e2e_workspace.data_dir / "transactions_additional",
        account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
        account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
        target_accounts=[ACCT_SIX_MOTIFS, ACCT_RG1],
        chunk_size_partitions=2,
        max_workers=1,
        execution_mode="sequential",
        generated_at_utc="2026-11-27T00:00:00Z",
        run_id="idem_run",
    )
    m1 = run_batch(cfg)
    m2 = run_batch(BatchConfig(**{**cfg.__dict__, "resume": True}))
    assert m1["canonical_rows_sha256"] == m2["canonical_rows_sha256"]
    tmp_files = [p for p in out_dir.rglob("*") if ".tmp." in p.name]
    assert tmp_files == []


@pytest.mark.phase1c_m4
def test_t1_f08_05_zero_transaction_account_completion_in_batch(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    preds_path = dest_data / "serving" / "account_predictions.parquet"
    dim_path = dest_data / "serving" / "account_dimension.parquet"
    preds_df = pd.read_parquet(preds_path)
    dim_df = pd.read_parquet(dim_path)
    zero_id = "ACCT_E2E_ZERO_TXN"
    preds_df = pd.concat([preds_df, pd.DataFrame([{**preds_df.iloc[0].to_dict(), "account_id": zero_id}])], ignore_index=True)
    dim_df = pd.concat([dim_df, pd.DataFrame([{**dim_df.iloc[0].to_dict(), "account_id": zero_id}])], ignore_index=True)
    preds_df.to_parquet(preds_path, index=False)
    dim_df.to_parquet(dim_path, index=False)

    manifest = run_batch(
        BatchConfig(
            output_dir=tmp_path / "zero_out",
            transactions_dir=dest_data / "transactions",
            additional_dir=dest_data / "transactions_additional",
            account_predictions_path=preds_path,
            account_dimension_path=dim_path,
            target_accounts=[zero_id],
            execution_mode="sequential",
            max_workers=1,
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    rows = pq.read_table(manifest["output_parquet_path"]).to_pylist()
    assert len(rows) == 1
    assert rows[0]["processing_status"] == "OK"
    assert rows[0]["coverage_status"] == "COMPLETE"
    assert rows[0]["m_valid_events"] == 0
    assert rows[0]["m_total_detected_motifs"] == 0


# ---------------------------------------------------------------------------
# F9: Scientific Evaluation Design & Leakage Controls (R5)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m5
def test_t1_f09_01_frozen_motif_catalog_digest_and_params() -> None:
    res = diag.check_frozen_motif_catalog(ROOT_DIR / "configs" / "motif_rules_v1.yaml")
    assert res["passed"] is True, res["errors"]
    assert res["sha256"] == "2ee565a20638b52d8d66188eef6d94d901ac4c3bcd1479aea8f0093250ab2f17"
    assert res["episode_gap_hours"]["FAN_IN"] == 72
    assert res["episode_gap_hours"]["DORMANT_TO_ACTIVE"] == 168


@pytest.mark.phase1c_m5
def test_t1_f09_02_stratified_group_kfold_disjoint_and_deterministic() -> None:
    rows = []
    for idx in range(30):
        rows.append(
            {
                "account_id": f"SYN_A_{idx:02d}",
                "customer_id": f"SYN_C_{idx // 2:02d}",
                "is_mule": 1 if idx < 10 else 0,
            }
        )
    res = diag.verify_customer_grouped_splits(pd.DataFrame(rows), n_splits=5, random_state=42)
    assert res["passed"] is True
    assert res["max_group_overlap"] == 0
    assert res["coverage_ratio"] == 1.0
    assert res["deterministic"] is True


@pytest.mark.phase1c_m5
def test_t1_f09_03_19_feature_leakage_exclusion() -> None:
    with open(ROOT_DIR / "models" / "feature_cols.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    v4_cols = pq.read_schema(ROOT_DIR / "features" / "all_features_v4.parquet").names
    res = diag.check_forbidden_feature_columns(feature_cols, all_feature_cols=v4_cols, expected_active_count=128)
    assert res["passed"] is True, res["errors"]
    assert res["active_feature_count"] == 128
    assert res["excluded_from_matrix_count"] >= 19


@pytest.mark.phase1c_m5
def test_t1_f09_04_zero_label_leakage_in_serving_and_test_tables() -> None:
    forbidden = {"is_mule", "mule_flag_date", "alert_reason", "flagged_by_branch"}
    test_cols = pq.read_schema(ROOT_DIR / "data" / "test_accounts.parquet").names
    dim_cols = pq.read_schema(ROOT_DIR / "data" / "serving" / "account_dimension.parquet").names
    pred_cols = pq.read_schema(ROOT_DIR / "data" / "serving" / "account_predictions.parquet").names
    assert test_cols == ["account_id"]
    assert not (forbidden & set(dim_cols))
    assert not (forbidden & set(pred_cols))


@pytest.mark.phase1c_m5
def test_t1_f09_05_five_level_framework_and_zero_holdout_disclosure() -> None:
    reg_res = diag.check_model_registry_claims(ROOT_DIR / "models" / "model_registry.json")
    assert reg_res["passed"] is True, reg_res["errors"]
    assert reg_res["ensemble_oof_average_precision"] == 0.74630
    doc_text = (ROOT_DIR / "docs" / "phase1c_scientific_evaluation.md").read_text(encoding="utf-8")
    assert "INTERNAL" in doc_text
    assert "UNVERIFIED" in doc_text


# ---------------------------------------------------------------------------
# F10: Structural Network vs ML Model Robustness Boundary (R5)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m5
def test_t1_f10_01_sensitivity_service_ml_model_rescored_false(e2e_workspace: E2EWorkspace) -> None:
    res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs")
    assert res.status_code == 200
    data = res.json()
    assert data["ml_model_rescored"] is False
    assert data["evaluation_scope"] == "STRUCTURAL_NETWORK_ONLY"
    assert all(sc["model_score_invariant"] is True and sc["risk_score_delta"] == 0.0 for sc in data["scenarios"])


@pytest.mark.phase1c_m5
def test_t1_f10_02_custom_post_sensitivity_determinism(e2e_workspace: E2EWorkspace) -> None:
    body = {
        "strategies": ["RANDOM_EDGE_MASKING", "DEGREE_BIASED_MASKING"],
        "masking_rates": [0.10, 0.25],
        "seeds": [42],
    }
    r1 = e2e_workspace.client.post(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs", json=body).json()
    r2 = e2e_workspace.client.post(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs", json=body).json()
    for s1, s2 in zip(r1["scenarios"], r2["scenarios"]):
        assert s1["degree_delta_pct"] == s2["degree_delta_pct"]
        assert s1["volume_retention_pct"] == s2["volume_retention_pct"]
        assert s1["rank_stability"] == s2["rank_stability"]


@pytest.mark.phase1c_m5
def test_t1_f10_03_cached_run_id_retrieval(e2e_workspace: E2EWorkspace) -> None:
    post_data = e2e_workspace.client.post(
        f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs",
        json={"strategies": ["RANDOM_EDGE_MASKING"], "masking_rates": [0.10], "seeds": [7]},
    ).json()
    run_id = post_data["run_id"]
    get_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs/{run_id}")
    assert get_res.status_code == 200
    assert get_res.json()["run_id"] == run_id
    assert get_res.json()["scenarios"] == post_data["scenarios"]


@pytest.mark.phase1c_m5
def test_t1_f10_04_claim_boundary_text_disclosures(e2e_workspace: E2EWorkspace) -> None:
    from src.schemas.sensitivity import SensitivityRunResponse

    raw = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs").json()
    parsed = SensitivityRunResponse(**raw)
    check = diag.check_sensitivity_claim_boundaries(parsed)
    assert check["passed"] is True, check["errors"]


@pytest.mark.phase1c_m5
def test_t1_f10_05_recommendation_stability_enum_correctness(e2e_workspace: E2EWorkspace) -> None:
    raw = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs").json()
    allowed = {v.value for v in RecommendationStability}
    for sc in raw["scenarios"]:
        assert sc["recommendation_stability"] in allowed
        assert sc["recommendation_stability"] != "ROBUST"


# ---------------------------------------------------------------------------
# F11: E2E Harness Isolation & DuckDB Oracle Parity (R6)
# ---------------------------------------------------------------------------


@pytest.mark.phase1c_m1
def test_t1_f11_01_e2e_workspace_singleton_isolation(e2e_workspace: E2EWorkspace) -> None:
    from src.data.store import account_store

    assert account_store.is_loaded is True
    assert len(account_store._joined_df) == len(ALL_SYNTHETIC_ACCOUNTS)


def test_t1_f11_02_multi_tier_pytest_markers_registered(pytestconfig: pytest.Config) -> None:
    registered = " ".join(pytestconfig.getini("markers"))
    for marker in (
        "tier1",
        "tier2",
        "tier3",
        "tier4",
        "baseline",
        "phase1c_m1",
        "phase1c_m2",
        "phase1c_m3",
        "phase1c_m4",
        "phase1c_m5",
    ):
        assert marker in registered


@pytest.mark.phase1c_m1
def test_t1_f11_03_duckdb_full_scan_oracle_consistency(e2e_workspace: E2EWorkspace) -> None:
    for aid in ALL_SYNTHETIC_ACCOUNTS:
        raw_df, meta = load_account_transactions_with_coverage(
            aid, txn_files=e2e_workspace.txn_files, use_footer_pruning=True
        )
        clean_pruned, _, _ = normalize_and_classify_transactions(raw_df, aid, load_metadata=meta)
        ddb_raw = duckdb_full_scan_account(e2e_workspace.txn_files, aid)
        clean_ddb, _, _ = normalize_and_classify_transactions(ddb_raw, aid)
        assert _ts_multiset(clean_pruned) == _ts_multiset(clean_ddb), f"Oracle mismatch on {aid}"


@pytest.mark.phase1c_m4
def test_t1_f11_04_readonly_batch_and_api_serialization(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs")
    assert res.status_code == 200
    run_batch(
        BatchConfig(
            output_dir=tmp_path / "ro_batch",
            transactions_dir=e2e_workspace.txn_dir,
            additional_dir=e2e_workspace.data_dir / "transactions_additional",
            account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
            account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
            target_accounts=[ACCT_SIX_MOTIFS],
            execution_mode="sequential",
            max_workers=1,
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    verify_all_11_protected_artifacts_sha256()


@pytest.mark.phase1c_m3
def test_t1_f11_05_frontend_type_and_openapi_contract_parity() -> None:
    api_d_ts = (ROOT_DIR / "frontend" / "src" / "types" / "api.d.ts").read_text(encoding="utf-8")
    for schema_name in (
        "AccountMotifAnalysisResponse",
        "AccountMotifSummaryResponse",
        "OffsetPaginationMeta",
        "SensitivityRunResponse",
    ):
        assert schema_name in api_d_ts

    from src.main import app

    paths = app.openapi()["paths"]
    assert "/api/v1/accounts/{account_id}/motifs" in paths
    assert "/api/v1/accounts/{account_id}/motif-summary" in paths
    assert "/api/v1/accounts/{account_id}/evidence-manifest" in paths
    assert "/api/v1/accounts/{account_id}/sensitivity-runs" in paths


# ---------------------------------------------------------------------------
# F12: Protected Artifact SHA-256 & Zero PII Exposure (R6)
# ---------------------------------------------------------------------------


def test_t1_f12_01_all_11_protected_artifacts_sha256() -> None:
    verify_all_11_protected_artifacts_sha256()


def test_t1_f12_02_zero_pii_exposure_in_motifs_and_summary(e2e_workspace: E2EWorkspace) -> None:
    for aid in (ACCT_SIX_MOTIFS, ACCT_HIGH_LAYER, ACCT_LOW_ZERO):
        m_payload = e2e_workspace.client.get(f"/api/v1/accounts/{aid}/motifs").json()
        s_payload = e2e_workspace.client.get(f"/api/v1/accounts/{aid}/motif-summary").json()
        assert_no_pii_or_labels(m_payload, context=f"/motifs:{aid}")
        assert_no_pii_or_labels(s_payload, context=f"/motif-summary:{aid}")


def test_t1_f12_03_zero_pii_exposure_in_evidence_manifest_section_2b(e2e_workspace: E2EWorkspace) -> None:
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest").json()
    sec2b = [a for a in manifest["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")]
    assert len(sec2b) > 0
    assert_no_pii_or_labels(sec2b, context="evidence-manifest-section-2b")


def test_t1_f12_04_zero_pii_exposure_in_batch_outputs(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    out_dir = tmp_path / "pii_batch"
    manifest = run_batch(
        BatchConfig(
            output_dir=out_dir,
            transactions_dir=e2e_workspace.txn_dir,
            additional_dir=e2e_workspace.data_dir / "transactions_additional",
            account_predictions_path=e2e_workspace.serving_dir / "account_predictions.parquet",
            account_dimension_path=e2e_workspace.serving_dir / "account_dimension.parquet",
            target_accounts=[ACCT_SIX_MOTIFS, ACCT_HIGH_LAYER],
            execution_mode="sequential",
            max_workers=1,
            generated_at_utc="2026-11-27T00:00:00Z",
            run_id="pii_run",
        )
    )
    tbl = pq.read_table(manifest["output_parquet_path"])
    assert_no_pii_or_labels(tbl.schema.names, context="batch_parquet_schema")
    assert_no_pii_or_labels(tbl.to_pylist(), context="batch_parquet_rows")
    for p in (
        Path(manifest["catalog_path"]),
        Path(manifest["checkpoint_path"]),
        Path(manifest["failures_path"]),
        out_dir / "batch_manifest.json",
        out_dir / "runs" / "pii_run" / "plan.json",
    ):
        assert_no_pii_or_labels(p.read_text(encoding="utf-8"), context=p.name)


def test_t1_f12_05_request_tracing_headers_and_openapi_parity(e2e_workspace: E2EWorkspace) -> None:
    for ep in ("motifs", "motif-summary"):
        res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/{ep}")
        assert res.status_code == 200
        assert "X-Process-Time-Ms" in res.headers
        assert "X-Request-ID" in res.headers
