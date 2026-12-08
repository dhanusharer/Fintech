"""
tests/e2e_phase1c/test_tier3_pairwise_combinations.py
Tier 3 Opaque-Box E2E Tests: 10 pairwise cross-feature interaction combinations (T3-01 .. T3-10).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import phase1c_eval_diagnostics as diag
from src.core.config import settings
from src.ml.motifs import MotifType, TemporalMotifDetector, extract_motif_summary_features
from src.ml.motifs.batch_runner import BatchConfig, MOTIF_FEATURES_ARROW_SCHEMA, run_batch
from src.ml.motifs.transaction_semantics import clear_footer_stats_cache
from src.schemas.sensitivity import SensitivityRunResponse
from src.services.motif_service import MotifService, motif_service

from tests.e2e_phase1c.conftest import (
    ACCT_BOUNDARY,
    ACCT_HIGH_LAYER,
    ACCT_REP_CLUSTER,
    ACCT_RG1,
    ACCT_SIX_MOTIFS,
    ACCT_TAIL_ONLY,
    E2EWorkspace,
    assert_no_pii_or_labels,
    copy_workspace_to_dir,
    duckdb_full_scan_account,
    make_tx,
)

pytestmark = [pytest.mark.tier3]


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m2
def test_t3_01_partition_split_part_0396_x_episode_grouping(e2e_workspace: E2EWorkspace) -> None:
    """T3-01: F1 (Partition Split + part_0396) x F3 (Episode Grouping) on ACCT_HIGH_LAYER."""
    det = TemporalMotifDetector()
    pruned_res = det.detect_for_account(
        ACCT_HIGH_LAYER, txn_files=e2e_workspace.txn_files, generated_at="2026-11-27T00:00:00Z"
    )
    ddb_df = duckdb_full_scan_account(e2e_workspace.txn_files, ACCT_HIGH_LAYER)
    full_scan_res = det.detect_from_dataframe(
        ACCT_HIGH_LAYER, ddb_df, generated_at="2026-11-27T00:00:00Z"
    )

    assert [m.motif_id for m in pruned_res.motifs] == [m.motif_id for m in full_scan_res.motifs]
    assert [ep.episode_id for ep in pruned_res.episodes] == [ep.episode_id for ep in full_scan_res.episodes]
    fan_out = [m for m in pruned_res.motifs if m.motif_type == MotifType.FAN_OUT]
    assert len(fan_out) == 1
    assert "TX_HL_FO_4" in fan_out[0].supporting_transaction_ids
    assert fan_out[0].window_end == "2025-06-30T23:59:59Z"


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m2
def test_t3_02_corrupt_partition_fallback_x_evidence_ledger_section_2b(
    e2e_workspace: E2EWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3-02: F2 (Corrupt Partition Fallback) x F4 (Evidence Ledger Section 2b)."""
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    monkeypatch.setattr(settings, "data_dir", dest_data)
    from src.data.transactions import transaction_reader

    transaction_reader._dataset = None
    transaction_reader._initialized = False
    transaction_reader._cache.clear()
    transaction_reader.get_account_transactions(ACCT_SIX_MOTIFS, limit=500)

    corrupt = dest_data / "transactions" / "batch-9" / "part_corrupt.parquet"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"CORRUPT_PARQUET")

    motif_service.clear_cache()
    clear_footer_stats_cache()

    motifs_res = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/motifs").json()
    assert motifs_res["coverage_status"] == "PARTIAL"
    assert motifs_res["total_motifs"] >= 6

    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest").json()
    sec2b = [a for a in manifest["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")]
    assert len(sec2b) == motifs_res["total_episodes"]
    for a in sec2b:
        assert a["value"]["coverage_status"] == "PARTIAL"
        assert "coverage=PARTIAL" in a["description"]


@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m3
def test_t3_03_evidence_ledger_x_bounded_pagination_and_dedup(e2e_workspace: E2EWorkspace) -> None:
    """T3-03: F4 (Evidence Ledger) x F5 (Bounded Pagination & Dedup) isolation."""
    paged = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={
            "motifs_limit": 2,
            "episodes_limit": 2,
            "deduplicate_transaction_refs": True,
        },
    ).json()
    assert len(paged["motifs"]) == 2
    assert len(paged["episodes"]) == 2
    assert paged["transaction_refs_deduplicated"] is True

    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_HIGH_LAYER}/evidence-manifest").json()
    sec2b = [a for a in manifest["assertions"] if a["unit"] == "motif_episode"]
    assert len(sec2b) == 27
    assert sum(a["value"]["instance_count"] for a in sec2b) == 113


@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m3
def test_t3_04_over_50_episode_cap_x_lossless_ledger_x_dedup_pagination(
    e2e_workspace: E2EWorkspace,
) -> None:
    """T3-04: F3 (>50-txn Episode Cap) x F4 (Lossless Union) x F5 (Dedup Pagination) on ACCT_REP_CLUSTER."""
    raw_motifs = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_REP_CLUSTER}/motifs",
        params={"motifs_limit": 100, "episodes_limit": 100, "deduplicate_transaction_refs": False},
    ).json()
    dedup_motifs = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_REP_CLUSTER}/motifs",
        params={"motifs_limit": 100, "episodes_limit": 100, "deduplicate_transaction_refs": True},
    ).json()

    fi_ep_raw = [ep for ep in raw_motifs["episodes"] if ep["motif_type"] == "FAN_IN"][0]
    fi_ep_dedup = [ep for ep in dedup_motifs["episodes"] if ep["motif_type"] == "FAN_IN"][0]
    assert len(fi_ep_raw["supporting_transaction_ids"]) == 50
    assert len(fi_ep_dedup["supporting_transaction_ids"]) < 50

    motif_map = {m["motif_id"]: set(m["supporting_transaction_ids"]) for m in dedup_motifs["motifs"]}
    reconstructed = set(fi_ep_dedup["supporting_transaction_ids"])
    for mid in fi_ep_dedup["supporting_motif_ids"]:
        reconstructed |= motif_map[mid]
    assert set(fi_ep_raw["supporting_transaction_ids"]).issubset(reconstructed)

    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_REP_CLUSTER}/evidence-manifest").json()
    fi_assert = [a for a in manifest["assertions"] if a.get("value", {}).get("motif_type") == "FAN_IN"][0]
    assert fi_assert["value"]["total_supporting_transaction_count"] == 60
    assert fi_assert["value"]["supporting_transaction_ids_truncated"] is True
    assert len(fi_assert["value"]["supporting_transaction_ids"]) == 55


@pytest.mark.phase1c_m3
def test_t3_05_pagination_cache_x_progressive_ui_accumulation(e2e_workspace: E2EWorkspace) -> None:
    """T3-05: F5 (Pagination + Cache) x F6 (Progressive UI Accumulation) sequence."""
    s1 = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 0, "motifs_limit": 25, "episodes_offset": 0, "episodes_limit": 10, "deduplicate_transaction_refs": True},
    ).json()
    s2 = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 25, "motifs_limit": 25, "episodes_offset": 0, "episodes_limit": 10, "deduplicate_transaction_refs": True},
    ).json()
    s3 = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 25, "motifs_limit": 25, "episodes_offset": 10, "episodes_limit": 15, "deduplicate_transaction_refs": True},
    ).json()
    s4 = e2e_workspace.client.get(
        f"/api/v1/accounts/{ACCT_HIGH_LAYER}/motifs",
        params={"motifs_offset": 0, "motifs_limit": 25, "episodes_offset": 0, "episodes_limit": 25, "motif_type": "FAN_IN"},
    ).json()

    accum_mids = [m["motif_id"] for m in s1["motifs"]] + [m["motif_id"] for m in s2["motifs"]]
    accum_ep_ids = [e["episode_id"] for e in s1["episodes"]] + [e["episode_id"] for e in s3["episodes"]]
    assert len(accum_mids) == len(set(accum_mids)) == 50
    assert len(accum_ep_ids) == len(set(accum_ep_ids)) == 25
    assert s4["filtered_total_motifs"] == 3
    assert s4["total_motifs"] == 113


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m4
def test_t3_06_cutoff_negative_isolation_x_batch_runner_process_mode(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    """T3-06: F1 (Cutoff & Negative Isolation) x F7 (Batch Runner process mode)."""
    targets = [ACCT_BOUNDARY, ACCT_HIGH_LAYER]
    out_dir = tmp_path / "batch_proc"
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
            max_workers=2,
            execution_mode="process",
            generated_at_utc="2026-11-27T00:00:00Z",
        )
    )
    rows = {r["account_id"]: r for r in pq.read_table(manifest["output_parquet_path"]).to_pylist()}
    det = TemporalMotifDetector()
    for aid in targets:
        expected = extract_motif_summary_features(
            det.detect_for_account(aid, txn_files=e2e_workspace.txn_files)
        )
        for k, v in expected.items():
            if k.startswith("m_"):
                assert rows[aid][k] == v


@pytest.mark.phase1c_m1
@pytest.mark.phase1c_m4
def test_t3_07_corrupt_unindexed_partitions_x_batch_checkpoint_resume(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    """T3-07: F2 (Corrupt/Unindexed Partitions) x F7 (Batch Checkpoint/Resume)."""
    dest_data = copy_workspace_to_dir(e2e_workspace, tmp_path)
    (dest_data / "transactions" / "batch-9").mkdir(parents=True, exist_ok=True)
    (dest_data / "transactions" / "batch-9" / "part_bad.parquet").write_bytes(b"CORRUPT")
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([make_tx("TX_UN_1", "2025-05-01T10:00:00Z", 500.0, account_id=ACCT_RG1)]),
            preserve_index=False,
        ),
        dest_data / "transactions" / "batch-9" / "part_unidx.parquet",
        write_statistics=False,
    )

    out_dir = tmp_path / "batch_fault_resume"
    common = dict(
        output_dir=out_dir,
        transactions_dir=dest_data / "transactions",
        additional_dir=dest_data / "transactions_additional",
        account_predictions_path=dest_data / "serving" / "account_predictions.parquet",
        account_dimension_path=dest_data / "serving" / "account_dimension.parquet",
        target_accounts=[ACCT_RG1, ACCT_HIGH_LAYER, ACCT_TAIL_ONLY],
        chunk_size_partitions=1,
        execution_mode="sequential",
        max_workers=1,
        generated_at_utc="2026-11-27T00:00:00Z",
        run_id="fault_resume",
    )

    class _Interrupt(RuntimeError):
        pass

    def _cb(cid: int, _ckpt: Dict[str, Any]) -> None:
        if cid == 0:
            raise _Interrupt("stop after 0")

    with pytest.raises(_Interrupt):
        run_batch(BatchConfig(on_chunk_complete=_cb, force_restart=True, **common))

    resumed = run_batch(BatchConfig(resume=True, **common))
    fresh = run_batch(BatchConfig(force_restart=True, **{**common, "output_dir": tmp_path / "fresh_fault"}))
    assert resumed["canonical_rows_sha256"] == fresh["canonical_rows_sha256"]
    rows = {r["account_id"]: r for r in pq.read_table(resumed["output_parquet_path"]).to_pylist()}
    assert rows[ACCT_RG1]["processing_status"] == "PARTIAL"
    fail_lines = [
        json.loads(line)
        for line in Path(resumed["failures_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sum(1 for r in fail_lines if r["record_type"] == "PARTITION_FAILURE" and r["chunk_id"] == -1) == 1


@pytest.mark.phase1c_m4
@pytest.mark.phase1c_m5
def test_t3_08_batch_schema_x_scientific_eval_leakage_guard(
    e2e_workspace: E2EWorkspace, tmp_path: Path
) -> None:
    """T3-08: F7 (Batch Schema) x F9 (Scientific Evaluation Leakage Guard)."""
    out_dir = tmp_path / "batch_eval_guard"
    manifest = run_batch(
        BatchConfig(
            output_dir=out_dir,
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
    tbl = pq.read_table(manifest["output_parquet_path"])
    assert tbl.schema == MOTIF_FEATURES_ARROW_SCHEMA
    assert_no_pii_or_labels(tbl.schema.names, context="t3_08_schema")
    assert_no_pii_or_labels(Path(manifest["catalog_path"]).read_text(encoding="utf-8"), context="t3_08_catalog")
    assert tbl.to_pylist()[0]["observation_cutoff"] == "2025-06-30T23:59:59Z"
    assert not any(c.startswith("f_cp2_") or c == "f_account_frozen" for c in tbl.schema.names)


@pytest.mark.phase1c_m2
@pytest.mark.phase1c_m5
def test_t3_09_evidence_ledger_x_sensitivity_claim_boundaries(e2e_workspace: E2EWorkspace) -> None:
    """T3-09: F4 (Evidence Ledger) x F10 (Sensitivity Service) epistemic boundary separation."""
    manifest = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/evidence-manifest").json()
    assertion_types = {a["assertion_type"] for a in manifest["assertions"]}
    assert {"OBSERVED_FACT", "DERIVED_INDICATOR", "MODEL_INFERENCE"}.issubset(assertion_types)

    sens_raw = e2e_workspace.client.get(f"/api/v1/accounts/{ACCT_SIX_MOTIFS}/sensitivity-runs").json()
    check = diag.check_sensitivity_claim_boundaries(SensitivityRunResponse(**sens_raw))
    assert check["passed"] is True, check["errors"]
    assert sens_raw["ml_model_rescored"] is False
    assert sens_raw["evaluation_scope"] == "STRUCTURAL_NETWORK_ONLY"


@pytest.mark.phase1c_m3
def test_t3_10_concurrent_lru_cache_x_zero_pii(e2e_workspace: E2EWorkspace) -> None:
    """T3-10: F5 (Concurrent LRU Cache) x F12 (Zero PII) across 8 threads + dedicated MotifService LRU."""
    local_svc = MotifService(max_cache_size=2)
    accounts = [ACCT_SIX_MOTIFS, ACCT_HIGH_LAYER, ACCT_BOUNDARY, ACCT_REP_CLUSTER]

    def _worker(idx: int) -> Dict[str, Any]:
        aid = accounts[idx % len(accounts)]
        m = e2e_workspace.client.get(f"/api/v1/accounts/{aid}/motifs", params={"motifs_limit": 15}).json()
        s = e2e_workspace.client.get(f"/api/v1/accounts/{aid}/motif-summary").json()
        ev = e2e_workspace.client.get(f"/api/v1/accounts/{aid}/evidence-manifest").json()
        local_svc.get_account_motifs(aid, motifs_limit=5)
        assert_no_pii_or_labels(m, context=f"t3_10_motifs_{aid}")
        assert_no_pii_or_labels(s, context=f"t3_10_summary_{aid}")
        sec2b = [a for a in ev["assertions"] if a["claim_code"].startswith("MOTIF_INDICATOR_")]
        assert_no_pii_or_labels(sec2b, context=f"t3_10_sec2b_{aid}")
        return {"account_id": aid, "total_motifs": m["total_motifs"], "summary_motifs": s["total_motifs"]}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(16)))
    assert len(results) == 16
    assert all(r["total_motifs"] == r["summary_motifs"] for r in results)
    assert len(local_svc._cache) == 2
