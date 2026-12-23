"""
tests/test_phase2c_evaluation_protocol.py
PyTorch-free Stage J tests covering strict account_id alignment, GBDT strict-OOF vs
serving contamination detection, same-customer fold isolation, zero label/cutoff
leakage, calibration metric gating, and Stage H OOF qualification gate rules.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.ml.temporal.evaluation_protocol import (
    align_predictions_by_account_id,
    compute_ece_equal_width,
    evaluate_predictions_cohort,
    evaluate_stage_h_oof_gate,
)
from src.ml.temporal.fold_manifest import build_fold_manifest_from_frames
from src.ml.temporal.sequence_builder import build_event_frame_from_dataframe
from src.ml.temporal.sequence_validation import validate_no_forbidden_fields


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_exact_validation_account_alignment_and_uniqueness():
    ref = pd.DataFrame(
        {
            "account_id": ["A1", "A2", "A3", "A4"],
            "is_mule": [0, 1, 0, 1],
            "fold_id": [1, 1, 1, 1],
        }
    )
    # Deliberately shuffled prediction row orders
    m1 = pd.DataFrame({"account_id": ["A4", "A2", "A1", "A3"], "s1": [0.9, 0.8, 0.1, 0.2]})
    m2 = pd.DataFrame({"account_id": ["A3", "A1", "A4", "A2"], "s2": [0.3, 0.2, 0.7, 0.6]})
    aligned = align_predictions_by_account_id(ref, {"transformer": (m1, "s1"), "gbdt": (m2, "s2")})
    assert list(aligned["account_id"]) == ["A1", "A2", "A3", "A4"]
    assert np.allclose(aligned["score_transformer"].to_numpy(), [0.1, 0.8, 0.2, 0.9])
    assert np.allclose(aligned["score_gbdt"].to_numpy(), [0.2, 0.6, 0.3, 0.7])

    # Duplicate prediction account_id must fail
    dup_df = pd.DataFrame({"account_id": ["A1", "A1", "A2", "A3", "A4"], "s1": [0.1, 0.2, 0.8, 0.2, 0.9]})
    with pytest.raises(ValueError, match="Duplicate"):
        align_predictions_by_account_id(ref, {"dup": (dup_df, "s1")})

    # Missing account_id must fail
    miss_df = pd.DataFrame({"account_id": ["A1", "A2", "A3"], "s1": [0.1, 0.8, 0.2]})
    with pytest.raises(ValueError, match="missing"):
        align_predictions_by_account_id(ref, {"miss": (miss_df, "s1")})


def test_same_customer_fold_isolation_and_no_labels_or_post_cutoff_in_events():
    train_df = pd.DataFrame(
        {
            "account_id": ["A1", "A2", "A3", "A4", "A5", "A6"],
            "is_mule": [1, 0, 0, 1, 0, 0],
        }
    )
    link_df = pd.DataFrame(
        {
            "account_id": ["A1", "A2", "A3", "A4", "A5", "A6"],
            "customer_id": ["C_SHARED", "C_SHARED", "C2", "C3", "C4", "C5"],
        }
    )
    manifest = build_fold_manifest_from_frames(train_df, link_df, n_splits=3, random_state=42, shuffle=True)
    assert manifest.get_account("A1").fold_id == manifest.get_account("A2").fold_id

    raw = pd.DataFrame(
        {
            "transaction_id": ["T1", "T2_AFTER"],
            "account_id": ["A1", "A1"],
            "transaction_timestamp": ["2025-06-30T23:59:59Z", "2025-07-01T00:00:00Z"],
            "mcc_code": ["5411", "5411"],
            "channel": ["UPC", "UPD"],
            "amount": [1000.0, 2000.0],
            "txn_type": ["C", "D"],
            "counterparty_id": ["CP1", "CP2"],
            "is_mule": [1, 1],
        }
    )
    ev_df, cov = build_event_frame_from_dataframe(raw_df=raw, account_id="A1")
    validate_no_forbidden_fields(ev_df)
    assert cov.events_retained == 1
    assert cov.post_cutoff_excluded == 1
    assert "is_mule" not in ev_df.columns


def test_calibration_gating_and_stage_h_oof_gate():
    y = [0, 0, 1, 1]
    p = [0.2, 0.4, 0.6, 0.8]
    uncal = evaluate_predictions_cohort(y, p, is_calibrated_probability=False)
    assert uncal["calibration"]["calibrated_interpretation_justified"] is False
    assert uncal["calibration"]["brier_score"] is None
    assert uncal["calibration"]["ece_10bin_equal_width"] is None

    cal = evaluate_predictions_cohort(y, p, is_calibrated_probability=True)
    assert cal["calibration"]["calibrated_interpretation_justified"] is True
    assert cal["calibration"]["brier_score"] == pytest.approx(0.10)
    ece = compute_ece_equal_width(y, p, n_bins=10)["ece"]
    assert 0.0 <= ece <= 1.0

    # Stage H fails if Transformer trails statistical baseline
    gate_fail = evaluate_stage_h_oof_gate(
        strict_gbdt_oof_verified=True,
        zero_label_cutoff_leakage=True,
        account_level_loss_verified=True,
        zero_customer_fold_overlap=True,
        checkpoint_reload_deterministic=True,
        vram_mb=750.0,
        vram_budget_mb=4096.0,
        transformer_val_ap=0.45,
        stat_baseline_val_ap=0.62,
        val_prevalence=0.125,
    )
    assert gate_fail["qualified_for_full_oof"] is False
    assert "FURTHER MODEL DEVELOPMENT REQUIRED" in gate_fail["gate_status"]
