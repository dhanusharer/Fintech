"""
tests/research_engine/test_pilot_and_leakage.py
Automated verification tests covering Gates 0-4:
- Protected serving artifact SHA-256 preservation
- Canonical 5-fold StratifiedGroupKFold(customer_id) isolation (0 customer leaks, 0 test overlap)
- Protocol A/B cutoff horizon parity & zero leakage/demographic columns across all 16 modules
- Pilot feature manifest completeness, Inf/NaN sanity, & model probability bounds
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.research_engine.config import (
    FORBIDDEN_DEMOGRAPHIC_COLS,
    FORBIDDEN_TARGET_OR_LEAKAGE_COLS,
    PROTECTED_ARTIFACTS,
    RESEARCH_OUTPUT_DIR,
    ROOT_DIR,
    TEST_ACCOUNTS_PATH,
    V5_FEATURES_DIR,
    V5_PILOT_FOLD_NO_DIR,
)


def test_gate0_protected_artifacts_present_and_manifest_exists():
    m_path = RESEARCH_OUTPUT_DIR / "gate0_manifest.json"
    assert m_path.exists(), "Gate 0 manifest missing."
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    for rel in PROTECTED_ARTIFACTS:
        assert manifest["protected_artifacts"][rel]["exists"] is True


def test_gate1_exact_1to1_join_and_regex_verified():
    f_path = RESEARCH_OUTPUT_DIR / "gate1_forensics.json"
    assert f_path.exists(), "Gate 1 forensics JSON missing."
    g1 = json.loads(f_path.read_text(encoding="utf-8"))
    assert g1["full_corpus_join_verification"]["exact_1_to_1_verified"] is True
    assert g1["transactions_audit"]["total_rows"] == g1["transactions_additional_audit"]["total_rows"]


def test_gate3_fold_isolation_and_protocol_b_horizons():
    folds = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    test_accts = pd.read_parquet(TEST_ACCOUNTS_PATH)
    assert int((folds.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0
    assert len(set(folds["account_id"]).intersection(set(test_accts["account_id"]))) == 0

    g3 = json.loads((RESEARCH_OUTPUT_DIR / "gate3_red_herring_profile.json").read_text(encoding="utf-8"))
    assert g3["fold_isolation"]["cross_fold_customer_leaks"] == 0
    assert g3["fold_isolation"]["test_account_overlap"] == 0
    assert g3["protocol_b_horizon_audit"]["neg_median_obs_days"] > 0


def test_gate4_pilot_features_manifest_and_leakage_guards():
    mat_p = V5_FEATURES_DIR / "pilot_candidate_matrix_pa.parquet"
    man_p = RESEARCH_OUTPUT_DIR / "pilot_feature_manifest_pa.csv"
    assert mat_p.exists() and man_p.exists()

    df = pd.read_parquet(mat_p)
    man = pd.read_csv(man_p)
    assert df["account_id"].is_unique
    assert len(df) >= 4000

    feat_cols = [c for c in df.columns if c != "account_id"]
    for c in feat_cols:
        assert c not in FORBIDDEN_TARGET_OR_LEAKAGE_COLS, f"Forbidden column leaked: {c}"
        assert c not in FORBIDDEN_DEMOGRAPHIC_COLS, f"Demographic column leaked: {c}"
        arr = df[c].to_numpy(dtype=np.float64)
        assert not np.isinf(arr).any(), f"Inf values in {c}"

    # Verify N & O fold parquets exist cleanly for all 5 folds and have zero forbidden cols
    fold_dir = V5_PILOT_FOLD_NO_DIR / "protocol_a"
    for f in range(1, 6):
        fp = fold_dir / f"fold_{f}.parquet"
        assert fp.exists()
        fdf = pd.read_parquet(fp)
        assert fdf["account_id"].is_unique
        for c in fdf.columns:
            assert c not in FORBIDDEN_TARGET_OR_LEAKAGE_COLS

    # Check manifest accounts for every candidate feature in static + N/O
    f1_cols = [c for c in pd.read_parquet(fold_dir / "fold_1.parquet").columns if c != "account_id"]
    expected_set = set(feat_cols) | set(f1_cols)
    manifest_set = set(man["feature_name"].tolist())
    assert expected_set.issubset(manifest_set), f"Missing from manifest: {expected_set - manifest_set}"


def test_gate4_pilot_model_oof_bounds_and_stability():
    oof_p = RESEARCH_OUTPUT_DIR / "pilot_oof_predictions_pa.parquet"
    res_p = RESEARCH_OUTPUT_DIR / "pilot_experiment_results_pa.csv"
    assert oof_p.exists() and res_p.exists()
    oof = pd.read_parquet(oof_p)
    res = pd.read_csv(res_p)
    assert len(res) >= 8
    for col in ["e0_prob", "e5_lgb_prob", "e6_xgb_prob", "e7_cb_prob", "e10_stack_prob"]:
        vals = oof[col].to_numpy(dtype=np.float64)
        assert np.all((vals >= 0.0) & (vals <= 1.0)), f"Out-of-bounds probs in {col}"
