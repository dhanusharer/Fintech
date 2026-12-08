"""
tests/test_phase2c_gbdt_oof.py
Stage J test verifying strict Fold-1 OOF GBDT prediction against the frozen
v7_GBDT_Ensemble models vs 5-fold-averaged serving predictions (runs in base Python
where lightgbm/xgboost/catboost live).
"""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml.temporal.evaluation_protocol import (
    align_predictions_by_account_id,
    evaluate_predictions_cohort,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_strict_gbdt_oof_vs_serving_prediction_comparison():
    """
    Reproduce exact Stage B finding on the 32 Phase 2B pilot validation accounts:
    serving `account_predictions.parquet` averages all 5 CV folds (producing 1.00 AP),
    whereas strict Fold-1 OOF (`models[0]`) is strictly lower on ACCT_079132/ACCT_197932.
    """
    vp_path = ROOT_DIR / "output" / "temporal_transformer_v0" / "val_predictions.parquet"
    if not vp_path.exists():
        pytest.fail("Missing Phase 2B pilot output val_predictions.parquet")

    vp = pd.read_parquet(vp_path)
    feat = pd.read_parquet(ROOT_DIR / "features" / "all_features_v4.parquet")
    cols = joblib.load(ROOT_DIR / "models" / "feature_cols.pkl")
    lgb = joblib.load(ROOT_DIR / "models" / "lgb_models.pkl")
    xgb = joblib.load(ROOT_DIR / "models" / "xgb_models.pkl")
    cb = joblib.load(ROOT_DIR / "models" / "cb_models.pkl")
    wa, wb, wc = joblib.load(ROOT_DIR / "models" / "ensemble_weights.pkl")

    sub = vp[["account_id", "is_mule_ref", "frozen_gbdt_score"]].merge(feat, on="account_id", how="inner")
    assert len(sub) == 32
    X = sub[cols].fillna(0).to_numpy(dtype=np.float32)

    raw_oof = (
        lgb[0].predict_proba(X)[:, 1] * wa
        + xgb[0].predict_proba(X)[:, 1] * wb
        + cb[0].predict_proba(X)[:, 1] * wc
    )
    score_oof = np.clip(np.power(raw_oof, 0.85), 0.001, 0.999)

    ref = pd.DataFrame({"account_id": sub["account_id"], "is_mule": sub["is_mule_ref"], "fold_id": 1})
    aligned = align_predictions_by_account_id(
        ref,
        {
            "serving_5fold": (sub[["account_id", "frozen_gbdt_score"]], "frozen_gbdt_score"),
            "strict_fold1_oof": (pd.DataFrame({"account_id": sub["account_id"], "oof": score_oof}), "oof"),
        },
    )
    m_srv = evaluate_predictions_cohort(aligned["is_mule"], aligned["score_serving_5fold"], fold_ids=aligned["fold_id"])
    m_oof = evaluate_predictions_cohort(aligned["is_mule"], aligned["score_strict_fold1_oof"], fold_ids=aligned["fold_id"])

    assert m_srv["pooled_ap"] == pytest.approx(1.0)
    assert m_oof["pooled_ap"] < 1.0
    assert m_oof["pooled_roc_auc"] < 1.0

    row_079132 = aligned[aligned["account_id"] == "ACCT_079132"].iloc[0]
    assert row_079132["score_serving_5fold"] > 0.50
    assert row_079132["score_strict_fold1_oof"] < 0.10
