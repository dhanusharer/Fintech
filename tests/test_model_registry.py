"""
tests/test_model_registry.py
Automated evaluation of Model Registry provenance, ensemble weight integrity,
and null-baseline target permutation testing.
"""
import pytest
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.core.config import settings
from src.data.store import account_store
from src.services.triage import triage_service


@pytest.fixture(scope="module", autouse=True)
def setup_stores():
    if not account_store.is_loaded:
        account_store.load()


def test_authoritative_model_identity():
    """Verify that the model version served across all configs and APIs is strictly v7_GBDT_Ensemble."""
    assert settings.model_version == "v7_GBDT_Ensemble"

    risk = triage_service.get_risk_assessment("ACCT_156301")
    assert risk.model_version == "v7_GBDT_Ensemble"
    assert risk.is_calibrated is False
    assert risk.calibrated_probability is None


def test_model_artifact_weights_and_threshold():
    """Verify that ensemble artifacts exist and weights sum to 1.0."""
    weights_path = settings.models_dir / "ensemble_weights.pkl"
    thresh_path = settings.models_dir / "best_threshold.pkl"
    transform_path = settings.models_dir / "score_transform.pkl"

    assert weights_path.exists()
    assert thresh_path.exists()
    assert transform_path.exists()

    with open(weights_path, "rb") as f:
        weights = pickle.load(f)
    assert len(weights) == 3
    assert abs(sum(weights) - 1.0) < 1e-4, "Ensemble weights must sum to 1.0"
    assert weights == (0.6, 0.35, 0.05)  # CatBoost 0.60, LightGBM 0.35, XGBoost 0.05

    with open(thresh_path, "rb") as f:
        thresh = pickle.load(f)
    assert thresh == 0.46  # Retrained leakage-free optimal F1 threshold

    with open(transform_path, "rb") as f:
        tf = pickle.load(f)
    assert tf["method"] == "power"
    assert tf["param"] == 0.85


def test_target_permutation_null_baseline():
    """Verify that shuffling target labels reduces ROC-AUC to null chance (0.50 ± 0.02)."""
    train_labels_path = settings.data_dir / "evaluation" / "train_labels.parquet"
    if not train_labels_path.exists():
        pytest.skip("Evaluation train labels not found in environment.")

    train_labels = pd.read_parquet(train_labels_path)
    preds = pd.read_parquet(settings.serving_dir / "account_predictions.parquet")
    merged = preds.merge(train_labels, on="account_id", how="inner")

    np.random.seed(42)
    shuffled_y = np.random.permutation(merged["is_mule"].values)
    null_auc = roc_auc_score(shuffled_y, merged["model_score"].values)

    assert 0.48 <= null_auc <= 0.52, f"Null baseline AUC {null_auc:.4f} is outside expected chance bounds!"


def test_model_metrics_endpoint_matches_frozen_registry():
    """Verify /api/v1/model-metrics reads calibration and metrics dynamically from model_registry.json."""
    from fastapi.testclient import TestClient
    from src.main import app

    client = TestClient(app)
    res = client.get("/api/v1/model-metrics")
    assert res.status_code == 200
    data = res.json()

    assert data["registry_available"] is True
    assert data["model_version"] == "v7_GBDT_Ensemble"
    assert data["features_count"] == 128
    assert data["decision_threshold"] == 0.46
    assert data["brier_score"] == 0.01002
    assert data["expected_calibration_error"] == 0.00531
    assert data["binary_log_loss"] == 0.04428
    assert data["mule_class_prevalence"] == 0.02792

    by_name = {m["metric_name"]: m["value"] for m in data["metrics"]}
    assert by_name["AUC-ROC"] == 0.95078
    assert by_name["Average Precision"] == 0.74630


def test_model_metrics_missing_registry_returns_unavailable_no_fake_fallbacks(tmp_path, monkeypatch):
    """Verify missing or invalid model_registry.json returns nulls and registry_available=False."""
    from fastapi.testclient import TestClient
    from src.main import app

    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    monkeypatch.setattr(settings, "models_dir", empty_models)

    client = TestClient(app)
    res = client.get("/api/v1/model-metrics")
    assert res.status_code == 200
    data = res.json()

    assert data["registry_available"] is False
    assert data["brier_score"] is None
    assert data["expected_calibration_error"] is None
    assert data["binary_log_loss"] is None
    assert data["decision_threshold"] is None
    assert data["features_count"] is None
    assert data["metrics"] == []
