"""
src/api/v1/metrics.py
FastAPI router for published model benchmark metrics.
Pulls authoritative frozen claims from models/model_registry.json when available.
"""
import json
from typing import Any, Dict, List, Optional
from fastapi import APIRouter
from src.core.config import settings
from src.schemas.metrics import MetricScore, ModelMetricsResponse

router = APIRouter(tags=["Model Performance"])


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


@router.get(
    "/model-metrics",
    response_model=ModelMetricsResponse,
    summary="Get Published Model Benchmarks",
    description="Retrieve verified validation metrics and ensemble weights dynamically from model_registry.json without inventing fallback scores."
)
def get_model_metrics() -> ModelMetricsResponse:
    registry_file = settings.models_dir / "model_registry.json"
    metrics_file = settings.output_dir / "metrics.json"

    reg: Dict[str, Any] = {}
    registry_available = False
    if registry_file.exists():
        try:
            with open(registry_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                reg = loaded
                registry_available = True
        except Exception:
            reg = {}
            registry_available = False

    out_metrics: Dict[str, Any] = {}
    if registry_available and metrics_file.exists():
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                loaded_m = json.load(f)
            if isinstance(loaded_m, dict):
                out_metrics = loaded_m
        except Exception:
            out_metrics = {}

    auth_metrics = reg.get("authoritative_metrics", {}) if isinstance(reg.get("authoritative_metrics"), dict) else {}
    disc = auth_metrics.get("discrimination_ranking", {}) if isinstance(auth_metrics.get("discrimination_ranking"), dict) else {}
    cal = auth_metrics.get("probabilistic_calibration", {}) if isinstance(auth_metrics.get("probabilistic_calibration"), dict) else {}
    fold_dist = disc.get("fold_level_average_precision_distribution", {}) if isinstance(disc.get("fold_level_average_precision_distribution"), dict) else {}
    op_thr = reg.get("operating_thresholds", {}) if isinstance(reg.get("operating_thresholds"), dict) else {}

    auc_roc = _safe_float(disc.get("authoritative_production_model_roc_auc"))
    if auc_roc is None and not registry_available:
        auc_roc = _safe_float(out_metrics.get("auc_roc"))

    avg_precision = _safe_float(disc.get("authoritative_production_model_average_precision"))
    cv_mean_ap = _safe_float(fold_dist.get("mean"))
    cv_std_ap = _safe_float(fold_dist.get("std_dev"))
    prevalence = _safe_float(reg.get("positive_class_prevalence"))
    if prevalence is None:
        prevalence = _safe_float(disc.get("prevalence_baseline_average_precision"))

    best_f1 = _safe_float(out_metrics.get("best_f1"))
    threshold = _safe_float(op_thr.get("optimal_f1_threshold"))
    if threshold is None and not registry_available:
        threshold = _safe_float(out_metrics.get("best_threshold"))

    n_features = _safe_int(reg.get("active_feature_count"))
    if n_features is None and not registry_available:
        n_features = _safe_int(out_metrics.get("n_features"))

    raw_weights = reg.get("ensemble_weights", {}) if isinstance(reg.get("ensemble_weights"), dict) else {}
    ensemble_weights: Dict[str, float] = {}
    for k, v in raw_weights.items():
        fv = _safe_float(v)
        if fv is not None:
            ensemble_weights[str(k)] = fv

    score_transform: Optional[str] = None
    if isinstance(reg.get("calibration_version"), str) and reg["calibration_version"].strip():
        score_transform = reg["calibration_version"].strip()
    elif isinstance(cal.get("calibration_method"), str):
        exp = _safe_float(cal.get("power_exponent"))
        score_transform = f"{cal['calibration_method']}({exp})" if exp is not None else cal["calibration_method"]

    brier = _safe_float(cal.get("brier_score_loss"))
    ece = _safe_float(cal.get("expected_calibration_error_ece"))
    log_loss = _safe_float(cal.get("binary_log_loss"))

    metrics_list: List[MetricScore] = []
    if auc_roc is not None:
        metrics_list.append(MetricScore(metric_name="AUC-ROC", value=auc_roc, evaluation_protocol="5-Fold Customer-Grouped CV Pooled OOF"))
    if avg_precision is not None:
        metrics_list.append(MetricScore(metric_name="Average Precision", value=avg_precision, evaluation_protocol="Authoritative 5-Fold Ensemble Pooled OOF"))
    if cv_mean_ap is not None:
        proto = f"5-Fold CV Mean +/- {cv_std_ap:.5f}" if cv_std_ap is not None else "5-Fold CV Mean"
        metrics_list.append(MetricScore(metric_name="CV Mean Average Precision", value=cv_mean_ap, evaluation_protocol=proto))
    if best_f1 is not None:
        thr_lbl = f"Threshold = {threshold:.2f}" if threshold is not None else "Validation Grid Sweep"
        metrics_list.append(MetricScore(metric_name="F1 Score", value=best_f1, evaluation_protocol=f"5-Fold Grid F1 Sweep ({thr_lbl})"))
    if threshold is not None:
        metrics_list.append(MetricScore(metric_name="Best Threshold", value=threshold, evaluation_protocol="Validation Argmax F1"))
    if brier is not None:
        metrics_list.append(MetricScore(metric_name="Brier Score", value=brier, evaluation_protocol="5-Fold OOF Calibration Evaluation"))
    if ece is not None:
        metrics_list.append(MetricScore(metric_name="Expected Calibration Error (ECE)", value=ece, evaluation_protocol="10-Bin OOF Calibration"))
    if prevalence is not None:
        metrics_list.append(MetricScore(metric_name="Prevalence Baseline AP", value=prevalence, evaluation_protocol=f"Class Prevalence ({prevalence * 100:.2f}%)"))

    return ModelMetricsResponse(
        model_version=str(reg.get("authoritative_model_name") or settings.model_version),
        model_family=str(reg.get("model_architecture") or "LightGBM + XGBoost + CatBoost Ensemble"),
        decision_threshold=threshold,
        ensemble_weights=ensemble_weights,
        score_transform=score_transform,
        features_count=n_features,
        metrics=metrics_list,
        brier_score=brier,
        expected_calibration_error=ece,
        binary_log_loss=log_loss,
        calibration_scope="Fitted strictly on 5-fold Out-Of-Fold (OOF) training predictions; test set remained untouched.",
        mule_class_prevalence=prevalence,
        registry_available=registry_available,
    )


@router.get(
    "/model-metrics/benchmark",
    summary="Get Phase 3 Unified Multi-Model OOF Benchmark",
    description="Retrieve reproducible 96,091-account comparison across Frozen GBDT, Temporal Transformer (raw + Platt OOF), and Customer-Grouped Meta-Fusion.",
)
def get_model_benchmark() -> Dict[str, Any]:
    bench_p = settings.evaluation_v2_dir / "benchmark_summary.json"
    if not bench_p.exists():
        return {"available": False, "detail": "Benchmark summary not generated yet; run scripts/run_phase3_model_eval.py."}
    try:
        return {"available": True, **json.loads(bench_p.read_text(encoding="utf-8"))}
    except Exception as exc:
        return {"available": False, "detail": f"Failed to parse benchmark summary: {exc}"}
