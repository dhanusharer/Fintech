"""
src/services/monitoring.py
Workstream 9 (Stage 3I) — Statistical Drift Computation (PSI, KS, JSD) & Observatory Service.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sqlalchemy.orm import Session

from src.core.audit import record_audit_event
from src.core.config import settings
from src.db.models import MonitoringAlertRecord
from src.schemas.monitoring import (
    DriftMetricEntry,
    MonitoringAlertItem,
    MonitoringObservatoryResponse,
)


def compute_psi_and_jsd(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> tuple[float, float]:
    """Compute Population Stability Index (PSI) and Jensen-Shannon divergence with quantile bins."""
    ref_clean = ref[np.isfinite(ref)]
    cur_clean = cur[np.isfinite(cur)]
    if len(ref_clean) < 10 or len(cur_clean) < 10:
        return 0.0, 0.0
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(ref_clean, quantiles))
    if len(edges) < 3:
        return 0.0, 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_clean, bins=edges)
    cur_counts, _ = np.histogram(cur_clean, bins=edges)
    eps = 1e-6
    ref_p = np.clip(ref_counts / max(len(ref_clean), 1), eps, 1.0)
    cur_p = np.clip(cur_counts / max(len(cur_clean), 1), eps, 1.0)
    ref_p /= ref_p.sum()
    cur_p /= cur_p.sum()
    psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    jsd = float(jensenshannon(ref_p, cur_p, base=2.0) ** 2)
    return round(max(0.0, psi), 6), round(max(0.0, jsd), 6)


def compute_drift_baseline(
    *,
    output_dir: Optional[Path] = None,
    feature_cols_sample: Optional[List[str]] = None,
    db: Optional[Session] = None,
) -> Dict[str, Any]:
    """
    Compute empirical reference (opening <= 2023) vs recent (opening >= 2024) drift metrics
    across top tabular features, GBDT & Transformer scores, data quality, and graph/motif rates.
    """
    out_dir = Path(output_dir or (settings.output_dir / "monitoring_v1"))
    out_dir.mkdir(parents=True, exist_ok=True)

    dim_df = pd.read_parquet(
        settings.serving_dir / "account_dimension.parquet",
        columns=["account_id", "split", "account_opening_date", "kyc_compliant_bool", "pan_available_bool", "aadhaar_available_bool", "avg_balance", "digital_footprint_score"],
    )
    pred_df = pd.read_parquet(
        settings.serving_dir / "account_predictions.parquet",
        columns=["account_id", "model_score", "risk_tier"],
    )
    feat_path = settings.data_dir.parent / "features" / "all_features_v4.parquet"
    df = dim_df.merge(pred_df, on="account_id", how="inner")

    years = pd.to_datetime(df["account_opening_date"], errors="coerce").dt.year
    ref_mask = years.fillna(2021) <= 2023
    cur_mask = years.fillna(2021) >= 2024
    if int(cur_mask.sum()) < 100:
        # Clean deterministic fallback split by train vs test if opening >= 2024 cohort is small
        ref_mask = df["split"] == "train"
        cur_mask = df["split"] != "train"
        ref_lbl, cur_lbl = "train_split", "test_split"
    else:
        ref_lbl, cur_lbl = "opening<=2023", "opening>=2024"

    entries: List[DriftMetricEntry] = []

    # 1. Prediction Drift (GBDT model_score)
    ref_s = df.loc[ref_mask, "model_score"].to_numpy(dtype=float)
    cur_s = df.loc[cur_mask, "model_score"].to_numpy(dtype=float)
    psi_s, jsd_s = compute_psi_and_jsd(ref_s, cur_s)
    ks_s = ks_2samp(ref_s, cur_s)
    entries.append(
        DriftMetricEntry(
            dimension="PREDICTION_DRIFT",
            feature_or_metric="gbdt_model_score",
            reference_window=ref_lbl,
            current_window=cur_lbl,
            psi=psi_s,
            ks_statistic=round(float(ks_s.statistic), 6),
            ks_pvalue=round(float(ks_s.pvalue), 6),
            js_divergence=jsd_s,
            reference_summary={"mean": round(float(np.mean(ref_s)), 5), "p95": round(float(np.percentile(ref_s, 95)), 5)},
            current_summary={"mean": round(float(np.mean(cur_s)), 5), "p95": round(float(np.percentile(cur_s, 95)), 5)},
            threshold_psi=0.20,
            status="DRIFT_WARNING" if psi_s >= 0.20 else ("WATCH" if psi_s >= 0.10 else "OK"),
        )
    )

    # 2. Feature Drift across key behavioral & balance indicators
    candidate_cols = feature_cols_sample or ["avg_balance", "digital_footprint_score"]
    if feat_path.exists():
        import pyarrow.parquet as pq
        avail_cols = [c for c in pq.read_schema(feat_path).names if c != "account_id"]
        pick_cols = [c for c in ["f_txn_count", "f_total_vol", "f_avg_txn_amt", "f_cp_cnt", "f_in_out_ratio", "f_nightly_ratio"] if c in avail_cols]
        if not pick_cols:
            pick_cols = avail_cols[:6]
        fdf = pd.read_parquet(feat_path, columns=["account_id"] + pick_cols)
        df = df.merge(fdf, on="account_id", how="left")
        candidate_cols = list(candidate_cols) + pick_cols

    for col in candidate_cols:
        if col not in df.columns:
            continue
        r_vals = pd.to_numeric(df.loc[ref_mask, col], errors="coerce").dropna().to_numpy(dtype=float)
        c_vals = pd.to_numeric(df.loc[cur_mask, col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(r_vals) < 10 or len(c_vals) < 10:
            continue
        psi_v, jsd_v = compute_psi_and_jsd(r_vals, c_vals)
        ks_v = ks_2samp(r_vals, c_vals)
        entries.append(
            DriftMetricEntry(
                dimension="FEATURE_DRIFT",
                feature_or_metric=col,
                reference_window=ref_lbl,
                current_window=cur_lbl,
                psi=psi_v,
                ks_statistic=round(float(ks_v.statistic), 6),
                ks_pvalue=round(float(ks_v.pvalue), 6),
                js_divergence=jsd_v,
                reference_summary={"mean": round(float(np.mean(r_vals)), 4), "median": round(float(np.median(r_vals)), 4)},
                current_summary={"mean": round(float(np.mean(c_vals)), 4), "median": round(float(np.median(c_vals)), 4)},
                threshold_psi=0.25,
                status="DRIFT_WARNING" if psi_v >= 0.25 else ("WATCH" if psi_v >= 0.12 else "OK"),
            )
        )

    # 3. Data Quality Summary
    dq_summary = {
        "ref_count": int(ref_mask.sum()),
        "cur_count": int(cur_mask.sum()),
        "ref_kyc_true_pct": round(float(df.loc[ref_mask, "kyc_compliant_bool"].fillna(False).astype(bool).mean()) * 100, 2),
        "cur_kyc_true_pct": round(float(df.loc[cur_mask, "kyc_compliant_bool"].fillna(False).astype(bool).mean()) * 100, 2),
        "ref_pan_missing_pct": round(float((~df.loc[ref_mask, "pan_available_bool"].fillna(False).astype(bool)).mean()) * 100, 2),
        "cur_pan_missing_pct": round(float((~df.loc[cur_mask, "pan_available_bool"].fillna(False).astype(bool)).mean()) * 100, 2),
    }

    # 4. Graph Structural Summary from data/graph_v1/manifest.json if built
    graph_mon: Dict[str, Any] = {"index_available": False}
    g_man_p = settings.graph_dir / "manifest.json"
    if g_man_p.exists():
        g_man = json.loads(g_man_p.read_text(encoding="utf-8"))
        graph_mon = {
            "index_available": True,
            "edge_rows": g_man.get("edge_rows"),
            "distinct_accounts": g_man.get("distinct_accounts"),
            "distinct_counterparties": g_man.get("distinct_counterparties"),
            "resolution_breakdown": g_man.get("resolution_breakdown", {}),
        }

    # 5. Motif Monitoring Snapshot
    motif_mon: Dict[str, Any] = {"catalog_version": "1.0.0", "rules_active": 6, "policy_aligned": 3, "experimental": 3}

    # Prediction histogram bins for UI Visualization
    hist_bins = [0.0, 0.2, 0.4, 0.68, 0.85, 1.01]
    hist_labels = ["0.00-0.20", "0.20-0.40", "0.40-0.68", "0.68-0.85", "0.85-1.00"]
    r_hist, _ = np.histogram(ref_s, bins=hist_bins)
    c_hist, _ = np.histogram(cur_s, bins=hist_bins)
    pred_dist = {
        "bins": [
            {
                "bucket": lbl,
                "reference_pct": round(float(r_hist[i]) / max(len(ref_s), 1) * 100, 3),
                "current_pct": round(float(c_hist[i]) / max(len(cur_s), 1) * 100, 3),
            }
            for i, lbl in enumerate(hist_labels)
        ]
    }

    overall_status = "DRIFT_WARNING" if any(e.status == "DRIFT_WARNING" for e in entries) else ("WATCH" if any(e.status == "WATCH" for e in entries) else "OK")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_window": ref_lbl,
        "comparison_window": cur_lbl,
        "overall_status": overall_status,
        "metrics": [e.model_dump() for e in entries],
        "prediction_distribution": pred_dist,
        "data_quality_summary": dq_summary,
        "motif_monitoring": motif_mon,
        "graph_monitoring": graph_mon,
    }
    (out_dir / "drift_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Sync any WATCH/DRIFT_WARNING alerts into DB if session supplied
    if db is not None:
        for e in entries:
            if e.status in {"WATCH", "DRIFT_WARNING"} and e.psi is not None:
                exists = (
                    db.query(MonitoringAlertRecord)
                    .filter(
                        MonitoringAlertRecord.dimension == e.dimension,
                        MonitoringAlertRecord.metric_name == e.feature_or_metric,
                        MonitoringAlertRecord.window_label == e.current_window,
                    )
                    .first()
                )
                if exists is None:
                    db.add(
                        MonitoringAlertRecord(
                            alert_id=f"MON-{uuid.uuid4().hex[:10].upper()}",
                            dimension=e.dimension,
                            metric_name=e.feature_or_metric,
                            metric_value=float(e.psi),
                            threshold_value=float(e.threshold_psi),
                            severity="HIGH" if e.status == "DRIFT_WARNING" else "MEDIUM",
                            window_label=e.current_window,
                            message=f"{e.feature_or_metric} PSI={e.psi:.4f} exceeded threshold context ({e.reference_window} vs {e.current_window}).",
                            acknowledged=False,
                        )
                    )
        db.commit()

    return report


class MonitoringService:
    def get_observatory_summary(self, db: Optional[Session] = None) -> MonitoringObservatoryResponse:
        rep_p = settings.output_dir / "monitoring_v1" / "drift_report.json"
        if not rep_p.exists():
            return MonitoringObservatoryResponse(report_available=False)
        data = json.loads(rep_p.read_text(encoding="utf-8"))
        alerts: List[MonitoringAlertItem] = []
        if db is not None:
            rows = db.query(MonitoringAlertRecord).order_by(MonitoringAlertRecord.created_at.desc()).limit(50).all()
            alerts = [
                MonitoringAlertItem(
                    alert_id=r.alert_id,
                    dimension=r.dimension,
                    metric_name=r.metric_name,
                    metric_value=r.metric_value,
                    threshold_value=r.threshold_value,
                    severity=r.severity,
                    window_label=r.window_label,
                    message=r.message,
                    acknowledged=bool(r.acknowledged),
                    acknowledged_by=r.acknowledged_by,
                    created_at=r.created_at,
                )
                for r in rows
            ]
        return MonitoringObservatoryResponse(
            report_available=True,
            generated_at_utc=data.get("generated_at_utc"),
            reference_window=str(data.get("reference_window", "2020-2023")),
            comparison_window=str(data.get("comparison_window", "2024-2025H1")),
            overall_status=str(data.get("overall_status", "OK")),
            metrics=[DriftMetricEntry(**m) for m in data.get("metrics", [])],
            prediction_distribution=data.get("prediction_distribution", {}),
            data_quality_summary=data.get("data_quality_summary", {}),
            motif_monitoring=data.get("motif_monitoring", {}),
            graph_monitoring=data.get("graph_monitoring", {}),
            alerts=alerts,
        )

    def acknowledge_alert(self, db: Session, *, alert_id: str, actor_id: str, actor_role: str) -> MonitoringAlertItem:
        row = db.query(MonitoringAlertRecord).filter(MonitoringAlertRecord.alert_id == alert_id).first()
        if row is None:
            from fastapi import HTTPException
            raise HTTPException(status_code=404, detail=f"Monitoring alert '{alert_id}' not found.")
        row.acknowledged = True
        row.acknowledged_by = actor_id
        record_audit_event(
            db,
            actor_id=actor_id,
            actor_role=actor_role,
            action="MONITORING_ALERT_ACKNOWLEDGED",
            resource_type="monitoring_alert",
            resource_id=alert_id,
            new_state={"acknowledged": True},
        )
        db.commit()
        db.refresh(row)
        return MonitoringAlertItem(
            alert_id=row.alert_id,
            dimension=row.dimension,
            metric_name=row.metric_name,
            metric_value=row.metric_value,
            threshold_value=row.threshold_value,
            severity=row.severity,
            window_label=row.window_label,
            message=row.message,
            acknowledged=bool(row.acknowledged),
            acknowledged_by=row.acknowledged_by,
            created_at=row.created_at,
        )


monitoring_service = MonitoringService()
