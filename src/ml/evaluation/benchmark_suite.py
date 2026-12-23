"""
src/ml/evaluation/benchmark_suite.py
Workstream 4 (Stage 3G) — Reproducible Advanced Model Evaluation & Validation Suite.
Evaluates Frozen GBDT OOF, Phase 2D2 Temporal Transformer (raw + fold-local Platt calibrated),
and strictly out-of-fold Customer-Grouped Meta-Fusion across all 96,091 labelled accounts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.core.config import settings


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y_true)
    if total == 0:
        return 0.0
    ece = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _precision_recall_at_k(y_true: np.ndarray, scores: np.ndarray, ks: List[int]) -> Dict[str, Dict[str, float]]:
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    total_pos = max(int(y_true.sum()), 1)
    out: Dict[str, Dict[str, float]] = {}
    for k in ks:
        kk = min(k, len(y_sorted))
        tp = int(y_sorted[:kk].sum())
        fp = kk - tp
        out[str(k)] = {
            "k": kk,
            "precision_at_k": round(tp / max(kk, 1), 6),
            "recall_at_k": round(tp / total_pos, 6),
            "tp": tp,
            "fp": fp,
            "fp_per_1000_flagged": round((fp / max(kk, 1)) * 1000.0, 2),
        }
    return out


def _customer_clustered_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    customer_ids: np.ndarray,
    *,
    n_resamples: int = 250,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Fast vectorized cluster-level bootstrap over unique customer_id groups."""
    rng = np.random.default_rng(seed)
    df_tmp = pd.DataFrame({"cid": customer_ids, "y": y_true, "s": scores})
    groups = [g.index.to_numpy() for _, g in df_tmp.groupby("cid", sort=False)]
    n_groups = len(groups)
    aps: List[float] = []
    aucs: List[float] = []
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[i] for i in sampled])
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        sb = scores[idx]
        aps.append(float(average_precision_score(yb, sb)))
        aucs.append(float(roc_auc_score(yb, sb)))
    return {
        "ap_95_ci": {
            "lower": round(float(np.percentile(aps, 2.5)), 6) if aps else 0.0,
            "upper": round(float(np.percentile(aps, 97.5)), 6) if aps else 0.0,
            "n_resamples": len(aps),
        },
        "roc_auc_95_ci": {
            "lower": round(float(np.percentile(aucs, 2.5)), 6) if aucs else 0.0,
            "upper": round(float(np.percentile(aucs, 97.5)), 6) if aucs else 0.0,
            "n_resamples": len(aucs),
        },
    }


def _evaluate_model_column(
    df: pd.DataFrame,
    score_col: str,
    *,
    calibrated: bool,
    bootstrap_resamples: int = 250,
) -> Dict[str, Any]:
    y = df["label"].to_numpy(dtype=int)
    s = df[score_col].to_numpy(dtype=float)
    folds = df["fold_id"].to_numpy(dtype=int)
    cids = df["customer_id"].astype(str).to_numpy()

    fold_aps: List[float] = []
    fold_aucs: List[float] = []
    per_fold: Dict[str, Dict[str, float]] = {}
    for f in sorted(np.unique(folds)):
        m = folds == f
        yf, sf = y[m], s[m]
        ap_f = float(average_precision_score(yf, sf))
        auc_f = float(roc_auc_score(yf, sf))
        fold_aps.append(ap_f)
        fold_aucs.append(auc_f)
        per_fold[str(int(f))] = {
            "n_accounts": int(m.sum()),
            "n_positives": int(yf.sum()),
            "ap": round(ap_f, 6),
            "roc_auc": round(auc_f, 6),
        }

    # False positives per 1,000 accounts at 0.50 cutoff
    pred_pos = s >= 0.50
    fp_050 = int((pred_pos & (y == 0)).sum())
    tp_050 = int((pred_pos & (y == 1)).sum())
    fn_050 = int((~pred_pos & (y == 1)).sum())

    ci = _customer_clustered_bootstrap_ci(y, s, cids, n_resamples=bootstrap_resamples, seed=42)
    return {
        "n_accounts": int(len(y)),
        "n_positives": int(y.sum()),
        "pooled_ap": round(float(average_precision_score(y, s)), 6),
        "pooled_roc_auc": round(float(roc_auc_score(y, s)), 6),
        "mean_fold_ap": round(float(np.mean(fold_aps)), 6),
        "std_fold_ap": round(float(np.std(fold_aps, ddof=1)), 6) if len(fold_aps) > 1 else 0.0,
        "mean_fold_roc_auc": round(float(np.mean(fold_aucs)), 6),
        "std_fold_roc_auc": round(float(np.std(fold_aucs, ddof=1)), 6) if len(fold_aucs) > 1 else 0.0,
        "per_fold": per_fold,
        "at_k": _precision_recall_at_k(y, s, [100, 500, 1000, 2500, 3000]),
        "threshold_0_50": {
            "precision": round(tp_050 / max(tp_050 + fp_050, 1), 6),
            "recall": round(tp_050 / max(tp_050 + fn_050, 1), 6),
            "tp": tp_050,
            "fp": fp_050,
            "fn": fn_050,
            "fp_per_1000_accounts": round((fp_050 / max(len(y), 1)) * 1000.0, 3),
        },
        "calibration": {
            "is_calibrated": calibrated,
            "brier_score": round(float(brier_score_loss(y, s)), 6) if calibrated else None,
            "ece_10bin": round(_compute_ece(y, s, 10), 6) if calibrated else None,
            "note": "Evaluated via 10 equal-width bins." if calibrated else "Withheld: uncalibrated rank signals only.",
        },
        "bootstrap_ci": ci,
    }


def run_benchmark_evaluation(
    *,
    gbdt_oof_path: Optional[Path] = None,
    transformer_oof_path: Optional[Path] = None,
    account_dim_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    bootstrap_resamples: int = 250,
) -> Dict[str, Any]:
    gbdt_p = Path(gbdt_oof_path or (settings.temporal_oof_dir / "strict_gbdt_oof_96091.parquet"))
    tr_p = Path(transformer_oof_path or (settings.temporal_oof_dir / "oof_predictions.parquet"))
    dim_p = Path(account_dim_path or (settings.serving_dir / "account_dimension.parquet"))
    out_dir = Path(output_dir or settings.evaluation_v2_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gbdt_df = pd.read_parquet(gbdt_p)
    tr_df = pd.read_parquet(tr_p)
    dim_df = pd.read_parquet(
        dim_p,
        columns=["account_id", "customer_id", "account_opening_date", "branch_type", "is_rural_branch"],
    )

    df = tr_df[["account_id", "fold_id", "label", "temporal_transformer_logit", "temporal_transformer_score"]].merge(
        gbdt_df[["account_id", "strict_gbdt_oof_score"]],
        on="account_id",
        how="inner",
    ).merge(dim_df, on="account_id", how="left")

    df["customer_id"] = df["customer_id"].fillna(df["account_id"]).astype(str)
    # Safe logit of GBDT calibrated score for meta-fusion
    eps = 1e-6
    g_clipped = np.clip(df["strict_gbdt_oof_score"].to_numpy(dtype=float), eps, 1.0 - eps)
    df["gbdt_logit"] = np.log(g_clipped / (1.0 - g_clipped))

    # Strict Fold-Local Platt Calibration for Transformer Logits + Strictly OOF Meta-Fusion
    tr_platt_oof = np.zeros(len(df), dtype=float)
    fusion_oof = np.zeros(len(df), dtype=float)
    folds = df["fold_id"].to_numpy(dtype=int)
    y = df["label"].to_numpy(dtype=int)
    X_tr = df[["temporal_transformer_logit"]].to_numpy(dtype=float)
    X_fusion = df[["gbdt_logit", "temporal_transformer_logit"]].to_numpy(dtype=float)

    for f in sorted(np.unique(folds)):
        val_mask = folds == f
        tr_mask = ~val_mask

        platt_clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        platt_clf.fit(X_tr[tr_mask], y[tr_mask])
        tr_platt_oof[val_mask] = platt_clf.predict_proba(X_tr[val_mask])[:, 1]

        fus_clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        fus_clf.fit(X_fusion[tr_mask], y[tr_mask])
        fusion_oof[val_mask] = fus_clf.predict_proba(X_fusion[val_mask])[:, 1]

    df["transformer_platt_oof_prob"] = tr_platt_oof
    df["meta_fusion_oof_prob"] = fusion_oof

    models_eval = {
        "frozen_gbdt_oof": _evaluate_model_column(df, "strict_gbdt_oof_score", calibrated=True, bootstrap_resamples=bootstrap_resamples),
        "temporal_transformer_raw": _evaluate_model_column(df, "temporal_transformer_score", calibrated=False, bootstrap_resamples=bootstrap_resamples),
        "temporal_transformer_platt_oof": _evaluate_model_column(df, "transformer_platt_oof_prob", calibrated=True, bootstrap_resamples=bootstrap_resamples),
        "meta_fusion_gbdt_plus_transformer_oof": _evaluate_model_column(df, "meta_fusion_oof_prob", calibrated=True, bootstrap_resamples=bootstrap_resamples),
    }

    # Segment-level breakdown: Account opening year vintage & Branch type
    years = pd.to_datetime(df["account_opening_date"], errors="coerce").dt.year
    df["opening_cohort"] = np.where(years.isna(), "UNKNOWN", np.where(years <= 2019, "<=2019", np.where(years <= 2022, "2020-2022", "2023+")))
    segment_eval: Dict[str, Dict[str, Any]] = {"opening_cohort": {}, "is_rural_branch": {}}
    for cohort, g in df.groupby("opening_cohort"):
        if len(g) >= 50 and g["label"].nunique() == 2:
            segment_eval["opening_cohort"][str(cohort)] = {
                "n_accounts": int(len(g)),
                "n_positives": int(g["label"].sum()),
                "gbdt_ap": round(float(average_precision_score(g["label"], g["strict_gbdt_oof_score"])), 6),
                "transformer_ap": round(float(average_precision_score(g["label"], g["temporal_transformer_score"])), 6),
                "fusion_ap": round(float(average_precision_score(g["label"], g["meta_fusion_oof_prob"])), 6),
            }
    for rural_val, g in df.groupby(df["is_rural_branch"].fillna("Unknown").astype(str)):
        if len(g) >= 50 and g["label"].nunique() == 2:
            segment_eval["is_rural_branch"][str(rural_val)] = {
                "n_accounts": int(len(g)),
                "n_positives": int(g["label"].sum()),
                "gbdt_ap": round(float(average_precision_score(g["label"], g["strict_gbdt_oof_score"])), 6),
                "transformer_ap": round(float(average_precision_score(g["label"], g["temporal_transformer_score"])), 6),
                "fusion_ap": round(float(average_precision_score(g["label"], g["meta_fusion_oof_prob"])), 6),
            }

    # False Positive / False Negative Agreement Analysis at 0.50
    gbdt_hit = df["strict_gbdt_oof_score"] >= 0.50
    fus_hit = df["meta_fusion_oof_prob"] >= 0.50
    is_pos = df["label"] == 1
    error_analysis = {
        "positives_caught_by_both": int((is_pos & gbdt_hit & fus_hit).sum()),
        "positives_caught_by_fusion_only": int((is_pos & ~gbdt_hit & fus_hit).sum()),
        "positives_caught_by_gbdt_only": int((is_pos & gbdt_hit & ~fus_hit).sum()),
        "positives_missed_by_both": int((is_pos & ~gbdt_hit & ~fus_hit).sum()),
        "negatives_fp_by_gbdt": int((~is_pos & gbdt_hit).sum()),
        "negatives_fp_by_fusion": int((~is_pos & fus_hit).sum()),
    }

    summary = {
        "benchmark_version": "evaluation_v2.0_strict_oof",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_accounts": int(len(df)),
        "cohort_positives": int(y.sum()),
        "prevalence": round(float(y.mean()), 6),
        "validation_disclaimer": (
            "Internal 5-fold customer-grouped CV only (96,091 labelled accounts; 343 customer bridges in canonical manifest). "
            "No untouched labelled holdout split exists in this dataset; 64,062 test_accounts remain unlabelled."
        ),
        "models": models_eval,
        "segment_analysis": segment_eval,
        "error_analysis": error_analysis,
    }

    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    df[
        [
            "account_id",
            "fold_id",
            "label",
            "strict_gbdt_oof_score",
            "temporal_transformer_score",
            "transformer_platt_oof_prob",
            "meta_fusion_oof_prob",
        ]
    ].to_parquet(out_dir / "oof_comparison_96091.parquet", index=False)
    return summary
