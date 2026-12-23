"""
src/ml/temporal/evaluation_protocol.py
Stage G & Stage H scientific evaluation protocol, strict out-of-fold alignment,
calibration diagnostics, and full five-fold OOF readiness gate for Phase 2C.

This module intentionally avoids importing PyTorch so it can execute in both
base Python (for frozen GBDT OOF scoring) and `.venv-phase2b`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece_equal_width(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> Dict[str, object]:
    """
    Compute Expected Calibration Error using n_bins uniform intervals across [0, 1].
    Caller must only interpret ECE/Brier as probabilistic error when predictions
    represent calibrated probabilities (never for raw uncalibrated logits/sigmoids).
    """
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    if len(y_arr) == 0:
        return {"ece": None, "n_bins": n_bins, "bins": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_meta: List[Dict[str, float]] = []
    n_total = float(len(y_arr))
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(p_arr[mask].mean())
        acc = float(y_arr[mask].mean())
        ece += (cnt / n_total) * abs(acc - conf)
        bins_meta.append(
            {
                "bin": i + 1,
                "lo": round(lo, 4),
                "hi": round(hi, 4),
                "count": cnt,
                "mean_score": round(conf, 6),
                "empirical_rate": round(acc, 6),
            }
        )
    return {"ece": float(ece), "n_bins": n_bins, "bins": bins_meta}


def align_predictions_by_account_id(
    reference_df: pd.DataFrame,
    pred_frames: Dict[str, Tuple[pd.DataFrame, str]],
) -> pd.DataFrame:
    """
    Join model predictions strictly on `account_id` (never positional row order).
    Enforces 1:1 account uniqueness and zero missing IDs across all comparators.
    """
    if "account_id" not in reference_df.columns or "is_mule" not in reference_df.columns:
        raise ValueError("reference_df must contain 'account_id' and 'is_mule'")
    if reference_df["account_id"].duplicated().any():
        raise ValueError("Duplicate account_id entries found in reference_df")

    merged = reference_df.copy()
    merged["account_id"] = merged["account_id"].astype(str)
    expected_ids = set(merged["account_id"].tolist())

    for model_name, (df_m, score_col) in pred_frames.items():
        if "account_id" not in df_m.columns or score_col not in df_m.columns:
            raise ValueError(f"{model_name} frame missing 'account_id' or '{score_col}'")
        sub = df_m[["account_id", score_col]].copy()
        sub["account_id"] = sub["account_id"].astype(str)
        if sub["account_id"].duplicated().any():
            raise ValueError(f"Duplicate account_id predictions emitted by {model_name}")
        missing = expected_ids - set(sub["account_id"].tolist())
        if missing:
            raise ValueError(f"{model_name} missing {len(missing)} validation account_ids")
        sub = sub.rename(columns={score_col: f"score_{model_name}"})
        merged = merged.merge(sub, on="account_id", how="inner")

    if len(merged) != len(reference_df):
        raise AssertionError("Aligned dataframe row count mismatch after account_id inner join")
    return merged


def evaluate_predictions_cohort(
    y_true: Sequence[int],
    y_score: Sequence[float],
    fold_ids: Optional[Sequence[int]] = None,
    operating_thresholds: Sequence[float] = (0.46, 0.50),
    is_calibrated_probability: bool = False,
) -> Dict[str, object]:
    """
    Compute per-fold and pooled OOF discrimination metrics plus explicitly gated
    calibration metrics across identical aligned accounts.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_score, dtype=np.float64)
    n_total = len(y_arr)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    prevalence = float(n_pos / max(n_total, 1))

    pooled_ap = float(average_precision_score(y_arr, p_arr)) if (n_pos > 0 and n_neg > 0) else None
    pooled_auc = float(roc_auc_score(y_arr, p_arr)) if (n_pos > 0 and n_neg > 0) else None

    op_points: Dict[str, Dict[str, float]] = {}
    for thr in operating_thresholds:
        y_hat = (p_arr >= thr).astype(np.int64)
        op_points[f"thr_{thr:.2f}"] = {
            "threshold": float(thr),
            "precision": float(precision_score(y_arr, y_hat, zero_division=0)),
            "recall": float(recall_score(y_arr, y_hat, zero_division=0)),
            "flagged_count": int(y_hat.sum()),
        }

    fold_metrics: Dict[int, Dict[str, Optional[float]]] = {}
    if fold_ids is not None:
        f_arr = np.asarray(fold_ids, dtype=np.int64)
        for fid in sorted(set(f_arr.tolist())):
            mask = f_arr == fid
            yf = y_arr[mask]
            pf = p_arr[mask]
            np_f = int((yf == 1).sum())
            nn_f = int((yf == 0).sum())
            fold_metrics[int(fid)] = {
                "n_accounts": int(mask.sum()),
                "n_positives": np_f,
                "prevalence": float(np_f / max(int(mask.sum()), 1)),
                "ap": float(average_precision_score(yf, pf)) if (np_f > 0 and nn_f > 0) else None,
                "roc_auc": float(roc_auc_score(yf, pf)) if (np_f > 0 and nn_f > 0) else None,
            }

    ap_vals = [v["ap"] for v in fold_metrics.values() if v["ap"] is not None]
    auc_vals = [v["roc_auc"] for v in fold_metrics.values() if v["roc_auc"] is not None]

    calibration_block: Dict[str, object]
    if is_calibrated_probability:
        ece_res = compute_ece_equal_width(y_arr, p_arr, n_bins=10)
        calibration_block = {
            "calibrated_interpretation_justified": True,
            "brier_score": float(brier_score_loss(y_arr, np.clip(p_arr, 0.0, 1.0))),
            "ece_10bin_equal_width": ece_res["ece"],
            "calibration_note": "Evaluated using 10 uniform equal-width bins across [0, 1].",
        }
    else:
        calibration_block = {
            "calibrated_interpretation_justified": False,
            "brier_score": None,
            "ece_10bin_equal_width": None,
            "calibration_note": "Brier and ECE withheld: uncalibrated research scores / rank signals only.",
        }

    return {
        "n_accounts": n_total,
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "prevalence": prevalence,
        "pooled_ap": pooled_ap,
        "pooled_roc_auc": pooled_auc,
        "mean_fold_ap": float(np.mean(ap_vals)) if ap_vals else None,
        "std_fold_ap": float(np.std(ap_vals, ddof=1)) if len(ap_vals) > 1 else None,
        "mean_fold_roc_auc": float(np.mean(auc_vals)) if auc_vals else None,
        "std_fold_roc_auc": float(np.std(auc_vals, ddof=1)) if len(auc_vals) > 1 else None,
        "fold_metrics": fold_metrics,
        "operating_points": op_points,
        "calibration": calibration_block,
        "validation_disclaimer": "Internal customer-grouped CV only; no untouched labelled holdout exists in this dataset.",
    }


def evaluate_stage_h_oof_gate(
    *,
    strict_gbdt_oof_verified: bool,
    zero_label_cutoff_leakage: bool,
    account_level_loss_verified: bool,
    zero_customer_fold_overlap: bool,
    checkpoint_reload_deterministic: bool,
    vram_mb: float,
    vram_budget_mb: float,
    transformer_val_ap: float,
    stat_baseline_val_ap: float,
    val_prevalence: float,
    ap_margin_over_stat_baseline: float = 0.0,
) -> Dict[str, object]:
    """
    Enforce Phase 2C Stage H gating criteria before launching full 5-fold OOF training.
    Requires both engineering integrity checks AND empirical evidence that the
    Transformer shows stable, meaningful learning exceeding the simple statistical baseline.
    """
    infra_checks = {
        "strict_gbdt_oof_verified": bool(strict_gbdt_oof_verified),
        "zero_label_cutoff_leakage": bool(zero_label_cutoff_leakage),
        "account_level_loss_verified": bool(account_level_loss_verified),
        "zero_customer_fold_overlap": bool(zero_customer_fold_overlap),
        "checkpoint_reload_deterministic": bool(checkpoint_reload_deterministic),
        "vram_sustainable": bool(vram_mb <= vram_budget_mb),
    }
    learning_checks = {
        "exceeds_prevalence_baseline": bool(transformer_val_ap > val_prevalence + 0.05),
        "exceeds_statistical_baseline": bool(
            transformer_val_ap >= stat_baseline_val_ap + ap_margin_over_stat_baseline
        ),
    }
    qualified = all(infra_checks.values()) and all(learning_checks.values())
    status = (
        "PHASE 2C COMPLETE — QUALIFIED FOR OOF"
        if qualified
        else "PHASE 2C COMPLETE — FURTHER MODEL DEVELOPMENT REQUIRED"
    )
    return {
        "qualified_for_full_oof": qualified,
        "gate_status": status,
        "infra_checks": infra_checks,
        "learning_checks": learning_checks,
        "transformer_val_ap": float(transformer_val_ap),
        "stat_baseline_val_ap": float(stat_baseline_val_ap),
        "val_prevalence": float(val_prevalence),
    }
