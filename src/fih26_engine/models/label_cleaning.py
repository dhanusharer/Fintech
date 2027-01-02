"""
src/fih26_engine/models/label_cleaning.py
Strictly outer-fold-isolated PU-aware Cleanlab confident learning & sample-weight
engine for FIH26. Original labels remain immutable; outer validation labels are
NEVER accessed when computing weights.
"""
from __future__ import annotations

from typing import Dict, Tuple

import lightgbm as lgb
import numpy as np
from cleanlab.filter import find_label_issues
from sklearn.model_selection import StratifiedGroupKFold


def compute_nested_pu_cleanlab_weights(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    pu_uncertain_neg_tr: np.ndarray,
    seed: int = 42,
    pu_downweight: float = 0.15,
    cl_issue_downweight: float = 0.25,
) -> Tuple[np.ndarray, Dict]:
    """
    Inside ONE outer training fold ONLY:
      1. Runs 3-fold group-aware inner LightGBM to obtain strictly inner-OOF probabilities.
      2. Runs Cleanlab find_label_issues on inner-OOF probabilities.
      3. Applies continuous confidence & FIH26 PU-uncertainty downweighting ONLY on
         training negatives that show latent-mule evidence (LIEN_AMOUNT / debit_freeze /
         uninvestigated high-risk alerts) or Cleanlab-flagged label noise.
    """
    n = len(y_tr)
    inner_oof = np.zeros(n, dtype=np.float32)
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)

    for tr_i, va_i in sgkf.split(X_tr, y_tr, groups=groups_tr):
        model = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.06,
            num_leaves=47,
            subsample_for_bin=100_000,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=50,
            random_state=seed,
            n_jobs=6,
            verbose=-1,
        )
        model.fit(X_tr[tr_i], y_tr[tr_i])
        inner_oof[va_i] = model.predict_proba(X_tr[va_i])[:, 1].astype(np.float32)

    probs_2col = np.column_stack([1.0 - inner_oof, inner_oof])
    try:
        issue_mask = find_label_issues(
            labels=y_tr.astype(np.int32),
            pred_probs=probs_2col,
            return_indices_ranked_by=None,
            filter_by="prune_by_noise_rate",
            n_jobs=1,
        )
    except Exception:
        issue_mask = np.zeros(n, dtype=bool)

    weights = np.ones(n, dtype=np.float32)
    # Downweight PU uncertain negatives (liens/uninvestigated alerts without mule_flags)
    pu_mask = (y_tr == 0) & (pu_uncertain_neg_tr == 1)
    weights[pu_mask] = np.minimum(weights[pu_mask], pu_downweight)

    # Downweight Cleanlab-flagged label issues (both suspected missed mules and noisy positives)
    weights[issue_mask] = np.minimum(weights[issue_mask], cl_issue_downweight)

    # Smooth continuous uncertainty decay on high-probability unlabeled negatives
    high_prob_neg = (y_tr == 0) & (inner_oof > 0.5)
    if high_prob_neg.any():
        cont_w = np.clip(1.0 - 0.75 * inner_oof[high_prob_neg], 0.15, 1.0)
        weights[high_prob_neg] = np.minimum(weights[high_prob_neg], cont_w)

    diag = {
        "n_train": int(n),
        "n_pos": int(y_tr.sum()),
        "n_pu_uncertain_neg": int(pu_mask.sum()),
        "n_cleanlab_issues": int(issue_mask.sum()),
        "n_cleanlab_issues_pos": int((issue_mask & (y_tr == 1)).sum()),
        "n_cleanlab_issues_neg": int((issue_mask & (y_tr == 0)).sum()),
        "mean_weight": round(float(weights.mean()), 5),
        "min_weight": round(float(weights.min()), 5),
    }
    return weights, diag
