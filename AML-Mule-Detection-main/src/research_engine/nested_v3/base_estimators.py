"""
src/research_engine/nested_v3/base_estimators.py
Leakage-free base estimator trainers with STRICT elimination of outer-fold early stopping.
For LightGBM, XGBoost, and CatBoost:
  1. Carve an inner customer-grouped validation slice strictly inside `tr` (`StratifiedGroupKFold`).
  2. Select `best_iteration` solely on that inner validation slice.
  3. Refit on 100% of `tr` using `fixed n_estimators = max(30, round(best_iter * 1.1))` (no eval_set on outer va!).
  4. Predict untouched `X_va`.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
import xgboost as xgb

from src.research_engine.config import RANDOM_SEED


def _inner_es_split(y_tr: np.ndarray, groups_tr: np.ndarray, seed: int = RANDOM_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic customer-grouped early-stopping split strictly inside `tr` (~16.7% val)."""
    pos_groups = len(set(groups_tr[y_tr == 1]))
    neg_groups = len(set(groups_tr[y_tr == 0]))
    n_splits = max(2, min(6, pos_groups, neg_groups))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    itr, iva = next(cv.split(np.zeros(len(y_tr)), y_tr, groups=groups_tr))
    return itr, iva


def fit_predict_lgb_nested(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    sample_weight_tr: np.ndarray | None = None,
    params: Dict[str, Any] | None = None,
    max_estimators: int = 400,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    itr, iva = _inner_es_split(y_tr, groups_tr, seed=seed)
    scale_pos = float((y_tr == 0).sum()) / max(int((y_tr == 1).sum()), 1)
    p: Dict[str, Any] = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 20,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "n_estimators": max_estimators,
        "random_state": seed,
        "n_jobs": 4,
        "verbose": -1,
    }
    if params:
        p.update(params)
    if sample_weight_tr is None:
        p.setdefault("scale_pos_weight", min(scale_pos, 10.0))

    sw_itr = sample_weight_tr[itr] if sample_weight_tr is not None else None
    probe = lgb.LGBMClassifier(**p)
    probe.fit(
        X_tr[itr],
        y_tr[itr],
        sample_weight=sw_itr,
        eval_set=[(X_tr[iva], y_tr[iva])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_iter = int(getattr(probe, "best_iteration_", 0) or max_estimators)
    chosen_n = max(40, min(max_estimators, int(round(best_iter * 1.1))))

    p_refit = {**p, "n_estimators": chosen_n}
    final_m = lgb.LGBMClassifier(**p_refit)
    final_m.fit(X_tr, y_tr, sample_weight=sample_weight_tr)
    va_prob = final_m.predict_proba(X_va)[:, 1].astype(np.float64)
    return va_prob, final_m, chosen_n


def fit_predict_xgb_nested(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    max_estimators: int = 300,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    itr, iva = _inner_es_split(y_tr, groups_tr, seed=seed)
    spw = min(float((y_tr == 0).sum()) / max(int((y_tr == 1).sum()), 1), 10.0)
    common = dict(
        max_depth=6,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.7,
        tree_method="hist",
        eval_metric="aucpr",
        scale_pos_weight=spw,
        random_state=seed,
        n_jobs=4,
    )
    probe = xgb.XGBClassifier(**common, n_estimators=max_estimators, early_stopping_rounds=40)
    probe.fit(X_tr[itr], y_tr[itr], eval_set=[(X_tr[iva], y_tr[iva])], verbose=False)
    best_iter = int(getattr(probe, "best_iteration", max_estimators - 1)) + 1
    chosen_n = max(40, min(max_estimators, int(round(best_iter * 1.1))))

    final_m = xgb.XGBClassifier(**common, n_estimators=chosen_n)
    final_m.fit(X_tr, y_tr, verbose=False)
    va_prob = final_m.predict_proba(X_va)[:, 1].astype(np.float64)
    return va_prob, final_m, chosen_n


def fit_predict_cb_nested(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    max_iterations: int = 400,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    itr, iva = _inner_es_split(y_tr, groups_tr, seed=seed)
    spw = min(float((y_tr == 0).sum()) / max(int((y_tr == 1).sum()), 1), 10.0)
    common = dict(
        learning_rate=0.05,
        depth=6,
        eval_metric="PRAUC",
        scale_pos_weight=spw,
        random_seed=seed,
        thread_count=4,
        verbose=0,
    )
    probe = CatBoostClassifier(**common, iterations=max_iterations)
    probe.fit(X_tr[itr], y_tr[itr], eval_set=(X_tr[iva], y_tr[iva]), early_stopping_rounds=40, verbose=False)
    best_iter = int(probe.get_best_iteration() or (max_iterations - 1)) + 1
    chosen_n = max(40, min(max_iterations, int(round(best_iter * 1.1))))

    final_m = CatBoostClassifier(**common, iterations=chosen_n)
    final_m.fit(X_tr, y_tr, verbose=False)
    va_prob = final_m.predict_proba(X_va)[:, 1].astype(np.float64)
    return va_prob, final_m, chosen_n


def fit_predict_et_nested(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    m = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_va)[:, 1].astype(np.float64), m, 150


def fit_predict_mlp_nested(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    """Strictly fold-local clipped/scaled MLP challenger with fixed early stopping=False regularization."""
    q05 = np.percentile(X_tr, 5, axis=0)
    q95 = np.percentile(X_tr, 95, axis=0)
    X_tr_c = np.clip(X_tr, q05, q95)
    X_va_c = np.clip(X_va, q05, q95)
    scl = RobustScaler(quantile_range=(5.0, 95.0))
    X_tr_s = np.clip(scl.fit_transform(X_tr_c), -10.0, 10.0)
    X_va_s = np.clip(scl.transform(X_va_c), -10.0, 10.0)
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=1e-2,
        batch_size=min(512, max(32, len(X_tr_s) // 4)),
        learning_rate_init=1e-3,
        max_iter=35,
        early_stopping=False,
        random_state=seed,
    )
    mlp.fit(X_tr_s, y_tr)
    return mlp.predict_proba(X_va_s)[:, 1].astype(np.float64), (q05, q95, scl, mlp), int(mlp.n_iter_)
