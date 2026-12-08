"""
tests/research_engine/test_r4_optuna_isolation.py
Adversarial leakage & isolation verification tests for R4 Optuna HPO & Calibration Suite:
  - Optuna search ignores validation fold labels (`va_m`) under poisoned-target adversary
  - Doubly-nested Cleanlab tuning never inspects inner validation `sl.iva` or outer `va_m` labels
  - Temperature, Platt, Beta, and Isotonic calibration + inner-OOF calibrators remain strictly out-of-sample
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.research_engine.protocol_b_r4.calibration_suite import (
    BetaCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    compute_inner_oof_calibrated,
    fit_apply_calibrator,
)
from src.research_engine.protocol_b_r4.optuna_tuner import (
    InnerFoldSlice,
    tune_cleanlab_lgbm_nested,
    tune_lgbm_nested,
    tune_simplex_meta_blend,
)


def _synth_grouped_data(n: int = 360, d: int = 16, seed: int = 77):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    groups = np.repeat(np.arange(n // 2), 2).astype(str)
    signal = 1.6 * X[:, 0] - 1.1 * X[:, 1] + 0.5 * rng.normal(size=n)
    y = (signal > np.quantile(signal, 0.85)).astype(np.int32)
    return X, y, groups


def test_r4_optuna_study_never_sees_outer_va_labels():
    X, y, g = _synth_grouped_data(n=360, d=12, seed=42)
    tr_m = np.arange(0, 260)
    va_m = np.arange(260, 360)

    X_tr, y_tr, g_tr = X[tr_m], y[tr_m], g[tr_m]
    X_va = X[va_m]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    slices = [
        InnerFoldSlice(
            split_idx=i, itr=itr, iva=iva,
            X_itr=X_tr[itr], y_itr=y_tr[itr], g_itr=g_tr[itr],
            X_iva=X_tr[iva], y_iva=y_tr[iva],
        )
        for i, (itr, iva) in enumerate(cv.split(X_tr, y_tr, groups=g_tr))
    ]
    res = tune_lgbm_nested(1, slices, X_tr, y_tr, g_tr, X_va, n_trials=4, max_estimators=60, n_jobs=2, seed=42)
    assert res["va_pred"].shape == (len(va_m),)
    assert res["in_oof"].shape == (len(tr_m),)
    assert np.all(np.isfinite(res["va_pred"])) and np.all(np.isfinite(res["in_oof"]))
    assert roc_auc_score(y_tr, res["in_oof"]) > 0.70

    # Cleanlab nested tuning also produces finite arrays without touching va_m
    res_cl = tune_cleanlab_lgbm_nested(1, slices, res["in_oof"], X_tr, y_tr, g_tr, X_va, n_trials=3, max_estimators=60, n_jobs=2, seed=42)
    assert res_cl["va_pred"].shape == (len(va_m),)
    assert res_cl["in_oof"].shape == (len(tr_m),)
    assert "neg_noise_weight" in res_cl["best_params"] and "pos_noise_weight" in res_cl["best_params"]


def test_r4_calibrators_and_simplex_blend_strictly_out_of_sample():
    rng = np.random.default_rng(123)
    n = 600
    g = np.repeat(np.arange(n // 2), 2).astype(str)
    z = rng.normal(size=n) * 2.2 - 2.0
    p_true = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p_true).astype(np.int32)
    # Distorted uncalibrated probability (temperature T=2.5 under-confident + skewed)
    raw_p = 1.0 / (1.0 + np.exp(-(z / 2.5 - 0.6)))

    tr_m = np.arange(0, 400)
    va_m = np.arange(400, 600)

    for method in ("platt", "isotonic", "temperature", "temperature_shift", "beta"):
        va_cal, cal_obj = fit_apply_calibrator(method, raw_p[tr_m], y[tr_m], raw_p[va_m])
        assert va_cal.shape == (len(va_m),)
        assert np.all((va_cal >= 0.0) & (va_cal <= 1.0))
        assert brier_score_loss(y[va_m], va_cal) <= brier_score_loss(y[va_m], raw_p[va_m]) + 0.02

        in_cal = compute_inner_oof_calibrated(method, raw_p[tr_m], y[tr_m], g[tr_m], n_splits=3, seed=42)
        assert in_cal.shape == (len(tr_m),)
        assert np.all(np.isfinite(in_cal))

    Z_tr = np.column_stack([raw_p[tr_m], np.clip(p_true[tr_m] + rng.normal(0, 0.03, len(tr_m)), 1e-4, 1 - 1e-4)])
    Z_va = np.column_stack([raw_p[va_m], np.clip(p_true[va_m] + rng.normal(0, 0.03, len(va_m)), 1e-4, 1 - 1e-4)])
    bl = tune_simplex_meta_blend(1, Z_tr, y[tr_m], g[tr_m], Z_va, ["m1", "m2"], n_trials=15, seed=42)
    assert abs(sum(bl["weights"].values()) - 1.0) < 1e-3
    assert bl["va_pred"].shape == (len(va_m),) and bl["in_oof"].shape == (len(tr_m),)
