"""
src/research_engine/protocol_b_r4/calibration_suite.py
Out-of-sample probability calibration methods strictly fit on inner-OOF scores inside `tr_m`
so zero validation (`va_m` or `iva`) rows overlap calibration fitting rows:
  - Temperature Scaling (single scalar temperature T > 0 optimizing NLL on logit(p))
  - Platt Scaling (L2 LogisticRegression on logit(p))
  - Beta Calibration (sigmoid(a * log(p) + b * log(1 - p) + c) with non-negative slopes option)
  - Isotonic Regression (out_of_bounds="clip")
Also provides strictly out-of-sample inner-OOF generators for R2 threshold selection.
"""
from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src.research_engine.config import RANDOM_SEED

PROB_CLIP_EPS = 1e-6


def clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(clip_probs(p))


class TemperatureCalibrator:
    """Single-parameter temperature scaling minimizing out-of-fold binary log-loss."""

    def __init__(self, *, fit_intercept: bool = False) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.temperature: float = 1.0
        self.bias: float = 0.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "TemperatureCalibrator":
        z = to_logit(probs)
        y_arr = np.asarray(y, dtype=np.float64)

        def _nll(params: np.ndarray) -> float:
            log_t = float(params[0])
            t = float(np.exp(np.clip(log_t, -3.0, 3.0)))
            b = float(params[1]) if self.fit_intercept else 0.0
            scaled = z / t + b
            # Numerically stable softplus binary NLL: log(1 + exp(s)) - y * s
            loss = np.logaddexp(0.0, scaled) - y_arr * scaled
            reg = 1e-4 * (log_t ** 2 + b ** 2)
            return float(np.mean(loss) + reg)

        x0 = np.array([0.0, 0.0], dtype=np.float64) if self.fit_intercept else np.array([0.0], dtype=np.float64)
        res = minimize(_nll, x0=x0, method="L-BFGS-B")
        self.temperature = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
        self.bias = float(res.x[1]) if self.fit_intercept else 0.0
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        z = to_logit(probs)
        return expit(z / self.temperature + self.bias).astype(np.float64)


class PlattCalibrator:
    """Standard Platt logistic calibration on clipped logit(p)."""

    def __init__(self, c_reg: float = 1.0) -> None:
        self.model = LogisticRegression(C=float(c_reg), max_iter=400)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.model.fit(to_logit(probs).reshape(-1, 1), np.asarray(y, dtype=np.int32))
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(to_logit(probs).reshape(-1, 1))[:, 1].astype(np.float64)


class BetaCalibrator:
    """
    Beta Calibration (Kull et al. 2017): P(y=1|s) = sigmoid(a*log(s) - b*log(1-s) + c), a >= 0, b >= 0.
    Handles asymmetric upper/lower score skew better than symmetric Platt/Temperature scaling.
    """

    def __init__(self, c_reg: float = 1e-3) -> None:
        self.c_reg = float(c_reg)
        self.a: float = 1.0
        self.b: float = 1.0
        self.c: float = 0.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "BetaCalibrator":
        p = clip_probs(probs)
        x1 = np.log(p)
        x2 = -np.log(1.0 - p)
        y_arr = np.asarray(y, dtype=np.float64)

        def _nll(params: np.ndarray) -> float:
            a, b, c = float(params[0]), float(params[1]), float(params[2])
            s = a * x1 + b * x2 + c
            loss = np.logaddexp(0.0, s) - y_arr * s
            reg = self.c_reg * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + 0.1 * c ** 2)
            return float(np.mean(loss) + reg)

        res = minimize(
            _nll,
            x0=np.array([1.0, 1.0, 0.0], dtype=np.float64),
            bounds=[(1e-4, 25.0), (1e-4, 25.0), (-20.0, 20.0)],
            method="L-BFGS-B",
        )
        self.a, self.b, self.c = float(res.x[0]), float(res.x[1]), float(res.x[2])
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        p = clip_probs(probs)
        s = self.a * np.log(p) - self.b * np.log(1.0 - p) + self.c
        return expit(s).astype(np.float64)


def fit_apply_calibrator(method: str, in_oof_tr: np.ndarray, y_tr: np.ndarray, p_va: np.ndarray) -> Tuple[np.ndarray, object]:
    """Fit specified calibrator strictly on `(in_oof_tr, y_tr)` and score untouched `p_va`."""
    m = method.lower()
    if m == "platt":
        cal = PlattCalibrator(c_reg=1.0).fit(in_oof_tr, y_tr)
        return cal.predict_proba(p_va), cal
    if m == "isotonic":
        cal = IsotonicRegression(out_of_bounds="clip").fit(clip_probs(in_oof_tr), np.asarray(y_tr, dtype=np.int32))
        return cal.transform(clip_probs(p_va)).astype(np.float64), cal
    if m == "temperature":
        cal = TemperatureCalibrator(fit_intercept=False).fit(in_oof_tr, y_tr)
        return cal.predict_proba(p_va), cal
    if m == "temperature_shift":
        cal = TemperatureCalibrator(fit_intercept=True).fit(in_oof_tr, y_tr)
        return cal.predict_proba(p_va), cal
    if m == "beta":
        cal = BetaCalibrator(c_reg=1e-3).fit(in_oof_tr, y_tr)
        return cal.predict_proba(p_va), cal
    raise ValueError(f"Unknown calibration method: {method}")


def compute_inner_oof_calibrated(
    method: str,
    in_oof_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    *,
    inner_splits: Sequence[Tuple[np.ndarray, np.ndarray]] | None = None,
    n_splits: int = 4,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """
    Strictly out-of-sample calibration inside `tr_m`: fits calibrator on `itr` and scores `iva`
    across customer-grouped splits so threshold optimization never uses in-sample calibrated scores.
    """
    if inner_splits is None:
        pos_g = len(set(groups_tr[y_tr == 1]))
        neg_g = len(set(groups_tr[y_tr == 0]))
        k = max(2, min(n_splits, pos_g, neg_g))
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        inner_splits = list(cv.split(np.zeros(len(y_tr)), y_tr, groups=groups_tr))

    out = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in inner_splits:
        pred_iva, _ = fit_apply_calibrator(method, in_oof_tr[itr], y_tr[itr], in_oof_tr[iva])
        out[iva] = pred_iva
    return out
