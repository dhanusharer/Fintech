"""
src/ml/temporal/time_encoding.py
Reproducible temporal feature computation and deterministic log-Fourier time basis
for chronological banking event sequences.

All elapsed-time and cross-direction timing calculations obey verified Phase 1 semantics:
- Negative reversals/adjustments and ambiguous directions NEVER update inflow/outflow timers.
- Identical timestamps produce zero inter-event elapsed delta cleanly distinguished via `is_first_event`.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.ml.motifs.contracts import NegativePostingClass

CLIP_DELTA_HOURS_MAX = 2160.0  # 90 days in hours (matches dormant-activity policy horizon)
DEFAULT_FOURIER_PERIODS_SEC: Tuple[float, ...] = (
    60.0,            # 1 minute
    600.0,           # 10 minutes
    3600.0,          # 1 hour
    21600.0,         # 6 hours
    86400.0,         # 1 day
    604800.0,        # 7 days
    2592000.0,       # 30 days
    15552000.0,      # 180 days
)


def compute_temporal_arrays(
    ts_utc: pd.Series,
    flow_classes: List[str],
    window_start_sec: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute deterministic temporal vectors for a chronologically sorted event sequence.

    Args:
        ts_utc: Sorted UTC timestamp Series (tz-aware UTC or datetime64[ns, UTC]).
        flow_classes: List of NegativePostingClass string values aligned to `ts_utc`.
        window_start_sec: Optional Unix-epoch seconds anchor for `elapsed_since_window_start_log1p`.
            Defaults to the first event timestamp when sequence is non-empty.

    Returns:
        Dictionary of 1D NumPy arrays (float32 / int64) keyed by canonical schema names.
    """
    n = len(ts_utc)
    if len(flow_classes) != n:
        raise ValueError(
            f"ts_utc length ({n}) does not match flow_classes length ({len(flow_classes)})"
        )

    if n == 0:
        return {
            "ts_ns": np.zeros(0, dtype=np.int64),
            "ts_sec": np.zeros(0, dtype=np.float64),
            "dt_prev_sec": np.zeros(0, dtype=np.float64),
            "delta_t_log1p_sec": np.zeros(0, dtype=np.float32),
            "delta_t_hours_clipped": np.zeros(0, dtype=np.float32),
            "is_first_event": np.zeros(0, dtype=np.float32),
            "hour_sin": np.zeros(0, dtype=np.float32),
            "hour_cos": np.zeros(0, dtype=np.float32),
            "dow_sin": np.zeros(0, dtype=np.float32),
            "dow_cos": np.zeros(0, dtype=np.float32),
            "is_weekend": np.zeros(0, dtype=np.float32),
            "delta_since_last_inflow_log1p": np.zeros(0, dtype=np.float32),
            "has_prior_inflow": np.zeros(0, dtype=np.float32),
            "delta_since_last_outflow_log1p": np.zeros(0, dtype=np.float32),
            "has_prior_outflow": np.zeros(0, dtype=np.float32),
            "elapsed_since_window_start_log1p": np.zeros(0, dtype=np.float32),
        }

    ts_parsed = pd.to_datetime(ts_utc, utc=True)
    ts_ns = ts_parsed.astype("int64").to_numpy(dtype=np.int64)
    if np.any(np.diff(ts_ns) < 0):
        raise ValueError("ts_utc must be sorted non-decreasingly prior to time encoding.")

    ts_sec = ts_ns.astype(np.float64) / 1e9
    anchor_sec = float(ts_sec[0]) if window_start_sec is None else float(window_start_sec)

    dt_prev_sec = np.zeros(n, dtype=np.float64)
    if n > 1:
        dt_prev_sec[1:] = np.maximum(0.0, np.diff(ts_sec))

    delta_t_log1p_sec = np.log1p(dt_prev_sec).astype(np.float32)
    delta_t_hours_clipped = np.minimum(
        dt_prev_sec / 3600.0, CLIP_DELTA_HOURS_MAX
    ).astype(np.float32)

    is_first = np.zeros(n, dtype=np.float32)
    is_first[0] = 1.0

    # Calendar & cyclic encodings (UTC)
    hours = (
        ts_parsed.dt.hour.to_numpy(dtype=np.float64)
        + ts_parsed.dt.minute.to_numpy(dtype=np.float64) / 60.0
        + ts_parsed.dt.second.to_numpy(dtype=np.float64) / 3600.0
    )
    hour_angle = 2.0 * np.pi * (hours / 24.0)
    hour_sin = np.sin(hour_angle).astype(np.float32)
    hour_cos = np.cos(hour_angle).astype(np.float32)

    dow = ts_parsed.dt.dayofweek.to_numpy(dtype=np.float64)
    dow_angle = 2.0 * np.pi * (dow / 7.0)
    dow_sin = np.sin(dow_angle).astype(np.float32)
    dow_cos = np.cos(dow_angle).astype(np.float32)
    is_weekend = (dow >= 5.0).astype(np.float32)

    # Semantically supported time-between-inflow-and-outflow tracking.
    # Only strictly POSITIVE_INFLOW and POSITIVE_OUTFLOW events advance the timers;
    # negative reversals and ambiguous rows never masquerade as directional transfers.
    dt_inflow_log1p = np.zeros(n, dtype=np.float32)
    has_prior_inflow = np.zeros(n, dtype=np.float32)
    dt_outflow_log1p = np.zeros(n, dtype=np.float32)
    has_prior_outflow = np.zeros(n, dtype=np.float32)

    last_inflow_sec: Optional[float] = None
    last_outflow_sec: Optional[float] = None
    inflow_tag = NegativePostingClass.POSITIVE_INFLOW.value
    outflow_tag = NegativePostingClass.POSITIVE_OUTFLOW.value

    for i in range(n):
        t_i = float(ts_sec[i])
        if last_inflow_sec is not None:
            has_prior_inflow[i] = 1.0
            dt_inflow_log1p[i] = np.float32(np.log1p(max(0.0, t_i - last_inflow_sec)))
        if last_outflow_sec is not None:
            has_prior_outflow[i] = 1.0
            dt_outflow_log1p[i] = np.float32(np.log1p(max(0.0, t_i - last_outflow_sec)))

        fc = flow_classes[i]
        if fc == inflow_tag:
            last_inflow_sec = t_i
        elif fc == outflow_tag:
            last_outflow_sec = t_i

    elapsed_window = np.log1p(np.maximum(0.0, ts_sec - anchor_sec)).astype(np.float32)

    return {
        "ts_ns": ts_ns,
        "ts_sec": ts_sec,
        "dt_prev_sec": dt_prev_sec,
        "delta_t_log1p_sec": delta_t_log1p_sec,
        "delta_t_hours_clipped": delta_t_hours_clipped,
        "is_first_event": is_first,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "is_weekend": is_weekend,
        "delta_since_last_inflow_log1p": dt_inflow_log1p,
        "has_prior_inflow": has_prior_inflow,
        "delta_since_last_outflow_log1p": dt_outflow_log1p,
        "has_prior_outflow": has_prior_outflow,
        "elapsed_since_window_start_log1p": elapsed_window,
    }


def compute_log_fourier_time_basis(
    delta_t_sec: np.ndarray,
    periods_sec: Tuple[float, ...] = DEFAULT_FOURIER_PERIODS_SEC,
) -> np.ndarray:
    """
    Compute deterministic multi-scale Fourier sin/cos encoding over elapsed time intervals.
    Produces shape (len(delta_t_sec), 2 * len(periods_sec)) in float32.

    Designed to evaluate temporal resolution offline before Phase 2B introduces
    learnable Time2Vec projections: Time2Vec(t) = [w_0 * t + phi_0, sin(w_k * t + phi_k)].
    """
    arr = np.asarray(delta_t_sec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("delta_t_sec must be a 1D array")
    n = len(arr)
    m = len(periods_sec)
    if n == 0 or m == 0:
        return np.zeros((n, 2 * m), dtype=np.float32)

    periods = np.asarray(periods_sec, dtype=np.float64)
    if np.any(periods <= 0.0):
        raise ValueError("All Fourier periods must be strictly positive")

    omegas = (2.0 * np.pi) / periods  # shape (m,)
    phases = np.outer(np.maximum(0.0, arr), omegas)  # shape (n, m)
    out = np.empty((n, 2 * m), dtype=np.float32)
    out[:, 0::2] = np.sin(phases).astype(np.float32)
    out[:, 1::2] = np.cos(phases).astype(np.float32)
    return out


def describe_phase2b_time2vec_spec(fourier_num_bands: int = len(DEFAULT_FOURIER_PERIODS_SEC)) -> Dict[str, object]:
    """Document the Phase 2B learnable Time2Vec parameterization grounded in Phase 2A telemetry."""
    return {
        "encoding_name": "Time2Vec + MultiScaleLogFourier",
        "linear_term": "w_0 * log1p(dt_sec) + b_0 (captures monotonic inter-event spacing)",
        "periodic_terms": f"{fourier_num_bands} learnable sin(w_k * dt_sec + phi_k) bands initialized at periods={list(DEFAULT_FOURIER_PERIODS_SEC)}",
        "total_time_dim": 1 + 2 * fourier_num_bands,
        "padding_rule": "Zero-masked by key_padding_mask == False for padded steps.",
    }
