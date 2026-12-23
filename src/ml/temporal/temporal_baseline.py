"""
src/ml/temporal/temporal_baseline.py
Simple, fold-safe Temporal Statistical Baseline built exclusively from Phase 2A
pre-cutoff event sequences (zero labels, zero freeze fields, zero post-cutoff leakage).
Used as the clean comparator alongside the frozen v7_GBDT_Ensemble benchmark.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.ml.motifs.contracts import NegativePostingClass
from src.ml.temporal.sequence_dataset import AccountEventSequence
from src.ml.temporal.sequence_windowing import estimate_chunk_count


BASELINE_FEATURE_NAMES: Tuple[str, ...] = (
    "log1p_events_count",
    "observed_span_days",
    "events_per_day",
    "inflow_ratio",
    "outflow_ratio",
    "negative_posting_ratio",
    "ambiguous_direction_ratio",
    "missing_cp_ratio",
    "system_cp_ratio",
    "internal_cp_ratio",
    "external_cp_ratio",
    "mean_log1p_abs_amount",
    "std_log1p_abs_amount",
    "p95_log1p_abs_amount",
    "max_log1p_abs_amount",
    "mean_delta_t_log1p",
    "std_delta_t_log1p",
    "p10_delta_t_log1p",
    "median_delta_t_log1p",
    "weekend_ratio",
    "rapid_in_out_1h_ratio",
    "rapid_in_out_24h_ratio",
    "unique_channel_count",
    "unique_mcc_count",
    "enrichment_coverage_ratio",
    "left_censored_flag",
    "log1p_estimated_chunks",
)


def extract_statistical_baseline_vector(seq: AccountEventSequence) -> np.ndarray:
    """Extract fixed-size deterministic summary vector from one AccountEventSequence."""
    df = seq.event_df
    cov = seq.coverage
    n = len(df)
    if n == 0:
        vec = np.zeros(len(BASELINE_FEATURE_NAMES), dtype=np.float32)
        vec[-2] = 1.0 if cov.left_censored else 0.0
        return vec

    fc = df["flow_class"].astype(str)
    inflow_mask = (fc == NegativePostingClass.POSITIVE_INFLOW.value).to_numpy()
    outflow_mask = (fc == NegativePostingClass.POSITIVE_OUTFLOW.value).to_numpy()
    neg_mask = (fc == NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value).to_numpy()
    ambig_mask = (fc == NegativePostingClass.AMBIGUOUS_DIRECTION.value).to_numpy()

    cp_type = df["counterparty_type"].astype(str)
    miss_cp = (cp_type == "MISSING").to_numpy()
    sys_cp = (cp_type == "SYSTEM").to_numpy()
    int_cp = (cp_type == "INTERNAL_ACCOUNT").to_numpy()
    ext_cp = (cp_type == "EXTERNAL_COUNTERPARTY").to_numpy()

    amt = df["log1p_abs_amount"].to_numpy(dtype=np.float64)
    dt = df["delta_t_log1p_sec"].to_numpy(dtype=np.float64)
    wknd = df["is_weekend"].to_numpy(dtype=np.float64)

    has_prior_in = df["has_prior_inflow"].to_numpy(dtype=np.float64) > 0.5
    dt_in = df["delta_since_last_inflow_log1p"].to_numpy(dtype=np.float64)
    rapid_1h = np.mean(outflow_mask & has_prior_in & (dt_in <= np.log1p(3600.0)))
    rapid_24h = np.mean(outflow_mask & has_prior_in & (dt_in <= np.log1p(86400.0)))

    span_d = float(max(cov.observed_span_days, 1))
    enr_cov = (
        float(df["enrichment_row_available"].mean())
        if "enrichment_row_available" in df.columns
        else 0.0
    )

    return np.asarray(
        [
            float(np.log1p(n)),
            float(cov.observed_span_days),
            float(n / span_d),
            float(np.mean(inflow_mask)),
            float(np.mean(outflow_mask)),
            float(np.mean(neg_mask)),
            float(np.mean(ambig_mask)),
            float(np.mean(miss_cp)),
            float(np.mean(sys_cp)),
            float(np.mean(int_cp)),
            float(np.mean(ext_cp)),
            float(np.mean(amt)),
            float(np.std(amt)),
            float(np.percentile(amt, 95)),
            float(np.max(amt)),
            float(np.mean(dt)),
            float(np.std(dt)),
            float(np.percentile(dt, 10)),
            float(np.median(dt)),
            float(np.mean(wknd)),
            float(rapid_1h),
            float(rapid_24h),
            float(df["channel"].nunique()),
            float(df["mcc_code"].nunique()),
            enr_cov,
            1.0 if cov.left_censored else 0.0,
            float(np.log1p(estimate_chunk_count(n))),
        ],
        dtype=np.float32,
    )


class TemporalStatisticalBaseline:
    """Fold-safe logistic regression over pre-cutoff sequence summary statistics."""

    def __init__(self, random_state: int = 42, c_reg: float = 1.0):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
        self.fitted: bool = False

    def fit(
        self,
        train_sequences: Sequence[AccountEventSequence],
        y_train: Sequence[int],
    ) -> "TemporalStatisticalBaseline":
        X = np.stack([extract_statistical_baseline_vector(s) for s in train_sequences], axis=0)
        y = np.asarray(y_train, dtype=np.int64)
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y)
        self.fitted = True
        return self

    def predict_proba(self, sequences: Sequence[AccountEventSequence]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TemporalStatisticalBaseline must be fitted before predict_proba.")
        if not sequences:
            return np.zeros(0, dtype=np.float32)
        X = np.stack([extract_statistical_baseline_vector(s) for s in sequences], axis=0)
        X_scaled = self.scaler.transform(X)
        return self.clf.predict_proba(X_scaled)[:, 1].astype(np.float32)
