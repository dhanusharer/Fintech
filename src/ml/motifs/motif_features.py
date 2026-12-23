"""
src/ml/motifs/motif_features.py
Additive, separately versioned summary feature extractor for temporal motifs.
Never writes to or modifies the frozen 128-feature matrix or models/feature_cols.pkl.
"""
from typing import Any, Dict, Optional

from src.ml.motifs.contracts import (
    AccountMotifAnalysisResult,
    DetectionStatus,
    MotifType,
)


MOTIF_FEATURE_VERSION = "motif_v1.0"


def extract_motif_summary_features(result: AccountMotifAnalysisResult) -> Dict[str, Any]:
    """
    Convert an AccountMotifAnalysisResult into an additive feature dictionary.
    Distinguishes UNSUPPORTED / INSUFFICIENT_HISTORY (None) from 0 observed detections.
    """
    eval_by_type = {ev.motif_type: ev for ev in result.rule_evaluations}

    def _count_or_none(mtype: MotifType) -> Optional[int]:
        ev = eval_by_type.get(mtype)
        if ev is None:
            return None
        if ev.detection_status in {
            DetectionStatus.UNSUPPORTED,
            DetectionStatus.INSUFFICIENT_HISTORY,
            DetectionStatus.DISABLED,
        }:
            return None
        return int(ev.candidate_count)

    return {
        "account_id": result.account_id,
        "motif_feature_version": MOTIF_FEATURE_VERSION,
        "observation_cutoff": result.observation_cutoff,
        "m_direction_verified": int(result.direction_semantics_verified),
        "m_observed_span_days": result.history_coverage.observed_span_days,
        "m_valid_events": result.history_coverage.valid_events_retained,
        "m_negative_postings_isolated": result.history_coverage.negative_postings_isolated,
        "m_left_censored": int(result.history_coverage.left_censored),
        "m_fan_in_count": _count_or_none(MotifType.FAN_IN),
        "m_fan_out_count": _count_or_none(MotifType.FAN_OUT),
        "m_rapid_inflow_outflow_count": _count_or_none(MotifType.RAPID_INFLOW_OUTFLOW),
        "m_burst_activity_count": _count_or_none(MotifType.BURST_ACTIVITY),
        "m_dormant_to_active_count": _count_or_none(MotifType.DORMANT_TO_ACTIVE),
        "m_repeated_amount_count": _count_or_none(MotifType.REPEATED_AMOUNT_PATTERN),
        "m_total_detected_motifs": len(result.motifs),
        "m_total_episodes": len(result.episodes),
    }
