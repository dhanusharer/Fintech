"""
src/ml/motifs/__init__.py
Phase 1B Deterministic Temporal Motif Intelligence Engine.
Investigative support module; never executes automated decisions or alters frozen GBDT weights.
"""
from src.ml.motifs.contracts import (
    AccountMotifAnalysisResult,
    CoverageStatus,
    DetectionStatus,
    HistoryCoverageReport,
    MotifEpisode,
    MotifInstance,
    MotifRuleDefinition,
    MotifRuleEvaluation,
    MotifType,
    NegativePostingClass,
    RuleStatus,
)
from src.ml.motifs.motif_catalog import load_motif_catalog
from src.ml.motifs.motif_detector import (
    TemporalMotifDetector,
    group_motifs_into_episodes,
    motif_detector,
)
from src.ml.motifs.motif_features import extract_motif_summary_features

__all__ = [
    "AccountMotifAnalysisResult",
    "CoverageStatus",
    "DetectionStatus",
    "HistoryCoverageReport",
    "MotifEpisode",
    "MotifInstance",
    "MotifRuleDefinition",
    "MotifRuleEvaluation",
    "MotifType",
    "NegativePostingClass",
    "RuleStatus",
    "TemporalMotifDetector",
    "extract_motif_summary_features",
    "group_motifs_into_episodes",
    "load_motif_catalog",
    "motif_detector",
]
