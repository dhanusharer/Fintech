from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class MaskingStrategy(str, Enum):
    RANDOM_EDGE_MASKING = "RANDOM_EDGE_MASKING"
    DEGREE_BIASED_MASKING = "DEGREE_BIASED_MASKING"
    VOLUME_BIASED_MASKING = "VOLUME_BIASED_MASKING"
    UNMAPPED_ENDPOINT_MASKING = "UNMAPPED_ENDPOINT_MASKING"
    TEMPORAL_WINDOW_MASKING = "TEMPORAL_WINDOW_MASKING"


class RankStabilityStatus(str, Enum):
    STABLE = "STABLE"
    MODERATE_SHIFT = "MODERATE_SHIFT"
    FRAGILE = "FRAGILE"


class RecommendationStability(str, Enum):
    UNCHANGED = "UNCHANGED"
    ATTENUATED = "ATTENUATED"
    SENSITIVE_TO_MISSING_LINKS = "SENSITIVE_TO_MISSING_LINKS"


class ScenarioStatisticalMetrics(BaseModel):
    mean: float
    median: float
    std_dev: float
    iqr: float
    ci_95_lower: float
    ci_95_upper: float


class SensitivityScenarioResult(BaseModel):
    scenario_id: str
    scenario_name: str
    strategy: MaskingStrategy
    masking_rate: float
    seed: int
    original_node_count: int
    original_edge_count: int
    removed_edge_count: int
    removed_volume: float
    baseline_degree: int
    masked_degree: int
    degree_delta_pct: float
    baseline_weighted_degree: float
    masked_weighted_degree: float
    baseline_volume: float
    masked_volume: float
    volume_retention_pct: float
    connected_components: int
    evidence_assertions_retained: int
    evidence_assertions_dropped: int
    recommendations_retained: int
    recommendations_altered: int
    model_score_invariant: bool = Field(
        default=True,
        description="True if model inference at serving time is decoupled from runtime Cytoscape graph manipulations."
    )
    rank_stability: RankStabilityStatus
    recommendation_stability: RecommendationStability
    baseline_counterparty_volume: Optional[float] = None
    masked_counterparty_volume: Optional[float] = None
    simulated_risk_score: Optional[float] = None
    risk_score_delta: Optional[float] = None
    tier_flipped: bool = False


class SensitivityRunRequest(BaseModel):
    strategies: List[MaskingStrategy] = Field(
        default=[
            MaskingStrategy.RANDOM_EDGE_MASKING,
            MaskingStrategy.DEGREE_BIASED_MASKING,
            MaskingStrategy.VOLUME_BIASED_MASKING,
            MaskingStrategy.UNMAPPED_ENDPOINT_MASKING,
            MaskingStrategy.TEMPORAL_WINDOW_MASKING,
        ],
        description="Controlled masking strategies to evaluate."
    )
    masking_rates: List[float] = Field(
        default=[0.05, 0.10, 0.20, 0.40],
        description="Controlled missingness rates (e.g. 5%, 10%, 20%, 40%)."
    )
    seeds: List[int] = Field(
        default=[42, 1337],
        description="Pseudorandom seeds. For exhaustive statistical validation, use the 30-seed benchmarking harness."
    )
    rescore_ml: bool = Field(
        default=False,
        description="When True, re-executes frozen GBDT inference on perturbed transaction-derived features to measure predictive robustness separately from structural stability."
    )


class SensitivityRunResponse(BaseModel):
    run_id: str
    account_id: str
    experiment_version: str = Field(
        default="sens_v2.0.0_multiseed",
        description="Experiment pipeline and algorithm version."
    )
    timestamp: str
    dataset_snapshot: str = Field(
        default="RBIH_NFPC_PHASE_2_FROZEN_202611",
        description="Immutable identifier of frozen underlying dataset extract."
    )
    baseline_risk_score: float
    total_runs: int
    seeds_evaluated: List[int]
    scenarios: List[SensitivityScenarioResult]
    statistical_summary: Dict[str, ScenarioStatisticalMetrics] = Field(
        default_factory=dict,
        description="Aggregated mean, median, std, IQR, and 95% CI metrics across seeds."
    )
    overall_robustness: str = Field(
        ...,
        description="Structural-only network stability verdict (STRUCTURAL_STABILITY_ONLY, MODERATE_STRUCTURAL_SENSITIVITY, HIGH_STRUCTURAL_FRAGILITY)."
    )
    ml_model_rescored: bool = Field(
        default=False,
        description="False because simulated graph masking does NOT re-execute GBDT model inference."
    )
    evaluation_scope: str = Field(
        default="STRUCTURAL_NETWORK_ONLY",
        description="Explicit claim scope: graph topology and deterministic verification rules only; not ML model robustness."
    )
    stability_scope_note: str = Field(
        default=(
            "Evaluates topological counterparty degree, turnover retention, and heuristic verification rules "
            "under simulated masking only. GBDT model inference was NOT re-executed and risk_score_delta=0.0 is fixed by construction."
        )
    )
    spearman_rank_correlation_est: float = Field(
        ...,
        description="Estimated topological stability index across simulated masking scenarios."
    )
    top_k_stability_score: float = Field(
        ...,
        description="Proportion of masking scenarios remaining within structural stability bounds."
    )
    model_graph_dependency_verdict: str = Field(
        default="Serving model risk score is invariant to ad-hoc runtime graph masking (GBDT model inference was NOT re-executed); graph masking directly stresses relationship evidence completeness and next-verification rule triggers.",
        description="Forensic disclosure of model input vs graph stress decoupling."
    )
    limitations_disclaimer: str = Field(
        default=(
            "Controlled simulated missingness evaluates graph topology and deterministic rule sensitivity ONLY. "
            "GBDT model inference was NOT re-scored under masking, so these results do NOT establish ML model robustness. "
            "Observed masking rates are synthetic stress parameters, not empirical hidden-link estimates."
        )
    )
    predictive_robustness_summary: Optional[Dict[str, Any]] = Field(
        default=None,
        description="True ML re-scoring metrics (risk deltas, tier flips) populated ONLY when rescore_ml=True."
    )
