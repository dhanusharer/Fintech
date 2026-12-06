"""
src/schemas/replay.py
Pydantic contracts for Decision Replay manifests, canonical hashing, and historical reproducibility.
"""
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class ReplayManifestResponse(BaseModel):
    manifest_schema_version: str = Field(
        default="replay_manifest_v2.0",
        description="Version of the decision replay manifest schema."
    )
    account_id: str
    assessment_id: str
    assessment_timestamp: str
    replay_verified_at: Optional[str] = Field(
        default=None,
        description="UTC ISO-8601 timestamp when replay verification metadata was generated."
    )
    dataset_snapshot_id: str = Field(
        default="RBIH_NFPC_PHASE_2_FROZEN_202611",
        description="Immutable identifier of frozen underlying dataset extract."
    )
    dataset_checksum_manifest: Dict[str, str] = Field(
        default_factory=dict,
        description="SHA-256 digests of underlying dataset parquets and frozen feature matrix."
    )
    temporal_cutoff: str = Field(
        default="2025-06-30T23:59:59Z",
        description="Point-in-time temporal boundary; transactions after this are excluded."
    )
    model_version: str = Field(
        default="v7_GBDT_Ensemble",
        description="Model artifact version used during scoring."
    )
    model_registry_version: Optional[str] = Field(
        default=None,
        description="Authoritative frozen model registry version read from model_registry.json."
    )
    model_artifact_identifier: str = Field(
        default="models/v7_GBDT_Ensemble",
        description="Relative path of model artifact ensemble."
    )
    model_artifact_sha256: Dict[str, str] = Field(
        default_factory=dict,
        description="SHA-256 digests of all constituent model pickle artifacts."
    )
    feature_version: str = Field(
        default="v4_128_leakage_free",
        description="Feature engineering pipeline contract version."
    )
    feature_lineage_manifest_version: str = Field(
        default="feature_lineage_v1.0",
        description="Version of the 128-feature provenance and lineage manifest."
    )
    feature_config_checksum: str = Field(
        ...,
        description="SHA-256 digest of feature column specification (feature_cols.pkl)."
    )
    policy_version: str = Field(
        default="1.0.0",
        description="Threshold policy and tier boundary definition version."
    )
    graph_engine_version: str = Field(
        default="hetero_bipartite_v1.2",
        description="Heterogeneous typed graph schema and traversal version."
    )
    code_commit_hash: str = Field(
        default="UNAVAILABLE",
        description="Git HEAD commit hash anchoring workspace base revision."
    )
    git_working_tree_dirty: Optional[bool] = Field(
        default=None,
        description="True when uncommitted or untracked changes exist in the local workspace."
    )
    dirty_file_count: Optional[int] = Field(
        default=None,
        description="Number of uncommitted/untracked entries reported by git status --porcelain."
    )
    source_code_fingerprint: Optional[str] = Field(
        default=None,
        description="SHA-256 fingerprint across active backend source, config, and training scripts."
    )
    dependency_lockfile_sha256: str = Field(
        default="MISSING_FILE",
        description="SHA-256 digest of python requirements specification."
    )
    python_version: str = Field(
        ...,
        description="Python runtime environment version."
    )
    operating_environment: str = Field(
        ...,
        description="Operating system platform details."
    )
    package_versions: Dict[str, str] = Field(
        default_factory=dict,
        description="Runtime versions of ML and serving packages."
    )
    canonical_input_features: Dict[str, Any] = Field(
        default_factory=dict,
        description="Non-sensitive canonical input provenance metadata (raw 128-feature vector redacted)."
    )
    canonical_input_hash: str = Field(
        ...,
        description="SHA-256 digest of the canonical ordered 128 model-input vector."
    )
    input_features_hash: Optional[str] = Field(
        default=None,
        description="Backward-compatible alias for canonical_input_hash."
    )
    input_fingerprint_status: str = Field(
        default="VERIFIED_128_FEATURES",
        description="Status of 128-feature model input fingerprint generation."
    )
    input_fingerprint_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata describing feature ordering, cutoff, snapshot version, and null count."
    )
    canonical_output_assessment: Dict[str, Any] = Field(
        default_factory=dict,
        description="Canonical output assessment payload."
    )
    canonical_output_hash: str = Field(
        ...,
        description="SHA-256 digest of RFC-8785 canonicalized assessment output."
    )
    output_assessment_hash: Optional[str] = Field(
        default=None,
        description="Backward-compatible alias for canonical_output_hash."
    )
    inference_replay_status: str = Field(
        default="NOT_EXECUTED",
        description="Result of live frozen-model inference comparison against stored model_score."
    )
    inference_abs_error: Optional[float] = Field(
        default=None,
        description="Absolute difference between stored serving score and replayed frozen-model inference."
    )
    inference_rel_error: Optional[float] = Field(
        default=None,
        description="Relative difference between stored serving score and replayed frozen-model inference."
    )
    determinism_verified: bool = Field(
        default=True,
        description="True if identical inputs and frozen artifacts reproduce output within tolerance."
    )
    floating_point_tolerance: float = Field(
        default=1e-6,
        description="Floating-point equivalence bound used during replay verification."
    )
    reproducibility_notes: str = Field(
        default="",
        description="Explicit notes covering Git dirty-tree status and replay execution scope."
    )
    immutability_disclaimer: str = Field(
        default=(
            "Cryptographic SHA-256 digests detect content modification against a trusted external reference. "
            "They do not independently verify author identity or prevent replacement by authorized administrative users. "
            "Ordinary hash records are tamper-evident, not inherently tamper-proof."
        )
    )
