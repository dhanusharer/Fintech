"""
src/ml/temporal/__init__.py
MULE-X Phase 2A Temporal Sequence Intelligence Data Foundation.
"""
from src.ml.temporal.event_encoder import FoldLocalEventPreprocessor, PREPROCESSOR_VERSION
from src.ml.temporal.event_schema import (
    CORE_CATEGORICAL_COLS,
    CORE_NUMERIC_COLS,
    DEFAULT_CHUNK_STRIDE,
    DEFAULT_MAX_SEQ_LEN,
    ENRICHMENT_CATEGORICAL_COLS,
    ENRICHMENT_NUMERIC_COLS,
    EVENT_SCHEMA_VERSION,
    AccountSequenceChunkRef,
    CounterpartyTypeClass,
    EventFeatureSpec,
    SequenceCoverageMetadata,
)
from src.ml.temporal.fold_manifest import (
    DATASET_SNAPSHOT_ID,
    SPLIT_CONFIG_VERSION,
    FoldAssignmentRecord,
    FoldManifest,
    attach_chunk_fold_membership,
    build_canonical_fold_manifest,
    build_fold_manifest_from_frames,
    verify_fold_manifest,
)
from src.ml.temporal.sequence_builder import (
    build_event_frame_from_dataframe,
    load_account_event_frame,
)
from src.ml.temporal.sequence_dataset import (
    AccountEventSequence,
    EncodedSequenceBatch,
    build_account_sequences_from_source,
    encode_windowed_dataset,
    save_pilot_artifacts,
)
from src.ml.temporal.sequence_validation import (
    SequenceValidationError,
    validate_chunk_arrays,
    validate_event_frame,
    validate_no_forbidden_fields,
)
from src.ml.temporal.sequence_windowing import (
    ChunkSlice,
    WindowingPlan,
    WindowingStrategy,
    build_windowing_plan,
    compute_attention_mask,
    estimate_chunk_count,
)
from src.ml.temporal.time_encoding import (
    DEFAULT_FOURIER_PERIODS_SEC,
    compute_log_fourier_time_basis,
    compute_temporal_arrays,
    describe_phase2b_time2vec_spec,
)

__all__ = [
    "CORE_CATEGORICAL_COLS",
    "CORE_NUMERIC_COLS",
    "DATASET_SNAPSHOT_ID",
    "DEFAULT_CHUNK_STRIDE",
    "DEFAULT_FOURIER_PERIODS_SEC",
    "DEFAULT_MAX_SEQ_LEN",
    "ENRICHMENT_CATEGORICAL_COLS",
    "ENRICHMENT_NUMERIC_COLS",
    "EVENT_SCHEMA_VERSION",
    "PREPROCESSOR_VERSION",
    "SPLIT_CONFIG_VERSION",
    "AccountEventSequence",
    "AccountSequenceChunkRef",
    "ChunkSlice",
    "CounterpartyTypeClass",
    "EncodedSequenceBatch",
    "EventFeatureSpec",
    "FoldAssignmentRecord",
    "FoldLocalEventPreprocessor",
    "FoldManifest",
    "SequenceCoverageMetadata",
    "SequenceValidationError",
    "WindowingPlan",
    "WindowingStrategy",
    "attach_chunk_fold_membership",
    "build_account_sequences_from_source",
    "build_canonical_fold_manifest",
    "build_event_frame_from_dataframe",
    "build_fold_manifest_from_frames",
    "build_windowing_plan",
    "compute_attention_mask",
    "compute_log_fourier_time_basis",
    "compute_temporal_arrays",
    "describe_phase2b_time2vec_spec",
    "encode_windowed_dataset",
    "estimate_chunk_count",
    "load_account_event_frame",
    "save_pilot_artifacts",
    "validate_chunk_arrays",
    "validate_event_frame",
    "validate_no_forbidden_fields",
    "verify_fold_manifest",
]
