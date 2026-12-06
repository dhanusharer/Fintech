"""
src/ml/temporal/sequence_validation.py
Invariant validators enforcing Stage C/D/E/F/G/H contracts:
- Zero forbidden label/PII fields in event frames or feature specs
- Monotonic UTC chronology and strict <= observation cutoff enforcement
- Exact negative-posting separation and unknown txn_type preservation
- Zero silent event loss against SequenceCoverageMetadata
- Padding/attention mask parity and customer-level fold isolation across chunks
"""
from typing import Dict, List, Sequence, Set
import numpy as np
import pandas as pd

from src.ml.motifs.contracts import NegativePostingClass
from src.ml.temporal.event_schema import (
    FLOW_CLASS_VOCAB,
    FORBIDDEN_EVENT_MODEL_FIELDS,
    PAD_ID,
    TXN_TYPE_VOCAB,
    UNK_ID,
    AccountSequenceChunkRef,
    EventFeatureSpec,
    SequenceCoverageMetadata,
)
from src.ml.temporal.fold_manifest import FoldManifest


class SequenceValidationError(AssertionError):
    """Raised when any temporal sequence integrity, cutoff, or leakage invariant fails."""


def validate_no_forbidden_fields(column_names: Sequence[str], context: str = "event_frame") -> None:
    forbidden = sorted(FORBIDDEN_EVENT_MODEL_FIELDS & set(column_names))
    if forbidden:
        raise SequenceValidationError(
            f"Forbidden label/PII/leakage column(s) found in {context}: {forbidden}"
        )


def validate_event_frame(
    event_df: pd.DataFrame,
    coverage: SequenceCoverageMetadata,
    spec: EventFeatureSpec,
) -> None:
    """Validate single-account canonical event frame invariants."""
    validate_no_forbidden_fields(list(event_df.columns), context=f"event_frame[{coverage.account_id}]")

    expected_cols = (
        list(spec.core_numeric_cols)
        + list(spec.core_categorical_cols)
        + (list(spec.enrichment_numeric_cols) + list(spec.enrichment_categorical_cols) if spec.include_enrichment else [])
    )
    missing_cols = [c for c in expected_cols if c not in event_df.columns]
    if missing_cols:
        raise SequenceValidationError(
            f"Missing required event columns for {coverage.account_id}: {missing_cols}"
        )

    if len(event_df) != coverage.events_retained:
        raise SequenceValidationError(
            f"Event count mismatch for {coverage.account_id}: df={len(event_df)} vs retained={coverage.events_retained}"
        )

    if coverage.original_event_count < coverage.events_retained:
        raise SequenceValidationError(
            f"Retained ({coverage.events_retained}) exceeds original ({coverage.original_event_count}) for {coverage.account_id}"
        )

    if coverage.events_retained + coverage.events_excluded != coverage.original_event_count:
        raise SequenceValidationError(
            f"Non-conserving event accounting for {coverage.account_id}: "
            f"{coverage.events_retained} + {coverage.events_excluded} != {coverage.original_event_count}"
        )

    if event_df.empty:
        return

    # 1. Monotonic chronology + strict observation cutoff
    ts_ns = event_df["ts_ns"].to_numpy(dtype=np.int64)
    if np.any(np.diff(ts_ns) < 0):
        raise SequenceValidationError(f"Non-monotonic ts_ns ordering for {coverage.account_id}")

    cutoff_ns = int(pd.Timestamp(coverage.observation_cutoff).tz_convert("UTC").value)
    if np.any(ts_ns > cutoff_ns):
        raise SequenceValidationError(
            f"Post-cutoff event leaked past {coverage.observation_cutoff} for {coverage.account_id}"
        )

    # 2. Finite numeric features
    for ncol in spec.core_numeric_cols:
        arr = pd.to_numeric(event_df[ncol], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise SequenceValidationError(f"Non-finite values in numeric column '{ncol}' for {coverage.account_id}")

    # 3. Negative postings never labeled as positive inflow/outflow
    neg_flags = event_df["is_negative_posting"].to_numpy(dtype=np.float32) > 0.5
    flow_vals = event_df["flow_class"].astype(str).tolist()
    inflow_outflow = {
        NegativePostingClass.POSITIVE_INFLOW.value,
        NegativePostingClass.POSITIVE_OUTFLOW.value,
    }
    for is_neg, fc in zip(neg_flags, flow_vals):
        if is_neg and fc in inflow_outflow:
            raise SequenceValidationError(
                f"Negative posting illegally labeled as {fc} for {coverage.account_id}"
            )
        if not is_neg and fc == NegativePostingClass.NEGATIVE_REVERSAL_OR_ADJUSTMENT.value:
            raise SequenceValidationError(
                f"flow_class={fc} without is_negative_posting=1 for {coverage.account_id}"
            )

    # 4. Unknown txn_types stay AMBIGUOUS_DIRECTION (never inferred as inflow/outflow)
    txn_types = event_df["txn_type"].astype(str).tolist()
    for tt, fc, is_neg, is_zero in zip(
        txn_types,
        flow_vals,
        neg_flags,
        event_df["is_zero_or_invalid_amount"].to_numpy(dtype=np.float32) > 0.5,
    ):
        if tt not in ("C", "D") and not is_neg and not is_zero:
            if fc != NegativePostingClass.AMBIGUOUS_DIRECTION.value:
                raise SequenceValidationError(
                    f"Unknown txn_type='{tt}' must map to AMBIGUOUS_DIRECTION, got '{fc}'"
                )


def validate_chunk_arrays(
    numeric_tensor: np.ndarray,
    categorical_tensor: np.ndarray,
    attention_mask: np.ndarray,
    chunk_refs: Sequence[AccountSequenceChunkRef],
    coverage_by_account: Dict[str, SequenceCoverageMetadata],
    manifest: FoldManifest,
) -> None:
    """Validate encoded batched tensors, padding masks, event coverage, and customer fold isolation."""
    b = len(chunk_refs)
    if numeric_tensor.shape[0] != b or categorical_tensor.shape[0] != b or attention_mask.shape[0] != b:
        raise SequenceValidationError("Batch size mismatch across tensors and chunk_refs.")
    if not np.all(np.isfinite(numeric_tensor)):
        raise SequenceValidationError("Encoded numeric_tensor contains NaN or infinite values.")

    # Verify masks align with valid_length and padded rows contain PAD_ID (0) and 0.0
    for i, ch in enumerate(chunk_refs):
        mask_row = attention_mask[i]
        if int(mask_row.sum()) != ch.valid_length:
            raise SequenceValidationError(
                f"Mask sum ({int(mask_row.sum())}) != valid_length ({ch.valid_length}) for {ch.chunk_id}"
            )
        if not np.all(mask_row[: ch.valid_length]) or np.any(mask_row[ch.valid_length :]):
            raise SequenceValidationError(f"Non-contiguous padding mask in {ch.chunk_id}")
        if ch.valid_length < ch.max_seq_len:
            if np.any(categorical_tensor[i, ch.valid_length :] != PAD_ID):
                raise SequenceValidationError(f"Non-zero PAD categorical ID in padded region of {ch.chunk_id}")
            if np.any(numeric_tensor[i, ch.valid_length :] != 0.0):
                raise SequenceValidationError(f"Non-zero value in padded numeric region of {ch.chunk_id}")

    # Verify no silent event loss across retained chunks per account
    chunks_by_acct: Dict[str, List[AccountSequenceChunkRef]] = {}
    for ch in chunk_refs:
        chunks_by_acct.setdefault(ch.account_id, []).append(ch)

    for aid, cov in coverage_by_account.items():
        ac_chunks = sorted(chunks_by_acct.get(aid, []), key=lambda c: c.chunk_index)
        if cov.events_retained == 0:
            if ac_chunks:
                raise SequenceValidationError(f"Empty account {aid} unexpectedly produced chunks")
            continue
        if not cov.history_truncated:
            covered_indices: Set[int] = set()
            for ch in ac_chunks:
                covered_indices.update(range(ch.start_event_index, ch.end_event_index_excl))
            expected_indices = set(range(cov.events_retained))
            if covered_indices != expected_indices:
                raise SequenceValidationError(
                    f"Silent event gap for non-truncated account {aid}: covered {len(covered_indices)}/{cov.events_retained}"
                )

    # Verify customer-level fold isolation across all chunks
    cust_folds: Dict[str, Set[int]] = {}
    for ch in chunk_refs:
        rec = manifest.get_account(ch.account_id)
        if rec is None:
            raise SequenceValidationError(f"Chunk {ch.chunk_id} references unknown account {ch.account_id}")
        if ch.customer_id != rec.customer_id or ch.fold_id != rec.fold_id:
            raise SequenceValidationError(f"Fold/customer mismatch on chunk {ch.chunk_id}")
        if rec.split == "train" and rec.fold_id is not None:
            cust_folds.setdefault(rec.customer_id, set()).add(rec.fold_id)

    leaky = [cid for cid, fs in cust_folds.items() if len(fs) > 1]
    if leaky:
        raise SequenceValidationError(f"Cross-fold customer leakage across chunks: {leaky}")
