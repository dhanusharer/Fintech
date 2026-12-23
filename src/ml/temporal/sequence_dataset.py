"""
src/ml/temporal/sequence_dataset.py
Framework-agnostic (NumPy / PyArrow) temporal sequence pipeline & padded chunk builder.

Deliberately imports NO PyTorch modules until Phase 2B environment & architecture review.
Enforces protected-path write guardrails so repository model/data/feature/config artifacts
can never be overwritten.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.core.config import settings
from src.ml.motifs.transaction_semantics import DEFAULT_CUTOFF_UTC, DEFAULT_HISTORY_START_UTC
from src.ml.temporal.event_encoder import FoldLocalEventPreprocessor
from src.ml.temporal.event_schema import (
    DEFAULT_CHUNK_STRIDE,
    DEFAULT_MAX_SEQ_LEN,
    PAD_ID,
    AccountSequenceChunkRef,
    EventFeatureSpec,
    SequenceCoverageMetadata,
)
from src.ml.temporal.fold_manifest import FoldManifest, attach_chunk_fold_membership
from src.ml.temporal.sequence_builder import (
    build_event_frame_from_dataframe,
    load_account_event_frame,
    load_batch_account_event_frames,
)
from src.ml.temporal.sequence_validation import (
    validate_chunk_arrays,
    validate_event_frame,
)
from src.ml.temporal.sequence_windowing import (
    WindowingStrategy,
    build_windowing_plan,
    compute_attention_mask,
)


PROTECTED_SUBPATHS = (
    "data",
    "models",
    "features",
    "configs",
    "output",
    "src",
)


def assert_safe_output_dir(output_dir: Path) -> Path:
    """Block writes inside protected repository directories."""
    resolved = Path(os.path.abspath(str(output_dir)))
    repo_root = Path(os.path.abspath(str(settings.data_dir.parent)))
    for sub in PROTECTED_SUBPATHS:
        protected = Path(os.path.abspath(str(repo_root / sub)))
        if resolved == protected or protected in resolved.parents:
            raise ValueError(
                f"Refusing to write Phase 2A sequence outputs inside protected directory '{protected}'."
            )
    return resolved


@dataclass
class AccountEventSequence:
    account_id: str
    event_df: pd.DataFrame
    coverage: SequenceCoverageMetadata


@dataclass
class EncodedSequenceBatch:
    numeric_tensor: np.ndarray        # shape: (B, L, D_num), float32
    categorical_tensor: np.ndarray    # shape: (B, L, D_cat), int32
    attention_mask: np.ndarray        # shape: (B, L), bool
    chunk_refs: List[AccountSequenceChunkRef]
    coverage_by_account: Dict[str, SequenceCoverageMetadata]
    feature_spec: EventFeatureSpec
    preprocessor: FoldLocalEventPreprocessor
    dataset_sha256: str


def build_account_sequences_from_source(
    account_ids: Sequence[str],
    opening_dates: Optional[Dict[str, Optional[str]]] = None,
    txn_files: Optional[List[str]] = None,
    use_footer_pruning: Optional[bool] = None,
    observation_cutoff: str = DEFAULT_CUTOFF_UTC,
    dataset_history_start: str = DEFAULT_HISTORY_START_UTC,
    include_enrichment: bool = False,
    additional_dir: Optional[Path] = None,
) -> Dict[str, AccountEventSequence]:
    """Stream real Parquet partitions out-of-core for an explicit list of account_ids."""
    frames = load_batch_account_event_frames(
        account_ids=account_ids,
        opening_dates=opening_dates,
        txn_files=txn_files,
        use_footer_pruning=use_footer_pruning,
        observation_cutoff=observation_cutoff,
        dataset_history_start=dataset_history_start,
        include_enrichment=include_enrichment,
        additional_dir=additional_dir,
    )
    return {
        aid: AccountEventSequence(account_id=aid, event_df=event_df, coverage=cov)
        for aid, (event_df, cov) in frames.items()
    }


def encode_windowed_dataset(
    sequences_by_account: Dict[str, AccountEventSequence],
    manifest: FoldManifest,
    preprocessor: FoldLocalEventPreprocessor,
    strategy: WindowingStrategy = WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    stride: int = DEFAULT_CHUNK_STRIDE,
    time_window_days: int = 90,
) -> EncodedSequenceBatch:
    """
    Window, pad, encode, and validate chronological event sequences into fixed-shape
    Transformer-ready NumPy arrays (zero target labels or PII in tensors).
    """
    spec = preprocessor.spec
    chunk_numeric_rows: List[np.ndarray] = []
    chunk_cat_rows: List[np.ndarray] = []
    chunk_mask_rows: List[np.ndarray] = []
    chunk_refs: List[AccountSequenceChunkRef] = []
    updated_cov_by_acct: Dict[str, SequenceCoverageMetadata] = {}

    d_num = spec.numeric_dim
    d_cat = spec.categorical_dim

    for aid in sorted(sequences_by_account.keys()):
        seq = sequences_by_account[aid]
        validate_event_frame(seq.event_df, seq.coverage, spec)

        n = len(seq.event_df)
        ts_sec_list: Optional[List[float]] = None
        if n > 0 and strategy == WindowingStrategy.TIME_BOUNDED_CHUNKS:
            ts_sec_list = (seq.event_df["ts_ns"].to_numpy(dtype=np.float64) / 1e9).tolist()

        plan = build_windowing_plan(
            total_events=n,
            strategy=strategy,
            max_seq_len=max_seq_len,
            stride=stride,
            ts_sec=ts_sec_list,
            time_window_days=time_window_days,
        )

        updated_cov = seq.coverage.model_copy(
            update={
                "num_chunks": len(plan.chunks),
                "max_seq_len": max_seq_len,
                "stride": plan.stride,
                "windowing_strategy": strategy.value,
                "historical_coverage_ratio": plan.historical_coverage_ratio,
                "history_truncated": seq.coverage.history_truncated or plan.history_truncated,
                "truncation_reason": plan.truncation_reason,
            }
        )
        updated_cov_by_acct[aid] = updated_cov

        if n == 0 or not plan.chunks:
            continue

        num_all, cat_all = preprocessor.transform_event_frame(seq.event_df)
        ts_strs = [
            pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            for t in seq.event_df["ts_utc"].tolist()
        ]
        neg_flags = seq.event_df["is_negative_posting"].to_numpy(dtype=np.float32) > 0.5
        ambig_flags = seq.event_df["flow_class"].astype(str).eq("AMBIGUOUS_DIRECTION").to_numpy()
        enr_avail = (
            seq.event_df["enrichment_row_available"].to_numpy(dtype=np.float32)
            if spec.include_enrichment and "enrichment_row_available" in seq.event_df.columns
            else np.zeros(n, dtype=np.float32)
        )

        acct_refs: List[AccountSequenceChunkRef] = []
        total_chunks = len(plan.chunks)
        for ch in plan.chunks:
            vlen = ch.valid_length
            pad_num = np.zeros((max_seq_len, d_num), dtype=np.float32)
            pad_cat = np.full((max_seq_len, d_cat), PAD_ID, dtype=np.int32)
            pad_num[:vlen] = num_all[ch.start_idx : ch.end_idx_excl]
            pad_cat[:vlen] = cat_all[ch.start_idx : ch.end_idx_excl]

            mask_row = np.asarray(compute_attention_mask(vlen, max_seq_len), dtype=bool)
            chunk_numeric_rows.append(pad_num)
            chunk_cat_rows.append(pad_cat)
            chunk_mask_rows.append(mask_row)

            acct_refs.append(
                AccountSequenceChunkRef(
                    chunk_id=f"{aid}__CH_{ch.chunk_index:04d}",
                    account_id=aid,
                    chunk_index=ch.chunk_index,
                    total_chunks_for_account=total_chunks,
                    start_event_index=ch.start_idx,
                    end_event_index_excl=ch.end_idx_excl,
                    valid_length=vlen,
                    max_seq_len=max_seq_len,
                    chunk_start_ts=ts_strs[ch.start_idx],
                    chunk_end_ts=ts_strs[ch.end_idx_excl - 1],
                    has_negative_posting=bool(np.any(neg_flags[ch.start_idx : ch.end_idx_excl])),
                    has_ambiguous_direction=bool(np.any(ambig_flags[ch.start_idx : ch.end_idx_excl])),
                    enrichment_coverage_ratio=round(float(np.mean(enr_avail[ch.start_idx : ch.end_idx_excl])), 6),
                )
            )

        chunk_refs.extend(attach_chunk_fold_membership(acct_refs, manifest))

    if chunk_numeric_rows:
        num_tensor = np.stack(chunk_numeric_rows, axis=0).astype(np.float32)
        cat_tensor = np.stack(chunk_cat_rows, axis=0).astype(np.int32)
        mask_tensor = np.stack(chunk_mask_rows, axis=0).astype(bool)
    else:
        num_tensor = np.zeros((0, max_seq_len, d_num), dtype=np.float32)
        cat_tensor = np.zeros((0, max_seq_len, d_cat), dtype=np.int32)
        mask_tensor = np.zeros((0, max_seq_len), dtype=bool)

    validate_chunk_arrays(
        numeric_tensor=num_tensor,
        categorical_tensor=cat_tensor,
        attention_mask=mask_tensor,
        chunk_refs=chunk_refs,
        coverage_by_account=updated_cov_by_acct,
        manifest=manifest,
    )

    h = hashlib.sha256()
    h.update(num_tensor.tobytes())
    h.update(cat_tensor.tobytes())
    h.update(mask_tensor.tobytes())

    return EncodedSequenceBatch(
        numeric_tensor=num_tensor,
        categorical_tensor=cat_tensor,
        attention_mask=mask_tensor,
        chunk_refs=chunk_refs,
        coverage_by_account=updated_cov_by_acct,
        feature_spec=spec,
        preprocessor=preprocessor,
        dataset_sha256=h.hexdigest(),
    )


def save_pilot_artifacts(
    batch: EncodedSequenceBatch,
    output_dir: Path,
    manifest: FoldManifest,
) -> Dict[str, str]:
    """
    Persist Phase 2A sequence tensors, chunk metadata, coverage report, fold manifest,
    and fold-local preprocessor artifact safely outside protected repository directories.
    """
    safe_dir = assert_safe_output_dir(output_dir)
    safe_dir.mkdir(parents=True, exist_ok=True)

    npz_path = safe_dir / "sequence_tensors.npz"
    np.savez_compressed(
        npz_path,
        numeric_tensor=batch.numeric_tensor,
        categorical_tensor=batch.categorical_tensor,
        attention_mask=batch.attention_mask,
    )

    chunk_rows = [ch.model_dump() for ch in batch.chunk_refs]
    chunks_path = safe_dir / "chunk_manifest.parquet"
    pd.DataFrame(chunk_rows).to_parquet(chunks_path, index=False)

    cov_rows = [cov.model_dump() for cov in batch.coverage_by_account.values()]
    cov_path = safe_dir / "coverage_report.json"
    cov_path.write_text(json.dumps(cov_rows, indent=2) + "\n", encoding="utf-8")

    prep_path = safe_dir / f"preprocessor_fold_{batch.preprocessor.fold_id}.json"
    batch.preprocessor.save_json(prep_path)

    acct_fold_rows = []
    for aid in sorted(batch.coverage_by_account.keys()):
        rec = manifest.get_account(aid)
        if rec is not None:
            acct_fold_rows.append(
                {
                    "account_id": rec.account_id,
                    "customer_id": rec.customer_id,
                    "split": rec.split,
                    "fold_id": rec.fold_id if rec.fold_id is not None else -1,
                    "has_cross_split_customer_bridge": rec.has_cross_split_customer_bridge,
                    "split_config_version": manifest.split_config_version,
                }
            )
    folds_path = safe_dir / "pilot_fold_manifest.parquet"
    pd.DataFrame(acct_fold_rows).to_parquet(folds_path, index=False)

    return {
        "npz": str(npz_path),
        "chunks": str(chunks_path),
        "coverage": str(cov_path),
        "preprocessor": str(prep_path),
        "fold_manifest": str(folds_path),
    }
