"""
src/ml/temporal/sequence_windowing.py
Explicit, lossless-accounting sequence windowing and chunking strategies.

Across all 96,091 labelled accounts, 97.19% exceed 256 events and 80.74% exceed 1,024
(max = 15,148). Therefore, automatic truncation to the most recent 256 events is
prohibited by default; the recommended strategy is FULL_OVERLAPPING_CHUNKS
(chunk_len=256, stride=192 -> 64-event boundary overlap).
"""
from dataclasses import dataclass
from enum import Enum
import math
from typing import List, Optional, Tuple


class WindowingStrategy(str, Enum):
    FULL_OVERLAPPING_CHUNKS = "FULL_OVERLAPPING_CHUNKS"
    NON_OVERLAPPING_CHUNKS = "NON_OVERLAPPING_CHUNKS"
    RECENT_FIXED_WINDOW = "RECENT_FIXED_WINDOW"
    TIME_BOUNDED_CHUNKS = "TIME_BOUNDED_CHUNKS"


@dataclass(frozen=True)
class ChunkSlice:
    chunk_index: int
    start_idx: int
    end_idx_excl: int

    @property
    def valid_length(self) -> int:
        return self.end_idx_excl - self.start_idx


@dataclass(frozen=True)
class WindowingPlan:
    strategy: WindowingStrategy
    original_event_count: int
    events_retained: int
    events_excluded: int
    max_seq_len: int
    stride: int
    chunks: List[ChunkSlice]
    historical_coverage_ratio: float
    history_truncated: bool
    truncation_reason: Optional[str]


def build_windowing_plan(
    total_events: int,
    strategy: WindowingStrategy = WindowingStrategy.FULL_OVERLAPPING_CHUNKS,
    max_seq_len: int = 256,
    stride: int = 192,
    ts_sec: Optional[List[float]] = None,
    time_window_days: int = 90,
) -> WindowingPlan:
    """
    Construct a deterministic chunking plan without silent truncation.

    For `total_events == 0`, returns 0 chunks (`events_retained=0`).
    For `RECENT_FIXED_WINDOW` when `total_events > max_seq_len`, explicitly sets
    `history_truncated=True`, `events_excluded = total_events - max_seq_len`,
    and populates `truncation_reason`.
    """
    if total_events < 0:
        raise ValueError("total_events must be non-negative")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be > 0")
    if stride <= 0 or stride > max_seq_len:
        raise ValueError("stride must satisfy 1 <= stride <= max_seq_len")

    if total_events == 0:
        return WindowingPlan(
            strategy=strategy,
            original_event_count=0,
            events_retained=0,
            events_excluded=0,
            max_seq_len=max_seq_len,
            stride=stride,
            chunks=[],
            historical_coverage_ratio=1.0,
            history_truncated=False,
            truncation_reason=None,
        )

    if strategy == WindowingStrategy.RECENT_FIXED_WINDOW:
        if total_events <= max_seq_len:
            chunks = [ChunkSlice(chunk_index=0, start_idx=0, end_idx_excl=total_events)]
            return WindowingPlan(
                strategy=strategy,
                original_event_count=total_events,
                events_retained=total_events,
                events_excluded=0,
                max_seq_len=max_seq_len,
                stride=max_seq_len,
                chunks=chunks,
                historical_coverage_ratio=1.0,
                history_truncated=False,
                truncation_reason=None,
            )
        start_idx = total_events - max_seq_len
        chunks = [ChunkSlice(chunk_index=0, start_idx=start_idx, end_idx_excl=total_events)]
        return WindowingPlan(
            strategy=strategy,
            original_event_count=total_events,
            events_retained=max_seq_len,
            events_excluded=start_idx,
            max_seq_len=max_seq_len,
            stride=max_seq_len,
            chunks=chunks,
            historical_coverage_ratio=round(max_seq_len / total_events, 6),
            history_truncated=True,
            truncation_reason=(
                f"Explicit RECENT_FIXED_WINDOW cap ({max_seq_len}) excluded "
                f"{start_idx} earlier event(s) out of {total_events}."
            ),
        )

    if strategy == WindowingStrategy.TIME_BOUNDED_CHUNKS:
        if ts_sec is None or len(ts_sec) != total_events:
            raise ValueError("TIME_BOUNDED_CHUNKS requires ts_sec aligned to total_events")
        if time_window_days <= 0:
            raise ValueError("time_window_days must be > 0")
        win_sec = float(time_window_days) * 86400.0
        chunks = []
        idx = 0
        chunk_idx = 0
        while idx < total_events:
            t_start = ts_sec[idx]
            t_end_limit = t_start + win_sec
            j = idx
            while j < total_events and (j - idx) < max_seq_len and ts_sec[j] <= t_end_limit:
                j += 1
            if j == idx:
                j = idx + 1
            chunks.append(ChunkSlice(chunk_index=chunk_idx, start_idx=idx, end_idx_excl=j))
            chunk_idx += 1
            idx = j
        return WindowingPlan(
            strategy=strategy,
            original_event_count=total_events,
            events_retained=total_events,
            events_excluded=0,
            max_seq_len=max_seq_len,
            stride=max_seq_len,
            chunks=chunks,
            historical_coverage_ratio=1.0,
            history_truncated=False,
            truncation_reason=None,
        )

    # FULL_OVERLAPPING_CHUNKS or NON_OVERLAPPING_CHUNKS
    eff_stride = max_seq_len if strategy == WindowingStrategy.NON_OVERLAPPING_CHUNKS else stride
    chunks = []
    if total_events <= max_seq_len:
        chunks.append(ChunkSlice(chunk_index=0, start_idx=0, end_idx_excl=total_events))
    else:
        pos = 0
        chunk_idx = 0
        while pos < total_events:
            end = min(total_events, pos + max_seq_len)
            chunks.append(ChunkSlice(chunk_index=chunk_idx, start_idx=pos, end_idx_excl=end))
            chunk_idx += 1
            if end == total_events:
                break
            pos += eff_stride

    return WindowingPlan(
        strategy=strategy,
        original_event_count=total_events,
        events_retained=total_events,
        events_excluded=0,
        max_seq_len=max_seq_len,
        stride=eff_stride,
        chunks=chunks,
        historical_coverage_ratio=1.0,
        history_truncated=False,
        truncation_reason=None,
    )


def estimate_chunk_count(total_events: int, max_seq_len: int = 256, stride: int = 192) -> int:
    """Compute exact chunk count produced by FULL_OVERLAPPING_CHUNKS for capacity planning."""
    if total_events <= 0:
        return 0
    if total_events <= max_seq_len:
        return 1
    return 1 + math.ceil((total_events - max_seq_len) / stride)


def compute_attention_mask(valid_length: int, max_seq_len: int) -> List[int]:
    """Return 1 for real events and 0 for padded slots."""
    if valid_length < 0 or valid_length > max_seq_len:
        raise ValueError(f"valid_length ({valid_length}) must be in [0, {max_seq_len}]")
    return [1] * valid_length + [0] * (max_seq_len - valid_length)
