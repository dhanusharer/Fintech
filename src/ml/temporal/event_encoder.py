"""
src/ml/temporal/event_encoder.py
Fold-local preprocessing for temporal event sequences.

All numeric standardization statistics (means/stds) and dynamic categorical vocabularies
(`channel`, `mcc_code`, optional enrichment categories) are fitted STRICTLY on training-fold
events without ever touching validation/test distributions or `is_mule` labels.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.ml.temporal.event_schema import (
    CORE_BOUNDED_NUMERIC_COLS,
    CORE_CATEGORICAL_COLS,
    CORE_NUMERIC_COLS,
    CORE_SCALABLE_NUMERIC_COLS,
    COUNTERPARTY_TYPE_VOCAB,
    ENRICHMENT_BOUNDED_NUMERIC_COLS,
    ENRICHMENT_CATEGORICAL_COLS,
    ENRICHMENT_NUMERIC_COLS,
    ENRICHMENT_SCALABLE_NUMERIC_COLS,
    FLOW_CLASS_VOCAB,
    MISSING_ID,
    MISSING_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    TXN_TYPE_VOCAB,
    UNK_ID,
    UNK_TOKEN,
    EventFeatureSpec,
)
from src.ml.temporal.time_encoding import (
    DEFAULT_FOURIER_PERIODS_SEC,
    compute_log_fourier_time_basis,
)

PREPROCESSOR_VERSION = "fold_local_event_preprocessor_v1.0"


@dataclass
class FoldScalerStats:
    means: Dict[str, float]
    stds: Dict[str, float]
    clip_z: Optional[float] = 10.0


class FoldLocalEventPreprocessor:
    """
    Fits numeric scaling parameters and unknown-safe categorical vocabularies
    exclusively on one training fold, then transforms arbitrary event frames cleanly.
    """

    def __init__(
        self,
        fold_id: Optional[int] = None,
        include_enrichment: bool = False,
        include_fourier_time: bool = False,
        fourier_periods_sec: Tuple[float, ...] = DEFAULT_FOURIER_PERIODS_SEC,
        clip_z: Optional[float] = 10.0,
    ):
        self.fold_id = fold_id
        self.include_enrichment = bool(include_enrichment)
        self.include_fourier_time = bool(include_fourier_time)
        self.fourier_periods_sec = tuple(float(p) for p in fourier_periods_sec) if include_fourier_time else ()
        self.clip_z = clip_z
        self.fitted: bool = False
        self.n_train_accounts: int = 0
        self.n_train_events: int = 0
        self.scaler_stats: Optional[FoldScalerStats] = None
        self.vocabs: Dict[str, Dict[str, int]] = {}
        self.spec = EventFeatureSpec(
            include_enrichment=self.include_enrichment,
            fourier_num_bands=len(self.fourier_periods_sec),
        )
        self.artifact_sha256: Optional[str] = None

    def fit(
        self,
        train_event_frames: Iterable[pd.DataFrame],
        fold_id: Optional[int] = None,
    ) -> "FoldLocalEventPreprocessor":
        """Fit numeric mean/std and categorical vocabularies using only training-fold frames."""
        if fold_id is not None:
            self.fold_id = int(fold_id)

        scalable_cols = list(CORE_SCALABLE_NUMERIC_COLS)
        dynamic_cat_cols = ["channel", "mcc_code"]
        if self.include_enrichment:
            scalable_cols += list(ENRICHMENT_SCALABLE_NUMERIC_COLS)
            dynamic_cat_cols += list(ENRICHMENT_CATEGORICAL_COLS)

        sums: Dict[str, float] = {c: 0.0 for c in scalable_cols}
        sum_sqs: Dict[str, float] = {c: 0.0 for c in scalable_cols}
        counts: Dict[str, int] = {c: 0 for c in scalable_cols}
        cat_sets: Dict[str, set] = {c: set() for c in dynamic_cat_cols}

        n_accts = 0
        n_events = 0

        for df in train_event_frames:
            n_accts += 1
            if df is None or df.empty:
                continue
            n_events += len(df)

            for c in scalable_cols:
                if c not in df.columns:
                    continue
                vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
                if c == "signed_log1p_balance_after" and "balance_available" in df.columns:
                    mask = (df["balance_available"].to_numpy(dtype=np.float64) > 0.5) & np.isfinite(vals)
                else:
                    mask = np.isfinite(vals)
                if np.any(mask):
                    v = vals[mask]
                    sums[c] += float(np.sum(v))
                    sum_sqs[c] += float(np.sum(v * v))
                    counts[c] += int(len(v))

            for c in dynamic_cat_cols:
                if c in df.columns:
                    for tok in df[c].astype(str).tolist():
                        if tok not in (PAD_TOKEN, UNK_TOKEN, MISSING_TOKEN, ""):
                            cat_sets[c].add(tok)

        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        for c in scalable_cols:
            cnt = counts[c]
            if cnt == 0:
                means[c] = 0.0
                stds[c] = 1.0
            else:
                mu = sums[c] / cnt
                var = max(0.0, (sum_sqs[c] / cnt) - (mu * mu))
                sd = float(np.sqrt(var))
                means[c] = float(mu)
                stds[c] = sd if sd > 1e-6 else 1.0

        self.scaler_stats = FoldScalerStats(means=means, stds=stds, clip_z=self.clip_z)

        vocabs: Dict[str, Dict[str, int]] = {
            "flow_class": dict(FLOW_CLASS_VOCAB),
            "txn_type": dict(TXN_TYPE_VOCAB),
            "counterparty_type": dict(COUNTERPARTY_TYPE_VOCAB),
        }
        for c in dynamic_cat_cols:
            vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, MISSING_TOKEN: MISSING_ID}
            for idx, tok in enumerate(sorted(cat_sets[c]), start=3):
                vocab[tok] = idx
            vocabs[c] = vocab

        self.vocabs = vocabs
        self.n_train_accounts = n_accts
        self.n_train_events = n_events
        self.fitted = True
        self.artifact_sha256 = self._compute_sha256()
        return self

    def transform_event_frame(
        self,
        df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform a canonical account event frame into deterministic NumPy arrays:
          - numeric: (N, D_num) float32
          - categorical: (N, D_cat) int32
        """
        if not self.fitted or self.scaler_stats is None:
            raise RuntimeError("FoldLocalEventPreprocessor must be fitted before calling transform.")

        n = 0 if df is None else len(df)
        d_num = self.spec.numeric_dim
        d_cat = self.spec.categorical_dim

        if n == 0:
            return np.zeros((0, d_num), dtype=np.float32), np.zeros((0, d_cat), dtype=np.int32)

        num_blocks: List[np.ndarray] = []
        means = self.scaler_stats.means
        stds = self.scaler_stats.stds

        # 1. Core numeric columns (scaled continuous + bounded cyclic/binary)
        core_mat = np.zeros((n, len(CORE_NUMERIC_COLS)), dtype=np.float32)
        for j, col in enumerate(CORE_NUMERIC_COLS):
            arr = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if col in CORE_SCALABLE_NUMERIC_COLS:
                z = (arr - means[col]) / stds[col]
                if self.clip_z is not None:
                    z = np.clip(z, -self.clip_z, self.clip_z)
                core_mat[:, j] = z.astype(np.float32)
            else:
                core_mat[:, j] = arr.astype(np.float32)
        num_blocks.append(core_mat)

        # 2. Optional deterministic Fourier time basis
        if self.include_fourier_time and len(self.fourier_periods_sec) > 0:
            dt_sec = pd.to_numeric(df["dt_prev_sec"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            num_blocks.append(compute_log_fourier_time_basis(dt_sec, self.fourier_periods_sec))

        # 3. Optional enrichment numeric columns (decoupled block)
        if self.include_enrichment:
            enr_mat = np.zeros((n, len(ENRICHMENT_NUMERIC_COLS)), dtype=np.float32)
            bal_avail = (
                pd.to_numeric(df["balance_available"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                if "balance_available" in df.columns
                else np.zeros(n, dtype=np.float64)
            )
            for j, col in enumerate(ENRICHMENT_NUMERIC_COLS):
                if col not in df.columns:
                    continue
                arr = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                if col in ENRICHMENT_SCALABLE_NUMERIC_COLS:
                    z = np.zeros(n, dtype=np.float64)
                    mask = bal_avail > 0.5
                    if np.any(mask):
                        z_masked = (arr[mask] - means[col]) / stds[col]
                        if self.clip_z is not None:
                            z_masked = np.clip(z_masked, -self.clip_z, self.clip_z)
                        z[mask] = z_masked
                    enr_mat[:, j] = z.astype(np.float32)
                else:
                    enr_mat[:, j] = arr.astype(np.float32)
            num_blocks.append(enr_mat)

        numeric_out = np.concatenate(num_blocks, axis=1).astype(np.float32)

        # 4. Categorical IDs with explicit <UNK>=1 / <MISSING>=2 handling
        cat_cols = list(CORE_CATEGORICAL_COLS) + (
            list(ENRICHMENT_CATEGORICAL_COLS) if self.include_enrichment else []
        )
        cat_out = np.zeros((n, len(cat_cols)), dtype=np.int32)
        for j, col in enumerate(cat_cols):
            vocab = self.vocabs[col]
            if col not in df.columns:
                cat_out[:, j] = MISSING_ID
                continue
            vals = df[col].astype(str).tolist()
            cat_out[:, j] = np.asarray([vocab.get(v, UNK_ID) for v in vals], dtype=np.int32)

        return numeric_out, cat_out

    def to_dict(self) -> Dict[str, object]:
        if not self.fitted or self.scaler_stats is None:
            raise RuntimeError("Cannot serialize unfitted FoldLocalEventPreprocessor.")
        return {
            "preprocessor_version": PREPROCESSOR_VERSION,
            "fold_id": self.fold_id,
            "include_enrichment": self.include_enrichment,
            "include_fourier_time": self.include_fourier_time,
            "fourier_periods_sec": list(self.fourier_periods_sec),
            "clip_z": self.clip_z,
            "n_train_accounts": self.n_train_accounts,
            "n_train_events": self.n_train_events,
            "numeric_means": self.scaler_stats.means,
            "numeric_stds": self.scaler_stats.stds,
            "vocabs": self.vocabs,
            "feature_spec": self.spec.model_dump(),
            "artifact_sha256": self.artifact_sha256,
        }

    def _compute_sha256(self) -> str:
        payload = {
            "fold_id": self.fold_id,
            "include_enrichment": self.include_enrichment,
            "include_fourier_time": self.include_fourier_time,
            "fourier_periods_sec": list(self.fourier_periods_sec),
            "clip_z": self.clip_z,
            "n_train_accounts": self.n_train_accounts,
            "n_train_events": self.n_train_events,
            "means": self.scaler_stats.means if self.scaler_stats else {},
            "stds": self.scaler_stats.stds if self.scaler_stats else {},
            "vocabs": self.vocabs,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save_json(self, output_path: Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "FoldLocalEventPreprocessor":
        obj = cls(
            fold_id=data["fold_id"],  # type: ignore[arg-type]
            include_enrichment=bool(data["include_enrichment"]),
            include_fourier_time=bool(data["include_fourier_time"]),
            fourier_periods_sec=tuple(data.get("fourier_periods_sec", [])),  # type: ignore[arg-type]
            clip_z=data.get("clip_z"),  # type: ignore[arg-type]
        )
        obj.n_train_accounts = int(data["n_train_accounts"])  # type: ignore[arg-type]
        obj.n_train_events = int(data["n_train_events"])  # type: ignore[arg-type]
        obj.scaler_stats = FoldScalerStats(
            means=dict(data["numeric_means"]),  # type: ignore[arg-type]
            stds=dict(data["numeric_stds"]),  # type: ignore[arg-type]
            clip_z=obj.clip_z,
        )
        obj.vocabs = {k: dict(v) for k, v in data["vocabs"].items()}  # type: ignore[union-attr]
        obj.fitted = True
        obj.artifact_sha256 = obj._compute_sha256()
        return obj
