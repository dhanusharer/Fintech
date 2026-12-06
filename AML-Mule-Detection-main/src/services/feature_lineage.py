"""
src/services/feature_lineage.py
Read-only Feature Lineage Inventory & Canonical 128-Feature Model Input Fingerprint Service.
Anchors the frozen 128-feature model-input contract without altering frozen artifacts.
"""
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.config import ROOT_DIR, settings


def canonical_json_bytes(obj: Any) -> bytes:
    """
    Canonical JSON serialization matching RFC-8785 principles:
    - Sorted dict keys
    - Preserves list ordering (critical for ordered 128-feature contracts)
    - Explicit NaN/NA -> JSON null, +/-inf sentinels, -0.0 -> 0.0
    - Deterministic float representation preserving small magnitudes (1e-7+)
    """
    def _sanitize(val: Any) -> Any:
        if val is None:
            return None
        if isinstance(val, dict):
            return {str(k): _sanitize(v) for k, v in sorted(val.items())}
        if isinstance(val, (list, tuple)):
            return [_sanitize(v) for v in val]
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, (float, np.floating)):
            fv = float(val)
            if math.isnan(fv):
                return None
            if math.isinf(fv):
                return "__POS_INF__" if fv > 0 else "__NEG_INF__"
            if fv == 0.0:
                return 0.0
            return round(fv, 10)
        try:
            if pd.isna(val):
                return None
        except (TypeError, ValueError):
            pass
        return val

    clean = _sanitize(obj)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_model_input_fingerprint(
    account_id: str,
    ordered_feature_names: List[str],
    feature_values_by_name: Dict[str, Any],
    feature_version: str,
    observation_cutoff: str,
    feature_snapshot_version: str,
) -> Tuple[str, Dict[str, Any]]:
    """
    Compute canonical SHA-256 fingerprint over the exact ordered 128 model inputs.
    Preserves ordered lists so altering either any value or feature ordering changes the digest.
    Does not expose raw sensitive feature values in returned metadata.
    """
    ordered_values: List[Any] = []
    null_feature_names: List[str] = []

    for fname in ordered_feature_names:
        if fname not in feature_values_by_name:
            ordered_values.append(None)
            null_feature_names.append(fname)
            continue
        raw_val = feature_values_by_name[fname]
        is_null = False
        if raw_val is None:
            is_null = True
        elif isinstance(raw_val, (float, np.floating)) and math.isnan(float(raw_val)):
            is_null = True
        else:
            try:
                if pd.isna(raw_val):
                    is_null = True
            except (TypeError, ValueError):
                pass
        if is_null:
            ordered_values.append(None)
            null_feature_names.append(fname)
        else:
            ordered_values.append(raw_val)

    contract_payload = {
        "account_id": account_id,
        "feature_version": feature_version,
        "feature_snapshot_version": feature_snapshot_version,
        "observation_cutoff": observation_cutoff,
        "ordered_feature_names": list(ordered_feature_names),
        "ordered_feature_values": ordered_values,
    }
    digest = hashlib.sha256(canonical_json_bytes(contract_payload)).hexdigest()
    names_digest = hashlib.sha256(
        canonical_json_bytes(list(ordered_feature_names))
    ).hexdigest()

    metadata = {
        "feature_count": len(ordered_feature_names),
        "feature_version": feature_version,
        "feature_snapshot_version": feature_snapshot_version,
        "observation_cutoff": observation_cutoff,
        "ordered_feature_names_sha256": names_digest,
        "null_feature_count": len(null_feature_names),
        "null_feature_names": null_feature_names,
        "null_imputation_at_inference": "fillna(0.0)",
        "raw_feature_values_redacted": True,
    }
    return digest, metadata


class FeatureLineageService:
    """Loads frozen feature contract, lineage manifest, and per-account ordered 128-feature rows."""

    def __init__(self):
        self._feature_cols: Optional[List[str]] = None
        self._lineage_manifest: Optional[Dict[str, Any]] = None
        self._matrix_df: Optional[pd.DataFrame] = None
        self._row_index: Dict[str, int] = {}
        self._loaded_matrix_path: Optional[Path] = None

    @property
    def feature_matrix_path(self) -> Path:
        return ROOT_DIR / "features" / "all_features_v4.parquet"

    @property
    def lineage_manifest_path(self) -> Path:
        return ROOT_DIR / "configs" / "feature_lineage_manifest_v1.json"

    def get_feature_cols(self) -> Optional[List[str]]:
        fcols_path = settings.models_dir / "feature_cols.pkl"
        if not fcols_path.exists():
            return None
        try:
            with open(fcols_path, "rb") as f:
                cols = pickle.load(f)
            if isinstance(cols, list) and len(cols) > 0:
                return [str(c) for c in cols]
        except Exception:
            return None
        return None

    def get_lineage_manifest(self) -> Optional[Dict[str, Any]]:
        if not self.lineage_manifest_path.exists():
            return None
        try:
            with open(self.lineage_manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def get_account_feature_vector(self, account_id: str) -> Optional[Tuple[List[str], Dict[str, Any]]]:
        """Retrieve exact ordered feature column list and raw value dict for a single account."""
        fcols = self.get_feature_cols()
        matrix_path = self.feature_matrix_path
        if not fcols or not matrix_path.exists():
            return None

        if self._matrix_df is None or self._loaded_matrix_path != matrix_path:
            cols_to_read = ["account_id"] + fcols
            df = pd.read_parquet(matrix_path, columns=cols_to_read)
            self._matrix_df = df
            self._row_index = {str(aid): idx for idx, aid in enumerate(df["account_id"].values)}
            self._loaded_matrix_path = matrix_path

        idx = self._row_index.get(account_id)
        if idx is None:
            return None

        row_series = self._matrix_df.iloc[idx]
        values_by_name = {col: row_series[col] for col in fcols}
        return fcols, values_by_name


feature_lineage_service = FeatureLineageService()
