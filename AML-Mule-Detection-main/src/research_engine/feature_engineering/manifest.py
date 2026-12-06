"""
src/research_engine/feature_engineering/manifest.py
Feature Manifest builder & validation guard for all 16 modules (A..P).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from src.research_engine.config import (
    FORBIDDEN_DEMOGRAPHIC_COLS,
    FORBIDDEN_TARGET_OR_LEAKAGE_COLS,
    RESEARCH_OUTPUT_DIR,
)


@dataclass
class FeatureSpec:
    feature_name: str
    module: str
    formula: str
    description: str
    input_columns: str
    source_table: str
    behavioural_pattern: str
    aggregation_grain: str = "account_id"
    temporal_cutoff: str = "protocol_effective_cutoff"
    null_behavior: str = "0.0_or_explicit_coverage"
    leakage_risk: str = "NONE"
    computational_complexity: str = "O(N_txns)"
    implementation_status: str = "IMPLEMENTED"
    missing_pct: float = 0.0
    duplicate_status: str = "UNIQUE"
    leakage_status: str = "PASS"
    importance_gain: float = 0.0
    shap_mean_abs: float = 0.0
    ablation_status: str = "CANDIDATE"


def validate_and_register_module_df(
    df: pd.DataFrame,
    specs: List[FeatureSpec],
    out_parquet: Path,
    *,
    expected_rows: int | None = None,
) -> List[Dict]:
    """Enforce schema, row count, Inf/duplicate/forbidden guards, and atomically persist float32 Parquet."""
    assert "account_id" in df.columns
    assert df.columns.is_unique, f"Duplicate column names in {out_parquet.name}"
    assert df["account_id"].is_unique, f"Duplicate account_id in {out_parquet.name}"
    if expected_rows is not None:
        assert len(df) == expected_rows, f"Row count mismatch in {out_parquet.name}: got {len(df)}, expected {expected_rows}"

    feat_cols = [c for c in df.columns if c != "account_id"]
    for c in feat_cols:
        assert c not in FORBIDDEN_TARGET_OR_LEAKAGE_COLS, f"Leakage column forbidden: {c}"
        assert c not in FORBIDDEN_DEMOGRAPHIC_COLS, f"Demographic column forbidden: {c}"
        if pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype("float32")
        elif pd.api.types.is_numeric_dtype(df[c]):
            arr = df[c].to_numpy(dtype=np.float64)
            assert not np.isinf(arr).any(), f"Inf values detected in {out_parquet.name}:{c}"
            df[c] = df[c].astype("float32")

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_parquet.with_suffix(".tmp.parquet")
    df.to_parquet(tmp_p, index=False)
    tmp_p.replace(out_parquet)

    spec_map = {s.feature_name: s for s in specs}
    rows = []
    n = max(len(df), 1)
    for col in feat_cols:
        miss = round(float(df[col].isna().sum()) / n * 100.0, 4)
        spec = spec_map.get(col)
        if spec is None:
            spec = FeatureSpec(
                feature_name=col,
                module="UNSPECIFIED",
                formula=col,
                description=col,
                input_columns="derived",
                source_table="transactions/static",
                behavioural_pattern="aml_signal",
            )
        spec.missing_pct = miss
        rows.append(asdict(spec))
    return rows


def save_feature_manifest(rows: List[Dict], path: Path | None = None) -> Path:
    out_p = path or (RESEARCH_OUTPUT_DIR / "feature_manifest.csv")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_p, index=False)
    return out_p
