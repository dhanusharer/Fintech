"""
src/research_engine/nested_v3/config_v3.py
Versioned, strictly isolated directories for Remediation R0 (`research_v3_nested`).
Never touches production serving artifacts or historical `output/research_v2/` outputs.
"""
from __future__ import annotations

from pathlib import Path
from src.research_engine.config import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    EVAL_V2_OOF_PATH,
    FORBIDDEN_DEMOGRAPHIC_COLS,
    FORBIDDEN_TARGET_OR_LEAKAGE_COLS,
    GRAPH_V1_DIR,
    LEGACY_MODELS_DIR,
    LEGACY_V4_FEATURES_PATH,
    N_SPLITS,
    PROTECTED_ARTIFACTS,
    RANDOM_SEED,
    RESEARCH_OUTPUT_DIR,
    ROOT_DIR,
    V5_FEATURES_DIR,
)

V3_OUTPUT_DIR = ROOT_DIR / "output" / "research_v3_nested"
V3_MODELS_DIR = ROOT_DIR / "models" / "research_v3_nested"
V3_FOLD_NO_DIR = V3_OUTPUT_DIR / "fold_n_o"
V3_MANIFEST_DIR = V3_OUTPUT_DIR / "manifests"
V3_REPORTS_DIR = ROOT_DIR / "reports" / "remediation_r0"


def ensure_v3_dirs() -> None:
    for d in (V3_OUTPUT_DIR, V3_MODELS_DIR, V3_FOLD_NO_DIR, V3_MANIFEST_DIR, V3_REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
