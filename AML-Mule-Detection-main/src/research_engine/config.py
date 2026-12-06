"""
src/research_engine/config.py
Central configuration, immutable resource guardrails, protected artifact paths,
and isolated output layout for the MULE-X Backend Intelligence Expansion.
"""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Dict, Any
import psutil

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# Read-only input data & conserved assets
DATA_DIR = ROOT_DIR / "data"
TXN_GLOB = (DATA_DIR / "transactions" / "batch-*" / "*.parquet").as_posix()
TXN_ADD_GLOB = (DATA_DIR / "transactions_additional" / "batch-*" / "*.parquet").as_posix()

ACCOUNTS_PATH = DATA_DIR / "accounts.parquet"
ACCOUNTS_ADD_PATH = DATA_DIR / "accounts-additional.parquet"
BRANCH_PATH = DATA_DIR / "branch.parquet"
CUSTOMERS_PATH = DATA_DIR / "customers.parquet"
LINKAGE_PATH = DATA_DIR / "customer_account_linkage.parquet"
DEMOGRAPHICS_PATH = DATA_DIR / "demographics.parquet"
PRODUCT_DETAILS_PATH = DATA_DIR / "product_details.parquet"
TRAIN_LABELS_PATH = DATA_DIR / "train_labels.parquet"
TEST_ACCOUNTS_PATH = DATA_DIR / "test_accounts.parquet"

SERVING_DIR = DATA_DIR / "serving"
GRAPH_V1_DIR = DATA_DIR / "graph_v1"
LEGACY_V4_FEATURES_PATH = ROOT_DIR / "features" / "all_features_v4.parquet"
LEGACY_MODELS_DIR = ROOT_DIR / "models"
TRANSFORMER_OOF_DIR = ROOT_DIR / "output" / "temporal_transformer_oof_v1"
EVAL_V2_OOF_PATH = ROOT_DIR / "output" / "evaluation_v2" / "oof_comparison_96091.parquet"

# Strict protected artifacts (read-only lock; never mutated)
PROTECTED_ARTIFACTS = (
    "models/lgb_models.pkl",
    "models/xgb_models.pkl",
    "models/cb_models.pkl",
    "models/feature_cols.pkl",
    "models/ensemble_weights.pkl",
    "models/best_threshold.pkl",
    "models/score_transform.pkl",
    "models/model_registry.json",
    "data/serving/account_dimension.parquet",
    "data/serving/account_predictions.parquet",
    "features/all_features_v4.parquet",
)

# Isolated Research Outputs
V5_FEATURES_DIR = ROOT_DIR / "features" / "v5_research"
V5_MODULES_DIR = V5_FEATURES_DIR / "modules"
V5_PILOT_MODULES_DIR = V5_FEATURES_DIR / "pilot_modules"
V5_FOLD_NO_DIR = V5_FEATURES_DIR / "fold_n_o"
V5_PILOT_FOLD_NO_DIR = V5_FEATURES_DIR / "pilot_fold_n_o"
V5_GRAPH_DIR = V5_FEATURES_DIR / "graph"

RESEARCH_MODELS_DIR = ROOT_DIR / "models" / "research_v2"
RESEARCH_OUTPUT_DIR = ROOT_DIR / "output" / "research_v2"
DUCKDB_TMP_DIR = RESEARCH_OUTPUT_DIR / "_duckdb_tmp"
REPORTS_DIR = ROOT_DIR / "reports"

# Canonical Protocol & Reproducibility Constants
OBSERVATION_CUTOFF_ISO = "2025-06-30T23:59:59Z"
OBSERVATION_CUTOFF_SQL = "2025-06-30 23:59:59"
N_SPLITS = 5
RANDOM_SEED = 42
NUM_COHORTS = 8

# Reconciled Host Resource Budgets (15.82 GiB Total RAM, ~5.4 GiB Avail -> 3.5 GB DuckDB Cap + 8 GiB Disk Reserve)
DUCKDB_MEMORY_LIMIT = "3500MB"
DUCKDB_THREADS = 2
MIN_FREE_DISK_BYTES = 8 * (1024 ** 3)  # 8.0 GiB hard floor abort
MAX_PYTHON_RSS_GB = 2.5

# Strict Leakage / Forbidden Column Guards
FORBIDDEN_TARGET_OR_LEAKAGE_COLS = frozenset({
    "is_mule",
    "mule_flag_date",
    "alert_reason",
    "flagged_by_branch",
    "effective_cutoff_ts",
    "fold_id",
    "f_account_frozen",
    "f_ever_frozen",
    "f_freeze_unfreeze",
    "f_days_frozen",
    "freeze_date",
    "unfreeze_date",
})

FORBIDDEN_DEMOGRAPHIC_COLS = frozenset({
    "name",
    "phone_number",
    "address",
    "gender",
    "date_of_birth",
    "nri_flag",
})


def ensure_research_dirs() -> None:
    for d in (
        V5_FEATURES_DIR,
        V5_MODULES_DIR,
        V5_PILOT_MODULES_DIR,
        V5_FOLD_NO_DIR,
        V5_PILOT_FOLD_NO_DIR,
        V5_GRAPH_DIR,
        RESEARCH_MODELS_DIR,
        RESEARCH_OUTPUT_DIR,
        DUCKDB_TMP_DIR,
        REPORTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def check_resource_guardrails(stage_name: str = "step") -> Dict[str, Any]:
    """Enforce disk reserve circuit breaker and record current Python RSS & temp disk spill telemetry."""
    usage = shutil.disk_usage(str(ROOT_DIR))
    free_gb = round(usage.free / (1024 ** 3), 3)
    rss_gb = round(psutil.Process().memory_info().rss / (1024 ** 3), 3)
    tmp_bytes = sum(f.stat().st_size for f in DUCKDB_TMP_DIR.rglob("*") if f.is_file()) if DUCKDB_TMP_DIR.exists() else 0
    tmp_mb = round(tmp_bytes / (1024 ** 2), 2)
    if usage.free < MIN_FREE_DISK_BYTES:
        raise RuntimeError(
            f"DISK CIRCUIT BREAKER at '{stage_name}': free={free_gb:.2f} GiB < 8.00 GiB hard reserve."
        )
    return {"stage": stage_name, "free_disk_gib": free_gb, "python_rss_gib": rss_gb, "duckdb_tmp_mb": tmp_mb}


def clean_duckdb_tmp() -> None:
    """Purge transient DuckDB out-of-core spill directory safely."""
    if DUCKDB_TMP_DIR.exists():
        shutil.rmtree(DUCKDB_TMP_DIR, ignore_errors=True)
    DUCKDB_TMP_DIR.mkdir(parents=True, exist_ok=True)
