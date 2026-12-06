"""
src/fih26_engine/config.py
Central configuration, bank metadata, DuckDB out-of-core factory,
disk/RAM guardrails, and immutable protected legacy SHA-256 manifest.
"""
from __future__ import annotations

import gc
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read-only FIH26 dataset roots
FIH26_ROOT = PROJECT_ROOT / "MULE_X_COMPLETE_DATA"
D1_ROOT = FIH26_ROOT / "CORE" / "D1_Core_Banking"
D2A_ROOT = FIH26_ROOT / "CORE" / "D2A_Sahyadri_National_Bank"
D2B_ROOT = FIH26_ROOT / "CORE" / "D2B_Meridian_Bank"
D2C_ROOT = FIH26_ROOT / "CORE" / "D2C_Unnati_SFB"
D2D_ROOT = FIH26_ROOT / "CORE" / "D2D_Deccan_Urban_Cooperative"
D2E_ROOT = FIH26_ROOT / "CORE" / "D2E_Swift_Payments_Bank"
D3_ROOT = FIH26_ROOT / "CORE" / "D3_Digital_Channel_Context"
D4_ROOT = FIH26_ROOT / "CORE" / "D4_Bank_Lending_Deposits"
D5_ROOT = FIH26_ROOT / "CORE" / "D5_Lite_Sample"
S5_ROOT = FIH26_ROOT / "SUPPLEMENTARY" / "S5_Scam_Artefacts"

# Isolated FIH26 output namespaces
FEATURES_DIR = PROJECT_ROOT / "features" / "fih26"
MODELS_DIR = PROJECT_ROOT / "models" / "fih26"
OUTPUT_DIR = PROJECT_ROOT / "output" / "fih26"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions" / "fih26"
SUBMISSIONS_BASELINE_DIR = SUBMISSIONS_DIR / "baseline"
SUBMISSIONS_CANDIDATE_DIR = SUBMISSIONS_DIR / "candidate"
DUCKDB_TMP_DIR = OUTPUT_DIR / "duckdb_tmp"

# Resource guardrails (verified local machine: 15.82 GiB RAM, ~32.7 GiB free disk)
MIN_FREE_DISK_GIB = 8.0
DUCKDB_MEMORY_LIMIT = "4GB"
DUCKDB_THREADS = 4
RANDOM_SEED = 42


@dataclass(frozen=True)
class BankSpec:
    bank_id: str
    short_code: str
    name: str
    d2_root: Path
    ts_precision: str  # 'second', 'minute', 'date'
    has_d3_sessions: bool
    d2_sub_rows: int


BANKS: Dict[str, BankSpec] = {
    "BNK_1HVW7FN4W8": BankSpec(
        bank_id="BNK_1HVW7FN4W8",
        short_code="D2A",
        name="Sahyadri National Bank",
        d2_root=D2A_ROOT,
        ts_precision="second",
        has_d3_sessions=True,
        d2_sub_rows=471_949,
    ),
    "BNK_39NSYXAQ6V": BankSpec(
        bank_id="BNK_39NSYXAQ6V",
        short_code="D2B",
        name="Meridian Bank",
        d2_root=D2B_ROOT,
        ts_precision="date",
        has_d3_sessions=True,
        d2_sub_rows=336_406,
    ),
    "BNK_3KC40AK69X": BankSpec(
        bank_id="BNK_3KC40AK69X",
        short_code="D2C",
        name="Unnati SFB",
        d2_root=D2C_ROOT,
        ts_precision="second",
        has_d3_sessions=True,
        d2_sub_rows=136_418,
    ),
    "BNK_0D317PCJEW": BankSpec(
        bank_id="BNK_0D317PCJEW",
        short_code="D2D",
        name="Deccan Urban Co-op",
        d2_root=D2D_ROOT,
        ts_precision="minute",
        has_d3_sessions=False,
        d2_sub_rows=57_800,
    ),
    "BNK_1DKTCR5W5B": BankSpec(
        bank_id="BNK_1DKTCR5W5B",
        short_code="D2E",
        name="Swift Payments Bank",
        d2_root=D2E_ROOT,
        ts_precision="second",
        has_d3_sessions=False,
        d2_sub_rows=149_119,
    ),
}

BANK_IDS: List[str] = list(BANKS.keys())

# Strictly banned leakage columns (Sept-30 post-detection states or train-only labels)
BANNED_DIRECT_ACCOUNT_FEATURES = frozenset(
    {
        "status",
        "status_code_raw",
        "close_date",
        "lien_amount",
        "flag_date",
        "is_mule",
        "y_mule",
        "in_negative_registry_self",
        "has_train_lien",
        "has_train_alert",
        "has_debit_freeze",
        "has_total_freeze",
    }
)

# 11 Immutable Legacy Protected Artifacts (verified against scripts/phase1c_eval_diagnostics.py)
PROTECTED_ARTIFACT_SHA256S: Dict[str, str] = {
    "models/lgb_models.pkl": "429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7",
    "models/xgb_models.pkl": "fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf",
    "models/cb_models.pkl": "46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a",
    "models/feature_cols.pkl": "27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad",
    "models/ensemble_weights.pkl": "95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0",
    "models/best_threshold.pkl": "eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756",
    "models/score_transform.pkl": "9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b",
    "models/model_registry.json": "27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0",
    "data/serving/account_dimension.parquet": "3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419",
    "data/serving/account_predictions.parquet": "fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b",
    "features/all_features_v4.parquet": "4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149",
}


def ensure_dirs() -> None:
    for d in [
        FEATURES_DIR,
        MODELS_DIR,
        OUTPUT_DIR,
        SUBMISSIONS_BASELINE_DIR,
        SUBMISSIONS_CANDIDATE_DIR,
        DUCKDB_TMP_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def posix(p: Path) -> str:
    return str(p).replace("\\", "/")


def check_resources(stage: str = "", min_disk_gib: float = MIN_FREE_DISK_GIB) -> Dict[str, float]:
    du = shutil.disk_usage(PROJECT_ROOT)
    free_gib = du.free / (1024**3)
    proc = psutil.Process(os.getpid())
    rss_gib = proc.memory_info().rss / (1024**3)
    vm = psutil.virtual_memory()
    avail_ram_gib = vm.available / (1024**3)
    stats = {
        "stage": stage,
        "timestamp": time.time(),
        "free_disk_gib": round(free_gib, 3),
        "rss_gib": round(rss_gib, 3),
        "avail_ram_gib": round(avail_ram_gib, 3),
    }
    if free_gib < min_disk_gib:
        raise RuntimeError(
            f"[DISK GUARDRAIL] Stage '{stage}' halted: free disk {free_gib:.2f} GiB < {min_disk_gib:.2f} GiB!"
        )
    return stats


def clean_duckdb_tmp() -> None:
    if DUCKDB_TMP_DIR.exists():
        for child in DUCKDB_TMP_DIR.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            except Exception:
                pass
    gc.collect()


def make_duckdb(memory_limit: str = DUCKDB_MEMORY_LIMIT, threads: int = DUCKDB_THREADS) -> duckdb.DuckDBPyConnection:
    ensure_dirs()
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads = {threads};")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET temp_directory = '{posix(DUCKDB_TMP_DIR)}';")
    con.execute("SET max_temp_directory_size = '8GiB';")
    con.execute("SET preserve_insertion_order = false;")
    return con
