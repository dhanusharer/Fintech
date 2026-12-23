"""
tests/e2e_phase1c/conftest.py
Shared pytest fixtures, marker registration, singleton-safe synthetic multi-partition
Parquet & serving store workspace (`e2e_workspace`), and read-only governance helpers
for Phase 1C Opaque-Box E2E Tests (Tiers 1-4).
"""
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional
import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from src.core.config import ROOT_DIR, settings
from src.data.store import account_store
from src.data.transactions import transaction_reader
from src.main import app
from src.ml.motifs import transaction_semantics
from src.services.motif_service import motif_service
from src.services.sensitivity import sensitivity_service


FIXED_GEN_TS = "2026-11-26T16:00:00Z"
OBSERVATION_CUTOFF_UTC = "2025-06-30T23:59:59Z"
DATASET_HISTORY_START_UTC = "2020-07-01T00:00:00Z"

# Synthetic E2E account IDs (zero real customer PII)
ACCT_LOW_ZERO = "ACCT_E2E_010_LOW_ZERO"
ACCT_SHORT_HIST = "ACCT_E2E_020_SHORT_HIST"
ACCT_LEFT_CENSOR = "ACCT_E2E_030_LEFT_CENSOR"
ACCT_BOUNDARY = "ACCT_E2E_040_BOUNDARY"
ACCT_NEG_AMBIG = "ACCT_E2E_050_NEG_AMBIG"
ACCT_GAP72 = "ACCT_E2E_060_GAP72"
ACCT_GAP168 = "ACCT_E2E_065_GAP168"
ACCT_SIX_MOTIFS = "ACCT_E2E_070_SIX_MOTIFS"
ACCT_RG1 = "ACCT_E2E_080_RG1"
ACCT_REP_CLUSTER = "ACCT_E2E_090_REP_CLUSTER"
ACCT_RG2 = "ACCT_E2E_100_RG2"
ACCT_HIGH_LAYER = "ACCT_E2E_110_HIGH_LAYER"
ACCT_TAIL_ONLY = "ACCT_E2E_120_TAIL_ONLY"

ALL_SYNTHETIC_ACCOUNTS = [
    ACCT_LOW_ZERO,
    ACCT_SHORT_HIST,
    ACCT_LEFT_CENSOR,
    ACCT_BOUNDARY,
    ACCT_NEG_AMBIG,
    ACCT_GAP72,
    ACCT_GAP168,
    ACCT_SIX_MOTIFS,
    ACCT_RG1,
    ACCT_REP_CLUSTER,
    ACCT_RG2,
    ACCT_HIGH_LAYER,
    ACCT_TAIL_ONLY,
]

# Authoritative Phase 1B Baseline Protected SHA-256 Checksums (All 11)
PROTECTED_ARTIFACT_SHA256: Dict[str, str] = {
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

FORBIDDEN_PII_AND_LABEL_TOKENS = [
    "masked_name",
    "masked_phone",
    "masked_address",
    "customer_name",
    "phone_number",
    "pan_number",
    "aadhaar",
    "email",
    "is_mule",
    "mule_label",
    "mcc_code",
]


def pytest_configure(config: pytest.Config) -> None:
    markers = [
        "tier1: Tier 1 isolated feature coverage (happy path)",
        "tier2: Tier 2 boundary, negative, and corner cases",
        "tier3: Tier 3 cross-feature pairwise combinations",
        "tier4: Tier 4 real-world AML-Mule-Detection E2E workflows",
        "baseline: Runnable immediately against Phase 1A/1B baseline codebase",
        "phase1c_m1: Phase 1C Milestone M1 partition coverage & equivalence contracts",
        "phase1c_m2: Phase 1C Milestone M2 episode quality & lossless evidence ledger contracts",
        "phase1c_m3: Phase 1C Milestone M3 bounded API pagination, thread-safe cache & progressive UI",
        "phase1c_m4: Phase 1C Milestone M4 out-of-core batch architecture & dry-run runner",
        "phase1c_m5: Phase 1C Milestone M5 scientific evaluation design & robustness claim separation",
    ]
    for m in markers:
        config.addinivalue_line("markers", m)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_tx(
    tid: str,
    ts: str,
    amt: float,
    txn_type: str = "C",
    cp: Optional[str] = "CP_001",
    channel: str = "UPC",
    account_id: str = ACCT_LOW_ZERO,
    mcc: int = 5411,
) -> Dict[str, Any]:
    return {
        "transaction_id": tid,
        "account_id": account_id,
        "transaction_timestamp": ts,
        "mcc_code": mcc,
        "channel": channel,
        "amount": float(amt),
        "txn_type": txn_type,
        "counterparty_id": cp,
    }


def duckdb_full_scan_account(txn_files: List[str], account_id: str) -> pd.DataFrame:
    """Independent DuckDB full-partition SQL query (no footer pruning) as oracle."""
    posix_files = [Path(p).as_posix() for p in txn_files]
    con = duckdb.connect()
    try:
        return con.execute(
            "SELECT transaction_id, account_id, transaction_timestamp, mcc_code, channel, "
            "amount, txn_type, counterparty_id "
            "FROM read_parquet(?) WHERE account_id = ?",
            [posix_files, account_id],
        ).df()
    finally:
        con.close()


def _build_synthetic_transactions() -> Dict[str, pd.DataFrame]:
    """Build deterministic multi-partition transaction frames with zero PII."""
    p1_rows: List[Dict[str, Any]] = []
    p2_rows: List[Dict[str, Any]] = []
    p3_rg0_rows: List[Dict[str, Any]] = []
    p3_rg1_rows: List[Dict[str, Any]] = []
    p396_rows: List[Dict[str, Any]] = []

    # 1. ACCT_LOW_ZERO: low activity across part_0001 + spillover in part_0396 -> 0 motifs
    for i in range(8):
        dt = datetime(2024, 1, 5, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=i * 18)
        p1_rows.append(
            make_tx(
                f"TX_LOW_{i:02d}",
                dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                150.0 + i * 10,
                "C" if i % 2 == 0 else "D",
                f"CP_LOW_{i % 2}",
                account_id=ACCT_LOW_ZERO,
            )
        )
    for i in range(2):
        dt = datetime(2024, 6, 10, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=i * 20)
        p396_rows.append(
            make_tx(
                f"TX_LOW_TAIL_{i:02d}",
                dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                200.0,
                "C",
                f"CP_LOW_{i}",
                account_id=ACCT_LOW_ZERO,
            )
        )

    # 2. ACCT_SHORT_HIST: < 7 days observed span -> INSUFFICIENT_HISTORY
    for i in range(4):
        dt = datetime(2025, 5, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=i)
        p1_rows.append(
            make_tx(
                f"TX_SHORT_{i:02d}",
                dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                1200.0,
                "C",
                f"CP_SH_{i}",
                account_id=ACCT_SHORT_HIST,
            )
        )

    # 3. ACCT_LEFT_CENSOR: opened 2018-01-15 (< 2020-07-01), no >= 90d gap post-2020-07-01
    for i, day_offset in enumerate([4, 30, 58, 86, 114, 128]):
        dt = datetime(2020, 7, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=day_offset)
        p1_rows.append(
            make_tx(
                f"TX_LC_{i:02d}",
                dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                1000.0,
                "C" if i % 2 == 0 else "D",
                f"CP_LC_{i % 2}",
                account_id=ACCT_LEFT_CENSOR,
            )
        )

    # 4. ACCT_BOUNDARY: sequential boundary spanning part_0001 and part_0002
    p1_rows.extend([
        make_tx("TX_BND_BASE", "2025-04-01T10:00:00Z", 1000.0, "C", "CP_BND_BASE", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_SYS", "2025-04-15T10:00:00Z", 250.0, "C", "BANK_INTEREST", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_DUP", "2025-04-20T10:00:00Z", 500.0, "C", "CP_BND_DUP", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_FI_0", "2025-05-10T10:00:00Z", 5000.0, "C", "CP_BND_1", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_FI_1", "2025-05-10T11:00:00Z", 5000.0, "C", "CP_BND_2", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_FI_2", "2025-05-10T12:00:00Z", 5000.0, "C", "CP_BND_3", account_id=ACCT_BOUNDARY),
    ])
    p2_rows.extend([
        make_tx("TX_BND_DUP", "2025-04-20T10:00:00Z", 500.0, "C", "CP_BND_DUP", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_FI_3", "2025-05-10T13:00:00Z", 5000.0, "C", "CP_BND_4", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_FI_4", "2025-05-10T14:00:00Z", 5000.0, "C", "CP_BND_5", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_FI_5", "2025-05-10T15:00:00Z", 5000.0, "C", "CP_BND_6", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_NEG", "2025-05-10T16:00:00Z", -1500.0, "D", "CP_BND_REV", channel="UPC", account_id=ACCT_BOUNDARY),
        make_tx("TX_BND_OUT", "2025-05-10T17:00:00Z", 25000.0, "D", "CP_BND_OUT", account_id=ACCT_BOUNDARY),
    ])

    # 5. ACCT_NEG_AMBIG: negative reversals + BANK_INTEREST + unrecognized txn_type="X"
    p2_rows.extend([
        make_tx("TX_NA_0", "2025-04-01T10:00:00Z", 5000.0, "C", "CP_NA_0", account_id=ACCT_NEG_AMBIG),
        make_tx("TX_NA_1", "2025-04-10T10:00:00Z", -2000.0, "C", "CP_NA_1", channel="UPC", account_id=ACCT_NEG_AMBIG),
        make_tx("TX_NA_2", "2025-04-11T10:00:00Z", -1000.0, "D", "CP_NA_2", channel="UPD", account_id=ACCT_NEG_AMBIG),
        make_tx("TX_NA_SYS", "2025-04-12T10:00:00Z", 300.0, "C", "BANK_INTEREST", account_id=ACCT_NEG_AMBIG),
        make_tx("TX_NA_AMB", "2025-04-20T10:00:00Z", 4000.0, "X", "CP_NA_3", account_id=ACCT_NEG_AMBIG),
    ])

    # 6. ACCT_GAP72: exact 72h00m00s merge vs 72h00m01s split (BURST_ACTIVITY)
    base_g72 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    for i in range(25):
        p2_rows.append(
            make_tx(
                f"TX_G72_H_{i:02d}",
                (base_g72 + timedelta(days=i * 3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                500.0,
                "C",
                f"CP_G72_H_{i % 3}",
                account_id=ACCT_GAP72,
            )
        )
    for k in range(8):
        ts = datetime(2025, 5, 1, 0, 0, 0, tzinfo=timezone.utc) + timedelta(hours=k)
        if k == 7:
            ts = datetime(2025, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        p2_rows.append(make_tx(f"TX_G72_B1_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 1000.0, "D", f"CP_G72_1_{k}", account_id=ACCT_GAP72))
    for k in range(8):
        ts = datetime(2025, 5, 4, 12, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=k * 30)
        if k == 7:
            ts = datetime(2025, 5, 4, 16, 0, 0, tzinfo=timezone.utc)
        p2_rows.append(make_tx(f"TX_G72_B2_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 1000.0, "D", f"CP_G72_2_{k}", account_id=ACCT_GAP72))
    for k in range(8):
        ts = datetime(2025, 5, 7, 16, 0, 1, tzinfo=timezone.utc) + timedelta(minutes=k * 20)
        p2_rows.append(make_tx(f"TX_G72_B3_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 1000.0, "D", f"CP_G72_3_{k}", account_id=ACCT_GAP72))

    # 7. ACCT_GAP168: exact 168h00m00s merge vs 168h00m01s split (REPEATED_AMOUNT_PATTERN)
    for i in range(6):
        dt = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=i * 4)
        p2_rows.append(make_tx(f"TX_G168_H_{i}", dt.strftime("%Y-%m-%dT%H:%M:%SZ"), 100.0 + i, "C", f"CP_G168_H_{i}", account_id=ACCT_GAP168))
    for k in range(5):
        ts = datetime(2025, 2, 1, 0, 0, 0, tzinfo=timezone.utc) + timedelta(hours=k)
        p2_rows.append(make_tx(f"TX_G168_C1_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 5000.0, "D", f"CP_G168_1_{k}", account_id=ACCT_GAP168))
    for k in range(5):
        ts = datetime(2025, 2, 8, 4, 0, 0, tzinfo=timezone.utc) + timedelta(hours=k)
        p2_rows.append(make_tx(f"TX_G168_C2_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 5000.0, "D", f"CP_G168_2_{k}", account_id=ACCT_GAP168))
    for k in range(5):
        ts = datetime(2025, 2, 15, 8, 0, 1, tzinfo=timezone.utc) + timedelta(hours=k)
        p2_rows.append(make_tx(f"TX_G168_C3_{k}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 5000.0, "D", f"CP_G168_3_{k}", account_id=ACCT_GAP168))

    # 8. ACCT_SIX_MOTIFS: triggers all 6 motif types cleanly
    p2_rows.append(make_tx("TX_6M_DORM_PRE", "2024-09-01T10:00:00Z", 500.0, "C", "CP_6M_PRE", account_id=ACCT_SIX_MOTIFS))
    p2_rows.append(make_tx("TX_6M_DORM_A1", "2025-01-10T10:00:00Z", 2000.0, "C", "CP_6M_DA1", account_id=ACCT_SIX_MOTIFS))
    p2_rows.append(make_tx("TX_6M_DORM_A2", "2025-01-11T10:00:00Z", 1500.0, "D", "CP_6M_DA2", account_id=ACCT_SIX_MOTIFS))
    for i in range(20):
        dt = datetime(2025, 2, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=i)
        p2_rows.append(make_tx(f"TX_6M_BASE_{i:02d}", dt.strftime("%Y-%m-%dT%H:%M:%SZ"), 200.0 + i, "C", f"CP_6M_B_{i % 2}", account_id=ACCT_SIX_MOTIFS))
    for i in range(6):
        p2_rows.append(make_tx(f"TX_6M_FI1_{i}", f"2025-03-10T1{i}:00:00Z", 3000.0 + i * 10, "C", f"CP_6M_FI1_{i}", account_id=ACCT_SIX_MOTIFS))
    for i in range(6):
        p2_rows.append(make_tx(f"TX_6M_FO_{i}", f"2025-04-10T1{i}:00:00Z", 3000.0 + i * 10, "D", f"CP_6M_FO_{i}", account_id=ACCT_SIX_MOTIFS))
    p2_rows.append(make_tx("TX_6M_RAP_IN", "2025-05-10T10:00:00Z", 40000.0, "C", "CP_6M_RIN", account_id=ACCT_SIX_MOTIFS))
    p2_rows.append(make_tx("TX_6M_RAP_OUT", "2025-05-10T12:00:00Z", 36000.0, "D", "CP_6M_ROUT", account_id=ACCT_SIX_MOTIFS))
    for i in range(5):
        p2_rows.append(make_tx(f"TX_6M_REP_{i}", f"2025-06-10T1{i}:00:00Z", 7500.0, "D", f"CP_6M_REP_{i}", account_id=ACCT_SIX_MOTIFS))
    for i in range(6):
        p2_rows.append(make_tx(f"TX_6M_FI2_{i}", f"2025-06-20T1{i}:00:00Z", 2500.0 + i * 10, "C", f"CP_6M_FI2_{i}", account_id=ACCT_SIX_MOTIFS))

    # 9. ACCT_RG1 (part_0003 RG 0): clean FAN_OUT
    p3_rg0_rows.append(make_tx("TX_RG1_BASE", "2025-04-01T10:00:00Z", 50000.0, "C", "CP_RG1_SEED", account_id=ACCT_RG1))
    for i in range(6):
        p3_rg0_rows.append(make_tx(f"TX_RG1_FO_{i}", f"2025-05-12T1{i}:00:00Z", 4000.0, "D", f"CP_RG1_D_{i}", account_id=ACCT_RG1))

    # 10. ACCT_REP_CLUSTER (part_0003 RG 0): overlapping repeated-amount clusters + >25 & >50 truncation
    p3_rg0_rows.append(make_tx("TX_RC_BASE", "2025-01-01T10:00:00Z", 100.0, "C", "CP_RC_0", account_id=ACCT_REP_CLUSTER))
    for i in range(5):
        p3_rg0_rows.append(make_tx(f"TX_RC_A_{i}", f"2025-03-01T1{i}:00:00Z", 500.0, "D", f"CP_RCA_{i}", account_id=ACCT_REP_CLUSTER))
        p3_rg0_rows.append(make_tx(f"TX_RC_B_{i}", f"2025-03-01T1{i}:30:00Z", 1000.0, "D", f"CP_RCB_{i}", account_id=ACCT_REP_CLUSTER))
    # Two chained FAN_IN windows within 72h with 30 distinct txns each -> instance >25, episode >50
    for i in range(30):
        ts = datetime(2025, 4, 1, 0, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=i * 30)
        p3_rg0_rows.append(make_tx(f"TX_RC_BIG1_{i:02d}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 2000.0, "C", f"CP_BIG1_{i:02d}", account_id=ACCT_REP_CLUSTER))
    for i in range(30):
        ts = datetime(2025, 4, 3, 0, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=i * 30)
        p3_rg0_rows.append(make_tx(f"TX_RC_BIG2_{i:02d}", ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 2000.0, "C", f"CP_BIG2_{i:02d}", account_id=ACCT_REP_CLUSTER))

    # 11. ACCT_RG2 (part_0003 RG 1): clean RAPID_INFLOW_OUTFLOW
    p3_rg1_rows.extend([
        make_tx("TX_RG2_B0", "2025-04-01T10:00:00Z", 1000.0, "C", "CP_RG2_0", account_id=ACCT_RG2),
        make_tx("TX_RG2_B1", "2025-04-05T10:00:00Z", 1000.0, "C", "CP_RG2_1", account_id=ACCT_RG2),
        make_tx("TX_RG2_IN", "2025-05-10T10:00:00Z", 30000.0, "C", "CP_RG2_IN", account_id=ACCT_RG2),
        make_tx("TX_RG2_OUT", "2025-05-10T13:00:00Z", 27000.0, "D", "CP_RG2_OUT", account_id=ACCT_RG2),
    ])

    # 12. ACCT_HIGH_LAYER (part_0003 RG 1 + part_0396 spillover & post-cutoff):
    #     21 episodes x 5 RAPID_INFLOW_OUTFLOW pairs = 105 RAPID motifs + 3 FAN_IN + 1 FAN_OUT + post-cutoff
    lay_start = datetime(2024, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
    for b in range(21):
        for p in range(5):
            dt_in = lay_start + timedelta(days=b * 8 + p)
            dt_out = dt_in + timedelta(hours=2)
            p3_rg1_rows.append(
                make_tx(
                    f"TX_HL_R_{b:02d}_{p}_IN",
                    dt_in.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    20000.0,
                    "C",
                    f"CP_HL_IN_{b}_{p}",
                    account_id=ACCT_HIGH_LAYER,
                )
            )
            p3_rg1_rows.append(
                make_tx(
                    f"TX_HL_R_{b:02d}_{p}_OUT",
                    dt_out.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    18000.0,
                    "D",
                    f"CP_HL_OUT_{b}_{p}",
                    account_id=ACCT_HIGH_LAYER,
                )
            )
    for ep_idx in range(3):
        base_fi = datetime(2025, 4, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(days=ep_idx * 5)
        for k in range(5):
            p3_rg1_rows.append(
                make_tx(
                    f"TX_HL_FI_{ep_idx}_{k}",
                    (base_fi + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    3000.0,
                    "C",
                    f"CP_HL_FI_{ep_idx}_{k}",
                    account_id=ACCT_HIGH_LAYER,
                )
            )
    # Split FAN_OUT across part_0003 RG 1 (3 rows) and part_0396 (2 rows incl exact cutoff 23:59:59Z)
    for k in range(3):
        p3_rg1_rows.append(
            make_tx(
                f"TX_HL_FO_{k}",
                f"2025-06-30T1{k + 6}:00:00Z",
                3000.0,
                "D",
                f"CP_HL_FO_{k}",
                account_id=ACCT_HIGH_LAYER,
            )
        )
    p396_rows.extend([
        make_tx("TX_HL_FO_3", "2025-06-30T22:00:00Z", 3000.0, "D", "CP_HL_FO_3", account_id=ACCT_HIGH_LAYER),
        make_tx("TX_HL_FO_4", "2025-06-30T23:59:59Z", 3000.0, "D", "CP_HL_FO_4", account_id=ACCT_HIGH_LAYER),
        make_tx("TX_HL_POST_1", "2025-07-01T00:00:00Z", 50000.0, "C", "CP_HL_P1", account_id=ACCT_HIGH_LAYER),
        make_tx("TX_HL_POST_2", "2025-07-05T12:00:00Z", 50000.0, "D", "CP_HL_P2", account_id=ACCT_HIGH_LAYER),
        make_tx("TX_HL_POST_3", "2025-07-10T18:00:00Z", 50000.0, "C", "CP_HL_P3", account_id=ACCT_HIGH_LAYER),
    ])

    # 13. ACCT_TAIL_ONLY: present only in part_0396
    p396_rows.extend([
        make_tx("TX_TAIL_B0", "2025-05-01T10:00:00Z", 1000.0, "C", "CP_TAIL_0", account_id=ACCT_TAIL_ONLY),
        make_tx("TX_TAIL_B1", "2025-05-05T10:00:00Z", 1000.0, "C", "CP_TAIL_1", account_id=ACCT_TAIL_ONLY),
        make_tx("TX_TAIL_IN", "2025-06-15T10:00:00Z", 25000.0, "C", "CP_TAIL_IN", account_id=ACCT_TAIL_ONLY),
        make_tx("TX_TAIL_OUT", "2025-06-15T13:00:00Z", 22000.0, "D", "CP_TAIL_OUT", account_id=ACCT_TAIL_ONLY),
        make_tx("TX_TAIL_POST", "2025-07-02T00:00:00Z", 15000.0, "C", "CP_TAIL_P", account_id=ACCT_TAIL_ONLY),
    ])

    return {
        "p1": pd.DataFrame(p1_rows),
        "p2": pd.DataFrame(p2_rows),
        "p3_rg0": pd.DataFrame(p3_rg0_rows),
        "p3_rg1": pd.DataFrame(p3_rg1_rows),
        "p396": pd.DataFrame(p396_rows),
    }


def _build_synthetic_serving_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    dim_rows = []
    pred_rows = []
    for idx, aid in enumerate(ALL_SYNTHETIC_ACCOUNTS):
        opening_date = "2018-01-15" if aid == ACCT_LEFT_CENSOR else "2023-01-10"
        score = 0.88 if aid in {ACCT_HIGH_LAYER, ACCT_SIX_MOTIFS, ACCT_BOUNDARY} else 0.12
        tier = "HIGH" if score >= 0.7 else "LOW"
        dim_rows.append(
            {
                "account_id": aid,
                "customer_id": f"CUST_E2E_{idx // 2:03d}",
                "customer_age": 34.0,
                "relationship_years": 3.5,
                "gender": "M",
                "account_status": "active",
                "product_family": "S",
                "product_code": 101,
                "scheme_code": "REGULAR",
                "account_opening_date": opening_date,
                "account_age_days": 850,
                "avg_balance": 12500.0,
                "monthly_avg_balance": 11800.0,
                "masked_name": "A**** B****",
                "masked_phone": "+91 ******0001",
                "masked_address": "***, TestCity, TS",
                "pan_available_bool": True,
                "aadhaar_available_bool": True,
                "kyc_compliant_bool": True,
                "last_kyc_date": "2024-12-01",
                "last_mobile_update_date": "2024-11-15",
                "days_since_mobile_update": 227,
                "days_since_kyc": 211,
                "freeze_date": None,
                "unfreeze_date": None,
                "branch_code": 1001,
                "branch_city": "TestCity",
                "branch_state": "TS",
                "branch_type": "urban",
                "branch_turnover": 5000000.0,
                "digital_footprint_score": 3,
                "split": "test",
            }
        )
        pred_rows.append(
            {
                "account_id": aid,
                "model_score": score,
                "calibrated_probability": score,
                "risk_tier": tier,
                "top_indicator": "rapid_pass_through" if score >= 0.7 else "normal_activity",
                "model_version": "v7_GBDT_Ensemble",
                "policy_version": "policy_v1",
                "scored_at": "2026-11-25T00:00:00Z",
            }
        )
    return pd.DataFrame(dim_rows), pd.DataFrame(pred_rows)


@dataclass
class E2EWorkspace:
    root: Path
    data_dir: Path
    serving_dir: Path
    txn_dir: Path
    txn_files: List[str]
    client: TestClient


@pytest.fixture(scope="session")
def _synthetic_e2e_bundle(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    root = tmp_path_factory.mktemp("e2e_phase1c_bundle")
    data_dir = root / "data"
    serving_dir = data_dir / "serving"
    b1_dir = data_dir / "transactions" / "batch-1"
    b2_dir = data_dir / "transactions" / "batch-2"
    b4_dir = data_dir / "transactions" / "batch-4"
    add_b1 = data_dir / "transactions_additional" / "batch-1"
    add_b4 = data_dir / "transactions_additional" / "batch-4"

    for d in (serving_dir, b1_dir, b2_dir, b4_dir, add_b1, add_b4):
        d.mkdir(parents=True, exist_ok=True)

    dim_df, pred_df = _build_synthetic_serving_dfs()
    dim_df.to_parquet(serving_dir / "account_dimension.parquet", index=False)
    pred_df.to_parquet(serving_dir / "account_predictions.parquet", index=False)

    tx_frames = _build_synthetic_transactions()
    p1 = b1_dir / "part_0001.parquet"
    p2 = b1_dir / "part_0002.parquet"
    p3 = b2_dir / "part_0003.parquet"
    p396 = b4_dir / "part_0396.parquet"

    pq.write_table(pa.Table.from_pandas(tx_frames["p1"], preserve_index=False), p1, write_statistics=True)
    pq.write_table(pa.Table.from_pandas(tx_frames["p2"], preserve_index=False), p2, write_statistics=True)

    t_rg0 = pa.Table.from_pandas(tx_frames["p3_rg0"], preserve_index=False)
    t_rg1 = pa.Table.from_pandas(tx_frames["p3_rg1"], preserve_index=False)
    with pq.ParquetWriter(p3, t_rg0.schema, write_statistics=True) as writer:
        writer.write_table(t_rg0)
        writer.write_table(t_rg1)

    pq.write_table(pa.Table.from_pandas(tx_frames["p396"], preserve_index=False), p396, write_statistics=True)

    # Partial transactions_additional coverage: present for batch-1 and split part_0310a/b, absent for batch-2/part_0396
    add_dummy = pa.Table.from_pandas(pd.DataFrame({"transaction_id": ["TX_DUMMY"], "ip_hash": ["000"]}), preserve_index=False)
    pq.write_table(add_dummy, add_b1 / "part_0001.parquet", write_statistics=True)
    pq.write_table(add_dummy, add_b1 / "part_0002.parquet", write_statistics=True)
    pq.write_table(add_dummy, add_b4 / "part_0310a.parquet", write_statistics=True)
    pq.write_table(add_dummy, add_b4 / "part_0310b.parquet", write_statistics=True)

    return {
        "root": root,
        "data_dir": data_dir,
        "serving_dir": serving_dir,
        "txn_dir": data_dir / "transactions",
        "txn_files": [str(p1), str(p2), str(p3), str(p396)],
    }


@pytest.fixture()
def e2e_workspace(_synthetic_e2e_bundle: Dict[str, Any]) -> E2EWorkspace:
    """
    Singleton-safe fixture pointing settings + account_store + transaction_reader + caches
    to the deterministic synthetic multi-partition workspace, restoring exact prior state on teardown.
    """
    # Snapshot settings
    orig_data_dir = settings.data_dir
    orig_serving_dir = settings.serving_dir
    orig_models_dir = settings.models_dir

    # Snapshot account_store
    orig_as_dim = account_store._dim_df
    orig_as_pred = account_store._pred_df
    orig_as_joined = account_store._joined_df
    orig_as_idx = account_store._id_index
    orig_as_loaded = account_store._loaded
    orig_as_qcache = OrderedDict(account_store._query_cache)

    # Snapshot transaction_reader
    orig_tr_ds = transaction_reader._dataset
    orig_tr_init = transaction_reader._initialized
    orig_tr_cache = OrderedDict(transaction_reader._cache)

    # Snapshot service & footer caches
    orig_motif_cache = OrderedDict(motif_service._cache)
    orig_sens_cache = OrderedDict(sensitivity_service._run_cache)
    orig_footer_cache = dict(transaction_semantics._FOOTER_STATS_CACHE)

    try:
        settings.data_dir = _synthetic_e2e_bundle["data_dir"]
        settings.serving_dir = _synthetic_e2e_bundle["serving_dir"]

        account_store._dim_df = None
        account_store._pred_df = None
        account_store._joined_df = None
        account_store._id_index = {}
        account_store._loaded = False
        account_store._query_cache.clear()
        account_store.load()

        transaction_reader._dataset = None
        transaction_reader._initialized = False
        transaction_reader._cache.clear()

        motif_service.clear_cache()
        sensitivity_service._run_cache.clear()
        transaction_semantics._FOOTER_STATS_CACHE.clear()

        yield E2EWorkspace(
            root=_synthetic_e2e_bundle["root"],
            data_dir=_synthetic_e2e_bundle["data_dir"],
            serving_dir=_synthetic_e2e_bundle["serving_dir"],
            txn_dir=_synthetic_e2e_bundle["txn_dir"],
            txn_files=list(_synthetic_e2e_bundle["txn_files"]),
            client=TestClient(app),
        )
    finally:
        settings.data_dir = orig_data_dir
        settings.serving_dir = orig_serving_dir
        settings.models_dir = orig_models_dir

        account_store._dim_df = orig_as_dim
        account_store._pred_df = orig_as_pred
        account_store._joined_df = orig_as_joined
        account_store._id_index = orig_as_idx
        account_store._loaded = orig_as_loaded
        account_store._query_cache = orig_as_qcache

        transaction_reader._dataset = orig_tr_ds
        transaction_reader._initialized = orig_tr_init
        transaction_reader._cache = orig_tr_cache

        motif_service._cache = orig_motif_cache
        sensitivity_service._run_cache = orig_sens_cache
        transaction_semantics._FOOTER_STATS_CACHE.clear()
        transaction_semantics._FOOTER_STATS_CACHE.update(orig_footer_cache)


@pytest.fixture()
def singleton_guard():
    """Lightweight snapshot/restore guard for tests that use real read-only serving store."""
    orig_data_dir = settings.data_dir
    orig_serving_dir = settings.serving_dir
    orig_models_dir = settings.models_dir
    orig_as_dim = account_store._dim_df
    orig_as_pred = account_store._pred_df
    orig_as_joined = account_store._joined_df
    orig_as_idx = account_store._id_index
    orig_as_loaded = account_store._loaded
    orig_as_qcache = OrderedDict(account_store._query_cache)
    orig_tr_ds = transaction_reader._dataset
    orig_tr_init = transaction_reader._initialized
    orig_tr_cache = OrderedDict(transaction_reader._cache)
    orig_motif_cache = OrderedDict(motif_service._cache)
    orig_sens_cache = OrderedDict(sensitivity_service._run_cache)
    orig_footer_cache = dict(transaction_semantics._FOOTER_STATS_CACHE)
    try:
        yield TestClient(app)
    finally:
        settings.data_dir = orig_data_dir
        settings.serving_dir = orig_serving_dir
        settings.models_dir = orig_models_dir
        account_store._dim_df = orig_as_dim
        account_store._pred_df = orig_as_pred
        account_store._joined_df = orig_as_joined
        account_store._id_index = orig_as_idx
        account_store._loaded = orig_as_loaded
        account_store._query_cache = orig_as_qcache
        transaction_reader._dataset = orig_tr_ds
        transaction_reader._initialized = orig_tr_init
        transaction_reader._cache = orig_tr_cache
        motif_service._cache = orig_motif_cache
        sensitivity_service._run_cache = orig_sens_cache
        transaction_semantics._FOOTER_STATS_CACHE.clear()
        transaction_semantics._FOOTER_STATS_CACHE.update(orig_footer_cache)


def verify_all_11_protected_artifacts_sha256() -> None:
    """Assert all 11 protected model/feature/serving artifacts match Phase 1B baseline verbatim."""
    for rel_path, expected_sha in PROTECTED_ARTIFACT_SHA256.items():
        abs_path = ROOT_DIR / rel_path
        assert abs_path.exists(), f"Protected artifact missing: {rel_path}"
        actual_sha = sha256_file(abs_path)
        assert actual_sha == expected_sha, (
            f"Protected artifact SHA-256 mismatch for {rel_path}: "
            f"expected {expected_sha}, got {actual_sha}"
        )


def load_yaml_catalog() -> Dict[str, Any]:
    import yaml

    with open(ROOT_DIR / "configs" / "motif_rules_v1.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_registry() -> Dict[str, Any]:
    with open(ROOT_DIR / "models" / "model_registry.json", "r", encoding="utf-8") as f:
        return json.load(f)


def assert_no_pii_or_labels(payload: Any, context: str = "payload") -> None:
    text = json.dumps(payload).lower()
    for tok in FORBIDDEN_PII_AND_LABEL_TOKENS:
        assert tok not in text, f"Forbidden PII/label token '{tok}' leaked in {context}"


def copy_workspace_to_dir(workspace: E2EWorkspace, dest_root: Path) -> Path:
    """Copy synthetic workspace data dir to an isolated writable temp directory for fault/batch tests."""
    dest_data = dest_root / "data"
    shutil.copytree(workspace.data_dir, dest_data)
    return dest_data
