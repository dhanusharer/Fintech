"""
src/fih26_engine/manifest_and_guards.py
Protected SHA-256 verification, data-source manifest generation,
and feature provenance / leakage auditing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd
import pyarrow.parquet as pq

from src.fih26_engine.config import (
    BANKS,
    BANNED_DIRECT_ACCOUNT_FEATURES,
    D1_ROOT,
    D3_ROOT,
    D4_ROOT,
    D5_ROOT,
    OUTPUT_DIR,
    PROJECT_ROOT,
    PROTECTED_ARTIFACT_SHA256S,
    S5_ROOT,
    check_resources,
    ensure_dirs,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_artifacts(save_report: bool = True) -> Dict:
    ensure_dirs()
    results = []
    matched = 0
    for rel_path, expected in PROTECTED_ARTIFACT_SHA256S.items():
        full = PROJECT_ROOT / rel_path
        exists = full.exists()
        actual = sha256_file(full) if exists else None
        ok = bool(exists and actual == expected)
        if ok:
            matched += 1
        results.append(
            {
                "path": rel_path,
                "exists": exists,
                "expected_sha256": expected,
                "actual_sha256": actual,
                "match": ok,
            }
        )
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total": len(PROTECTED_ARTIFACT_SHA256S),
        "matched": matched,
        "all_match": matched == len(PROTECTED_ARTIFACT_SHA256S),
        "artifacts": results,
    }
    if save_report:
        out_path = OUTPUT_DIR / "protected_sha256_audit.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["all_match"]:
        raise RuntimeError(f"PROTECTED ARTIFACT INTEGRITY FAILURE: {matched}/{len(PROTECTED_ARTIFACT_SHA256S)}")
    return report


def build_data_source_manifest() -> Dict:
    ensure_dirs()
    res = check_resources("manifest")

    def summarize_dir(base: Path) -> Dict:
        pqs = list(base.rglob("*.parquet"))
        csvs = list(base.rglob("*.csv"))
        total_bytes = sum(f.stat().st_size for f in pqs + csvs)
        return {
            "path": str(base.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "parquet_files": len(pqs),
            "csv_files": len(csvs),
            "data_gib": round(total_bytes / (1024**3), 4),
        }

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "resources": res,
        "datasets": {
            "D1": summarize_dir(D1_ROOT),
            "D3": summarize_dir(D3_ROOT),
            "D4": summarize_dir(D4_ROOT),
            "D5": summarize_dir(D5_ROOT),
            "S5": summarize_dir(S5_ROOT),
        },
        "banks": {
            bid: {
                "short_code": b.short_code,
                "name": b.name,
                "ts_precision": b.ts_precision,
                "has_d3_sessions": b.has_d3_sessions,
                "d2_sub_rows": b.d2_sub_rows,
                "d2_summary": summarize_dir(b.d2_root),
            }
            for bid, b in BANKS.items()
        },
        "submission_ground_truth": {
            "D1_mule_accounts": 1_151_692,
            "D1_fraud_transactions": 81_563_588,
            "D3_payment_sessions": 3_612_582,
            "D4_loan_default": 11_710,
            "S5_scam_artefacts": 2_521_422,
        },
    }
    out_path = OUTPUT_DIR / "data_source_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def audit_feature_columns(
    feature_cols: Sequence[str],
    mode: str = "D1_GLOBAL",
    d2_forbidden_prefixes: Sequence[str] = ("xbnk_", "glob_", "pan_cluster_", "aadhaar_cluster_", "mob_cluster_"),
) -> Dict:
    banned_hits = [c for c in feature_cols if c in BANNED_DIRECT_ACCOUNT_FEATURES]
    d2_hits = []
    if mode.startswith("D2_"):
        d2_hits = [c for c in feature_cols if any(c.startswith(p) for p in d2_forbidden_prefixes)]
    ok = (len(banned_hits) == 0) and (len(d2_hits) == 0)
    audit = {
        "mode": mode,
        "n_features": len(feature_cols),
        "banned_hits": banned_hits,
        "d2_cross_bank_hits": d2_hits,
        "passed": ok,
    }
    if not ok:
        raise ValueError(f"LEAKAGE / COMPLIANCE AUDIT FAILED ({mode}): {audit}")
    return audit


def save_feature_registry(records: List[Dict], filename: str = "feature_registry.csv") -> Path:
    ensure_dirs()
    df = pd.DataFrame(records)
    out = OUTPUT_DIR / filename
    df.to_csv(out, index=False)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-protected", action="store_true")
    parser.add_argument("--build-manifest", action="store_true")
    args = parser.parse_args()
    if args.verify_protected or not args.build_manifest:
        rep = verify_protected_artifacts(save_report=True)
        print(f"PROTECTED SHA-256: {rep['matched']}/{rep['total']} MATCH")
    if args.build_manifest:
        man = build_data_source_manifest()
        print(f"MANIFEST SAVED: free_disk={man['resources']['free_disk_gib']} GiB")
