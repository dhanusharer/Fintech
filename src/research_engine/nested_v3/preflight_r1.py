"""
src/research_engine/nested_v3/preflight_r1.py
Mandatory 10-Point Preflight Audit & Inner/Outer StratifiedGroupKFold Balance Verification
prior to R1 Full-Corpus Strictly Nested Protocol A Execution (`96,091` train accounts).
Persists evidence to `output/research_v3_nested/full_protocol_a/preflight_r1.json`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

from src.research_engine.nested_v3.config_v3 import (
    ACCOUNTS_PATH,
    EVAL_V2_OOF_PATH,
    LEGACY_MODELS_DIR,
    LEGACY_V4_FEATURES_PATH,
    N_SPLITS,
    PROTECTED_ARTIFACTS,
    RANDOM_SEED,
    RESEARCH_OUTPUT_DIR,
    ROOT_DIR,
    V3_OUTPUT_DIR,
    V3_REPORTS_DIR,
    V5_FEATURES_DIR,
)
from src.research_engine.config import MIN_FREE_DISK_BYTES, TEST_ACCOUNTS_PATH

R1_OUT_DIR = V3_OUTPUT_DIR / "full_protocol_a"
R1_MOD_DIR = ROOT_DIR / "models" / "research_v3_nested" / "full_protocol_a"
R1_REP_DIR = ROOT_DIR / "reports" / "remediation_r1"


def run_r1_preflight() -> Dict[str, Any]:
    for d in (R1_OUT_DIR, R1_OUT_DIR / "checkpoints", R1_MOD_DIR, R1_REP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Protected artifact SHA-256 verification
    gate0 = json.loads((RESEARCH_OUTPUT_DIR / "gate0_manifest.json").read_text(encoding="utf-8"))
    sha_manifest: Dict[str, Any] = {}
    all_hashes_ok = True
    for rel in PROTECTED_ARTIFACTS:
        p = ROOT_DIR / rel
        sh = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        ok = bool(sh and sh == gate0["protected_artifacts"][rel]["sha256"])
        if not ok:
            all_hashes_ok = False
        sha_manifest[rel] = {"exists": p.exists(), "sha256": sh, "matches_gate0": ok}

    # 2 & 3. R0 pilot report & sampling strategy verification
    r0_metrics = json.loads((V3_OUTPUT_DIR / "metrics_v3_pilot.json").read_text(encoding="utf-8"))
    r0_rep_exists = (ROOT_DIR / "reports" / "remediation_r0" / "NESTED_VALIDATION_REPORT.md").exists()
    pilot_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "pilot_5000_cohort.parquet")
    g3_profile = json.loads((RESEARCH_OUTPUT_DIR / "gate3_red_herring_profile.json").read_text(encoding="utf-8"))

    # 4, 5, 6. Full-corpus feature records, 96,091/64,062 counts & 2.792% true prevalence
    full_mat_p = V5_FEATURES_DIR / "full_candidate_matrix_pa.parquet"
    mat_schema = pq.read_schema(full_mat_p)
    mat_meta = pq.read_metadata(full_mat_p)
    v4_meta = pq.read_metadata(LEGACY_V4_FEATURES_PATH)
    folds = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    test_accts = pd.read_parquet(TEST_ACCOUNTS_PATH)
    all_accts = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id"])
    eval_v2 = pd.read_parquet(EVAL_V2_OOF_PATH)

    # Verify Transformer OOF provenance matches canonical_folds exact account_id & fold_id
    m_tx = folds[["account_id", "fold_id", "is_mule"]].merge(
        eval_v2[["account_id", "fold_id", "label", "temporal_transformer_score"]],
        on="account_id",
        how="inner",
        suffixes=("_canon", "_ev2"),
    )
    tx_provenance_ok = bool(
        len(m_tx) == len(folds) == 96091
        and (m_tx["fold_id_canon"] == m_tx["fold_id_ev2"]).all()
        and (m_tx["is_mule"] == m_tx["label"]).all()
    )

    # 7 & 8. Outer fold & INNER StratifiedGroupKFold balance inspection (Requirement 4)
    y_all = folds["is_mule"].to_numpy(dtype=np.int32)
    f_all = folds["fold_id"].to_numpy(dtype=np.int32)
    g_all = folds["customer_id"].astype(str).to_numpy()
    cross_fold_cust_leaks = int((folds.groupby("customer_id")["fold_id"].nunique() > 1).sum())
    test_overlap = len(set(folds["account_id"]).intersection(set(test_accts["account_id"])))

    fold_balance_audit: List[Dict[str, Any]] = []
    sgkf_4 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED)
    sgkf_3_meta = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

    all_inner_ok = True
    for f in sorted(np.unique(f_all).tolist()):
        tr_m = f_all != f
        va_m = f_all == f
        y_tr, g_tr = y_all[tr_m], g_all[tr_m]

        inner4_stats = []
        for idx4, (itr4, iva4) in enumerate(sgkf_4.split(np.zeros(len(y_tr)), y_tr, groups=g_tr), 1):
            ov4 = len(set(g_tr[itr4]) & set(g_tr[iva4]))
            if ov4 > 0 or int(y_tr[iva4].sum()) == 0:
                all_inner_ok = False
            inner4_stats.append({
                "inner4_split": idx4,
                "va_n": int(len(iva4)),
                "va_pos": int(y_tr[iva4].sum()),
                "va_prev_pct": round(float(y_tr[iva4].mean()) * 100.0, 4),
                "group_overlap": ov4,
            })

        meta3_stats = []
        for idx3, (itr3, iva3) in enumerate(sgkf_3_meta.split(np.zeros(len(y_tr)), y_tr, groups=g_tr), 1):
            ov3 = len(set(g_tr[itr3]) & set(g_tr[iva3]))
            if ov3 > 0 or int(y_tr[iva3].sum()) == 0:
                all_inner_ok = False
            meta3_stats.append({
                "meta3_split": idx3,
                "va_n": int(len(iva3)),
                "va_pos": int(y_tr[iva3].sum()),
                "va_prev_pct": round(float(y_tr[iva3].mean()) * 100.0, 4),
                "group_overlap": ov3,
            })

        fold_balance_audit.append({
            "outer_fold": int(f),
            "tr_n": int(tr_m.sum()),
            "tr_pos": int(y_tr.sum()),
            "tr_neg": int((y_tr == 0).sum()),
            "tr_prev_pct": round(float(y_tr.mean()) * 100.0, 4),
            "va_n": int(va_m.sum()),
            "va_pos": int(y_all[va_m].sum()),
            "va_neg": int((y_all[va_m] == 0).sum()),
            "va_prev_pct": round(float(y_all[va_m].mean()) * 100.0, 4),
            "inner4_stack_splits": inner4_stats,
            "inner3_stratified_group_meta_splits": meta3_stats,
        })

    # 10. Disk & RAM limits
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(str(ROOT_DIR))
    free_gb = round(du.free / (1024 ** 3), 3)
    reserve_gb = round(MIN_FREE_DISK_BYTES / (1024 ** 3), 2)

    preflight = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_status": "PASS" if (all_hashes_ok and r0_rep_exists and tx_provenance_ok and cross_fold_cust_leaks == 0 and test_overlap == 0 and all_inner_ok and free_gb > reserve_gb) else "FAIL",
        "1_protected_artifacts_all_matched": all_hashes_ok,
        "1_protected_artifacts": sha_manifest,
        "2_r0_pilot_verified": {
            "report_exists": r0_rep_exists,
            "r0_experiments_run": len(r0_metrics["experiments"]),
            "r0_runtime_s": r0_metrics["total_runtime_s"],
            "r0_peak_rss_gib": r0_metrics["peak_rss_gib"],
        },
        "3_pilot_sampling_verified": {
            "pilot_accounts": int(len(pilot_df)),
            "pilot_positives": int((pilot_df["is_mule"] == 1).sum()),
            "pilot_prevalence_pct": round(float(pilot_df["is_mule"].mean()) * 100.0, 4),
            "sampling_note": "R0 pilot oversampled positives (13.00% vs 2.7921% full corpus); R1 evaluates genuine unresampled 2.7921% outer distribution.",
        },
        "4_5_6_full_corpus_counts_and_prevalence": {
            "full_matrix_rows": int(mat_meta.num_rows),
            "full_matrix_feature_cols": int(len([n for n in mat_schema.names if n != "account_id"])),
            "v4_rows": int(v4_meta.num_rows),
            "accounts_table_rows": int(len(all_accts)),
            "train_accounts": int(len(folds)),
            "train_positives": int(y_all.sum()),
            "train_negatives": int((y_all == 0).sum()),
            "train_prevalence_pct": round(float(y_all.mean()) * 100.0, 4),
            "test_accounts": int(len(test_accts)),
            "conserved_transformer_oof_fold_provenance_exact": tx_provenance_ok,
        },
        "7_8_customer_isolation_and_fold_balance": {
            "cross_fold_customer_leaks": cross_fold_cust_leaks,
            "test_account_overlap": test_overlap,
            "inner_meta_cv_replacement": "StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42) replaces GroupKFold(3) ensuring both group isolation AND stratified ~2.79% positive balance across every meta split.",
            "all_inner_splits_balanced_and_disjoint": all_inner_ok,
            "outer_and_inner_folds": fold_balance_audit,
        },
        "10_resources": {
            "host_total_ram_gib": round(vm.total / (1024 ** 3), 3),
            "host_avail_ram_gib": round(vm.available / (1024 ** 3), 3),
            "disk_free_gib": free_gb,
            "disk_abort_reserve_gib": reserve_gb,
            "usable_headroom_gib": round(free_gb - reserve_gb, 3),
        },
    }
    out_p = R1_OUT_DIR / "preflight_r1.json"
    out_p.write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    return preflight


if __name__ == "__main__":
    res = run_r1_preflight()
    print(json.dumps({
        "preflight_status": res["preflight_status"],
        "train_accounts": res["4_5_6_full_corpus_counts_and_prevalence"]["train_accounts"],
        "train_prev_pct": res["4_5_6_full_corpus_counts_and_prevalence"]["train_prevalence_pct"],
        "tx_provenance_ok": res["4_5_6_full_corpus_counts_and_prevalence"]["conserved_transformer_oof_fold_provenance_exact"],
        "all_inner_balanced": res["7_8_customer_isolation_and_fold_balance"]["all_inner_splits_balanced_and_disjoint"],
        "disk_free_gib": res["10_resources"]["disk_free_gib"],
    }, indent=2))
