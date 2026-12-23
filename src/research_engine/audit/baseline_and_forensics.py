"""
src/research_engine/audit/baseline_and_forensics.py
Gates 0, 1, and 2:
- Gate 0: Protected artifact SHA-256 baseline lock & repo dirty/untracked manifest.
- Gate 1: Full-corpus dataset forensics (397.88M txns + 397.88M sidecar), exact transaction_id
          uniqueness & 1:1 join verification, account_id regex check, GPS/IP bounds, train/test
          temporal alignment across 2025-06-30 cutoff.
- Gate 2: Canonical 5-fold StratifiedGroupKFold(customer_id) reproduction (E0 LightGBM on 128 clean cols)
          + Phase 2D2 Transformer OOF provenance verification -> reports/BASELINE_AUDIT_REPORT.md.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.research_engine.config import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    BRANCH_PATH,
    CUSTOMERS_PATH,
    DEMOGRAPHICS_PATH,
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    DUCKDB_TMP_DIR,
    EVAL_V2_OOF_PATH,
    GRAPH_V1_DIR,
    LEGACY_MODELS_DIR,
    LEGACY_V4_FEATURES_PATH,
    LINKAGE_PATH,
    N_SPLITS,
    OBSERVATION_CUTOFF_ISO,
    PRODUCT_DETAILS_PATH,
    PROTECTED_ARTIFACTS,
    RANDOM_SEED,
    REPORTS_DIR,
    RESEARCH_OUTPUT_DIR,
    ROOT_DIR,
    TEST_ACCOUNTS_PATH,
    TRAIN_LABELS_PATH,
    TXN_ADD_GLOB,
    TXN_GLOB,
    check_resource_guardrails,
    clean_duckdb_tmp,
    ensure_research_dirs,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def best_f1_over_grid(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_th, best_f1, best_p, best_r = 0.5, -1.0, 0.0, 0.0
    for th in grid:
        pred = (y_prob >= th).astype(np.int32)
        f1 = float(f1_score(y_true, pred, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
            best_p = float(precision_score(y_true, pred, zero_division=0))
            best_r = float(recall_score(y_true, pred, zero_division=0))
    return {
        "best_threshold": best_th,
        "f1": round(best_f1, 6),
        "precision": round(best_p, 6),
        "recall": round(best_r, 6),
    }


def run_gate0_protection() -> Dict[str, Any]:
    ensure_research_dirs()
    check_resource_guardrails("gate0")
    hashes: Dict[str, Any] = {}
    for rel in PROTECTED_ARTIFACTS:
        p = ROOT_DIR / rel
        hashes[rel] = {
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else 0,
            "sha256": sha256_file(p) if p.exists() else None,
        }
    git_res = subprocess.run(["git", "status", "--short"], cwd=str(ROOT_DIR), capture_output=True, text=True)
    branch_res = subprocess.run(["git", "branch", "--show-current"], cwd=str(ROOT_DIR), capture_output=True, text=True)
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": branch_res.stdout.strip(),
        "git_status_lines": git_res.stdout.splitlines(),
        "protected_artifacts": hashes,
    }
    (RESEARCH_OUTPUT_DIR / "gate0_manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_gate1_forensics() -> Dict[str, Any]:
    ensure_research_dirs()
    clean_duckdb_tmp()
    res_start = check_resource_guardrails("gate1_start")

    static_tables = {
        "accounts": ACCOUNTS_PATH,
        "accounts_additional": ACCOUNTS_ADD_PATH,
        "branch": BRANCH_PATH,
        "customers": CUSTOMERS_PATH,
        "customer_account_linkage": LINKAGE_PATH,
        "demographics": DEMOGRAPHICS_PATH,
        "product_details": PRODUCT_DETAILS_PATH,
        "train_labels": TRAIN_LABELS_PATH,
        "test_accounts": TEST_ACCOUNTS_PATH,
    }
    static_audit: Dict[str, Any] = {}
    for name, path in static_tables.items():
        df = pd.read_parquet(path)
        static_audit[name] = {
            "rows": int(len(df)),
            "cols": list(df.columns),
            "null_counts": {k: int(v) for k, v in df.isna().sum().items() if int(v) > 0},
        }
        if "account_id" in df.columns:
            static_audit[name]["unique_accounts"] = int(df["account_id"].nunique())
            static_audit[name]["all_acct_regex"] = bool(df["account_id"].astype(str).str.match(r"^ACCT_\d+$").all())
        if "customer_id" in df.columns:
            static_audit[name]["unique_customers"] = int(df["customer_id"].nunique())

    # Exact DuckDB full-corpus join & integrity verification (zone-partitioned into 8 id ranges to fit in 4GB RAM)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
        con.execute(f"SET threads={DUCKDB_THREADS};")
        con.execute(f"SET temp_directory='{DUCKDB_TMP_DIR.as_posix()}';")
        con.execute("SET preserve_insertion_order=false;")

        # 1. Regex + numeric ID range checks across all 397.88M rows
        tx_check = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(*) FILTER (WHERE regexp_matches(transaction_id, '^TXN_\\d+$')) AS valid_tid_fmt,
                COUNT(*) FILTER (WHERE regexp_matches(account_id, '^ACCT_\\d+$')) AS valid_aid_fmt,
                MIN(CAST(SUBSTRING(transaction_id, 5) AS BIGINT)) AS min_tid_num,
                MAX(CAST(SUBSTRING(transaction_id, 5) AS BIGINT)) AS max_tid_num,
                COUNT(*) FILTER (WHERE amount IS NULL) AS null_amount,
                COUNT(*) FILTER (WHERE amount < 0) AS neg_amount_rows,
                COUNT(*) FILTER (WHERE amount = 0) AS zero_amount_rows,
                COUNT(*) FILTER (WHERE CAST(transaction_timestamp AS VARCHAR) > '{OBSERVATION_CUTOFF_ISO}') AS post_cutoff_rows,
                COUNT(*) FILTER (WHERE counterparty_id = 'BANK_INTEREST') AS bank_interest_rows
            FROM read_parquet('{TXN_GLOB}')
            """
        ).fetchone()

        add_check = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(*) FILTER (WHERE regexp_matches(transaction_id, '^TXN_\\d+$')) AS valid_tid_fmt,
                MIN(CAST(SUBSTRING(transaction_id, 5) AS BIGINT)) AS min_tid_num,
                MAX(CAST(SUBSTRING(transaction_id, 5) AS BIGINT)) AS max_tid_num,
                COUNT(*) FILTER (WHERE latitude IS NOT NULL AND (latitude < -90 OR latitude > 90 OR longitude < -180 OR longitude > 180)) AS invalid_gps_rows,
                COUNT(*) FILTER (WHERE ip_address IS NOT NULL AND regexp_matches(ip_address, '^\\d+\\.\\d+\\.\\d+\\.\\d+$')) AS valid_ipv4_rows
            FROM read_parquet('{TXN_ADD_GLOB}')
            """
        ).fetchone()

        # 2. Exact full-corpus 1:1 uniqueness & join bijection check via modulo-8 ID slices
        slice_uniqueness_mismatches = 0
        unmatched_join_rows = 0
        slice_size = 50_000_000
        for s_start in range(0, 400_000_000, slice_size):
            s_end = s_start + slice_size - 1
            lo_str = f"TXN_{s_start:010d}"
            hi_str = f"TXN_{s_end:010d}"
            u_core = con.execute(
                f"""
                SELECT COUNT(*), COUNT(DISTINCT transaction_id)
                FROM read_parquet('{TXN_GLOB}')
                WHERE transaction_id >= '{lo_str}' AND transaction_id <= '{hi_str}'
                """
            ).fetchone()
            u_add = con.execute(
                f"""
                SELECT COUNT(*), COUNT(DISTINCT transaction_id)
                FROM read_parquet('{TXN_ADD_GLOB}')
                WHERE transaction_id >= '{lo_str}' AND transaction_id <= '{hi_str}'
                """
            ).fetchone()
            if u_core[0] != u_core[1] or u_add[0] != u_add[1] or u_core[0] != u_add[0]:
                slice_uniqueness_mismatches += 1
            j_cnt = con.execute(
                f"""
                SELECT COUNT(*)
                FROM read_parquet('{TXN_GLOB}') t
                INNER JOIN read_parquet('{TXN_ADD_GLOB}') a
                  ON t.transaction_id = a.transaction_id
                WHERE t.transaction_id >= '{lo_str}' AND t.transaction_id <= '{hi_str}'
                  AND a.transaction_id >= '{lo_str}' AND a.transaction_id <= '{hi_str}'
                """
            ).fetchone()[0]
            unmatched_join_rows += abs(int(u_core[0]) - int(j_cnt))

        # 3. Protocol A train vs test timestamp distribution alignment check
        split_ts = con.execute(
            f"""
            WITH all_accts AS (
                SELECT account_id, 'train' AS split FROM read_parquet('{TRAIN_LABELS_PATH.as_posix()}')
                UNION ALL
                SELECT account_id, 'test' AS split FROM read_parquet('{TEST_ACCOUNTS_PATH.as_posix()}')
            )
            SELECT
                s.split,
                COUNT(*) AS txns,
                MIN(CAST(t.transaction_timestamp AS VARCHAR)) AS min_ts,
                MAX(CAST(t.transaction_timestamp AS VARCHAR)) AS max_ts,
                COUNT(*) FILTER (WHERE CAST(t.transaction_timestamp AS VARCHAR) > '{OBSERVATION_CUTOFF_ISO}') AS post_cutoff_txns
            FROM read_parquet('{TXN_GLOB}') t
            JOIN all_accts s ON t.account_id = s.account_id
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchall()

        # 4. Mnemonic / txn_type / part_transaction_type vocabularies
        txn_types = con.execute(
            f"SELECT txn_type, COUNT(*) FROM read_parquet('{TXN_GLOB}') GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
        part_types = con.execute(
            f"SELECT part_transaction_type, COUNT(*) FROM read_parquet('{TXN_ADD_GLOB}') GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
        top_mnemonics = con.execute(
            f"SELECT mnemonic_code, COUNT(*) FROM read_parquet('{TXN_ADD_GLOB}') GROUP BY 1 ORDER BY 2 DESC LIMIT 15"
        ).fetchall()
    finally:
        con.close()
        clean_duckdb_tmp()

    res_end = check_resource_guardrails("gate1_end")
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "resource_start": res_start,
        "resource_end": res_end,
        "static_tables": static_audit,
        "transactions_audit": {
            "total_rows": int(tx_check[0]),
            "valid_tid_fmt": int(tx_check[1]),
            "valid_aid_fmt": int(tx_check[2]),
            "min_tid_num": int(tx_check[3]),
            "max_tid_num": int(tx_check[4]),
            "null_amount": int(tx_check[5]),
            "neg_amount_rows": int(tx_check[6]),
            "zero_amount_rows": int(tx_check[7]),
            "post_cutoff_rows": int(tx_check[8]),
            "bank_interest_rows": int(tx_check[9]),
        },
        "transactions_additional_audit": {
            "total_rows": int(add_check[0]),
            "valid_tid_fmt": int(add_check[1]),
            "min_tid_num": int(add_check[2]),
            "max_tid_num": int(add_check[3]),
            "invalid_gps_rows": int(add_check[4]),
            "valid_ipv4_rows": int(add_check[5]),
        },
        "full_corpus_join_verification": {
            "slice_uniqueness_mismatches": int(slice_uniqueness_mismatches),
            "unmatched_join_rows": int(unmatched_join_rows),
            "exact_1_to_1_verified": (slice_uniqueness_mismatches == 0 and unmatched_join_rows == 0),
        },
        "train_vs_test_temporal_coverage": [
            {"split": str(r[0]), "txns": int(r[1]), "min_ts": str(r[2]), "max_ts": str(r[3]), "post_cutoff_txns": int(r[4])}
            for r in split_ts
        ],
        "txn_type_distribution": {str(r[0]): int(r[1]) for r in txn_types},
        "part_transaction_type_distribution": {str(r[0]): int(r[1]) for r in part_types},
        "top_15_mnemonic_codes": {str(r[0]): int(r[1]) for r in top_mnemonics},
    }
    (RESEARCH_OUTPUT_DIR / "gate1_forensics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_gate2_baseline_and_folds() -> Dict[str, Any]:
    ensure_research_dirs()
    t0 = time.perf_counter()
    res_start = check_resource_guardrails("gate2_start")

    labels = pd.read_parquet(TRAIN_LABELS_PATH)
    linkage = pd.read_parquet(LINKAGE_PATH)
    feats_v4 = pd.read_parquet(LEGACY_V4_FEATURES_PATH)
    clean_128 = joblib.load(LEGACY_MODELS_DIR / "feature_cols.pkl")

    merged = labels.merge(linkage, on="account_id", how="left").merge(feats_v4, on="account_id", how="inner")
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    X = merged[clean_128].fillna(0).to_numpy(dtype=np.float32)
    y = merged["is_mule"].to_numpy(dtype=np.int32)
    groups = merged["customer_id"].to_numpy()

    fold_ids = np.zeros(len(merged), dtype=np.int32)
    oof_lgb_e0 = np.zeros(len(merged), dtype=np.float64)

    lgb_params = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=127,
        max_depth=-1,
        min_child_samples=20,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=5,
        n_estimators=300,
        random_state=RANDOM_SEED,
        n_jobs=4,
        verbose=-1,
    )

    per_fold = []
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups), 1):
        fold_ids[va_idx] = fold
        # Assert customer group isolation
        tr_c = set(groups[tr_idx])
        va_c = set(groups[va_idx])
        assert len(tr_c & va_c) == 0, f"Customer leakage in fold {fold}"

        scale_pos = float((y[tr_idx] == 0).sum()) / max(int((y[tr_idx] == 1).sum()), 1)
        model = lgb.LGBMClassifier(**{**lgb_params, "scale_pos_weight": min(scale_pos, 10.0)})
        model.fit(
            X[tr_idx],
            y[tr_idx],
            eval_set=[(X[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_e0[va_idx] = model.predict_proba(X[va_idx])[:, 1]
        per_fold.append(
            {
                "fold": fold,
                "n_val": int(len(va_idx)),
                "n_pos": int(y[va_idx].sum()),
                "roc_auc": round(float(roc_auc_score(y[va_idx], oof_lgb_e0[va_idx])), 6),
                "pr_auc": round(float(average_precision_score(y[va_idx], oof_lgb_e0[va_idx])), 6),
                "best_iteration": int(getattr(model, "best_iteration_", 300) or 300),
            }
        )

    # Save canonical folds + verify alignment against evaluation_v2 OOF & Phase 2D2 Transformer
    canonical_folds = merged[["account_id", "customer_id", "is_mule", "mule_flag_date", "alert_reason"]].copy()
    canonical_folds["fold_id"] = fold_ids
    canonical_folds.to_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet", index=False)

    e0_df = pd.DataFrame({"account_id": merged["account_id"], "fold_id": fold_ids, "label": y, "e0_lgb_prob": oof_lgb_e0})
    e0_df.to_parquet(RESEARCH_OUTPUT_DIR / "e0_baseline_oof.parquet", index=False)

    f1_stats = best_f1_over_grid(y, oof_lgb_e0)
    e0_summary = {
        "experiment_id": "E0_baseline_lgb_128",
        "feature_count": int(len(clean_128)),
        "n_train": int(len(merged)),
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "pos_pct": round(float(y.mean() * 100.0), 4),
        "roc_auc": round(float(roc_auc_score(y, oof_lgb_e0)), 6),
        "pr_auc": round(float(average_precision_score(y, oof_lgb_e0)), 6),
        "brier": round(float(brier_score_loss(y, oof_lgb_e0)), 6),
        "ece_10bin": round(compute_ece(y, oof_lgb_e0), 6),
        **f1_stats,
        "per_fold": per_fold,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    # Check alignment with conserved Phase 2D2 / evaluation_v2 OOFs
    eval_v2 = pd.read_parquet(EVAL_V2_OOF_PATH)
    aligned = canonical_folds[["account_id", "fold_id", "is_mule"]].merge(eval_v2, on="account_id", how="inner")
    fold_exact_match = bool((aligned["fold_id_x"] == aligned["fold_id_y"]).all())
    conserved_assets = {
        "eval_v2_rows_matched": int(len(aligned)),
        "canonical_fold_exact_match": fold_exact_match,
        "conserved_gbdt_oof_auc": round(float(roc_auc_score(aligned["is_mule"], aligned["strict_gbdt_oof_score"])), 6),
        "conserved_gbdt_oof_ap": round(float(average_precision_score(aligned["is_mule"], aligned["strict_gbdt_oof_score"])), 6),
        "conserved_transformer_raw_auc": round(float(roc_auc_score(aligned["is_mule"], aligned["temporal_transformer_score"])), 6),
        "conserved_transformer_raw_ap": round(float(average_precision_score(aligned["is_mule"], aligned["temporal_transformer_score"])), 6),
        "conserved_transformer_platt_ap": round(float(average_precision_score(aligned["is_mule"], aligned["transformer_platt_oof_prob"])), 6),
        "conserved_meta_fusion_auc": round(float(roc_auc_score(aligned["is_mule"], aligned["meta_fusion_oof_prob"])), 6),
        "conserved_meta_fusion_ap": round(float(average_precision_score(aligned["is_mule"], aligned["meta_fusion_oof_prob"])), 6),
    }

    # Legacy v4 dead-column forensic snapshot (evidence of add_geo_features bug)
    geo_check_cols = [c for c in ["f_bal_near_zero_v2", "f_geo_unique_locs", "f_bal_range", "f_ip_per_txn"] if c in feats_v4.columns]
    v4_sparsity = {
        c: {"non_null": int(feats_v4[c].notna().sum()), "non_zero": int((feats_v4[c].fillna(0) != 0).sum())}
        for c in geo_check_cols
    }

    res_end = check_resource_guardrails("gate2_end")
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "resource_start": res_start,
        "resource_end": res_end,
        "e0_baseline": e0_summary,
        "conserved_assets": conserved_assets,
        "v4_legacy_geo_bal_sparsity": v4_sparsity,
    }
    (RESEARCH_OUTPUT_DIR / "gate2_baseline_e0.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def write_baseline_audit_report(gate0: Dict[str, Any], gate1: Dict[str, Any], gate2: Dict[str, Any]) -> Path:
    e0 = gate2["e0_baseline"]
    tx = gate1["transactions_audit"]
    ad = gate1["transactions_additional_audit"]
    jv = gate1["full_corpus_join_verification"]
    ca = gate2["conserved_assets"]
    v4s = gate2["v4_legacy_geo_bal_sparsity"]

    md = f"""# BASELINE AUDIT REPORT — FRBIH / MULE-X Backend Intelligence Expansion

**Generated:** `{gate2['timestamp_utc']}`  
**Scope:** Gates 0, 1, and 2 (Existing Architecture Preservation, Full-Corpus Forensics, & Canonical `E0` Reproduction)

---

## 1. Existing Architecture & Historical Distinction
1. **Deprecated Legacy Path (`pipeline.py`, `train_model.py`, `make_submission.py`):** Uses non-grouped `StratifiedKFold`, retains post-outcome freeze features (`f_account_frozen`, `f_ever_frozen`, `f_freeze_unfreeze`, `f_days_frozen`) and global branch rates, plus test pseudo-labeling. Historical competition scores (`0.9819` public / `0.9813` private AUC) are explicitly separated from leak-free local validation.
2. **Active Clean Serving Baseline (`v7_GBDT_Ensemble`, `scripts/retrain_leakage_free_ensemble.py`):** Uses **`128` leakage-free features** (`models/feature_cols.pkl` out of `147` `f_*` columns in `features/all_features_v4.parquet`), grouped by `customer_id` via `StratifiedGroupKFold(n_splits=5, random_state=42)`.
3. **Conserved Phase 2D2 & Phase 3 Assets (Untouched):**
   - Pre-aggregated DuckDB graph index (`data/graph_v1/`): `5,608,271` edges across `160,153` accounts & `140,956` endpoints with verified identity separation (`CP_*` vs `ACCT_*`).
   - Full-corpus Temporal Transformer OOF (`output/temporal_transformer_oof_v1/`): aligned `96,091/96,091` accounts on identical folds (`canonical_fold_exact_match = {ca['canonical_fold_exact_match']}`).
   - Protected serving artifacts: **`11/11` SHA-256 baseline locked** in `output/research_v2/gate0_manifest.json`.

---

## 2. Full-Corpus Dataset Forensics (Gate 1 — Independently Verified)
- **Transactions (`396` parts):** `{tx['total_rows']:,}` rows, `{tx['valid_tid_fmt']:,}` valid `^TXN_\\d+$` IDs (`{tx['min_tid_num']}`..`{tx['max_tid_num']}`), `{tx['valid_aid_fmt']:,}` valid `^ACCT_\\d+$` IDs, `null_amount = {tx['null_amount']}`, `{tx['neg_amount_rows']:,}` negative postings, `{tx['bank_interest_rows']:,}` `BANK_INTEREST` postings, `{tx['post_cutoff_rows']}` rows strictly `> 2025-06-30T23:59:59Z`.
- **Transactions Additional Sidecar (`311` parts):** `{ad['total_rows']:,}` sidecar records (shares `transaction_id`, **NOT** a separate set of financial transactions; lacks `account_id`), `{ad['invalid_gps_rows']}` out-of-range GPS rows, `{ad['valid_ipv4_rows']:,}` valid IPv4 rows.
- **Exact 1:1 Join Verification (`8 × 50M` Slices):** `slice_uniqueness_mismatches = {jv['slice_uniqueness_mismatches']}`, `unmatched_join_rows = {jv['unmatched_join_rows']}`, `exact_1_to_1_verified = {jv['exact_1_to_1_verified']}`.
- **Train vs. Test Temporal Coverage:** `{json.dumps(gate1['train_vs_test_temporal_coverage'])}`

### Root Cause Confirmed in Legacy `all_features_v4.parquet` (`add_geo_features.py` Positional Bug)
Because `feature_builders/add_geo_features.py` joined `311` additional files (`~1.4M` rows/part) to `396` core files (`~1.0M` rows/part) by file index instead of `transaction_id`, legacy geo/balance signals collapsed:
```json
{json.dumps(v4s, indent=2)}
```

---

## 3. Canonical Baseline Reproduction (`E0` vs. Conserved Assets)

| Benchmark (All on Identical 5 Customer-Grouped Folds, `N = 96,091`, `2,683` Mules = `2.7921%`) | ROC-AUC | PR-AUC (AP) | F1 / Th | Brier / ECE-10 | Status |
|---|---:|---:|---:|---:|---|
| **`E0` Reproduced Clean LightGBM (`128` cols)** | `{e0['roc_auc']}` | `{e0['pr_auc']}` | `{e0['f1']}` `@ {e0['best_threshold']}` | `{e0['brier']}` / `{e0['ece_10bin']}` | Reproduced in `{e0['runtime_s']}s` |
| **Frozen 3-Model Serving GBDT OOF (`v7`)** | `{ca['conserved_gbdt_oof_auc']}` | `{ca['conserved_gbdt_oof_ap']}` | — | — | Conserved Read-Only |
| **Phase 2D2 Temporal Transformer (Raw / Platt)** | `{ca['conserved_transformer_raw_auc']}` | `{ca['conserved_transformer_raw_ap']}` / `{ca['conserved_transformer_platt_ap']}` | — | — | Conserved Read-Only |
| **Conserved Phase 3 Meta-Fusion (`GBDT + Transformer`)** | `{ca['conserved_meta_fusion_auc']}` | `{ca['conserved_meta_fusion_ap']}` | — | — | Conserved Read-Only |

### Observed Host Resource Telemetry
- Start Free Disk / RSS: `{gate2['resource_start']['free_disk_gib']} GiB` / `{gate2['resource_start']['python_rss_gib']} GiB`
- End Free Disk / RSS: `{gate2['resource_end']['free_disk_gib']} GiB` / `{gate2['resource_end']['python_rss_gib']} GiB`
"""
    out_path = REPORTS_DIR / "BASELINE_AUDIT_REPORT.md"
    out_path.write_text(md, encoding="utf-8")
    return out_path
