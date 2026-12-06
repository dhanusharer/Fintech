"""
src/fih26_engine/validation.py
Connected-identity-cluster GroupKFold builder, PU-uncertainty train mask,
and competition-grade metric suite (AP primary, ROC-AUC, P@K, R@K, fold-honest F1, ECE).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.fih26_engine.config import (
    D1_ROOT,
    D3_ROOT,
    FEATURES_DIR,
    OUTPUT_DIR,
    RANDOM_SEED,
    check_resources,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int32)
        self.size = np.ones(n, dtype=np.int32)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def build_identity_clusters_and_folds(force: bool = False) -> Path:
    """
    Build connected-component identity_cluster_id across all 1,177,060 D1 accounts
    linking accounts that share customer_id, pan_hash, mobile_hash, aadhaar_hash,
    or device_id (device degree <= 50 to avoid merging shared public kiosks).
    Assigns deterministic 5-fold StratifiedGroupKFold stratified by (bank_id, is_mule).
    Also stores PU-uncertainty flags (for training-fold sample weighting ONLY, NEVER as features).
    """
    ensure_dirs()
    out_path = FEATURES_DIR / "account_master_folds.parquet"
    if out_path.exists() and not force:
        return out_path

    t0 = time.time()
    check_resources("build_identity_clusters_start")
    con = make_duckdb()

    d1p = posix(D1_ROOT)
    d3p = posix(D3_ROOT)

    # 1. Master account table (snapshot UNION ALL post-snapshot) + labels + submission flag
    acct_df = con.execute(
        f"""
        WITH snap AS (
            SELECT account_id, customer_id, bank_id, branch_id, native_acct_no,
                   open_date, status, 0 AS is_post_snapshot
            FROM read_parquet('{d1p}/customers/accounts_snapshot.parquet')
        ),
        post AS (
            SELECT account_id, customer_id, bank_id, branch_id, native_acct_no,
                   open_date, 'POST_SNAP' AS status, 1 AS is_post_snapshot
            FROM read_parquet('{d1p}/customers/accounts_opened_after_snapshot.parquet')
        ),
        all_a AS (SELECT * FROM snap UNION ALL SELECT * FROM post),
        mules AS (
            SELECT account_id, MIN(flag_date) AS flag_date, MIN(source) AS flag_source
            FROM read_parquet('{d1p}/labels_train/mule_flags_*.parquet')
            GROUP BY 1
        ),
        sub AS (SELECT account_id, 1 AS in_d1_sub FROM read_csv_auto('{d1p}/sample_submission_mule_accounts.csv')),
        liens_pu AS (
            SELECT DISTINCT account_id, 1 AS has_train_lien_pu
            FROM read_parquet('{d1p}/labels_train/liens.parquet')
        ),
        alerts_pu AS (
            SELECT account_id,
                   MAX(CASE WHEN source = 'external_complaint' OR (source = 'model' AND investigated = false) THEN 1 ELSE 0 END) AS has_highrisk_alert_pu
            FROM read_parquet('{d1p}/labels_train/alerts_*.parquet')
            GROUP BY 1
        )
        SELECT a.account_id, a.customer_id, a.bank_id, a.branch_id, a.native_acct_no,
               a.open_date, a.is_post_snapshot,
               COALESCE(s.in_d1_sub, 0)::TINYINT AS in_d1_sub,
               CASE WHEN m.account_id IS NOT NULL THEN 1 ELSE 0 END::TINYINT AS is_mule_train,
               m.flag_date,
               COALESCE(m.flag_source, '') AS flag_source,
               -- PU uncertainty flags strictly for training sample_weight cleaning (NEVER features)
               CASE WHEN m.account_id IS NULL AND (
                   COALESCE(lp.has_train_lien_pu, 0) = 1
                   OR a.status IN ('debit_freeze', 'total_freeze')
                   OR COALESCE(ap.has_highrisk_alert_pu, 0) = 1
               ) THEN 1 ELSE 0 END::TINYINT AS is_pu_uncertain_neg
        FROM all_a a
        LEFT JOIN mules m ON a.account_id = m.account_id
        LEFT JOIN sub s ON a.account_id = s.account_id
        LEFT JOIN liens_pu lp ON a.account_id = lp.account_id
        LEFT JOIN alerts_pu ap ON a.account_id = ap.account_id
        ORDER BY a.account_id
        """
    ).df()

    n = len(acct_df)
    acct_to_idx = pd.Series(np.arange(n, dtype=np.int32), index=acct_df["account_id"].values)
    uf = UnionFind(n)

    def union_groups(sql: str, label: str) -> int:
        pairs = con.execute(sql).fetchall()
        merged = 0
        for a_id, b_id in pairs:
            ia = acct_to_idx.get(a_id)
            ib = acct_to_idx.get(b_id)
            if ia is not None and ib is not None:
                uf.union(int(ia), int(ib))
                merged += 1
        print(f"  [IdentityUF] {label}: merged {merged:,} edges")
        return merged

    # Link via customer_account_linkage (primary, joint, nominee, guardian)
    union_groups(
        f"""
        WITH g AS (
            SELECT customer_id, MIN(account_id) AS anchor
            FROM read_parquet('{d1p}/customers/customer_account_linkage.parquet')
            GROUP BY 1 HAVING COUNT(DISTINCT account_id) > 1
        )
        SELECT DISTINCT g.anchor, l.account_id
        FROM read_parquet('{d1p}/customers/customer_account_linkage.parquet') l
        JOIN g ON l.customer_id = g.customer_id
        WHERE l.account_id != g.anchor
        """,
        "customer_account_linkage",
    )

    # Link via pan_hash, mobile_hash, aadhaar_hash across all 5 banks (cap group <= 50)
    for col in ["pan_hash", "mobile_hash", "aadhaar_hash"]:
        union_groups(
            f"""
            WITH ac AS (
                SELECT l.account_id, c.{col} AS key_val
                FROM read_parquet('{d1p}/customers/customer_account_linkage.parquet') l
                JOIN read_parquet('{d1p}/customers/customers.parquet') c ON l.customer_id = c.customer_id
                WHERE c.{col} IS NOT NULL AND c.{col} != ''
            ),
            g AS (
                SELECT key_val, MIN(account_id) AS anchor
                FROM ac GROUP BY 1 HAVING COUNT(DISTINCT account_id) BETWEEN 2 AND 50
            )
            SELECT DISTINCT g.anchor, ac.account_id
            FROM ac JOIN g ON ac.key_val = g.key_val
            WHERE ac.account_id != g.anchor
            """,
            col,
        )

    # Link via shared device_id in D3/devices/bindings (degree 2..50)
    union_groups(
        f"""
        WITH b AS (
            SELECT DISTINCT device_id, account_id
            FROM read_parquet('{d3p}/devices/bindings/**/*.parquet')
            WHERE device_id IS NOT NULL
        ),
        g AS (
            SELECT device_id, MIN(account_id) AS anchor
            FROM b GROUP BY 1 HAVING COUNT(DISTINCT account_id) BETWEEN 2 AND 50
        )
        SELECT DISTINCT g.anchor, b.account_id
        FROM b JOIN g ON b.device_id = g.device_id
        WHERE b.account_id != g.anchor
        """,
        "d3_device_id",
    )

    roots = np.array([uf.find(i) for i in range(n)], dtype=np.int32)
    # Remap roots to contiguous cluster IDs
    _, cluster_ids = np.unique(roots, return_inverse=True)
    acct_df["identity_cluster_id"] = cluster_ids.astype(np.int32)

    # Assign 6-month training block for every train mule:
    # H1: 2024-04-01..2024-09-30, H2: 2024-10-01..2025-03-31, H3: 2025-04-01..2025-09-30
    fdt = pd.to_datetime(acct_df["flag_date"])
    h_blk = np.zeros(n, dtype=np.int8)
    h_blk[(fdt >= "2024-04-01") & (fdt <= "2024-09-30")] = 1
    h_blk[(fdt >= "2024-10-01") & (fdt <= "2025-03-31")] = 2
    h_blk[(fdt >= "2025-04-01") & (fdt <= "2025-09-30")] = 3
    acct_df["mule_half_block"] = h_blk

    # Assign exact quarter (1..6) for train mules
    q_blk = np.zeros(n, dtype=np.int8)
    q_bounds = [
        (1, "2024-04-01", "2024-06-30"),
        (2, "2024-07-01", "2024-09-30"),
        (3, "2024-10-01", "2024-12-31"),
        (4, "2025-01-01", "2025-03-31"),
        (5, "2025-04-01", "2025-06-30"),
        (6, "2025-07-01", "2025-09-30"),
    ]
    for qi, qs, qe in q_bounds:
        q_blk[(fdt >= qs) & (fdt <= qe)] = qi
    acct_df["mule_qtr_block"] = q_blk

    # StratifiedGroupKFold(n_splits=5) stratified on (bank_id, is_mule_train)
    strat_key = acct_df["bank_id"].astype(str) + "_" + acct_df["is_mule_train"].astype(str)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds = np.full(n, -1, dtype=np.int8)
    for fold_id, (_, va_idx) in enumerate(sgkf.split(acct_df, strat_key, groups=acct_df["identity_cluster_id"])):
        folds[va_idx] = fold_id
    assert (folds >= 0).all(), "Unassigned folds!"
    acct_df["fold_id"] = folds

    # Verify ZERO identity cluster leakage across folds
    c_folds = acct_df.groupby("identity_cluster_id")["fold_id"].nunique()
    assert int(c_folds.max()) == 1, f"IDENTITY LEAKAGE DETECTED! max folds per cluster = {c_folds.max()}"

    acct_df.to_parquet(out_path, index=False, compression="zstd")
    con.close()
    clean_duckdb_tmp()

    summary = {
        "n_accounts": int(n),
        "n_identity_clusters": int(acct_df["identity_cluster_id"].nunique()),
        "n_train_mules": int(acct_df["is_mule_train"].sum()),
        "n_pu_uncertain_neg": int(acct_df["is_pu_uncertain_neg"].sum()),
        "n_d1_sub": int(acct_df["in_d1_sub"].sum()),
        "half_block_mules": {str(k): int((h_blk == k).sum()) for k in [1, 2, 3]},
        "fold_mules": {str(f): int(acct_df.loc[acct_df["fold_id"] == f, "is_mule_train"].sum()) for f in range(5)},
        "max_folds_per_cluster": int(c_folds.max()),
        "runtime_s": round(time.time() - t0, 2),
        "resources": check_resources("build_identity_clusters_done"),
    }
    (OUTPUT_DIR / "identity_folds_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("IDENTITY CLUSTERS & FOLDS BUILT:", json.dumps(summary, indent=2))
    return out_path


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    # Fast quantile + uniform grid search strictly on inner-OOF predictions
    qs = np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), np.quantile(y_prob, np.linspace(0.90, 0.9995, 50))]))
    best_t, best_f1 = 0.5, 0.0
    for t in qs:
        pred = (y_prob >= t).astype(np.int8)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        if tp == 0:
            continue
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def compute_full_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fold_ids: Optional[np.ndarray] = None,
    bank_ids: Optional[np.ndarray] = None,
    fold_thresholds: Optional[Dict[int, float]] = None,
    ks: Tuple[int, ...] = (1000, 3000, 5000, 10000),
) -> Dict:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    ap = float(average_precision_score(y_true, y_prob))
    auc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob)

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    total_pos = max(int(y_true.sum()), 1)
    pk, rk = {}, {}
    for k in ks:
        kk = min(k, len(y_sorted))
        hits = int(y_sorted[:kk].sum())
        pk[f"P@{k}"] = round(hits / kk, 5)
        rk[f"R@{k}"] = round(hits / total_pos, 5)

    # Fold-honest thresholded F1 if per-fold thresholds supplied, else leave-one-fold-out threshold
    if fold_ids is not None:
        pred_bin = np.zeros_like(y_true)
        used_th = {}
        for f in sorted(np.unique(fold_ids)):
            va_m = fold_ids == f
            if fold_thresholds is not None and int(f) in fold_thresholds:
                th = fold_thresholds[int(f)]
            else:
                tr_m = ~va_m
                th, _ = find_best_f1_threshold(y_true[tr_m], y_prob[tr_m])
            used_th[int(f)] = round(float(th), 5)
            pred_bin[va_m] = (y_prob[va_m] >= th).astype(np.int8)
        f1_fh = float(f1_score(y_true, pred_bin, zero_division=0))
        prec_fh = float(precision_score(y_true, pred_bin, zero_division=0))
        rec_fh = float(recall_score(y_true, pred_bin, zero_division=0))
    else:
        used_th = {}
        pred_bin = (y_prob >= 0.5).astype(np.int8)
        f1_fh = float(f1_score(y_true, pred_bin, zero_division=0))
        prec_fh = float(precision_score(y_true, pred_bin, zero_division=0))
        rec_fh = float(recall_score(y_true, pred_bin, zero_division=0))

    fold_metrics = {}
    if fold_ids is not None:
        aps, aucs = [], []
        for f in sorted(np.unique(fold_ids)):
            m = fold_ids == f
            f_ap = float(average_precision_score(y_true[m], y_prob[m]))
            f_auc = float(roc_auc_score(y_true[m], y_prob[m]))
            aps.append(f_ap)
            aucs.append(f_auc)
            fold_metrics[str(int(f))] = {"ap": round(f_ap, 6), "roc_auc": round(f_auc, 6), "pos": int(y_true[m].sum()), "n": int(m.sum())}
        fold_metrics["mean_ap"] = round(float(np.mean(aps)), 6)
        fold_metrics["std_ap"] = round(float(np.std(aps)), 6)
        fold_metrics["mean_roc_auc"] = round(float(np.mean(aucs)), 6)
        fold_metrics["std_roc_auc"] = round(float(np.std(aucs)), 6)

    bank_metrics = {}
    if bank_ids is not None:
        for b in sorted(np.unique(bank_ids)):
            m = bank_ids == b
            if y_true[m].sum() > 0:
                bank_metrics[str(b)] = {
                    "ap": round(float(average_precision_score(y_true[m], y_prob[m])), 6),
                    "roc_auc": round(float(roc_auc_score(y_true[m], y_prob[m])), 6),
                    "pos": int(y_true[m].sum()),
                    "n": int(m.sum()),
                }

    return {
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "prevalence_pct": round(100.0 * float(y_true.mean()), 4),
        "ap": round(ap, 6),
        "roc_auc": round(auc, 6),
        "f1_fold_honest": round(f1_fh, 6),
        "precision_fh": round(prec_fh, 6),
        "recall_fh": round(rec_fh, 6),
        "brier": round(brier, 6),
        "ece_10bin": round(ece, 6),
        "precision_at_k": pk,
        "recall_at_k": rk,
        "fold_thresholds": used_th,
        "per_fold": fold_metrics,
        "per_bank": bank_metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_identity_clusters_and_folds(force=args.force)
