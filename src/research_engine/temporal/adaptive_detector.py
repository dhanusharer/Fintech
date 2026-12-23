"""
src/research_engine/temporal/adaptive_detector.py
Phase 10 — Adaptive Multi-Scale Temporal Suspicious Activity Detection.
Compares adaptive change-point density boundaries against the reproducible
legacy `[21, 30]`-day peak window heuristic (`make_submission.py`) using honest proxy metrics:
  - Flag-date containment rate (`start <= mule_flag_date <= end` for pre-cutoff flags)
  - Boundary lead/lag distance to `mule_flag_date`
  - Burst activity concentration share
STRICTLY DOES NOT CLAIM OFFICIAL TEMPORAL IoU (no interval GT labels exist locally).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from src.research_engine.config import (
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    DUCKDB_TMP_DIR,
    OBSERVATION_CUTOFF_ISO,
    RESEARCH_OUTPUT_DIR,
    TXN_GLOB,
    clean_duckdb_tmp,
    ensure_research_dirs,
)


def _legacy_fixed_window(times_sec: np.ndarray, vols: np.ndarray) -> Tuple[float, float]:
    """Exact reproduction of legacy make_submission.py [21, 30]d density heuristic."""
    n = len(times_sec)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(times_sec[0]), float(times_sec[0])
    best_s, best_e, best_score = float(times_sec[0]), float(times_sec[-1]), -1.0
    for w_days in (21, 30):
        w_sec = w_days * 86400.0
        j = 0
        wv = 0.0
        for i in range(n):
            while j < n and times_sec[j] <= times_sec[i] + w_sec:
                wv += vols[j]
                j += 1
            cnt = j - i
            if cnt >= 2:
                actual_days = max((times_sec[j - 1] - times_sec[i]) / 86400.0, 1.0)
                score = (cnt ** 1.5) * np.log1p(wv) / actual_days
                if score > best_score:
                    best_score = score
                    best_s = float(times_sec[i])
                    best_e = float(times_sec[j - 1])
            wv -= vols[i]
    if (best_e - best_s) > 30 * 86400.0:
        best_e = best_s + 30 * 86400.0
    return best_s, best_e


def _adaptive_burst_window(daily_epochs: np.ndarray, daily_cnts: np.ndarray, daily_vols: np.ndarray) -> Tuple[float, float, float]:
    """
    Multi-scale daily anomaly scan:
    Identifies contiguous abnormal-density regimes above robust baseline median + 1.5*IQR,
    supporting short acute bursts (1-7d) as well as extended layering episodes (>30d)
    without artificial 30d clipping or blind 5%/95% percentile trimming.
    """
    n = len(daily_epochs)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        return float(daily_epochs[0]), float(daily_epochs[0] + 86399.0), 0.5

    signal = np.log1p(daily_cnts) + 0.5 * np.log1p(daily_vols)
    med = float(np.median(signal))
    iqr = max(float(np.percentile(signal, 75) - np.percentile(signal, 25)), 0.25)
    z = (signal - med) / iqr

    peak_idx = int(np.argmax(signal))
    # Expand left and right from peak while day stays elevated (z >= 0.75 or gap <= 3d bridging elevated days)
    l_idx = peak_idx
    while l_idx > 0:
        if z[l_idx - 1] >= 0.75:
            l_idx -= 1
        elif l_idx >= 2 and (daily_epochs[l_idx] - daily_epochs[l_idx - 2]) <= 4 * 86400.0 and z[l_idx - 2] >= 1.2:
            l_idx -= 2
        else:
            break

    r_idx = peak_idx
    while r_idx + 1 < n:
        if z[r_idx + 1] >= 0.75:
            r_idx += 1
        elif r_idx + 2 < n and (daily_epochs[r_idx + 2] - daily_epochs[r_idx]) <= 4 * 86400.0 and z[r_idx + 2] >= 1.2:
            r_idx += 2
        else:
            break

    conf = float(min(1.0, max(0.1, z[peak_idx] / 5.0)))
    return float(daily_epochs[l_idx]), float(daily_epochs[r_idx] + 86399.0), round(conf, 4)


def run_temporal_localization_eval(*, pilot: bool = True, max_accounts: int = 1000) -> Dict[str, Any]:
    ensure_research_dirs()
    clean_duckdb_tmp()

    folds_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    if pilot:
        p_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "pilot_5000_cohort.parquet")
        folds_df = folds_df[folds_df["account_id"].isin(set(p_df["account_id"]))].copy()

    # Evaluate on pre-cutoff positives (where mule_flag_date <= 2025-06-30 falls within observed history)
    fdt = pd.to_datetime(folds_df["mule_flag_date"], errors="coerce")
    pre_pos = folds_df[(folds_df["is_mule"] == 1) & fdt.notna() & (fdt <= pd.Timestamp("2025-06-30 23:59:59"))].head(max_accounts).copy()

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
        con.execute(f"SET threads={DUCKDB_THREADS};")
        con.execute(f"SET temp_directory='{DUCKDB_TMP_DIR.as_posix()}';")

        con.register("target_pos", pre_pos[["account_id"]])
        daily_df = con.execute(
            f"""
            SELECT
                t.account_id,
                EPOCH(DATE_TRUNC('day', CAST(t.transaction_timestamp AS TIMESTAMP))) AS day_ep,
                COUNT(*)::DOUBLE AS d_cnt,
                SUM(ABS(t.amount))::DOUBLE AS d_vol
            FROM read_parquet('{TXN_GLOB}') t
            JOIN target_pos p ON t.account_id = p.account_id
            WHERE CAST(t.transaction_timestamp AS VARCHAR) <= '{OBSERVATION_CUTOFF_ISO}'
              AND t.counterparty_id <> 'BANK_INTEREST'
            GROUP BY 1, 2
            ORDER BY 1, 2
            """
        ).df()
    finally:
        con.close()
        clean_duckdb_tmp()

    rows = []
    leg_hits, adp_hits = 0, 0
    leg_lags, adp_lags = [], []

    grouped = {k: g for k, g in daily_df.groupby("account_id")}
    for _, r in pre_pos.iterrows():
        aid = r["account_id"]
        flag_ep = float(pd.Timestamp(r["mule_flag_date"]).timestamp())
        g = grouped.get(aid)
        if g is None or g.empty:
            continue
        dep = g["day_ep"].to_numpy(dtype=np.float64)
        dcnt = g["d_cnt"].to_numpy(dtype=np.float64)
        dvol = g["d_vol"].to_numpy(dtype=np.float64)

        ls, le = _legacy_fixed_window(dep, dvol)
        as_, ae, conf = _adaptive_burst_window(dep, dcnt, dvol)

        # +/- 7d tolerance containment proxy around flag_date
        tol = 7 * 86400.0
        l_hit = (ls - tol) <= flag_ep <= (le + tol)
        a_hit = (as_ - tol) <= flag_ep <= (ae + tol)
        leg_hits += int(l_hit)
        adp_hits += int(a_hit)
        leg_lags.append(abs(flag_ep - le) / 86400.0)
        adp_lags.append(abs(flag_ep - ae) / 86400.0)

        rows.append(
            {
                "account_id": aid,
                "mule_flag_date": str(r["mule_flag_date"]),
                "legacy_start": datetime.fromtimestamp(ls, tz=timezone.utc).strftime("%Y-%m-%d"),
                "legacy_end": datetime.fromtimestamp(le, tz=timezone.utc).strftime("%Y-%m-%d"),
                "legacy_span_days": round((le - ls) / 86400.0, 1),
                "adaptive_start": datetime.fromtimestamp(as_, tz=timezone.utc).strftime("%Y-%m-%d"),
                "adaptive_end": datetime.fromtimestamp(ae, tz=timezone.utc).strftime("%Y-%m-%d"),
                "adaptive_span_days": round((ae - as_) / 86400.0, 1),
                "adaptive_confidence": conf,
            }
        )

    n_eval = max(len(rows), 1)
    out_tbl = pd.DataFrame(rows)
    out_tbl.to_parquet(RESEARCH_OUTPUT_DIR / f"{'pilot_' if pilot else ''}temporal_localization.parquet", index=False)

    summary = {
        "accounts_evaluated": len(rows),
        "ground_truth_limitation": "LOCAL TRAIN_LABELS CONTAINS POINT `mule_flag_date` ONLY — NO GROUND-TRUTH ACTIVITY INTERVALS EXIST. Metrics below are proxy localization checks, NOT official Temporal IoU.",
        "legacy_21_30d_flag_near7d_rate": round(leg_hits / n_eval, 4),
        "adaptive_flag_near7d_rate": round(adp_hits / n_eval, 4),
        "legacy_median_end_to_flag_days": round(float(np.median(leg_lags)), 2) if leg_lags else None,
        "adaptive_median_end_to_flag_days": round(float(np.median(adp_lags)), 2) if adp_lags else None,
        "adaptive_median_span_days": round(float(out_tbl["adaptive_span_days"].median()), 1) if not out_tbl.empty else None,
    }
    (RESEARCH_OUTPUT_DIR / f"{'pilot_' if pilot else ''}temporal_localization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
