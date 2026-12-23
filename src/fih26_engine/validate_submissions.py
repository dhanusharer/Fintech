"""
src/fih26_engine/validate_submissions.py
Out-of-core DuckDB streaming validator verifying every FIH26 submission CSV
against its official sample_submission*.csv ground truth.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from src.fih26_engine.config import (
    BANKS,
    D1_ROOT,
    D3_ROOT,
    D4_ROOT,
    OUTPUT_DIR,
    S5_ROOT,
    SUBMISSIONS_BASELINE_DIR,
    SUBMISSIONS_CANDIDATE_DIR,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)


def validate_two_col_submission(
    sub_path: Path,
    sample_path: Path,
    id_col: str,
    score_col: str = "score",
    check_order: bool = True,
) -> Dict:
    if not sub_path.exists():
        return {"submission": str(sub_path), "exists": False, "passed": False}

    con = make_duckdb(memory_limit="4GB", threads=6)
    sp = posix(sub_path)
    smp = posix(sample_path)

    # Check headers
    sub_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv('{sp}', header=true, auto_detect=true) LIMIT 0").fetchall()]
    smp_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv('{smp}', header=true, auto_detect=true) LIMIT 0").fetchall()]

    # Basic stats & NaN/Inf/Duplicate/Null check
    stats = con.execute(
        f"""
        WITH s AS (SELECT "{id_col}" AS k, TRY_CAST("{score_col}" AS DOUBLE) AS sc, "{score_col}" AS raw_sc
                   FROM read_csv('{sp}', header=true, auto_detect=true)),
             r AS (SELECT "{id_col}" AS k FROM read_csv('{smp}', header=true, auto_detect=true))
        SELECT
            (SELECT COUNT(*) FROM s) AS sub_rows,
            (SELECT COUNT(*) FROM r) AS sample_rows,
            (SELECT COUNT(DISTINCT k) FROM s) AS sub_distinct_keys,
            (SELECT COUNT(*) FROM s WHERE k IS NULL OR sc IS NULL OR isnan(sc) OR isinf(sc)) AS bad_values,
            (SELECT MIN(sc) FROM s) AS min_score,
            (SELECT MAX(sc) FROM s) AS max_score,
            (SELECT AVG(sc) FROM s) AS mean_score,
            (SELECT STDDEV(sc) FROM s) AS std_score,
            (SELECT COUNT(*) FROM r LEFT JOIN s ON r.k = s.k WHERE s.k IS NULL) AS missing_keys,
            (SELECT COUNT(*) FROM s LEFT JOIN r ON s.k = r.k WHERE r.k IS NULL) AS extra_keys
        """
    ).fetchone()

    sub_rows, sample_rows, sub_distinct, bad_vals, mn, mx, avg, std, missing_k, extra_k = stats

    order_mismatches = 0
    if check_order and sub_rows == sample_rows:
        order_mismatches = int(
            con.execute(
                f"""
                WITH s AS (SELECT row_number() OVER () AS rn, "{id_col}" AS k FROM read_csv('{sp}', header=true, auto_detect=true)),
                     r AS (SELECT row_number() OVER () AS rn, "{id_col}" AS k FROM read_csv('{smp}', header=true, auto_detect=true))
                SELECT COUNT(*) FROM s JOIN r ON s.rn = r.rn WHERE s.k != r.k
                """
            ).fetchone()[0]
        )

    con.close()
    clean_duckdb_tmp()

    passed = (
        sub_cols == smp_cols
        and sub_rows == sample_rows
        and sub_distinct == sample_rows
        and bad_vals == 0
        and missing_k == 0
        and extra_k == 0
        and order_mismatches == 0
        and std is not None
        and float(std) > 1e-9
    )

    return {
        "submission": str(sub_path.name),
        "path": str(sub_path),
        "sample": str(sample_path.name),
        "exists": True,
        "columns_match": sub_cols == smp_cols,
        "sub_cols": sub_cols,
        "sample_cols": smp_cols,
        "sub_rows": int(sub_rows),
        "sample_rows": int(sample_rows),
        "distinct_keys": int(sub_distinct),
        "bad_values": int(bad_vals),
        "missing_keys": int(missing_k),
        "extra_keys": int(extra_k),
        "order_mismatches": int(order_mismatches),
        "min_score": round(float(mn), 6) if mn is not None else None,
        "max_score": round(float(mx), 6) if mx is not None else None,
        "mean_score": round(float(avg), 6) if avg is not None else None,
        "std_score": round(float(std), 6) if std is not None else None,
        "size_mb": round(sub_path.stat().st_size / (1024**2), 2),
        "passed": bool(passed),
    }


def validate_all_present() -> Dict:
    ensure_dirs()
    specs = [
        (SUBMISSIONS_BASELINE_DIR / "D1_mule_accounts_baseline.csv", D1_ROOT / "sample_submission_mule_accounts.csv", "account_id", "score"),
        (SUBMISSIONS_CANDIDATE_DIR / "D1_mule_accounts_v2.csv", D1_ROOT / "sample_submission_mule_accounts.csv", "account_id", "score"),
        (SUBMISSIONS_CANDIDATE_DIR / "D3_payment_sessions.csv", D3_ROOT / "sample_submission_payment_sessions.csv", "session_id", "score"),
        (SUBMISSIONS_CANDIDATE_DIR / "D4_loan_default.csv", D4_ROOT / "sample_submission_loan_default.csv", "loan_id", "score"),
    ]
    for b in BANKS.values():
        specs.append(
            (
                SUBMISSIONS_CANDIDATE_DIR / f"{b.short_code}_mule_accounts.csv",
                b.d2_root / "sample_submission_mule_accounts.csv",
                "native_acct_no",
                "score",
            )
        )

    results = []
    for sub_p, smp_p, idc, scc in specs:
        if sub_p.exists():
            res = validate_two_col_submission(sub_p, smp_p, idc, scc)
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(f"  [{status}] {res['submission']}: rows={res['sub_rows']:,}/{res['sample_rows']:,} bad={res['bad_values']} mean={res['mean_score']} std={res['std_score']}")

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "validated_count": len(results),
        "all_passed": all(r["passed"] for r in results) if results else False,
        "results": results,
    }
    (OUTPUT_DIR / "submission_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    validate_all_present()
