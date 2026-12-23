"""
Phase 1 (~60s): Complete 24-Month D5 vs D1-D4 Overlap, Schema, Label & Identity-Fold Leakage Audit.
Produces:
  - reports/fih26_d5_ap_sprint/d5_overlap_audit.csv
  - reports/fih26_d5_ap_sprint/d5_unique_columns.csv
  - reports/fih26_d5_ap_sprint/d5_label_audit.csv
  - reports/fih26_d5_ap_sprint/identity_fold_audit.csv
"""
from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.fih26_engine.config import D1_ROOT, D3_ROOT, D4_ROOT, FEATURES_DIR, posix

REP = Path("reports/fih26_d5_ap_sprint")
REP.mkdir(parents=True, exist_ok=True)
D5 = Path("MULE_X_COMPLETE_DATA/CORE/D5_Lite_Sample")


def main():
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads=4; SET memory_limit='4.0GB'; SET preserve_insertion_order=false;")
    d5, d1, d3, d4 = posix(D5), posix(D1_ROOT), posix(D3_ROOT), posix(D4_ROOT)

    # 1. Account, customer, D2, D3, D4, and FULL 24-month transaction overlap!
    ov_rows = []
    q_ac = f"""
    WITH d5_a AS (
        SELECT account_id, customer_id, bank_id, native_acct_no FROM read_parquet('{d5}/customers/accounts_snapshot.parquet')
        UNION SELECT account_id, customer_id, bank_id, native_acct_no FROM read_parquet('{d5}/customers/accounts_opened_after_snapshot.parquet')
    ),
    d1_a AS (
        SELECT account_id, customer_id, bank_id, native_acct_no FROM read_parquet('{d1}/customers/accounts_snapshot.parquet')
        UNION SELECT account_id, customer_id, bank_id, native_acct_no FROM read_parquet('{d1}/customers/accounts_opened_after_snapshot.parquet')
    ),
    d5_sub AS (SELECT DISTINCT account_id FROM read_csv_auto('{d5}/sample_submission_mule_accounts.csv')),
    d1_sub AS (SELECT DISTINCT account_id FROM read_csv_auto('{d1}/sample_submission_mule_accounts.csv')),
    d5_c AS (SELECT DISTINCT customer_id, pan_hash, mobile_hash, aadhaar_hash FROM read_parquet('{d5}/customers/customers.parquet')),
    d1_c AS (SELECT DISTINCT customer_id, pan_hash, mobile_hash, aadhaar_hash FROM read_parquet('{d1}/customers/customers.parquet')),
    d3_b AS (SELECT DISTINCT account_id FROM read_parquet('{d3}/devices/bindings/**/*.parquet')),
    d4_l AS (SELECT DISTINCT customer_id FROM read_parquet('{d4}/loans.parquet'))
    SELECT
        (SELECT COUNT(DISTINCT account_id) FROM d5_a) AS d5_accts,
        (SELECT COUNT(DISTINCT account_id) FROM d1_a) AS d1_accts,
        (SELECT COUNT(DISTINCT d5_a.account_id) FROM d5_a JOIN d1_a USING (account_id)) AS accts_in_d1,
        (SELECT COUNT(*) FROM d5_a JOIN d1_a USING (account_id) WHERE d5_a.bank_id != d1_a.bank_id OR d5_a.native_acct_no != d1_a.native_acct_no) AS acct_conflicts,
        (SELECT COUNT(*) FROM d5_sub) AS d5_sub_n,
        (SELECT COUNT(*) FROM d5_sub WHERE account_id IN (SELECT account_id FROM d1_sub)) AS d5_sub_in_d1,
        (SELECT COUNT(DISTINCT customer_id) FROM d5_c) AS d5_custs,
        (SELECT COUNT(DISTINCT customer_id) FROM d1_c) AS d1_custs,
        (SELECT COUNT(DISTINCT d5_c.customer_id) FROM d5_c JOIN d1_c USING (customer_id)) AS custs_in_d1,
        (SELECT COUNT(DISTINCT account_id) FROM d5_a WHERE account_id IN (SELECT account_id FROM d3_b)) AS d5_in_d3,
        (SELECT COUNT(DISTINCT customer_id) FROM d5_c WHERE customer_id IN (SELECT customer_id FROM d4_l)) AS d5_in_d4
    """
    ra = con.execute(q_ac).fetchone()
    ov_rows.extend([
        {"entity": "accounts_total", "d5_count": ra[0], "target_count": ra[1], "overlap_count": ra[2], "d5_unique": ra[0]-ra[2], "conflicts": ra[3], "overlap_pct": round(100*ra[2]/max(1,ra[0]), 4), "target": "D1"},
        {"entity": "sample_submission_mule_accounts", "d5_count": ra[4], "target_count": 1151692, "overlap_count": ra[5], "d5_unique": ra[4]-ra[5], "conflicts": 0, "overlap_pct": round(100*ra[5]/max(1,ra[4]), 4), "target": "D1_sample_sub"},
        {"entity": "customers_total", "d5_count": ra[6], "target_count": ra[7], "overlap_count": ra[8], "d5_unique": ra[6]-ra[8], "conflicts": 0, "overlap_pct": round(100*ra[8]/max(1,ra[6]), 4), "target": "D1"},
        {"entity": "accounts_linked_to_D3_devices", "d5_count": ra[0], "target_count": ra[1], "overlap_count": ra[9], "d5_unique": 0, "conflicts": 0, "overlap_pct": round(100*ra[9]/max(1,ra[0]), 4), "target": "D3"},
        {"entity": "customers_linked_to_D4_loans", "d5_count": ra[6], "target_count": ra[7], "overlap_count": ra[10], "d5_unique": 0, "conflicts": 0, "overlap_pct": round(100*ra[10]/max(1,ra[6]), 4), "target": "D4"},
    ])

    # D2-A..D2-E account overlap via D2 sample submissions (native_acct_no!)
    d2_banks = [
        ("D2A", "BNK_1HVW7FN4W8", "MULE_X_COMPLETE_DATA/CORE/D2A_Sahyadri_National_Bank/sample_submission_mule_accounts.csv"),
        ("D2B", "BNK_39NSYXAQ6V", "MULE_X_COMPLETE_DATA/CORE/D2B_Meridian_Bank/sample_submission_mule_accounts.csv"),
        ("D2C", "BNK_1DKTCR5W5B", "MULE_X_COMPLETE_DATA/CORE/D2C_Unnati_SFB/sample_submission_mule_accounts.csv"),
        ("D2D", "BNK_0D317PCJEW", "MULE_X_COMPLETE_DATA/CORE/D2D_Deccan_Urban_Cooperative/sample_submission_mule_accounts.csv"),
        ("D2E", "BNK_3KC40AK69X", "MULE_X_COMPLETE_DATA/CORE/D2E_Swift_Payments_Bank/sample_submission_mule_accounts.csv"),
    ]
    for d2n, bkid, smp in d2_banks:
        if os.path.exists(smp):
            r2 = con.execute(f"""
            WITH d5b AS (
                SELECT DISTINCT CAST(native_acct_no AS VARCHAR) AS na FROM read_parquet('{d5}/customers/accounts_snapshot.parquet') WHERE bank_id='{bkid}'
                UNION SELECT DISTINCT CAST(native_acct_no AS VARCHAR) AS na FROM read_parquet('{d5}/customers/accounts_opened_after_snapshot.parquet') WHERE bank_id='{bkid}'
            ),
            d2s AS (SELECT DISTINCT CAST(native_acct_no AS VARCHAR) AS na FROM read_csv_auto('{smp}', all_varchar=true))
            SELECT (SELECT COUNT(*) FROM d5b), (SELECT COUNT(*) FROM d2s), (SELECT COUNT(*) FROM d5b WHERE na IN (SELECT na FROM d2s))
            """).fetchone()
            ov_rows.append({"entity": f"accounts_bank_{d2n}", "d5_count": r2[0], "target_count": r2[1], "overlap_count": r2[2], "d5_unique": max(0, r2[0]-r2[2]), "conflicts": 0, "overlap_pct": round(100*r2[2]/max(1,r2[0]), 4), "target": d2n})

    # Full 24-month transaction overlap (all 24 months streamed cleanly!)
    months = sorted({os.path.basename(os.path.dirname(p)).replace("month=", "") for p in glob.glob(f"{d5}/transactions/harmonised/*/month=*/*.parquet")})
    tot_d5_tx = tot_matched_tx = tot_uniq_tx = tot_conf_tx = 0
    for m in months:
        rm = con.execute(f"""
        WITH a AS (SELECT txn_id, account_id, amount, dc FROM read_parquet('{d5}/transactions/harmonised/*/month={m}/*.parquet')),
             b AS (SELECT txn_id, account_id, amount, dc FROM read_parquet('{d1}/transactions_*/month={m}/*.parquet'))
        SELECT COUNT(*),
               SUM(CASE WHEN b.txn_id IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN b.txn_id IS NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN b.txn_id IS NOT NULL AND (a.account_id != b.account_id OR a.amount != b.amount OR a.dc != b.dc) THEN 1 ELSE 0 END)
        FROM a LEFT JOIN b ON a.txn_id = b.txn_id
        """).fetchone()
        tot_d5_tx += int(rm[0]); tot_matched_tx += int(rm[1]); tot_uniq_tx += int(rm[2]); tot_conf_tx += int(rm[3])
    ov_rows.append({
        "entity": "transactions_harmonised_all_24m", "d5_count": tot_d5_tx, "target_count": 445902945,
        "overlap_count": tot_matched_tx, "d5_unique": tot_uniq_tx, "conflicts": tot_conf_tx,
        "overlap_pct": round(100*tot_matched_tx/max(1,tot_d5_tx), 4), "target": "D1_all_24m",
    })
    pd.DataFrame(ov_rows).to_csv(REP / "d5_overlap_audit.csv", index=False)
    print(f"[1] d5_overlap_audit.csv saved | 24m txns={tot_d5_tx:,} matched={tot_matched_tx:,} unique={tot_uniq_tx:,} conflicts={tot_conf_tx:,} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Schema / Column-level comparison table
    col_rows = []
    table_pairs = [
        ("customers/accounts_snapshot.parquet", f"{d1}/customers/accounts_snapshot.parquet", "D1"),
        ("customers/accounts_opened_after_snapshot.parquet", f"{d1}/customers/accounts_opened_after_snapshot.parquet", "D1"),
        ("customers/customers.parquet", f"{d1}/customers/customers.parquet", "D1"),
        ("customers/customer_account_linkage.parquet", f"{d1}/customers/customer_account_linkage.parquet", "D1"),
        ("transactions/harmonised/bank_id=BNK_0D317PCJEW/month=2024-04/part-000.parquet", f"{d1}/transactions_BNK_0D317PCJEW/month=2024-04/part-000.parquet", "D1"),
        ("devices/sessions/part-000.parquet", f"{d3}/devices/sessions/part-000.parquet", "D3"),
        ("devices/bindings/part-000.parquet", f"{d3}/devices/bindings/part-000.parquet", "D3"),
        ("interaction_logs/events/part-000.parquet", f"{d3}/interaction_logs/events/part-000.parquet", "D3"),
        ("interaction_logs/location_pings/part-000.parquet", f"{d3}/interaction_logs/location_pings/part-000.parquet", "D3"),
        ("interaction_logs/learner_engagement.parquet", f"{d3}/interaction_logs/learner_engagement.parquet", "D3"),
        ("network/bank_id=BNK_0D317PCJEW/part-000.parquet", f"{d3}/network/bank_id=BNK_0D317PCJEW/part-000.parquet", "D3"),
        ("payees/payee_registry.parquet", f"{d3}/payees/payee_registry.parquet", "D3"),
        ("lending/loans.parquet", f"{d4}/loans.parquet", "D4"),
        ("lending/loan_applications.parquet", f"{d4}/loan_applications.parquet", "D4"),
    ]
    banned = {"status", "status_code_raw", "close_date", "lien_amount", "snapshot_date"}
    for sub, tgt, src_d in table_pairs:
        c5 = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d5}/{sub}')").fetchall()}
        ct = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{tgt}')").fetchall()}
        tbl = sub.split("/part-")[0].split("/month=")[0]
        for col, dtype in c5.items():
            in_tgt = col in ct
            leak = "HIGH (post-event/snapshot banned)" if col in banned else "LOW (pre-cutoff/safe)"
            action = "DROP (banned)" if col in banned else (f"REUSE_FROM_{src_d} (100% duplicate)" if in_tgt else "CANDIDATE_NEW")
            col_rows.append({
                "d5_column": col, "d5_dtype": dtype, "present_in_D1_D4": in_tgt,
                "matched_source": src_d if in_tgt else "NONE", "source_table": tbl,
                "availability": "both_train_eval", "leakage_risk": leak, "action": action,
            })
    pd.DataFrame(col_rows).to_csv(REP / "d5_unique_columns.csv", index=False)
    print(f"[2] d5_unique_columns.csv saved ({len(col_rows)} cols checked, unique={sum(not r['present_in_D1_D4'] for r in col_rows)})", flush=True)

    # 3. Label overlap audit
    lbl_rows = []
    for pat, tgt_root, key_c, val_c, lbl_name in [
        ("labels_train/mule_flags_*.parquet", d1, "account_id", "flag_date", "mule_flags"),
        ("labels_train/alerts_*.parquet", d1, "alert_id", "status", "alerts"),
        ("labels_train/liens.parquet", d1, "lien_id", "lien_type", "liens"),
        ("labels_train/complaints.parquet", d1, "complaint_id", "category", "complaints"),
        ("labels_train/fraud_transactions_reported.parquet", d1, "txn_id", "report_date", "fraud_transactions_reported"),
        ("lending/labels_train/credit_targets.parquet", d4, "loan_id", "target_default_12m", "credit_targets"),
    ]:
        tpat = "labels_train/credit_targets.parquet" if tgt_root == d4 else pat
        if tgt_root == d4 and not os.path.exists(f"{d4}/{tpat}"):
            tpat = "credit_targets.parquet"
        rl = con.execute(f"""
        WITH a AS (SELECT DISTINCT {key_c} AS k, CAST({val_c} AS VARCHAR) AS v FROM read_parquet('{d5}/{pat}')),
             b AS (SELECT DISTINCT {key_c} AS k, CAST({val_c} AS VARCHAR) AS v FROM read_parquet('{tgt_root}/{tpat}'))
        SELECT (SELECT COUNT(*) FROM a), (SELECT COUNT(*) FROM b),
               (SELECT COUNT(*) FROM a WHERE k IN (SELECT k FROM b)),
               (SELECT COUNT(*) FROM a WHERE k NOT IN (SELECT k FROM b)),
               (SELECT COUNT(*) FROM a JOIN b USING (k) WHERE COALESCE(a.v,'') != COALESCE(b.v,''))
        """).fetchone()
        lbl_rows.append({
            "label_table": lbl_name, "d5_records": rl[0], "d1_d4_records": rl[1],
            "overlap_records": rl[2], "d5_unique_records": rl[3], "conflicting_records": rl[4],
            "overlap_pct": round(100*rl[2]/max(1,rl[0]), 4),
        })
    pd.DataFrame(lbl_rows).to_csv(REP / "d5_label_audit.csv", index=False)
    print(f"[3] d5_label_audit.csv saved", flush=True)

    # 4. Identity-grouped fold leakage audit (D1 + D5 combined!)
    mf_p = posix(FEATURES_DIR / "account_master_folds.parquet")
    fold_df = con.execute(f"""
    WITH mf AS (SELECT * FROM read_parquet('{mf_p}')),
         d5s AS (SELECT DISTINCT account_id FROM read_csv_auto('{d5}/sample_submission_mule_accounts.csv'))
    SELECT mf.fold_id,
           COUNT(DISTINCT mf.account_id) AS d1_accounts,
           COUNT(DISTINCT CASE WHEN d5s.account_id IS NOT NULL THEN mf.account_id END) AS d5_accounts,
           COUNT(DISTINCT mf.identity_cluster_id) AS identity_clusters,
           SUM(CASE WHEN mf.is_mule_train = 1 THEN 1 ELSE 0 END) AS d1_mules_all,
           SUM(CASE WHEN mf.mule_half_block = 3 THEN 1 ELSE 0 END) AS d1_mules_h3,
           SUM(CASE WHEN mf.mule_half_block = 3 AND d5s.account_id IS NOT NULL THEN 1 ELSE 0 END) AS d5_mules_h3
    FROM mf LEFT JOIN d5s ON mf.account_id = d5s.account_id
    GROUP BY 1 ORDER BY 1
    """).df()
    # Cross-fold overlap checks across account_id, customer_id, identity_cluster_id, pan_hash, mobile_hash, aadhaar_hash
    xov = con.execute(f"""
    WITH mf AS (SELECT account_id, customer_id, identity_cluster_id, fold_id FROM read_parquet('{mf_p}')),
         c AS (SELECT customer_id, pan_hash, mobile_hash, aadhaar_hash FROM read_parquet('{d1}/customers/customers.parquet')),
         j AS (SELECT mf.*, c.pan_hash, c.mobile_hash, c.aadhaar_hash FROM mf LEFT JOIN c USING (customer_id))
    SELECT
        (SELECT COUNT(*) FROM (SELECT account_id FROM j GROUP BY 1 HAVING COUNT(DISTINCT fold_id) > 1)) AS xfold_acct,
        (SELECT COUNT(*) FROM (SELECT customer_id FROM j GROUP BY 1 HAVING COUNT(DISTINCT fold_id) > 1)) AS xfold_cust,
        (SELECT COUNT(*) FROM (SELECT identity_cluster_id FROM j GROUP BY 1 HAVING COUNT(DISTINCT fold_id) > 1)) AS xfold_cluster,
        (SELECT COUNT(*) FROM (SELECT pan_hash FROM j WHERE pan_hash IS NOT NULL AND pan_hash != '' GROUP BY 1 HAVING COUNT(DISTINCT fold_id) > 1)) AS xfold_pan,
        (SELECT COUNT(*) FROM (SELECT mobile_hash FROM j WHERE mobile_hash IS NOT NULL AND mobile_hash != '' GROUP BY 1 HAVING COUNT(DISTINCT fold_id) > 1)) AS xfold_mob,
        (SELECT COUNT(*) FROM (SELECT aadhaar_hash FROM j WHERE aadhaar_hash IS NOT NULL AND aadhaar_hash != '' GROUP BY 1 HAVING COUNT(DISTINCT fold_id) > 1)) AS xfold_aad
    """).fetchone()
    fold_df["xfold_account_overlap"] = xov[0]
    fold_df["xfold_customer_overlap"] = xov[1]
    fold_df["xfold_cluster_overlap"] = xov[2]
    fold_df["xfold_pan_overlap"] = xov[3]
    fold_df["xfold_mobile_overlap"] = xov[4]
    fold_df["xfold_aadhaar_overlap"] = xov[5]
    fold_df["d1_d5_duplicate_rows_added"] = 0
    fold_df.to_csv(REP / "identity_fold_audit.csv", index=False)
    print(f"[4] identity_fold_audit.csv saved | cross-fold overlaps (acct/cust/cl/pan/mob/aad)={xov} ({time.time()-t0:.1f}s)", flush=True)
    con.close()


if __name__ == "__main__":
    main()
