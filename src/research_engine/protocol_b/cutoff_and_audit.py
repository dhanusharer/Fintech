"""
src/research_engine/protocol_b/cutoff_and_audit.py
R3 Protocol B — Stage 1:
  - Baseline 11-artifact SHA-256 verification & disk/RAM abort-reserve check
  - Formal Static Account Metadata As-Of Audit
  - Strict pre-alert Protocol B cutoffs (`transaction_timestamp < mule_flag_date` for positives;
    opening-vintage & horizon-matched reproducible pseudo-index dates for negative controls)
  - Symmetrical observable-history exclusion accounting (`open_dt <= obs_ref_cutoff` & `pre_txn_cnt >= 1`)
  - Outputs isolated under `features/v5_research/protocol_b/` and `output/research_v3_nested/full_protocol_b/`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd

from src.research_engine.config import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    BRANCH_PATH,
    CUSTOMERS_PATH,
    DEMOGRAPHICS_PATH,
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    MIN_FREE_DISK_BYTES,
    OBSERVATION_CUTOFF_ISO,
    PRODUCT_DETAILS_PATH,
    PROTECTED_ARTIFACTS,
    RANDOM_SEED,
    RESEARCH_OUTPUT_DIR,
    ROOT_DIR,
    TEST_ACCOUNTS_PATH,
    TRAIN_LABELS_PATH,
    TXN_GLOB,
    V5_FEATURES_DIR,
    check_resource_guardrails,
)

PB_FEAT_DIR = V5_FEATURES_DIR / "protocol_b"
PB_MOD_DIR = PB_FEAT_DIR / "modules"
PB_GRAPH_DIR = PB_FEAT_DIR / "graph"
PB_OUT_DIR = ROOT_DIR / "output" / "research_v3_nested" / "full_protocol_b"
PB_MOD_OUT_DIR = ROOT_DIR / "models" / "research_v3_nested" / "full_protocol_b"
PB_REP_DIR = ROOT_DIR / "reports" / "remediation_r1" / "protocol_b"

PB_CUTOFF_PATH = PB_FEAT_DIR / "pb_index_cutoffs.parquet"
GLOBAL_OBS_CUTOFF_TS = pd.Timestamp("2025-06-30 23:59:59")


def ensure_pb_dirs() -> None:
    for d in (PB_FEAT_DIR, PB_MOD_DIR, PB_GRAPH_DIR, PB_OUT_DIR, PB_MOD_OUT_DIR, PB_REP_DIR, PB_OUT_DIR / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_artifacts() -> Dict[str, Any]:
    gate0 = json.loads((RESEARCH_OUTPUT_DIR / "gate0_manifest.json").read_text(encoding="utf-8"))["protected_artifacts"]
    recs: Dict[str, Any] = {}
    all_ok = True
    for rel in PROTECTED_ARTIFACTS:
        p = ROOT_DIR / rel
        exists = p.exists()
        actual = _sha256_file(p) if exists else None
        exp = gate0.get(rel, {}).get("sha256")
        ok = bool(exists and actual == exp)
        if not ok:
            all_ok = False
        recs[rel] = {"exists": exists, "sha256": actual, "matches_gate0": ok}
    return {"all_matched": all_ok, "verified_count": sum(1 for v in recs.values() if v["matches_gate0"]), "artifacts": recs}


def run_as_of_metadata_audit(cutoff_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Audit every field in accounts, accounts-additional, customers, demographics, product_details, and branch
    against Protocol B cutoffs to distinguish safe static fields vs. post-cutoff / end-of-extract snapshot fields.
    """
    accts = pd.read_parquet(ACCOUNTS_PATH)
    cust = pd.read_parquet(CUSTOMERS_PATH)
    demo = pd.read_parquet(DEMOGRAPHICS_PATH)
    df = cutoff_df.drop(columns=["account_opening_date"], errors="ignore").merge(accts, on="account_id", how="left").merge(cust, on="customer_id", how="left").merge(
        demo[["customer_id", "address_last_update_date", "passbook_last_update_date", "joint_account_flag", "nri_flag"]],
        on="customer_id",
        how="left",
    )
    obs_cut = pd.to_datetime(df["obs_ref_cutoff"])

    date_audit: Dict[str, Any] = {}
    for col in [
        "account_opening_date",
        "relationship_start_date",
        "last_mobile_update_date",
        "last_kyc_date",
        "freeze_date",
        "unfreeze_date",
        "address_last_update_date",
        "passbook_last_update_date",
    ]:
        dt = pd.to_datetime(df[col], errors="coerce")
        after_all = int((dt.notna() & (dt > obs_cut)).sum())
        after_elig = int((df["pb_eligible"] & dt.notna() & (dt > obs_cut)).sum())
        after_elig_pos = int((df["pb_eligible"] & (df["is_mule"] == 1) & dt.notna() & (dt > obs_cut)).sum())
        after_elig_neg = int((df["pb_eligible"] & (df["is_mule"] == 0) & dt.notna() & (dt > obs_cut)).sum())
        date_audit[col] = {
            "non_null": int(dt.notna().sum()),
            "after_obs_cutoff_all_96091": after_all,
            "after_obs_cutoff_eligible": after_elig,
            "after_eligible_pos": after_elig_pos,
            "after_eligible_neg": after_elig_neg,
        }

    field_decisions = {
        "EXCLUDE_POST_OUTCOME_OR_POST_CUTOFF": [
            {"field": "account_status", "reason": "End-of-horizon state (frozen=49.1% pos vs 4.5% neg); reconstructable freeze history incomplete."},
            {"field": "freeze_date", "reason": "Post-outcome enforcement event (1,366 after PB cutoff)."},
            {"field": "unfreeze_date", "reason": "Post-outcome enforcement event (534 after PB cutoff)."},
            {"field": "last_mobile_update_date", "reason": "Single latest snapshot date overwritten post-cutoff (6,812 after PB cutoff; masking to NaN still leaks future update propensity)."},
            {"field": "last_kyc_date", "reason": "Single latest snapshot date overwritten post-cutoff (13,912 after PB cutoff; 41.8% pos vs 13.7% neg post-cutoff overwrite asymmetry)."},
            {"field": "kyc_compliant", "reason": "Paired current state with last_kyc_date; excluded alongside last_kyc_date."},
            {"field": "address_last_update_date", "reason": "Single latest update date without change log (overwritten post-cutoff)."},
            {"field": "passbook_last_update_date", "reason": "Single latest update date without change log (overwritten post-cutoff)."},
            {"field": "accounts.avg_balance", "reason": "End-of-extract snapshot balance replaced by strict pre-cutoff Module K balance_after_transaction trajectory (ts < eff_txn_cutoff)."},
            {"field": "accounts.monthly_avg_balance", "reason": "End-of-extract snapshot balance replaced by strict pre-cutoff Module K trajectory."},
            {"field": "accounts.quarterly_avg_balance", "reason": "End-of-extract snapshot balance replaced by strict pre-cutoff Module K trajectory."},
            {"field": "accounts.daily_avg_balance", "reason": "End-of-extract snapshot balance replaced by strict pre-cutoff Module K trajectory."},
            {"field": "demographics.nri_flag,gender,date_of_birth,name,phone_number,address", "reason": "Forbidden demographic / PII attributes excluded under governance policy."},
            {"field": "features/all_features_v4.parquet", "reason": "Full-history 2025-06-30 Protocol A matrix + frozen/update snapshot features; completely excluded in Protocol B."},
        ],
        "STATIC_OR_POINT_IN_TIME_SAFE": [
            {"field": "account_opening_date", "handling": "Strictly <= obs_ref_cutoff for all eligible accounts; exact ml_account_age_days = obs_ref_cutoff - open_dt."},
            {"field": "relationship_start_date", "handling": "Clamped if > obs_ref_cutoff only to 0 days with explicit prior-open consistency; ml_cust_rel_days."},
            {"field": "product_code, product_family, scheme_code, currency_code, branch_code, branch_pin, rural_branch, nomination_flag, cheque_allowed, cheque_availed, num_chequebooks", "handling": "Treated as structural/product configuration (schema lacks change-log timestamps; flagged as quasi-static schema limitation)."},
            {"field": "customers.pan_available, aadhaar_available, passport_available, mobile_banking_flag, internet_banking_flag, atm_card_flag, demat_flag, credit_card_flag, fastag_flag, customer_pin, permanent_pin", "handling": "Treated as structural customer profile (schema lacks change-log timestamps; documented in limitation section)."},
            {"field": "demographics.joint_account_flag", "handling": "Structural joint account indicator (non-protected governance flag)."},
            {"field": "product_details.*", "handling": "Schema lacks snapshot timestamps; included cleanly inside full E4a/E4b and excluded from pure txn+opening E0 baseline."},
            {"field": "branch.*", "handling": "Static branch capacity/type combined ONLY with strict pre-cutoff Module M transaction graph aggregates (edges_pb)."},
        ],
    }

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "date_field_post_cutoff_counts": date_audit,
        "field_classification": field_decisions,
    }
    (PB_OUT_DIR / "pb_as_of_metadata_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def build_protocol_b_cutoffs_and_preflight() -> Dict[str, Any]:
    """
    Build reproducible Protocol B observation cutoffs across canonical 96,091 labelled accounts
    WITHOUT touching any test account or test label:
      - Positives: strict eff_txn_cutoff = mule_flag_date (enforcing txn.ts < mule_flag_date),
        and obs_ref_cutoff = min(mule_flag_date, 2025-06-30 23:59:59) so post-2025-06-30 flags
        never leak artificial >199d gaps since raw transactions stop 2025-06-30 23:59:59.
      - Eligible Positives: open_dt <= obs_ref_cutoff AND >=1 txn strictly before eff_txn_cutoff (n=2,484).
      - Controls: Vintage-stratified matching (deciles of eligible positive account_opening_date, seed=42)
        grouped per customer_id; draws empirical (obs_ref_cutoff, horizon_s) from same opening vintage.
      - Eligible Controls: open_dt <= obs_ref_cutoff AND >=1 txn strictly before eff_txn_cutoff.
    """
    ensure_pb_dirs()
    res0 = check_resource_guardrails("pb_preflight_start")
    prot = verify_protected_artifacts()
    assert prot["all_matched"], f"Protected artifact mismatch: {prot}"

    folds_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    labels_df = pd.read_parquet(TRAIN_LABELS_PATH)[["account_id", "is_mule", "mule_flag_date"]]
    accts_df = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id", "account_opening_date"])
    test_df = pd.read_parquet(TEST_ACCOUNTS_PATH, columns=["account_id"])

    assert int((folds_df.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0
    assert len(set(folds_df["account_id"]).intersection(set(test_df["account_id"]))) == 0
    assert len(folds_df) == 96091

    df = (
        folds_df[["account_id", "customer_id", "fold_id"]]
        .merge(labels_df, on="account_id", how="inner")
        .merge(accts_df, on="account_id", how="left")
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    df["open_dt"] = pd.to_datetime(df["account_opening_date"], errors="coerce")
    df["flag_dt"] = pd.to_datetime(df["mule_flag_date"], errors="coerce")
    pos_m = df["is_mule"] == 1

    # Count strict pre-flag transactions for positives using raw DuckDB scan (one-shot for 2,683 positives)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
    con.execute(f"SET threads={DUCKDB_THREADS};")
    pos_tbl = df.loc[pos_m, ["account_id", "flag_dt"]].copy()
    con.register("pos_tbl", pos_tbl)
    pos_tx = con.execute(
        f"""
        SELECT p.account_id, COUNT(t.transaction_id) AS pre_pos_cnt
        FROM pos_tbl p
        LEFT JOIN read_parquet('{TXN_GLOB}') t
          ON p.account_id = t.account_id
         AND CAST(t.transaction_timestamp AS TIMESTAMP) < p.flag_dt
        GROUP BY 1
        """
    ).df()
    df = df.merge(pos_tx, on="account_id", how="left")

    df["obs_ref_cutoff"] = pd.NaT
    df["eff_txn_cutoff"] = pd.NaT
    df.loc[pos_m, "eff_txn_cutoff"] = df.loc[pos_m, "flag_dt"]
    df.loc[pos_m, "obs_ref_cutoff"] = df.loc[pos_m, "flag_dt"].clip(upper=GLOBAL_OBS_CUTOFF_TS)

    pos_elig = (
        pos_m
        & df["flag_dt"].notna()
        & df["open_dt"].notna()
        & (df["open_dt"] <= df["obs_ref_cutoff"])
        & (df["pre_pos_cnt"].fillna(0) >= 1)
    )

    pos_ref = df.loc[pos_elig, ["open_dt", "obs_ref_cutoff"]].copy()
    pos_ref["horizon_s"] = (pos_ref["obs_ref_cutoff"] - pos_ref["open_dt"]).dt.total_seconds().clip(lower=1.0)
    pos_ref["open_ep"] = pos_ref["open_dt"].dt.as_unit("s").astype("int64")
    pos_ref["cut_ep"] = pos_ref["obs_ref_cutoff"].dt.as_unit("s").astype("int64")

    bins = np.quantile(pos_ref["open_ep"], np.linspace(0, 1, 11))
    bins[0] -= 1e9
    bins[-1] += 1e9
    pos_ref["vbin"] = np.digitize(pos_ref["open_ep"], bins) - 1
    pool_by_bin = {b: pos_ref.loc[pos_ref["vbin"] == b, ["cut_ep", "horizon_s"]].to_numpy() for b in range(10)}
    global_pool = pos_ref[["cut_ep", "horizon_s"]].to_numpy()

    # Vintage-matched pseudo-index assignment per customer_id (seed=42)
    rng = np.random.default_rng(RANDOM_SEED)
    neg_custs = df.loc[~pos_m, ["customer_id", "open_dt"]].groupby("customer_id", as_index=False)["open_dt"].max().sort_values("customer_id")
    neg_custs["open_ep"] = neg_custs["open_dt"].dt.as_unit("s").astype("int64")
    neg_custs["vbin"] = np.clip(np.digitize(neg_custs["open_ep"], bins) - 1, 0, 9)
    cut_global_ep = int(GLOBAL_OBS_CUTOFF_TS.timestamp())

    cid_to_cut: Dict[str, pd.Timestamp] = {}
    for cid, oep, vb in zip(neg_custs["customer_id"], neg_custs["open_ep"], neg_custs["vbin"]):
        pool = pool_by_bin[int(vb)]
        if len(pool) == 0:
            pool = global_pool
        pick_c, pick_h = pool[rng.integers(0, len(pool))]
        if pick_c > oep + 86400:
            c_ep = int(pick_c)
        else:
            c_ep = int(min(cut_global_ep, oep + max(86400, int(pick_h))))
        cid_to_cut[cid] = pd.Timestamp(c_ep, unit="s")

    neg_cuts = pd.to_datetime(df.loc[~pos_m, "customer_id"].map(cid_to_cut)).clip(upper=GLOBAL_OBS_CUTOFF_TS)
    df.loc[~pos_m, "obs_ref_cutoff"] = neg_cuts
    df.loc[~pos_m, "eff_txn_cutoff"] = neg_cuts

    # Count strict pre-cutoff transactions across negative controls in one clean bounded scan
    neg_tbl = df.loc[~pos_m, ["account_id", "eff_txn_cutoff"]].copy()
    con.register("neg_tbl", neg_tbl)
    neg_tx = con.execute(
        f"""
        SELECT n.account_id, COUNT(t.transaction_id) AS pre_neg_cnt
        FROM neg_tbl n
        LEFT JOIN read_parquet('{TXN_GLOB}') t
          ON n.account_id = t.account_id
         AND CAST(t.transaction_timestamp AS TIMESTAMP) < n.eff_txn_cutoff
        GROUP BY 1
        """
    ).df()
    con.close()
    df = df.merge(neg_tx, on="account_id", how="left")

    df["pre_cutoff_txn_count"] = np.where(pos_m, df["pre_pos_cnt"].fillna(0), df["pre_neg_cnt"].fillna(0)).astype(np.int64)
    df["exclusion_reason"] = "ELIGIBLE"
    df.loc[df["open_dt"].isna(), "exclusion_reason"] = "MISSING_OPEN_DATE"
    df.loc[pos_m & df["flag_dt"].notna() & df["open_dt"].notna() & (df["open_dt"] > df["obs_ref_cutoff"]), "exclusion_reason"] = "POS_OPEN_AFTER_FLAG_DATE"
    df.loc[(df["exclusion_reason"] == "ELIGIBLE") & (df["pre_cutoff_txn_count"] < 1), "exclusion_reason"] = np.where(
        pos_m[(df["exclusion_reason"] == "ELIGIBLE") & (df["pre_cutoff_txn_count"] < 1)],
        "POS_ZERO_PRE_FLAG_TXNS",
        "NEG_ZERO_PRE_CUTOFF_TXNS",
    )
    df["pb_eligible"] = df["exclusion_reason"] == "ELIGIBLE"
    df["horizon_days"] = ((df["obs_ref_cutoff"] - df["open_dt"]).dt.total_seconds() / 86400.0).astype(np.float64)

    out_df = df[
        [
            "account_id",
            "customer_id",
            "fold_id",
            "is_mule",
            "account_opening_date",
            "eff_txn_cutoff",
            "obs_ref_cutoff",
            "pre_cutoff_txn_count",
            "horizon_days",
            "pb_eligible",
            "exclusion_reason",
        ]
    ].copy()
    # Explicitly ensure mule_flag_date is NOT saved inside the Protocol B model cutoff table
    tmp_p = PB_CUTOFF_PATH.with_suffix(".tmp.parquet")
    out_df.to_parquet(tmp_p, index=False)
    tmp_p.replace(PB_CUTOFF_PATH)

    audit = run_as_of_metadata_audit(out_df)

    # Summarize horizons, calendar coverage, folds & exclusions cleanly
    elig = out_df[out_df["pb_eligible"]].copy()
    pos_e = elig[elig["is_mule"] == 1]
    neg_e = elig[elig["is_mule"] == 0]
    excl_counts = out_df.loc[~out_df["pb_eligible"]].groupby(["is_mule", "exclusion_reason"]).size().to_dict()
    fold_summary = []
    for fid, g in elig.groupby("fold_id"):
        fold_summary.append({
            "fold_id": int(fid),
            "n_accts": int(len(g)),
            "n_pos": int((g["is_mule"] == 1).sum()),
            "n_neg": int((g["is_mule"] == 0).sum()),
            "prev_pct": round(float(g["is_mule"].mean()) * 100.0, 4),
        })

    preflight = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_status": "PASS",
        "matching_algorithm": "Vintage-stratified (10 opening-date deciles of eligible positives), grouped by customer_id, random_seed=42; strict ts < eff_txn_cutoff.",
        "total_labelled_accounts": int(len(out_df)),
        "eligible_accounts": int(len(elig)),
        "eligible_positives": int(len(pos_e)),
        "eligible_negatives": int(len(neg_e)),
        "eligible_prevalence_pct": round(float(elig["is_mule"].mean()) * 100.0, 4),
        "eligible_unique_customers": int(elig["customer_id"].nunique()),
        "eligible_cross_fold_customer_leaks": int((elig.groupby("customer_id")["fold_id"].nunique() > 1).sum()),
        "excluded_accounts_total": int((~out_df["pb_eligible"]).sum()),
        "excluded_breakdown": {f"is_mule={k[0]}|{k[1]}": int(v) for k, v in excl_counts.items()},
        "horizon_quantiles_days": {
            "positives_p05_p25_p50_p75_p95": [round(float(x), 1) for x in np.quantile(pos_e["horizon_days"], [0.05, 0.25, 0.50, 0.75, 0.95])],
            "negatives_p05_p25_p50_p75_p95": [round(float(x), 1) for x in np.quantile(neg_e["horizon_days"], [0.05, 0.25, 0.50, 0.75, 0.95])],
        },
        "calendar_quantiles_utc": {
            "positives_p05_p25_p50_p75_p95": pos_e["obs_ref_cutoff"].quantile([0.05, 0.25, 0.50, 0.75, 0.95]).astype(str).tolist(),
            "negatives_p05_p25_p50_p75_p95": neg_e["obs_ref_cutoff"].quantile([0.05, 0.25, 0.50, 0.75, 0.95]).astype(str).tolist(),
        },
        "eligible_folds": fold_summary,
        "protected_artifacts": prot,
        "resources_start": res0,
        "abort_reserve_gib": round(MIN_FREE_DISK_BYTES / (1024 ** 3), 2),
        "as_of_audit_summary": audit["date_field_post_cutoff_counts"],
    }
    (PB_OUT_DIR / "pb_preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    return preflight


if __name__ == "__main__":
    out = build_protocol_b_cutoffs_and_preflight()
    print(
        f"PB_PREFLIGHT_OK | elig={out['eligible_accounts']} | pos={out['eligible_positives']} | "
        f"excl={out['excluded_accounts_total']} | free_disk={out['resources_start']['free_disk_gib']} GiB"
    )
